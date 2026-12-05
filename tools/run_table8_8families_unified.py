#!/usr/bin/env python3
"""Unified 8-SDD-scene-family evaluation for Table VIII (standard b=0.01 protocol).

Stages:
  --stage fixed    Run the 5 new/reused dense scenes under Clean Fixed (isolated Docker, seed=0)
  --stage vlm      Query qwen3.8-flash (10 calls: 5 scenes x {person, biker}) and compile (rho, T)
  --stage sams     Run the 5 dense scenes under SAMS-PHD Default (isolated Docker, seed=0)
  --stage summary  Print VLM audit table + complete 8-family unified summary table (reusing accepted deathCircle/nexus/hyang)
"""

from __future__ import annotations

import argparse
import ast
import base64
import concurrent.futures
import json
import os
import queue
import re
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib import request as urlrequest


REPO_ROOT = Path(__file__).resolve().parents[1]
DOCKER_RUNNER = REPO_ROOT / "LLM_PHDmix/docker/noetic/run_container.sh"
CONTAINER_ROOT = Path("/workspace/SPHD")
PROMPT_PATH = REPO_ROOT / "experiments/prompts/scene_only_mode_descriptor_v1.txt"
OUT_ROOT = REPO_ROOT / "runs/taes_revision/table8_8families_unified"

W1_W2_JSON = REPO_ROOT / "runs/taes_revision/w1_w2/results.json"
CLEAN_AUDIT_JSON = REPO_ROOT / "runs/taes_revision/table8_clean_audit/results.json"
DEFAULT_SAMS_JSON = REPO_ROOT / "runs/taes_revision/table8_default_sams/results.json"

MODEL_NAMES = {
    0: "Static (near-zero displacement)",
    1: "GRW (locally irregular or maneuvering motion)",
    2: "CV (approximately constant short-horizon velocity)",
}


@dataclass(frozen=True)
class SceneJob:
    scene: str
    seq_rel: str
    expected_frames: int


NEW_FIVE_SCENES = [
    SceneJob("gates", "data/SDD_MOT/train/SDD-35s-gates-video3-ped-biker-f0-dense", 1050),
    SceneJob("bookstore", "data/SDD_MOT/train/SDD-35s-bookstore-video0-ped-biker-f8558-dense", 1050),
    SceneJob("coupa", "data/SDD_MOT/train/SDD-35s-coupa-video0-ped-biker-f1500", 1050),
    SceneJob("little", "data/SDD_MOT/train/SDD-35s-little-video3-ped-biker-f10600-dense", 1050),
    SceneJob("quad", "data/SDD_MOT/train/SDD-35s-quad-video1-ped-biker-f0-dense", 509),
]


def h2c(p: Path) -> str:
    return str(CONTAINER_ROOT / p.resolve().relative_to(REPO_ROOT.resolve()))


def load_metric_yaml(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        out[k.strip()] = v.strip()
    return out


def parse_ospa(path: Path) -> Dict[str, float]:
    if not path.is_file():
        return {"frames": 0}
    cols: List[str] = []
    rows: List[Dict[str, float]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith("# columns:"):
            cols = s.split(":", 1)[1].strip().split()
            continue
        if s.startswith("#") or not cols:
            continue
        parts = s.split()
        if len(parts) < len(cols):
            continue
        rows.append({c: float(v) for c, v in zip(cols, parts)})
    if not rows:
        return {"frames": 0}
    c = rows[0].get("cutoff", 10.0)
    n = len(rows)

    def summarize(ospa_k: str, est_k: str, gt_k: str) -> Dict[str, float]:
        os_v = [r[ospa_k] for r in rows]
        cd_v = [
            c * abs(r[est_k] - r[gt_k]) / max(r[est_k], r[gt_k])
            if max(r[est_k], r[gt_k]) > 0
            else 0.0
            for r in rows
        ]
        lc_v = [o - cd for o, cd in zip(os_v, cd_v)]
        max_add_err = max(abs((l + cd) - o) for l, cd, o in zip(lc_v, cd_v, os_v))
        return {
            "ospa": sum(os_v) / n,
            "loc": sum(lc_v) / n,
            "card": sum(cd_v) / n,
            "gt_n": sum(r[gt_k] for r in rows) / n,
            "est_n": sum(r[est_k] for r in rows) / n,
            "max_add_err": max_add_err,
        }

    all_s = summarize("ospa_all", "est_n", "gt_n")
    out: Dict[str, float] = {"frames": n, **all_s}
    if "ospa_person" in cols and "est_n_person" in cols:
        ps = summarize("ospa_person", "est_n_person", "gt_n_person")
        for k, v in ps.items():
            out[f"person_{k}"] = v
    if "ospa_biker" in cols and "est_n_biker" in cols:
        bs = summarize("ospa_biker", "est_n_biker", "gt_n_biker")
        for k, v in bs.items():
            out[f"biker_{k}"] = v
    return out


# ---------- Exact Constrained Adapter (matches vlm_mode_transition_adapter.py + sdd_nexus_multiclass_all_vlm.launch) ----------

def _normalize_probs(values: List[float]) -> List[float]:
    clipped = [max(0.0, float(v)) for v in values]
    total = sum(clipped)
    if total <= 0.0:
        return [1.0 / float(len(clipped)) for _ in clipped]
    return [v / total for v in clipped]


def compile_constrained_adapter(
    descriptor: Dict[str, Any],
    mode_ids: List[int] = [1, 2],
    confidence_threshold: float = 0.3,
    suppressed_mode_prob: float = 1e-3,
    neutral_stay_prob: float = 0.97,
    guided_stay_prob_min: float = 0.90,
    guided_stay_prob: float = 0.995,
    excluded_stay_prob: float = 0.10,
    descriptor_prior_gamma_base: float = 1.0,
    descriptor_prior_gamma_scale: float = 2.0,
) -> Dict[str, Any]:
    conf = max(0.0, min(1.0, float(descriptor.get("confidence", 0.0))))
    neutral_priors = [1.0 / len(mode_ids) for _ in mode_ids]
    off_n = (1.0 - neutral_stay_prob) / float(len(mode_ids) - 1)
    neutral_matrix = [
        neutral_stay_prob if i == j else off_n
        for i in range(len(mode_ids))
        for j in range(len(mode_ids))
    ]
    if conf < confidence_threshold:
        return {
            "accepted": False,
            "reason": f"below_confidence_threshold:{confidence_threshold}",
            "mode_priors": neutral_priors,
            "transition_matrix": neutral_matrix,
        }

    active_modes = [int(x) for x in descriptor["active_modes"]]
    excluded_modes = [int(x) for x in descriptor.get("excluded_modes", [])]
    active_prior = _normalize_probs([float(x) for x in descriptor["prior"]])
    allowed = set(mode_ids)
    if not active_modes or len(active_modes) != len(active_prior):
        raise ValueError("invalid active_modes/prior length")
    if any(m not in allowed for m in active_modes + excluded_modes):
        raise ValueError(f"mode outside {mode_ids}")

    guided = [suppressed_mode_prob for _ in mode_ids]
    for m, p in zip(active_modes, active_prior):
        guided[mode_ids.index(m)] = p
    for m in excluded_modes:
        guided[mode_ids.index(m)] = suppressed_mode_prob
    guided = _normalize_probs(guided)

    # Confidence sharpening (matches _sharpen_descriptor_prior)
    gamma = max(1.0, descriptor_prior_gamma_base + descriptor_prior_gamma_scale * conf)
    if gamma > 1.0:
        guided = _normalize_probs([pow(max(1e-9, p), gamma) for p in guided])

    # Guided transition matrix (matches _build_guided_matrix)
    n = len(mode_ids)
    active_stay_min = min(guided_stay_prob_min, guided_stay_prob)
    active_stay_max = max(guided_stay_prob_min, guided_stay_prob)
    suppressed_threshold = suppressed_mode_prob * 2.0
    guided_matrix: List[float] = []
    for i in range(n):
        if guided[i] <= suppressed_threshold:
            stay = excluded_stay_prob
        else:
            stay = active_stay_min + (active_stay_max - active_stay_min) * guided[i]
        row = [0.0 for _ in range(n)]
        row[i] = stay
        other_mass = max(0.0, 1.0 - stay)
        other_priors = [guided[j] if j != i else 0.0 for j in range(n)]
        denom = sum(other_priors)
        if denom <= 0.0:
            row[i] = 1.0
        else:
            for j in range(n):
                if j != i:
                    row[j] = other_mass * other_priors[j] / denom
        guided_matrix.extend(row)

    # Confidence-weighted blend with neutral
    priors = _normalize_probs([(1.0 - conf) * a + conf * b for a, b in zip(neutral_priors, guided)])
    matrix = [(1.0 - conf) * a + conf * b for a, b in zip(neutral_matrix, guided_matrix)]

    return {
        "accepted": True,
        "gamma": round(gamma, 4),
        "guided_priors_pre_blend": [round(x, 6) for x in guided],
        "mode_priors": [round(x, 6) for x in priors],
        "transition_matrix": [round(x, 6) for x in matrix],
    }


def strip_code_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\n", "", s)
        s = re.sub(r"\n```$", "", s)
    return s.strip()


def extract_first_json_object(s: str) -> Optional[str]:
    s = s.strip()
    if not s:
        return None
    if s.startswith("{") and s.endswith("}"):
        return s
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]
    return None


def stage_vlm(model: str, api_base: str, api_key_env: str) -> None:
    api_key = os.environ.get(api_key_env, "").strip()
    if not api_key:
        raise SystemExit(f"ERROR: environment variable {api_key_env} is not set.")

    instruction = PROMPT_PATH.read_text(encoding="utf-8").strip()
    vlm_dir = OUT_ROOT / "vlm_priors"
    vlm_dir.mkdir(parents=True, exist_ok=True)
    allowed_ids = [1, 2]
    candidates = "; ".join(f"{mid}={MODEL_NAMES[mid]}" for mid in allowed_ids)

    calls: List[Tuple[SceneJob, str]] = []
    for job in NEW_FIVE_SCENES:
        calls.append((job, "person"))
        calls.append((job, "biker"))

    def query_one(item: Tuple[SceneJob, str]) -> Dict[str, Any]:
        job, target_type = item
        img_path = REPO_ROOT / job.seq_rel / "img1/000001.jpg"
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        data_url = f"data:image/jpeg;base64,{b64}"
        text_prompt = (
            f"{instruction}\n"
            f"frame=1\n"
            f"target_type={target_type}\n"
            f"candidate_motion_models={candidates}"
        )
        payload = {
            "model": model,
            "temperature": 0.0,
            "enable_thinking": False,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": text_prompt},
                    ],
                }
            ],
        }
        url = f"{api_base.rstrip('/')}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        body = json.dumps(payload).encode("utf-8")
        raw_content = ""
        err = ""
        t0 = time.perf_counter()
        for attempt in range(3):
            t0 = time.perf_counter()
            try:
                req = urlrequest.Request(url=url, data=body, headers=headers, method="POST")
                with urlrequest.urlopen(req, timeout=60.0) as resp:
                    resp_obj = json.loads(resp.read().decode("utf-8"))
                raw_content = str(resp_obj["choices"][0]["message"]["content"])
                err = ""
                break
            except Exception as exc:
                err = str(exc)
                time.sleep(1.5 * (attempt + 1))
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if err:
            raise RuntimeError(f"VLM call failed for {job.scene}/{target_type}: {err}")

        blob = extract_first_json_object(strip_code_fences(raw_content))
        if blob is None:
            raise RuntimeError(f"No JSON returned for {job.scene}/{target_type}: {raw_content}")
        try:
            descriptor = json.loads(blob)
        except json.JSONDecodeError:
            descriptor = ast.literal_eval(blob)

        compiled = compile_constrained_adapter(descriptor, mode_ids=[1, 2])
        rec = {
            "scene": job.scene,
            "seq_rel": job.seq_rel,
            "image": str(img_path.relative_to(REPO_ROOT)),
            "target_type": target_type,
            "model": model,
            "temperature": 0.0,
            "enable_thinking": False,
            "prompt_file": str(PROMPT_PATH.relative_to(REPO_ROOT)),
            "infer_ms": infer_ms,
            "raw_content": raw_content,
            "descriptor": descriptor,
            "compiled": compiled,
        }
        (vlm_dir / f"{job.scene}_{target_type}.json").write_text(
            json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(
            f"[VLM] {job.scene:10s} {target_type:6s} | raw={descriptor.get('active_modes')}:{descriptor.get('prior')} "
            f"conf={descriptor.get('confidence')} -> rho={compiled['mode_priors']} "
            f"T_diag=({compiled['transition_matrix'][0]:.3f},{compiled['transition_matrix'][3]:.3f}) [{infer_ms:.0f}ms]",
            flush=True,
        )
        return rec

    records: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        for rec in pool.map(query_one, calls):
            records.append(rec)

    (vlm_dir / "all_vlm_priors.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Saved 10 VLM records to {vlm_dir / 'all_vlm_priors.json'}")


def run_docker_fixed(job: SceneJob, port: int) -> Dict[str, Any]:
    case_dir = OUT_ROOT / f"{job.scene}_fixed"
    case_dir.mkdir(parents=True, exist_ok=True)
    ospa_path = case_dir / "ospa.txt"
    log_path = case_dir / "run.log"

    seq = REPO_ROOT / job.seq_rel
    metric = load_metric_yaml(seq / "auto_map/map_metric_auto.yaml")
    map_w = float(metric.get("map_width", metric.get("width", "40.0")))
    map_h = float(metric.get("map_height", metric.get("height", "30.0")))
    map_yaml = Path(metric["map_yaml"])
    if not map_yaml.is_absolute():
        map_yaml = (seq / "auto_map" / map_yaml).resolve()

    launch_args = [
        f"sphd_root:={CONTAINER_ROOT}",
        f"seq:={h2c(seq)}",
        "frame_start:=1",
        "frame_end:=-1",
        "loop:=false",
        "rviz:=false",
        "publish_image:=false",
        "publish_empty_target_frame_marker:=false",
        f"map_width:={map_w}",
        f"map_height:={map_h}",
        f"map_yaml:={h2c(map_yaml)}",
        "dt:=0.03333333333333333",
        "publisher_rate:=15.0",
        "post_run_sleep_sec:=3.0",
        "person_default_model_id:=1",
        "biker_default_model_id:=2",
        "vlm_enabled:=false",
        "ospa_peak_threshold:=1e-5",
        "birth_rate:=0.01",
        "num_particles_birth:=50",
        "num_particles_birth_per_measurement:=10",
        "frac_birth_measurement:=0.3",
        "rng_seed:=0",
        f"ospa_filename:={h2c(ospa_path)}",
    ]
    inner = " && ".join(
        [
            "source /opt/ros/noetic/setup.bash",
            "source /opt/sphd/devel/setup.bash",
            f"timeout 240s roslaunch -p {port} {CONTAINER_ROOT}/LLM_PHDmix/ros_ws/src/mot17_tools/launch/sdd_multiclass_ped_biker.launch "
            + " ".join(shlex.quote(a) for a in launch_args),
        ]
    )
    cmd = ["bash", str(DOCKER_RUNNER), "bash", "-lc", inner]
    env = os.environ.copy()
    env["ROS_MASTER_URI"] = f"http://127.0.0.1:{port}"
    t0 = time.time()
    print(f"[START Fixed port={port}] {job.scene}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
    elapsed = time.time() - t0
    stats = parse_ospa(ospa_path)
    log_txt = log_path.read_text(encoding="utf-8", errors="replace")
    imm_hits = len(re.findall(r"MotionPredictor:.*(?:IMM|multi-?mode).*enabled", log_txt, re.I))
    nb_match = re.findall(r"/phd_filter/num_particles_birth:\s*(\S+)", log_txt)
    fb_match = re.findall(r"/phd_filter/frac_birth_measurement:\s*(\S+)", log_txt)
    row = {
        "scene": job.scene,
        "method": "fixed",
        "seq_rel": job.seq_rel,
        "expected_frames": job.expected_frames,
        "returncode": proc.returncode,
        "elapsed_sec": round(elapsed, 1),
        "imm_hits": imm_hits,
        "nb": nb_match[0] if nb_match else "",
        "fb": fb_match[0] if fb_match else "",
        **stats,
    }
    (case_dir / "summary.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    print(
        f"[DONE  Fixed port={port}] {job.scene:10s}: rc={proc.returncode} frames={stats.get('frames')}/{job.expected_frames} "
        f"GT/f={stats.get('gt_n',0):.2f} OSPA={stats.get('ospa',-1):.4f} (L={stats.get('loc',-1):.3f}/C={stats.get('card',-1):.3f}) "
        f"imm={imm_hits} nb={row['nb']} fb={row['fb']} [{elapsed:.1f}s]",
        flush=True,
    )
    return row


def run_docker_sams(job: SceneJob, port: int, vlm_map: Dict[Tuple[str, str], Dict[str, Any]]) -> Dict[str, Any]:
    case_dir = OUT_ROOT / f"{job.scene}_sams"
    case_dir.mkdir(parents=True, exist_ok=True)
    ospa_path = case_dir / "ospa.txt"
    log_path = case_dir / "run.log"

    p_comp = vlm_map[(job.scene, "person")]["compiled"]
    b_comp = vlm_map[(job.scene, "biker")]["compiled"]

    seq = REPO_ROOT / job.seq_rel
    metric = load_metric_yaml(seq / "auto_map/map_metric_auto.yaml")
    map_w = float(metric.get("map_width", metric.get("width", "40.0")))
    map_h = float(metric.get("map_height", metric.get("height", "30.0")))
    map_yaml = Path(metric["map_yaml"])
    if not map_yaml.is_absolute():
        map_yaml = (seq / "auto_map" / map_yaml).resolve()

    def fmt_list(vals: List[float]) -> str:
        return "[" + ",".join(f"{v:.6f}" for v in vals) + "]"

    launch_args = [
        f"sphd_root:={CONTAINER_ROOT}",
        f"seq:={h2c(seq)}",
        "frame_start:=1",
        "frame_end:=-1",
        "loop:=false",
        "rviz:=false",
        "publish_image:=false",
        "publish_empty_target_frame_marker:=false",
        f"map_width:={map_w}",
        f"map_height:={map_h}",
        f"map_yaml:={h2c(map_yaml)}",
        "dt:=0.03333333333333333",
        "publisher_rate:=15.0",
        "post_run_sleep_sec:=3.0",
        "birth_rate:=0.01",
        "num_particles_birth:=50",
        "num_particles_birth_per_measurement:=10",
        "frac_birth_measurement:=0.3",
        "ospa_peak_threshold:=1e-5",
        "use_vlm_param_init:=false",
        "wait_for_vlm_init:=false",
        "apply_mode_params:=false",
        "preserve_birth_rate:=true",
        f"person_mode_priors:={fmt_list(p_comp['mode_priors'])}",
        f"person_transition_matrix:={fmt_list(p_comp['transition_matrix'])}",
        f"biker_mode_priors:={fmt_list(b_comp['mode_priors'])}",
        f"biker_transition_matrix:={fmt_list(b_comp['transition_matrix'])}",
        f"ospa_filename:={h2c(ospa_path)}",
    ]
    inner = " && ".join(
        [
            "source /opt/ros/noetic/setup.bash",
            "source /opt/sphd/devel/setup.bash",
            f"timeout 240s roslaunch -p {port} {CONTAINER_ROOT}/LLM_PHDmix/ros_ws/src/mot17_tools/launch/sdd_multiclass_ped_biker_paramgen.launch "
            + " ".join(shlex.quote(a) for a in launch_args),
        ]
    )
    cmd = ["bash", str(DOCKER_RUNNER), "bash", "-lc", inner]
    env = os.environ.copy()
    env["ROS_MASTER_URI"] = f"http://127.0.0.1:{port}"
    t0 = time.time()
    print(f"[START SAMS  port={port}] {job.scene}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
    elapsed = time.time() - t0
    stats = parse_ospa(ospa_path)
    log_txt = log_path.read_text(encoding="utf-8", errors="replace")
    imm_hits = len(re.findall(r"MotionPredictor:.*(?:IMM|multi-?mode).*enabled", log_txt, re.I))
    nb_match = re.findall(r"/phd_filter/num_particles_birth:\s*(\S+)", log_txt)
    fb_match = re.findall(r"/phd_filter/frac_birth_measurement:\s*(\S+)", log_txt)
    row = {
        "scene": job.scene,
        "method": "sams_default",
        "seq_rel": job.seq_rel,
        "expected_frames": job.expected_frames,
        "returncode": proc.returncode,
        "elapsed_sec": round(elapsed, 1),
        "imm_hits": imm_hits,
        "nb": nb_match[0] if nb_match else "",
        "fb": fb_match[0] if fb_match else "",
        "person_priors": p_comp["mode_priors"],
        "biker_priors": b_comp["mode_priors"],
        **stats,
    }
    (case_dir / "summary.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    print(
        f"[DONE  SAMS  port={port}] {job.scene:10s}: rc={proc.returncode} frames={stats.get('frames')}/{job.expected_frames} "
        f"GT/f={stats.get('gt_n',0):.2f} OSPA={stats.get('ospa',-1):.4f} (L={stats.get('loc',-1):.3f}/C={stats.get('card',-1):.3f}) "
        f"imm={imm_hits} nb={row['nb']} fb={row['fb']} [{elapsed:.1f}s]",
        flush=True,
    )
    return row


def stage_fixed() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    ports = [11510 + i for i in range(len(NEW_FIVE_SCENES))]
    by_scene: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        futs = {pool.submit(run_docker_fixed, j, p): j.scene for j, p in zip(NEW_FIVE_SCENES, ports)}
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            by_scene[r["scene"]] = r
    rows = [by_scene[j.scene] for j in NEW_FIVE_SCENES]
    (OUT_ROOT / "fixed_results.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


def stage_sams() -> None:
    vlm_file = OUT_ROOT / "vlm_priors/all_vlm_priors.json"
    if not vlm_file.is_file():
        raise SystemExit(f"Missing {vlm_file}; run --stage vlm first.")
    vlm_list = json.loads(vlm_file.read_text(encoding="utf-8"))
    vlm_map = {(r["scene"], r["target_type"]): r for r in vlm_list}

    ports = [11520 + i for i in range(len(NEW_FIVE_SCENES))]
    by_scene: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        futs = {pool.submit(run_docker_sams, j, p, vlm_map): j.scene for j, p in zip(NEW_FIVE_SCENES, ports)}
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            by_scene[r["scene"]] = r
    rows = [by_scene[j.scene] for j in NEW_FIVE_SCENES]
    (OUT_ROOT / "sams_results.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


def stage_summary() -> None:
    # Accepted 3 scenes (NEVER re-run)
    w1_w2 = {r["name"]: r for r in json.loads(W1_W2_JSON.read_text(encoding="utf-8"))}
    clean_audit = {(r["scene"], r["regime"]): r for r in json.loads(CLEAN_AUDIT_JSON.read_text(encoding="utf-8"))}
    default_sams = {(r["scene"], r["regime"]): r for r in json.loads(DEFAULT_SAMS_JSON.read_text(encoding="utf-8"))}

    fixed_new = {r["scene"]: r for r in json.loads((OUT_ROOT / "fixed_results.json").read_text(encoding="utf-8"))}
    sams_new = {r["scene"]: r for r in json.loads((OUT_ROOT / "sams_results.json").read_text(encoding="utf-8"))}

    rows_8 = [
        {
            "scene": "deathCircle",
            "classes": "P+B+C",
            "frames": int(w1_w2["dc_fixed_b001"]["frames"]),
            "gt_n": w1_w2["dc_fixed_b001"]["all_gt_n"],
            "fixed_ospa": w1_w2["dc_fixed_b001"]["all_ospa"],
            "fixed_loc": w1_w2["dc_fixed_b001"]["all_loc"],
            "fixed_card": w1_w2["dc_fixed_b001"]["all_card"],
            "sams_ospa": w1_w2["dc_sams_p3src_b001"]["all_ospa"],
            "sams_loc": w1_w2["dc_sams_p3src_b001"]["all_loc"],
            "sams_card": w1_w2["dc_sams_p3src_b001"]["all_card"],
            "source": "accepted w1_w2",
        },
        {
            "scene": "nexus",
            "classes": "P+B+C",
            "frames": int(w1_w2["nexus_fixed_b001"]["frames"]),
            "gt_n": w1_w2["nexus_fixed_b001"]["all_gt_n"],
            "fixed_ospa": w1_w2["nexus_fixed_b001"]["all_ospa"],
            "fixed_loc": w1_w2["nexus_fixed_b001"]["all_loc"],
            "fixed_card": w1_w2["nexus_fixed_b001"]["all_card"],
            "sams_ospa": w1_w2["nexus_sams_scheduled_b001"]["all_ospa"],
            "sams_loc": w1_w2["nexus_sams_scheduled_b001"]["all_loc"],
            "sams_card": w1_w2["nexus_sams_scheduled_b001"]["all_card"],
            "source": "accepted w1_w2",
        },
        {
            "scene": "hyang",
            "classes": "P+B",
            "frames": int(clean_audit[("hyang", "dense")]["frames"]),
            "gt_n": clean_audit[("hyang", "dense")]["gt_n"],
            "fixed_ospa": clean_audit[("hyang", "dense")]["ospa"],
            "fixed_loc": clean_audit[("hyang", "dense")]["loc"],
            "fixed_card": clean_audit[("hyang", "dense")]["card"],
            "sams_ospa": default_sams[("hyang", "dense")]["ospa"],
            "sams_loc": default_sams[("hyang", "dense")]["loc"],
            "sams_card": default_sams[("hyang", "dense")]["card"],
            "source": "accepted table8_default_sams",
        },
    ]
    for j in NEW_FIVE_SCENES:
        fx = fixed_new[j.scene]
        sm = sams_new[j.scene]
        rows_8.append(
            {
                "scene": j.scene,
                "classes": "P+B",
                "frames": int(fx["frames"]),
                "gt_n": fx["gt_n"],
                "fixed_ospa": fx["ospa"],
                "fixed_loc": fx["loc"],
                "fixed_card": fx["card"],
                "sams_ospa": sm["ospa"],
                "sams_loc": sm["loc"],
                "sams_card": sm["card"],
                "person_fixed": fx.get("person_ospa"),
                "person_sams": sm.get("person_ospa"),
                "biker_fixed": fx.get("biker_ospa"),
                "biker_sams": sm.get("biker_ospa"),
                "source": "table8_8families_unified",
            }
        )

    for r in rows_8:
        r["gain_pct"] = (r["sams_ospa"] - r["fixed_ospa"]) / r["fixed_ospa"] * 100.0

    mf = sum(r["fixed_ospa"] for r in rows_8) / len(rows_8)
    ms = sum(r["sams_ospa"] for r in rows_8) / len(rows_8)
    per_clip_pct = sum(r["gain_pct"] for r in rows_8) / len(rows_8)
    ratio_pct = (ms - mf) / mf * 100.0

    summary = {
        "rows_8": rows_8,
        "mean_8": {
            "mean_fixed": mf,
            "mean_sams": ms,
            "per_clip_pct": per_clip_pct,
            "ratio_mean_pct": ratio_pct,
        },
    }
    (OUT_ROOT / "unified_8families_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    print("\n=== 8-SDD-SCENE-FAMILY UNIFIED PROTOCOL SUMMARY ===")
    for r in rows_8:
        print(
            f"{r['scene']:12s} | {r['classes']:5s} | {r['frames']:4d}f | GT/f={r['gt_n']:5.2f} | "
            f"Fixed={r['fixed_ospa']:.3f} ({r['fixed_loc']:.3f}/{r['fixed_card']:.3f}) | "
            f"SAMS={r['sams_ospa']:.3f} ({r['sams_loc']:.3f}/{r['sams_card']:.3f}) | Gain={r['gain_pct']:+.1f}%"
        )
    print(
        f"MEAN (8)     |       |       |            | Fixed={mf:.3f} | SAMS={ms:.3f} | "
        f"Per-clip={per_clip_pct:+.1f}% | Ratio={ratio_pct:+.1f}%"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["fixed", "vlm", "sams", "summary", "all"], required=True)
    ap.add_argument("--model", default="qwen3.8-flash")
    ap.add_argument("--api-base", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    args = ap.parse_args()

    if args.stage in ("fixed", "all"):
        stage_fixed()
    if args.stage in ("vlm", "all"):
        stage_vlm(args.model, args.api_base, args.api_key_env)
    if args.stage in ("sams", "all"):
        stage_sams()
    if args.stage in ("summary", "all"):
        stage_summary()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
