#!/usr/bin/env python3
"""Reproduce Table VII: Unified 8-SDD-scene-family generalization (Fixed, Uniform, qwen3.8-flash).

Evaluates all eight SDD scene families (2 three-class P+B+C scenes + 6 two-class P+B scenes)
under the standardized protocol:
  - birth_rate b = 0.01 (dynamic modes), static_birth_rate b_0 = 0.0
  - rng_seed = 0, isolated ROS Noetic Docker containers, zero per-scene tuning
  - Three columns:
      1. Fixed single-model SPHD (GRW / CV / CV)
      2. Uniform multi-mode [0.5, 0.5] (neutral T_diag = 0.97)
      3. SAMS-PHD (Default) with 100% frame-1 bootstrap from qwen3.8-flash
         (temperature=0.0, enable_thinking=False; 18 calls across 8 scenes)

Stages:
  --stage fixed    Run Fixed single-model SPHD on all 8 SDD scene families
  --stage uniform  Run Uniform [0.5, 0.5] multi-mode on all 8 SDD scene families
  --stage vlm      Run 18 frame-1 zero-shot qwen3.8-flash calls (requires DASHSCOPE_API_KEY)
  --stage sams     Run SAMS-PHD frame-1 bootstrap on all 8 scenes (uses --vlm-priors-json or stage vlm output)
  --stage summary  Aggregate Fixed / Uniform / SAMS-PHD into Table VII summary JSON & Markdown
  --stage all      Execute fixed -> uniform -> vlm -> sams -> summary

Offline replay example (no API call required):
  python3 tools/run_table7_qwen38_flash.py --stage sams \\
      --vlm-priors-json experiments/vlm_logs_sample/table7_qwen38_flash_8families/all_vlm_priors.json
"""

from __future__ import annotations

import argparse
import ast
import base64
import concurrent.futures
import csv
import json
import math
import os
import queue
import re
import shlex
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib import request as urlrequest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_taes_revision_suite as suite  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[1]
DOCKER_RUNNER = REPO_ROOT / "LLM_PHDmix/docker/noetic/run_container.sh"
CONTAINER_ROOT = Path("/workspace/SPHD")
PROMPT_PATH = REPO_ROOT / "experiments/prompts/scene_only_mode_descriptor_v1.txt"
DEFAULT_OUT_ROOT = REPO_ROOT / "runs/taes_revision/table7_qwen38_flash_8families"
DEFAULT_SAMPLE_PRIORS = (
    REPO_ROOT / "experiments/vlm_logs_sample/table7_qwen38_flash_8families/all_vlm_priors.json"
)

MODEL_NAMES = {
    0: "Static (near-zero displacement)",
    1: "GRW (locally irregular or maneuvering motion)",
    2: "CV (approximately constant short-horizon velocity)",
}


@dataclass(frozen=True)
class SceneSpec:
    scene: str
    seq_rel: str
    expected_frames: int
    classes: Tuple[str, ...]  # ("person", "biker", "car") or ("person", "biker")


ALL_EIGHT_SCENES: List[SceneSpec] = [
    SceneSpec(
        "deathCircle",
        "data/SDD_MOT/train/SDD-35s-deathCircle-video1-ped-biker-car-f12450",
        1050,
        ("person", "biker", "car"),
    ),
    SceneSpec(
        "nexus",
        "data/SDD_MOT/train/SDD-35s-nexus-ann11-video3-ped-biker-car-f4050",
        1050,
        ("person", "biker", "car"),
    ),
    SceneSpec(
        "gates",
        "data/SDD_MOT/train/SDD-35s-gates-video3-ped-biker-f0-dense",
        1050,
        ("person", "biker"),
    ),
    SceneSpec(
        "little",
        "data/SDD_MOT/train/SDD-35s-little-video3-ped-biker-f10600-dense",
        1050,
        ("person", "biker"),
    ),
    SceneSpec(
        "hyang",
        "data/SDD_MOT/train/SDD-35s-hyang-video2-ped-biker",
        1057,
        ("person", "biker"),
    ),
    SceneSpec(
        "quad",
        "data/SDD_MOT/train/SDD-35s-quad-video1-ped-biker-f0-dense",
        509,
        ("person", "biker"),
    ),
    SceneSpec(
        "bookstore",
        "data/SDD_MOT/train/SDD-35s-bookstore-video0-ped-biker-f8558-dense",
        1050,
        ("person", "biker"),
    ),
    SceneSpec(
        "coupa",
        "data/SDD_MOT/train/SDD-35s-coupa-video0-ped-biker-f1500",
        1050,
        ("person", "biker"),
    ),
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


def _normalize_probs(values: List[float]) -> List[float]:
    clipped = [max(0.0, float(v)) for v in values]
    total = sum(clipped)
    if total <= 0.0:
        return [1.0 / float(len(clipped)) for _ in clipped]
    return [v / total for v in clipped]


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def compile_constrained_adapter(
    descriptor: Dict[str, Any],
    mode_ids: List[int],
    confidence_threshold: float = 0.3,
    suppressed_mode_prob: float = 1e-3,
    neutral_stay_prob: float = 0.97,
    guided_stay_prob_min: float = 0.90,
    guided_stay_prob: float = 0.995,
    excluded_stay_prob: float = 0.10,
    descriptor_prior_gamma_base: float = 1.0,
    descriptor_prior_gamma_scale: float = 2.0,
) -> Dict[str, Any]:
    """Deterministic constrained adapter matching vlm_mode_transition_adapter.py."""
    neutral_priors = [round(1.0 / float(len(mode_ids)), 6) for _ in mode_ids]
    off_n = (1.0 - neutral_stay_prob) / float(len(mode_ids) - 1)
    neutral_matrix = [
        round(neutral_stay_prob if i == j else off_n, 6)
        for i in range(len(mode_ids))
        for j in range(len(mode_ids))
    ]

    raw_conf = descriptor.get("confidence", 0.0)
    if not _is_real_number(raw_conf):
        return {
            "accepted": False,
            "reason": "schema_fallback:invalid_confidence",
            "mode_priors": neutral_priors,
            "transition_matrix": neutral_matrix,
        }
    conf = max(0.0, min(1.0, float(raw_conf)))
    if conf < confidence_threshold:
        return {
            "accepted": False,
            "reason": f"below_confidence_threshold:{confidence_threshold}",
            "mode_priors": neutral_priors,
            "transition_matrix": neutral_matrix,
        }

    raw_am = descriptor.get("active_modes")
    raw_ex = descriptor.get("excluded_modes", [])
    raw_pr = descriptor.get("prior")
    if not isinstance(raw_pr, list):
        return {
            "accepted": False,
            "reason": "build_update_error:prior_not_list_schema_reject",
            "mode_priors": neutral_priors,
            "transition_matrix": neutral_matrix,
        }
    if not isinstance(raw_am, list) or not isinstance(raw_ex, list):
        return {
            "accepted": False,
            "reason": "build_update_error:modes_not_list_schema_reject",
            "mode_priors": neutral_priors,
            "transition_matrix": neutral_matrix,
        }
    try:
        if any(isinstance(x, bool) for x in raw_am + raw_ex):
            raise ValueError("bool_mode_id")
        active_modes = [int(x) for x in raw_am]
        excluded_modes = [int(x) for x in raw_ex]
        if not all(_is_real_number(x) for x in raw_pr):
            raise ValueError("non_numeric_prior")
        raw_prior_floats = [float(x) for x in raw_pr]
    except Exception as exc:
        return {
            "accepted": False,
            "reason": f"build_update_error:{exc}",
            "mode_priors": neutral_priors,
            "transition_matrix": neutral_matrix,
        }

    allowed = set(mode_ids)
    if (
        not active_modes
        or len(active_modes) != len(raw_prior_floats)
        or len(set(active_modes)) != len(active_modes)
        or not set(active_modes).isdisjoint(set(excluded_modes))
        or any(m not in allowed for m in active_modes + excluded_modes)
        or any(p < 0.0 for p in raw_prior_floats)
        or sum(raw_prior_floats) <= 0.0
    ):
        return {
            "accepted": False,
            "reason": "build_update_error:invalid_descriptor_schema",
            "mode_priors": neutral_priors,
            "transition_matrix": neutral_matrix,
        }

    active_prior = _normalize_probs(raw_prior_floats)
    guided = [suppressed_mode_prob for _ in mode_ids]
    for m, p in zip(active_modes, active_prior):
        guided[mode_ids.index(m)] = p
    for m in excluded_modes:
        guided[mode_ids.index(m)] = suppressed_mode_prob
    guided = _normalize_probs(guided)

    gamma = max(1.0, descriptor_prior_gamma_base + descriptor_prior_gamma_scale * conf)
    if gamma > 1.0:
        guided = _normalize_probs([pow(max(1e-9, p), gamma) for p in guided])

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


def write_replay_csvs(vlm_records: List[Dict[str, Any]], vlm_dir: Path) -> None:
    """Materialize per-scene vlm_<class>.csv replay files for 3-class launch files."""
    by_scene: Dict[str, List[Dict[str, Any]]] = {}
    for rec in vlm_records:
        by_scene.setdefault(rec["scene"], []).append(rec)
    for scene, recs in by_scene.items():
        scene_dir = vlm_dir / scene
        scene_dir.mkdir(parents=True, exist_ok=True)
        for rec in recs:
            cls = rec["target_type"]
            csv_path = scene_dir / f"vlm_{cls}.csv"
            desc = rec.get("descriptor") or {}
            comp = rec.get("compiled") or {}
            ok_flag = 1 if comp.get("accepted", False) else 0
            msg = "descriptor_updated" if ok_flag else str(comp.get("reason", "schema_fallback"))
            conf = float(desc.get("confidence", 0.0)) if _is_real_number(desc.get("confidence", 0.0)) else 0.0
            reason = str(desc.get("reason", ""))
            raw = str(rec.get("raw_content", "")).replace("\n", "\\n")
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        "time_sec",
                        "frame",
                        "triggered",
                        "used_model",
                        "confidence",
                        "infer_ms",
                        "ok",
                        "message",
                        "reason",
                        "raw_content",
                    ]
                )
                w.writerow(
                    [
                        f"{time.time():.6f}",
                        1,
                        1,
                        rec.get("model", "qwen3.8-flash"),
                        f"{conf:.4f}",
                        f"{float(rec.get('infer_ms', 0.0)):.2f}",
                        ok_flag,
                        msg,
                        reason,
                        raw,
                    ]
                )


def stage_vlm(out_root: Path, model: str, api_base: str, api_key_env: str, workers: int) -> Path:
    api_key = os.environ.get(api_key_env, "").strip()
    if not api_key:
        raise SystemExit(
            f"ERROR: environment variable {api_key_env} is not set. "
            "Export it in your shell or pass --vlm-priors-json for offline replay."
        )

    instruction = PROMPT_PATH.read_text(encoding="utf-8").strip()
    vlm_dir = out_root / "vlm_priors"
    vlm_dir.mkdir(parents=True, exist_ok=True)

    calls: List[Tuple[SceneSpec, str, List[int]]] = []
    for spec in ALL_EIGHT_SCENES:
        for cls in spec.classes:
            mode_ids = [0, 2] if cls == "car" else [1, 2]
            calls.append((spec, cls, mode_ids))

    def query_one(item: Tuple[SceneSpec, str, List[int]]) -> Dict[str, Any]:
        spec, target_type, mode_ids = item
        img_path = REPO_ROOT / spec.seq_rel / "img1/000001.jpg"
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        data_url = f"data:image/jpeg;base64,{b64}"
        candidates = "; ".join(f"{mid}={MODEL_NAMES[mid]}" for mid in mode_ids)
        text_prompt = (
            f"{instruction}\n"
            f"frame=1\n"
            f"target_type={target_type}\n"
            f"candidate_motion_models={candidates}"
        )
        payload: Dict[str, Any] = {
            "model": model,
            "temperature": 0.0,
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
        if "qwen3." in model.lower():
            payload["enable_thinking"] = False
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
            raise RuntimeError(f"VLM call failed for {spec.scene}/{target_type}: {err}")

        blob = extract_first_json_object(strip_code_fences(raw_content))
        if blob is None:
            raise RuntimeError(f"No JSON returned for {spec.scene}/{target_type}: {raw_content}")
        try:
            descriptor = json.loads(blob)
        except json.JSONDecodeError:
            descriptor = ast.literal_eval(blob)

        compiled = compile_constrained_adapter(descriptor, mode_ids=mode_ids)
        rec = {
            "scene": spec.scene,
            "seq_rel": spec.seq_rel,
            "image": str(img_path.relative_to(REPO_ROOT)),
            "target_type": target_type,
            "mode_ids": mode_ids,
            "model": model,
            "temperature": 0.0,
            "enable_thinking": False,
            "prompt_file": str(PROMPT_PATH.relative_to(REPO_ROOT)),
            "infer_ms": infer_ms,
            "raw_content": raw_content,
            "descriptor": descriptor,
            "compiled": compiled,
        }
        scene_dir = vlm_dir / spec.scene
        scene_dir.mkdir(parents=True, exist_ok=True)
        (scene_dir / f"{spec.scene}_{target_type}.json").write_text(
            json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(
            f"[VLM] {spec.scene:11s} {target_type:6s} | accepted={compiled['accepted']} "
            f"rho={compiled['mode_priors']} [{infer_ms:.0f}ms]",
            flush=True,
        )
        return rec

    records: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for rec in pool.map(query_one, calls):
            records.append(rec)

    all_path = vlm_dir / "all_vlm_priors.json"
    all_path.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_replay_csvs(records, vlm_dir)
    print(f"Saved {len(records)} VLM records to {all_path}")
    return all_path


def _fmt_list(vals: List[float]) -> str:
    return "[" + ",".join(f"{v:.6f}" for v in vals) + "]"


def _run_2class_scene(
    spec: SceneSpec,
    method: str,
    out_root: Path,
    port: int,
    priors_pair: Optional[Tuple[Dict[str, Any], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    case_dir = out_root / f"{spec.scene}_{method}"
    case_dir.mkdir(parents=True, exist_ok=True)
    ospa_path = case_dir / "ospa.txt"
    log_path = case_dir / "run.log"

    seq = REPO_ROOT / spec.seq_rel
    metric = load_metric_yaml(seq / "auto_map/map_metric_auto.yaml")
    map_w = float(metric.get("map_width", metric.get("width", "40.0")))
    map_h = float(metric.get("map_height", metric.get("height", "30.0")))
    map_yaml = Path(metric["map_yaml"])
    if not map_yaml.is_absolute():
        map_yaml = (seq / "auto_map" / map_yaml).resolve()

    common = [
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
        f"ospa_filename:={h2c(ospa_path)}",
    ]

    if method == "fixed":
        launch = f"{CONTAINER_ROOT}/LLM_PHDmix/ros_ws/src/mot17_tools/launch/sdd_multiclass_ped_biker.launch"
        launch_args = common + [
            "person_default_model_id:=1",
            "biker_default_model_id:=2",
            "vlm_enabled:=false",
            "rng_seed:=0",
        ]
    else:
        launch = f"{CONTAINER_ROOT}/LLM_PHDmix/ros_ws/src/mot17_tools/launch/sdd_multiclass_ped_biker_paramgen.launch"
        if method == "uniform":
            p_priors, p_mat = [0.5, 0.5], [0.97, 0.03, 0.03, 0.97]
            b_priors, b_mat = [0.5, 0.5], [0.97, 0.03, 0.03, 0.97]
        else:
            assert priors_pair is not None
            p_comp, b_comp = priors_pair
            p_priors, p_mat = p_comp["mode_priors"], p_comp["transition_matrix"]
            b_priors, b_mat = b_comp["mode_priors"], b_comp["transition_matrix"]
        launch_args = common + [
            "use_vlm_param_init:=false",
            "wait_for_vlm_init:=false",
            "apply_mode_params:=false",
            "preserve_birth_rate:=true",
            f"person_mode_priors:={_fmt_list(p_priors)}",
            f"person_transition_matrix:={_fmt_list(p_mat)}",
            f"biker_mode_priors:={_fmt_list(b_priors)}",
            f"biker_transition_matrix:={_fmt_list(b_mat)}",
        ]

    inner = " && ".join(
        [
            "source /opt/ros/noetic/setup.bash",
            "source /opt/sphd/devel/setup.bash",
            f"timeout 240s roslaunch -p {port} {launch} " + " ".join(shlex.quote(a) for a in launch_args),
        ]
    )
    cmd = ["bash", str(DOCKER_RUNNER), "bash", "-lc", inner]
    env = os.environ.copy()
    env["ROS_MASTER_URI"] = f"http://127.0.0.1:{port}"
    t0 = time.time()
    print(f"[START {method:7s} port={port}] {spec.scene}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
    elapsed = time.time() - t0
    stats = suite.parse_ospa_full(ospa_path)
    row: Dict[str, Any] = {
        "name": f"{spec.scene}_{method}",
        "scene": spec.scene,
        "method": method,
        "classes": "P+B",
        "expected_frames": spec.expected_frames,
        "returncode": proc.returncode,
        "elapsed_sec": round(elapsed, 2),
    }
    row.update(stats)
    (case_dir / "summary.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    print(
        f"[DONE  {method:7s} port={port}] {spec.scene:11s}: rc={proc.returncode} "
        f"frames={row.get('frames')}/{spec.expected_frames} OSPA={row.get('all_ospa', -1):.4f} [{elapsed:.1f}s]",
        flush=True,
    )
    return row


def _run_3class_scene(
    spec: SceneSpec,
    method: str,
    out_root: Path,
    port: int,
    replay_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    scene_key = "deathcircle" if spec.scene == "deathCircle" else spec.scene
    if method == "fixed":
        kind = "fixed"
        rsrc = None
    elif method == "uniform":
        kind = "uniform"
        rsrc = None
    else:
        kind = "sams_replay"
        assert replay_dir is not None
        rsrc = replay_dir
    run_spec = suite.RunSpec(
        name=f"{spec.scene}_{method}",
        group="table7_qwen38_flash",
        scene=scene_key,
        kind=kind,
        birth_rate=0.01,
        static_birth_rate=0.0,
        rng_seed=0,
        replay_source=rsrc,
        replay_mode="bootstrap_first",
        note=f"{spec.scene} {method} (b=0.01, b0=0, seed=0)",
    )
    row = suite.run_case(run_spec, out_root, port, resume=False)
    row["scene"] = spec.scene
    row["method"] = method
    row["classes"] = "P+B+C"
    row["expected_frames"] = spec.expected_frames
    return row


def run_method_stage(
    method: str,
    out_root: Path,
    workers: int,
    base_port: int,
    vlm_priors_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    out_root.mkdir(parents=True, exist_ok=True)
    vlm_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    vlm_replay_root = out_root / "vlm_priors"
    if method == "sams":
        priors_file = vlm_priors_path or (out_root / "vlm_priors/all_vlm_priors.json")
        if not priors_file.is_file():
            raise SystemExit(
                f"Missing VLM priors file {priors_file}. Run --stage vlm first or pass --vlm-priors-json."
            )
        vlm_records = json.loads(priors_file.read_text(encoding="utf-8"))
        for rec in vlm_records:
            vlm_map[(rec["scene"], rec["target_type"])] = rec
        write_replay_csvs(vlm_records, vlm_replay_root)

    port_q: queue.Queue[int] = queue.Queue()
    for i in range(max(1, workers)):
        port_q.put(base_port + i)

    def worker(spec: SceneSpec) -> Dict[str, Any]:
        port = port_q.get()
        try:
            if len(spec.classes) == 3:
                return _run_3class_scene(
                    spec,
                    method,
                    out_root,
                    port,
                    replay_dir=(vlm_replay_root / spec.scene) if method == "sams" else None,
                )
            pair = None
            if method == "sams":
                pair = (
                    vlm_map[(spec.scene, "person")]["compiled"],
                    vlm_map[(spec.scene, "biker")]["compiled"],
                )
            return _run_2class_scene(spec, method, out_root, port, priors_pair=pair)
        finally:
            port_q.put(port)

    by_scene: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(worker, s): s.scene for s in ALL_EIGHT_SCENES}
        for fut in concurrent.futures.as_completed(futs):
            row = fut.result()
            by_scene[row["scene"]] = row

    ordered = [by_scene[s.scene] for s in ALL_EIGHT_SCENES]
    out_file = out_root / f"{method}_qwen38_flash_results.json"
    out_file.write_text(json.dumps(ordered, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {len(ordered)} {method} results to {out_file}")
    return ordered


def stage_summary(out_root: Path) -> None:
    fx_path = out_root / "fixed_qwen38_flash_results.json"
    un_path = out_root / "uniform_qwen38_flash_results.json"
    sm_path = out_root / "sams_qwen38_flash_results.json"
    for p in (fx_path, un_path, sm_path):
        if not p.is_file():
            raise SystemExit(f"Missing stage output: {p}")

    fx_by = {r["scene"]: r for r in json.loads(fx_path.read_text(encoding="utf-8"))}
    un_by = {r["scene"]: r for r in json.loads(un_path.read_text(encoding="utf-8"))}
    sm_by = {r["scene"]: r for r in json.loads(sm_path.read_text(encoding="utf-8"))}

    rows: List[Dict[str, Any]] = []
    for spec in ALL_EIGHT_SCENES:
        f_o = float(fx_by[spec.scene]["all_ospa"])
        u_o = float(un_by[spec.scene]["all_ospa"])
        s_o = float(sm_by[spec.scene]["all_ospa"])
        rows.append(
            {
                "scene": spec.scene,
                "classes": "P+B+C" if len(spec.classes) == 3 else "P+B",
                "frames": int(sm_by[spec.scene]["frames"]),
                "fixed_ospa": f_o,
                "uniform_ospa": u_o,
                "sams_ospa": s_o,
                "delta_vs_fixed_pct": (s_o - f_o) / f_o * 100.0,
                "delta_vs_uniform_pct": (s_o - u_o) / u_o * 100.0,
            }
        )

    mean_f = statistics.mean(r["fixed_ospa"] for r in rows)
    mean_u = statistics.mean(r["uniform_ospa"] for r in rows)
    mean_s = statistics.mean(r["sams_ospa"] for r in rows)
    per_f = statistics.mean(r["delta_vs_fixed_pct"] for r in rows)
    rat_f = (mean_s - mean_f) / mean_f * 100.0
    per_u = statistics.mean(r["delta_vs_uniform_pct"] for r in rows)
    rat_u = (mean_s - mean_u) / mean_u * 100.0

    summary = {
        "rows": rows,
        "overall_mean_8": {
            "fixed_ospa": round(mean_f, 4),
            "uniform_ospa": round(mean_u, 4),
            "sams_ospa": round(mean_s, 4),
            "delta_vs_fixed_per_scene_pct": round(per_f, 2),
            "delta_vs_fixed_ratio_pct": round(rat_f, 2),
            "delta_vs_uniform_per_scene_pct": round(per_u, 2),
            "delta_vs_uniform_ratio_pct": round(rat_u, 2),
        },
    }
    (out_root / "table7_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== Table VII: Unified 8-SDD-Scene-Family Generalization (qwen3.8-flash) ===")
    print(f"{'Scene':12s} | {'Cls':5s} | {'Fixed':7s} | {'Uniform':7s} | {'SAMS-PHD':8s} | {'vs Fix':8s} | {'vs Unif':8s}")
    for r in rows:
        print(
            f"{r['scene']:12s} | {r['classes']:5s} | {r['fixed_ospa']:7.3f} | {r['uniform_ospa']:7.3f} | "
            f"{r['sams_ospa']:8.3f} | {r['delta_vs_fixed_pct']:+7.1f}% | {r['delta_vs_uniform_pct']:+7.1f}%"
        )
    print(
        f"{'MEAN (8)':12s} | {'All':5s} | {mean_f:7.3f} | {mean_u:7.3f} | {mean_s:8.3f} | "
        f"{per_f:+7.1f}% ({rat_f:+.1f}%) | {per_u:+7.1f}% ({rat_u:+.1f}%)"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["fixed", "uniform", "vlm", "sams", "summary", "all"], required=True)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_ROOT))
    ap.add_argument("--vlm-priors-json", default="", help="Optional pre-recorded all_vlm_priors.json for offline SAMS replay")
    ap.add_argument("--model", default=os.environ.get("VLM_MODEL", "qwen3.8-flash"))
    ap.add_argument("--api-base", default=os.environ.get("VLM_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1"))
    ap.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--base-port", type=int, default=11550)
    args = ap.parse_args()

    out_root = Path(args.out_dir).resolve()
    priors_path = Path(args.vlm_priors_json).resolve() if args.vlm_priors_json else None

    if args.stage in ("fixed", "all"):
        run_method_stage("fixed", out_root, args.workers, args.base_port)
    if args.stage in ("uniform", "all"):
        run_method_stage("uniform", out_root, args.workers, args.base_port + 20)
    if args.stage in ("vlm", "all"):
        priors_path = stage_vlm(out_root, args.model, args.api_base, args.api_key_env, args.workers)
    if args.stage in ("sams", "all"):
        run_method_stage("sams", out_root, args.workers, args.base_port + 40, vlm_priors_path=priors_path)
    if args.stage in ("summary", "all"):
        stage_summary(out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
