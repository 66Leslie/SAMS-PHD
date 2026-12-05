#!/usr/bin/env python3
"""Task 1.5C: Unified Default SAMS-PHD (apply_mode_params=false) for Table VIII's remaining 9 clips."""

from __future__ import annotations

import concurrent.futures
import json
import os
import queue
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List


REPO_ROOT = Path(__file__).resolve().parents[1]
DOCKER_RUNNER = REPO_ROOT / "LLM_PHDmix/docker/noetic/run_container.sh"
CONTAINER_ROOT = Path("/workspace/SPHD")
OUT_ROOT = REPO_ROOT / "runs/taes_revision/table8_default_sams"
CLEAN_AUDIT_JSON = REPO_ROOT / "runs/taes_revision/table8_clean_audit/results.json"
W1_W2_JSON = REPO_ROOT / "runs/taes_revision/w1_w2/results.json"

HYANG_VLM_DIR = REPO_ROOT / "runs/formal/20260622_224205_sdd_hyang_dense_sams_ped_biker_paramgen/hyang_video2_f1_full_vlm"
SPARSE_VLM_ROOT = REPO_ROOT / "runs/formal/20260622_222354_sdd_scene_family_coverage_sams_paramgen_sparse"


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
    os_v = [r["ospa_all"] for r in rows]
    cd_v = [
        c * abs(r["est_n"] - r["gt_n"]) / max(r["est_n"], r["gt_n"])
        if max(r["est_n"], r["gt_n"]) > 0
        else 0.0
        for r in rows
    ]
    lc_v = [o - cd for o, cd in zip(os_v, cd_v)]
    n = len(rows)
    return {
        "frames": n,
        "ospa": sum(os_v) / n,
        "loc": sum(lc_v) / n,
        "card": sum(cd_v) / n,
        "gt_n": sum(r["gt_n"] for r in rows) / n,
        "est_n": sum(r["est_n"] for r in rows) / n,
    }


@dataclass
class ClipJob:
    name: str
    scene: str
    regime: str
    seq_rel: str
    vlm_dir: Path
    num_particles_birth: int
    publish_empty_marker: bool = True


JOBS = [
    ClipJob("hyang_dense_default_sams", "hyang", "dense", "data/SDD_MOT/train/SDD-35s-hyang-video2-ped-biker", HYANG_VLM_DIR, num_particles_birth=50, publish_empty_marker=False),
    ClipJob("deathCircle_sparse_default_sams", "deathCircle", "sparse", "data/SDD_MOT/train/SDD-35s-deathCircle-video1-ped-biker-f11491", SPARSE_VLM_ROOT / "deathCircle", num_particles_birth=0),
    ClipJob("nexus_sparse_default_sams", "nexus", "sparse", "data/SDD_MOT/train/SDD-35s-nexus-video1-ped-biker-f11631", SPARSE_VLM_ROOT / "nexus", num_particles_birth=0),
    ClipJob("hyang_sparse_default_sams", "hyang", "sparse", "data/SDD_MOT/train/SDD-35s-hyang-video0-ped-biker-f5322", SPARSE_VLM_ROOT / "hyang", num_particles_birth=0),
    ClipJob("bookstore_sparse_default_sams", "bookstore", "sparse", "data/SDD_MOT/train/SDD-35s-bookstore-video2-ped-biker-f811", SPARSE_VLM_ROOT / "bookstore", num_particles_birth=0),
    ClipJob("coupa_sparse_default_sams", "coupa", "sparse", "data/SDD_MOT/train/SDD-35s-coupa-video1-ped-biker-f1672", SPARSE_VLM_ROOT / "coupa", num_particles_birth=0),
    ClipJob("gates_sparse_default_sams", "gates", "sparse", "data/SDD_MOT/train/SDD-35s-gates-video3-ped-biker-f491", SPARSE_VLM_ROOT / "gates", num_particles_birth=0),
    ClipJob("little_sparse_default_sams", "little", "sparse", "data/SDD_MOT/train/SDD-35s-little-video3-ped-biker-f5761", SPARSE_VLM_ROOT / "little", num_particles_birth=0),
    ClipJob("quad_sparse_default_sams", "quad", "sparse", "data/SDD_MOT/train/SDD-philip-quad-video1-ped-biker-f0", SPARSE_VLM_ROOT / "quad", num_particles_birth=0),
]


def run_job(job: ClipJob, port: int) -> Dict[str, Any]:
    case_dir = OUT_ROOT / job.name
    case_dir.mkdir(parents=True, exist_ok=True)
    ospa_path = case_dir / "ospa.txt"
    log_path = case_dir / "run.log"
    p_csv = case_dir / "vlm_apply_person.csv"
    b_csv = case_dir / "vlm_apply_biker.csv"

    seq = REPO_ROOT / job.seq_rel
    metric = load_metric_yaml(seq / "auto_map/map_metric_auto.yaml")
    map_w = float(metric.get("map_width", metric.get("width", "40.0")))
    map_h = float(metric.get("map_height", metric.get("height", "30.0")))
    map_yaml = Path(metric["map_yaml"])
    if not map_yaml.is_absolute():
        map_yaml = (seq / "auto_map" / map_yaml).resolve()

    launch_args = [
        f"sphd_root:={CONTAINER_ROOT}",
        f"replay_source_dir:={h2c(job.vlm_dir)}",
        f"seq:={h2c(seq)}",
        "frame_start:=1",
        "frame_end:=-1",
        f"map_width:={map_w}",
        f"map_height:={map_h}",
        f"map_yaml:={h2c(map_yaml)}",
        "dt:=0.03333333333333333",
        "birth_rate:=0.01",
        f"num_particles_birth:={job.num_particles_birth}",
        "num_particles_birth_per_measurement:=10",
        "frac_birth_measurement:=0.3",
        "publisher_rate:=15.0",
        "post_run_sleep_sec:=3.0",
        f"publish_empty_target_frame_marker:={'true' if job.publish_empty_marker else 'false'}",
        "rng_seed:=0",
        "apply_mode_params:=false",
        "preserve_birth_rate:=true",
        "vlm_confidence_threshold:=0.0",
        f"ospa_filename:={h2c(ospa_path)}",
        f"person_vlm_apply_log_csv:={h2c(p_csv)}",
        f"biker_vlm_apply_log_csv:={h2c(b_csv)}",
    ]

    inner = " && ".join(
        [
            "source /opt/ros/noetic/setup.bash",
            "source /opt/sphd/devel/setup.bash",
            f"timeout 240s roslaunch -p {port} {CONTAINER_ROOT}/LLM_PHDmix/ros_ws/src/mot17_tools/launch/sdd_multiclass_ped_biker_paramgen_replay.launch "
            + " ".join(shlex.quote(a) for a in launch_args),
        ]
    )
    cmd = ["bash", str(DOCKER_RUNNER), "bash", "-lc", inner]
    env = os.environ.copy()
    env["ROS_MASTER_URI"] = f"http://127.0.0.1:{port}"
    t0 = time.time()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    elapsed = time.time() - t0
    log_path.write_text(proc.stdout, encoding="utf-8")

    metrics = parse_ospa(ospa_path)
    p_msg = ""
    b_msg = ""
    if p_csv.is_file():
        lines = p_csv.read_text(encoding="utf-8").splitlines()
        if len(lines) >= 2:
            p_msg = lines[1].split(",")[-1]
    if b_csv.is_file():
        lines = b_csv.read_text(encoding="utf-8").splitlines()
        if len(lines) >= 2:
            b_msg = lines[1].split(",")[-1]

    res = {
        "name": job.name,
        "scene": job.scene,
        "regime": job.regime,
        "returncode": proc.returncode,
        "elapsed_sec": round(elapsed, 1),
        "person_apply_msg": p_msg,
        "biker_apply_msg": b_msg,
        **metrics,
    }
    (case_dir / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"[DONE] {job.name:34s} rc={proc.returncode} frames={metrics.get('frames',0)} "
        f"ospa={metrics.get('ospa',0):.4f} (loc={metrics.get('loc',0):.4f}/card={metrics.get('card',0):.4f}) "
        f"p={p_msg} b={b_msg} ({elapsed:.1f}s)",
        flush=True,
    )
    return res


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    ports: queue.Queue[int] = queue.Queue()
    for p in range(12211, 12211 + 8):
        ports.put(p)

    def worker(job: ClipJob) -> Dict[str, Any]:
        port = ports.get()
        try:
            return run_job(job, port)
        finally:
            ports.put(port)

    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(worker, j) for j in JOBS]
        for f in futs:
            results.append(f.result())

    order = [j.name for j in JOBS]
    results.sort(key=lambda r: order.index(r["name"]))
    (OUT_ROOT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Build unified 11-clip comparison against clean matched Fixed baselines
    clean_audit = { (r["scene"], r["regime"]): r for r in json.loads(CLEAN_AUDIT_JSON.read_text()) }
    w1_w2 = { r["name"]: r for r in json.loads(W1_W2_JSON.read_text()) }

    rows_11 = [
        {
            "scene": "deathCircle",
            "regime": "dense",
            "fixed": w1_w2["dc_fixed_b001"]["all_ospa"],
            "sams": w1_w2["dc_sams_p3src_b001"]["all_ospa"],
            "source": "w1_w2/dc_sams_p3src_b001",
        },
        {
            "scene": "nexus",
            "regime": "dense",
            "fixed": w1_w2["nexus_fixed_b001"]["all_ospa"],
            "sams": w1_w2["nexus_sams_scheduled_b001"]["all_ospa"],
            "source": "w1_w2/nexus_sams_scheduled_b001",
        },
    ]
    for r in results:
        fx = clean_audit[(r["scene"], r["regime"])]["ospa"]
        rows_11.append(
            {
                "scene": r["scene"],
                "regime": r["regime"],
                "fixed": fx,
                "sams": r["ospa"],
                "source": f"table8_default_sams/{r['name']}",
            }
        )

    def agg(sub: List[Dict[str, Any]]) -> Dict[str, float]:
        mf = sum(x["fixed"] for x in sub) / len(sub)
        ms = sum(x["sams"] for x in sub) / len(sub)
        per_clip = sum((x["sams"] - x["fixed"]) / x["fixed"] * 100.0 for x in sub) / len(sub)
        ratio_mean = (ms - mf) / mf * 100.0
        return {"mean_fixed": mf, "mean_sams": ms, "per_clip_pct": per_clip, "ratio_mean_pct": ratio_mean}

    dense_agg = agg([x for x in rows_11 if x["regime"] == "dense"])
    sparse_agg = agg([x for x in rows_11 if x["regime"] == "sparse"])
    all_agg = agg(rows_11)

    summary = {
        "rows_11": rows_11,
        "dense_3": dense_agg,
        "sparse_8": sparse_agg,
        "all_11": all_agg,
    }
    (OUT_ROOT / "unified_11clip_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Unified 11-Clip Default SAMS-PHD Table ===")
    for x in rows_11:
        g = (x["sams"] - x["fixed"]) / x["fixed"] * 100.0
        print(f"{x['scene']:12s} | {x['regime']:6s} | Fixed={x['fixed']:.3f} | SAMS={x['sams']:.3f} | Gain={g:+.2f}%")
    for label, d in (("Dense (3)", dense_agg), ("Sparse (8)", sparse_agg), ("All (11)", all_agg)):
        print(
            f"{label:12s} | Fixed={d['mean_fixed']:.3f} | SAMS={d['mean_sams']:.3f} "
            f"| Per-clip={d['per_clip_pct']:+.2f}% | Ratio-of-means={d['ratio_mean_pct']:+.2f}%"
        )


if __name__ == "__main__":
    main()
