#!/usr/bin/env python3
"""Audit Table VIII (11 SDD clips) Fixed baselines in isolated containers."""

from __future__ import annotations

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
from typing import Any, Dict, List


REPO_ROOT = Path(__file__).resolve().parents[1]
DOCKER_RUNNER = REPO_ROOT / "LLM_PHDmix/docker/noetic/run_container.sh"
CONTAINER_ROOT = Path("/workspace/SPHD")
OUT_ROOT = REPO_ROOT / "runs/taes_revision/table8_clean_audit"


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
    gt_v = [r["gt_n"] for r in rows]
    en_v = [r["est_n"] for r in rows]
    n = len(rows)
    return {
        "frames": n,
        "ospa": sum(os_v) / n,
        "loc": sum(lc_v) / n,
        "card": sum(cd_v) / n,
        "gt_n": sum(gt_v) / n,
        "est_n": sum(en_v) / n,
    }


@dataclass
class ClipJob:
    name: str
    scene: str
    regime: str
    seq_rel: str
    num_particles_birth: int
    birth_rate: float = 0.01
    person_model: int = 1
    biker_model: int = 2
    publish_empty_marker: bool = True


JOBS = [
    ClipJob("hyang_dense_fixed_b001", "hyang", "dense", "data/SDD_MOT/train/SDD-35s-hyang-video2-ped-biker", num_particles_birth=50, birth_rate=0.01, publish_empty_marker=False),
    ClipJob("deathCircle_sparse_fixed", "deathCircle", "sparse", "data/SDD_MOT/train/SDD-35s-deathCircle-video1-ped-biker-f11491", num_particles_birth=0),
    ClipJob("nexus_sparse_fixed", "nexus", "sparse", "data/SDD_MOT/train/SDD-35s-nexus-video1-ped-biker-f11631", num_particles_birth=0),
    ClipJob("hyang_sparse_fixed", "hyang", "sparse", "data/SDD_MOT/train/SDD-35s-hyang-video0-ped-biker-f5322", num_particles_birth=0),
    ClipJob("bookstore_sparse_fixed", "bookstore", "sparse", "data/SDD_MOT/train/SDD-35s-bookstore-video2-ped-biker-f811", num_particles_birth=0),
    ClipJob("coupa_sparse_fixed", "coupa", "sparse", "data/SDD_MOT/train/SDD-35s-coupa-video1-ped-biker-f1672", num_particles_birth=0),
    ClipJob("gates_sparse_fixed", "gates", "sparse", "data/SDD_MOT/train/SDD-35s-gates-video3-ped-biker-f491", num_particles_birth=0),
    ClipJob("little_sparse_fixed", "little", "sparse", "data/SDD_MOT/train/SDD-35s-little-video3-ped-biker-f5761", num_particles_birth=0),
    ClipJob("quad_sparse_fixed", "quad", "sparse", "data/SDD_MOT/train/SDD-philip-quad-video1-ped-biker-f0", num_particles_birth=0),
]


def run_job(job: ClipJob, port: int) -> Dict[str, Any]:
    case_dir = OUT_ROOT / job.name
    case_dir.mkdir(parents=True, exist_ok=True)
    ospa_path = case_dir / "ospa.txt"
    log_path = case_dir / "run.log"
    summary_path = case_dir / "summary.json"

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
        f"publish_empty_target_frame_marker:={'true' if job.publish_empty_marker else 'false'}",
        f"map_width:={map_w}",
        f"map_height:={map_h}",
        f"map_yaml:={h2c(map_yaml)}",
        "dt:=0.03333333333333333",
        "publisher_rate:=15.0",
        "post_run_sleep_sec:=3.0",
        f"person_default_model_id:={job.person_model}",
        f"biker_default_model_id:={job.biker_model}",
        "vlm_enabled:=false",
        "ospa_peak_threshold:=1e-5",
        f"birth_rate:={job.birth_rate}",
        f"num_particles_birth:={job.num_particles_birth}",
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
    print(f"[START port={port}] {job.name}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
    elapsed = time.time() - t0
    stats = parse_ospa(ospa_path)
    log_txt = log_path.read_text(encoding="utf-8", errors="replace")
    imm_hits = len(re.findall(r"MotionPredictor:.*(?:IMM|multi-?mode).*enabled", log_txt, re.I))
    nb_match = re.findall(r"/phd_filter/num_particles_birth:\s*(\S+)", log_txt)
    fb_match = re.findall(r"/phd_filter/frac_birth_measurement:\s*(\S+)", log_txt)
    row = {
        "name": job.name,
        "scene": job.scene,
        "regime": job.regime,
        "returncode": proc.returncode,
        "elapsed_sec": round(elapsed, 1),
        "imm_hits": imm_hits,
        "num_particles_birth_logged": nb_match[0] if nb_match else "",
        "frac_birth_measurement_logged": fb_match[0] if fb_match else "",
        **stats,
    }
    summary_path.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    print(
        f"[DONE  port={port}] {job.name}: rc={proc.returncode} frames={stats.get('frames')} "
        f"OSPA={stats.get('ospa', -1):.4f} (L={stats.get('loc', -1):.3f}/C={stats.get('card', -1):.3f}) "
        f"imm={imm_hits} nb={row['num_particles_birth_logged']} fb={row['frac_birth_measurement_logged']} [{elapsed:.1f}s]",
        flush=True,
    )
    return row


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    port_q: queue.Queue[int] = queue.Queue()
    for p in range(11450, 11456):
        port_q.put(p)

    def worker(j: ClipJob) -> Dict[str, Any]:
        port = port_q.get()
        try:
            return run_job(j, port)
        finally:
            port_q.put(port)

    by_name: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(worker, j) for j in JOBS]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            by_name[r["name"]] = r

    rows = [by_name[j.name] for j in JOBS]
    (OUT_ROOT / "results.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
