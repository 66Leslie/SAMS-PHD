#!/usr/bin/env python3
"""Strictly aligned Table VI detector-derived evaluation runner (Fixed vs SAMS-PHD).

Runs 4 isolated ROS Noetic containers in parallel on distinct ROS_MASTER_URI ports
for SDD nexus and deathCircle under a 100% matched projection-only detector frontend:
  - det_conf_min = 0.35
  - bbox_jitter_px = 0.0
  - miss_rate_scale = 0.0
  - use_sensor_params = false
  - use_detection_confidence = false (unified across both scenes and methods)
  - birth_rate = 0.01 (dynamic modes), static_birth_rate b_0 = 0.0
  - SAMS-PHD uses default (rho, T) Constrained Adapter (vlm_mode_transition_adapter.py,
    apply_mode_params=False by construction, b_0=0).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import queue
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_taes_revision_suite as suite  # noqa: E402


REPO_ROOT = suite.REPO_ROOT
OUT_DEFAULT = REPO_ROOT / "runs/taes_revision/w5_table6_det_aligned"

NEXUS_DET = REPO_ROOT / "runs/formal/20260605_exp6_det_frontend_try/nexus_det_input/det.txt"
DC_DET = REPO_ROOT / "runs/formal/20260606_deathcircle_det_compare/deathcircle_det_input/det.txt"


@dataclass
class DetRunSpec:
    name: str
    scene: str  # "nexus" or "deathcircle"
    method: str  # "fixed" or "sams"
    det_file: Path
    birth_rate: float = 0.01
    static_birth_rate: float = 0.0
    det_conf_min: float = 0.35
    bbox_jitter_px: float = 0.0
    miss_rate_scale: float = 0.0
    use_sensor_params: bool = False
    use_detection_confidence: bool = False
    sensor_det_prob: Optional[float] = None
    rng_seed: int = 0
    replay_source: Optional[Path] = None
    replay_mode: str = "scheduled"
    frame_end: int = 1050
    publisher_rate: float = 10.0
    post_run_sleep_sec: float = 5.0
    timeout_sec: int = 420


def check_ospa_integrity(path: Path, expected_end: int = 1050) -> Dict[str, Any]:
    if not path.is_file():
        return {"frames": 0, "nan_count": 0, "missing_frames": list(range(1, expected_end + 1))}
    cols: List[str] = []
    frames: List[int] = []
    nan_count = 0
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("# columns:"):
            cols = line.split(":", 1)[1].strip().split()
            continue
        if line.startswith("#") or not cols:
            continue
        parts = line.split()
        if len(parts) < len(cols):
            continue
        vals = [float(v) for v in parts[: len(cols)]]
        for v in vals:
            if math.isnan(v) or math.isinf(v):
                nan_count += 1
        row = dict(zip(cols, vals))
        frames.append(int(round(row["frame"])))
    present = set(frames)
    missing = [f for f in range(1, expected_end + 1) if f not in present]
    return {
        "frames": len(frames),
        "first_frame": min(frames) if frames else None,
        "last_frame": max(frames) if frames else None,
        "nan_count": nan_count,
        "missing_frames": missing,
    }


def parse_ospa_window(path: Path, frame_min: int = 1) -> Dict[str, float]:
    if not path.is_file():
        return {}
    cols: List[str] = []
    rows: List[Dict[str, float]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("# columns:"):
            cols = line.split(":", 1)[1].strip().split()
            continue
        if line.startswith("#") or not cols:
            continue
        parts = line.split()
        if len(parts) < len(cols):
            continue
        row = {c: float(v) for c, v in zip(cols, parts)}
        if int(round(row["frame"])) >= frame_min:
            rows.append(row)
    if not rows:
        return {}
    cutoff = rows[0].get("cutoff", 10.0)
    ospas = [r["ospa_all"] for r in rows]
    est_ns = [r["est_n"] for r in rows]
    gt_ns = [r["gt_n"] for r in rows]
    locs, cards = [], []
    for o, en, gn in zip(ospas, est_ns, gt_ns):
        n = max(en, gn)
        if n <= 0:
            locs.append(0.0)
            cards.append(0.0)
        else:
            c = cutoff * abs(en - gn) / n
            cards.append(c)
            locs.append(o - c)
    m = len(rows)
    return {
        "frames": m,
        "ospa": sum(ospas) / m,
        "loc": sum(locs) / m,
        "card": sum(cards) / m,
        "est_n": sum(est_ns) / m,
        "gt_n": sum(gt_ns) / m,
    }


def build_launch(spec: DetRunSpec, case_dir: Path, cfg: Dict[str, Path]) -> tuple[str, List[str]]:
    seq_ctx = suite.resolve_seq_ctx(suite.NEXUS_SEQ if spec.scene == "nexus" else suite.DC_SEQ)
    ospa_path = case_dir / "ospa.txt"

    common = [
        f"sphd_root:={suite.CONTAINER_ROOT}",
        f"seq:={suite.host_to_container(seq_ctx['seq'])}",
        "frame_start:=1",
        f"frame_end:={spec.frame_end}",
        f"map_width:={seq_ctx['map_width']}",
        f"map_height:={seq_ctx['map_height']}",
        f"map_yaml:={suite.host_to_container(seq_ctx['map_yaml'])}",
        f"dt:={seq_ctx['dt']}",
        f"publisher_rate:={spec.publisher_rate}",
        f"post_run_sleep_sec:={spec.post_run_sleep_sec}",
        "loop:=false",
        "publish_image:=false",
        f"rng_seed:={spec.rng_seed}",
        "measurement_source:=det_frontend",
        f"det_file:={suite.host_to_container(spec.det_file)}",
        f"frontend_det_conf_min:={spec.det_conf_min}",
        f"frontend_use_detection_confidence:={str(spec.use_detection_confidence).lower()}",
        f"frontend_bbox_jitter_px:={spec.bbox_jitter_px}",
        f"frontend_miss_rate_scale:={spec.miss_rate_scale}",
        f"frontend_use_sensor_params:={str(spec.use_sensor_params).lower()}",
        f"ospa_filename:={suite.host_to_container(ospa_path)}",
        f"sensor_config_file:={suite.host_to_container(cfg['sensor'])}",
        f"person_motion_config_file:={suite.host_to_container(cfg['person_grw'])}",
        f"biker_motion_config_file:={suite.host_to_container(cfg['biker_cv'])}",
        f"car_motion_config_file:={suite.host_to_container(cfg['car_cv'])}",
        "person_default_model_id:=1",
        "biker_default_model_id:=2",
        "car_default_model_id:=2",
    ]

    if spec.method == "fixed":
        return "sdd_multiclass_ped_biker_car.launch", common + ["vlm_enabled:=false"]

    if spec.method == "sams":
        assert spec.replay_source is not None
        mm_cfgs = [
            f"person_cv_motion_config_file:={suite.host_to_container(cfg['person_cv'])}",
            f"biker_grw_motion_config_file:={suite.host_to_container(cfg['biker_grw'])}",
            f"static_motion_config_file:={suite.host_to_container(cfg['car_static'])}",
        ]
        return "sdd_nexus_multiclass_all_vlm.launch", common + mm_cfgs + [
            "use_replay:=true",
            f"replay_source_dir:={suite.host_to_container(spec.replay_source)}",
            f"replay_mode:={spec.replay_mode}",
            "replay_min_subscribers:=3",
            "vlm_gate_enabled:=true",
            "vlm_gate_topic:=/vlm/decision_applied",
            "vlm_applied_topic:=/vlm/decision_applied",
            f"person_vlm_mode_log_csv:={suite.host_to_container(case_dir / 'vlm_mode_person.csv')}",
            f"biker_vlm_mode_log_csv:={suite.host_to_container(case_dir / 'vlm_mode_biker.csv')}",
            f"car_vlm_mode_log_csv:={suite.host_to_container(case_dir / 'vlm_mode_car.csv')}",
        ]

    raise ValueError(f"unknown method: {spec.method}")


def run_one(spec: DetRunSpec, out_root: Path, port: int, resume: bool = True) -> Dict[str, Any]:
    case_dir = out_root / spec.name
    case_dir.mkdir(parents=True, exist_ok=True)
    ospa_path = case_dir / "ospa.txt"
    summary_path = case_dir / "summary.json"

    if resume and summary_path.is_file() and ospa_path.is_file():
        prev = json.loads(summary_path.read_text(encoding="utf-8"))
        if prev.get("returncode") == 0 and int(prev.get("frames", 0)) >= spec.frame_end - 2 and prev.get("nan_count", 0) == 0:
            print(f"[SKIP] {spec.name}: all_ospa={prev.get('all_ospa'):.4f}", flush=True)
            return prev

    cfg = suite.materialize_configs(
        case_dir,
        birth_rate=spec.birth_rate,
        static_birth_rate=spec.static_birth_rate,
    )
    if spec.sensor_det_prob is not None:
        s_data = suite.load_yaml(cfg["sensor"])
        rmin = float(s_data.get("range_min", 0.0))
        rmax = float(s_data.get("range_max", 60.0))
        s_data["det_prob"] = [
            {"range": rmin, "prob": float(spec.sensor_det_prob)},
            {"range": rmax, "prob": float(spec.sensor_det_prob)},
        ]
        suite.dump_yaml(cfg["sensor"], s_data)
    launch, launch_args = build_launch(spec, case_dir, cfg)
    inner = " && ".join(
        [
            "source /opt/ros/noetic/setup.bash",
            "source /opt/sphd/devel/setup.bash",
            f"timeout {spec.timeout_sec}s roslaunch -p {port} mot17_tools {launch} "
            + " ".join(shlex.quote(a) for a in launch_args),
        ]
    )
    cmd = ["bash", str(suite.DOCKER_RUNNER), "bash", "-lc", inner]
    env = os.environ.copy()
    env["ROS_MASTER_URI"] = f"http://127.0.0.1:{port}"

    log_path = case_dir / "run.log"
    t0 = time.time()
    print(f"[START port={port}] {spec.name}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"# ROS_MASTER_URI={env['ROS_MASTER_URI']}\n")
        log.write("$ " + shlex.join(cmd) + "\n\n")
        log.flush()
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
        elapsed = time.time() - t0
        log.write(f"\n[exit_code] {proc.returncode}\n[elapsed_sec] {elapsed:.2f}\n")

    stats = suite.parse_ospa_full(ospa_path)
    integrity = check_ospa_integrity(ospa_path, spec.frame_end)
    w2 = parse_ospa_window(ospa_path, frame_min=2)
    row: Dict[str, Any] = {
        "name": spec.name,
        "scene": spec.scene,
        "method": spec.method,
        "launch": launch,
        "birth_rate": spec.birth_rate,
        "static_birth_rate": spec.static_birth_rate,
        "apply_mode_params": False,
        "det_conf_min": spec.det_conf_min,
        "bbox_jitter_px": spec.bbox_jitter_px,
        "miss_rate_scale": spec.miss_rate_scale,
        "use_sensor_params": spec.use_sensor_params,
        "use_detection_confidence": spec.use_detection_confidence,
        "sensor_det_prob": spec.sensor_det_prob,
        "rng_seed": spec.rng_seed,
        "replay_mode": spec.replay_mode if spec.method == "sams" else "",
        "returncode": proc.returncode,
        "elapsed_sec": round(elapsed, 2),
        "f2_1050": w2,
    }
    row.update(stats)
    row.update(integrity)
    summary_path.write_text(json.dumps(row, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ospa_s = f"{row['all_ospa']:.4f}" if isinstance(row.get("all_ospa"), float) else "ERR"
    loc_s = f"{row['all_loc']:.4f}" if isinstance(row.get("all_loc"), float) else "ERR"
    card_s = f"{row['all_card']:.4f}" if isinstance(row.get("all_card"), float) else "ERR"
    print(
        f"[DONE  port={port}] {spec.name} rc={proc.returncode} frames={row.get('frames')} "
        f"nan={row.get('nan_count')} missing={len(row.get('missing_frames', []))} "
        f"OSPA={ospa_s} (Loc={loc_s}, Card={card_s}, EstN={row.get('all_est_n', 0):.2f}) [{elapsed:.1f}s]",
        flush=True,
    )
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(OUT_DEFAULT))
    parser.add_argument("--use-det-conf", action="store_true", help="Unify use_detection_confidence=True instead of False")
    parser.add_argument("--det-prob", type=float, default=None, help="Override sensor.yaml det_prob uniformly for Fixed and SAMS")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--base-port", type=int, default=11450)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    use_conf = bool(args.use_det_conf)
    det_prob = args.det_prob

    specs = [
        DetRunSpec(
            name="nexus_fixed_det_aligned",
            scene="nexus",
            method="fixed",
            det_file=NEXUS_DET,
            use_detection_confidence=use_conf,
            sensor_det_prob=det_prob,
        ),
        DetRunSpec(
            name="nexus_sams_det_aligned",
            scene="nexus",
            method="sams",
            det_file=NEXUS_DET,
            use_detection_confidence=use_conf,
            sensor_det_prob=det_prob,
            replay_source=suite.NEXUS_EXP06_VLM_SRC,
            replay_mode="scheduled",
        ),
        DetRunSpec(
            name="dc_fixed_det_aligned",
            scene="deathcircle",
            method="fixed",
            det_file=DC_DET,
            use_detection_confidence=use_conf,
            sensor_det_prob=det_prob,
        ),
        DetRunSpec(
            name="dc_sams_det_aligned",
            scene="deathcircle",
            method="sams",
            det_file=DC_DET,
            use_detection_confidence=use_conf,
            sensor_det_prob=det_prob,
            replay_source=suite.DC_P3_VLM_SRC,
            replay_mode="bootstrap_first",
        ),
    ]

    port_q: queue.Queue[int] = queue.Queue()
    for i in range(max(1, args.workers)):
        port_q.put(args.base_port + i)

    def worker(spec: DetRunSpec) -> Dict[str, Any]:
        port = port_q.get()
        try:
            return run_one(spec, out_root, port, resume=not args.no_resume)
        finally:
            port_q.put(port)

    t0 = time.time()
    by_name: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(worker, s): s for s in specs}
        for fut in concurrent.futures.as_completed(futs):
            row = fut.result()
            by_name[row["name"]] = row

    ordered = [by_name[s.name] for s in specs]
    (out_root / "results.json").write_text(json.dumps(ordered, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nAll 4 Table VI aligned runs finished in {time.time() - t0:.1f}s -> {out_root / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
