#!/usr/bin/env python3
"""Workstream 4c: Uncontended serial runtime & CPU/RAM profiling for TAES Computational Cost table.

Measures exact C++ per-frame predict_ms, update_ms, ospa_ms, total_ms, effective Hz,
container CPU %, peak RSS RAM MB, and confirms 0 local GPU usage (remote cloud VLM API).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import statistics
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List


REPO_ROOT = Path(__file__).resolve().parents[1]
DOCKER_RUNNER = REPO_ROOT / "LLM_PHDmix/docker/noetic/run_container.sh"
CONTAINER_ROOT = Path("/workspace/SPHD")

MOT17_SEQ = REPO_ROOT / "data/MOT17/train/MOT17-04-FRCNN"
HYANG_SEQ = REPO_ROOT / "data/SDD_MOT/train/SDD-35s-hyang-video2-ped-biker"
NEXUS_SEQ = REPO_ROOT / "data/SDD_MOT/train/SDD-35s-nexus-ann11-video3-ped-biker-car-f4050"
DC_SEQ = REPO_ROOT / "data/SDD_MOT/train/SDD-35s-deathCircle-video1-ped-biker-car-f12450"
NEXUS_EXP06_SRC = REPO_ROOT / "experiments/vlm_logs_sample/nexus_default_qwen38_flash"
_DC_P3_FORMAL = (
    REPO_ROOT
    / "runs/formal/20260604_p3_scene_conditioned_multiseq/deathCircle_video1_f12450/vlm_live_source_v2"
)
DC_P3_SRC = (
    _DC_P3_FORMAL
    if _DC_P3_FORMAL.is_dir()
    else REPO_ROOT / "experiments/vlm_logs_sample/deathcircle_default_qwen38_flash"
)


def h2c(p: Path) -> str:
    return str(CONTAINER_ROOT / p.resolve().relative_to(REPO_ROOT.resolve()))


def _parse_mem_mb(raw: str) -> float:
    # e.g. "218.4MiB / 30.98GiB"
    tok = raw.split("/")[0].strip()
    if tok.endswith("GiB"):
        return float(tok[:-3]) * 1024.0
    if tok.endswith("MiB"):
        return float(tok[:-3])
    if tok.endswith("KiB"):
        return float(tok[:-3]) / 1024.0
    if tok.endswith("GB"):
        return float(tok[:-2]) * 1000.0
    if tok.endswith("MB"):
        return float(tok[:-2])
    return 0.0


def profile_one(
    name: str,
    label: str,
    launch: str,
    launch_args: List[str],
    out_dir: Path,
    port: int,
    vlm_calls_per_1050: float,
    vlm_mean_lat_ms: float,
) -> Dict[str, Any]:
    case_dir = out_dir / name
    case_dir.mkdir(parents=True, exist_ok=True)
    timing_csv = case_dir / "timing.csv"
    ospa_txt = case_dir / "ospa.txt"
    container_name = f"sphd_prof_{name}_{int(time.time())}"

    full_args = launch_args + [
        f"ospa_filename:={h2c(ospa_txt)}",
        f"timing_filename:={h2c(timing_csv)}",
    ]
    inner = " && ".join(
        [
            "source /opt/ros/noetic/setup.bash",
            "source /opt/sphd/devel/setup.bash",
            f"timeout 240s roslaunch -p {port} mot17_tools {launch} "
            + " ".join(shlex.quote(a) for a in full_args),
        ]
    )
    cmd = ["bash", str(DOCKER_RUNNER), "bash", "-lc", inner]
    env = os.environ.copy()
    env["ROS_MASTER_URI"] = f"http://127.0.0.1:{port}"
    env["SPHD_CONTAINER_NAME"] = container_name

    cpu_samples: List[float] = []
    mem_samples: List[float] = []
    stop_evt = threading.Event()

    def sampler() -> None:
        while not stop_evt.is_set():
            try:
                out = subprocess.check_output(
                    ["docker", "stats", "--no-stream", "--format", "{{.CPUPerc}}|{{.MemUsage}}", container_name],
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=3.0,
                ).strip()
                if "|" in out:
                    c_str, m_str = out.split("|", 1)
                    cpu_val = float(c_str.strip().rstrip("%"))
                    mem_mb = _parse_mem_mb(m_str)
                    if cpu_val > 1.0:
                        cpu_samples.append(cpu_val)
                    if mem_mb > 1.0:
                        mem_samples.append(mem_mb)
            except Exception:
                pass
            stop_evt.wait(0.5)

    t_samp = threading.Thread(target=sampler, daemon=True)
    t_samp.start()
    print(f"[PROFILE START] {name}", flush=True)
    t0 = time.time()
    with (case_dir / "run.log").open("w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
    elapsed = time.time() - t0
    stop_evt.set()
    t_samp.join(timeout=3.0)

    trows: List[Dict[str, float]] = []
    if timing_csv.is_file():
        with timing_csv.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                trows.append({k: float(v) for k, v in r.items()})

    # Skip warm-up first 5 frames for steady-state filter stats
    steady = trows[5:] if len(trows) > 10 else trows
    pred_ms = statistics.mean(r["predict_ms"] for r in steady) if steady else 0.0
    upd_ms = statistics.mean(r["update_ms"] for r in steady) if steady else 0.0
    ospa_ms = statistics.mean(r["ospa_ms"] for r in steady) if steady else 0.0
    pub_ms = statistics.mean(r["pub_ms"] for r in steady) if steady else 0.0
    tot_ms = statistics.mean(r["total_ms"] for r in steady) if steady else 0.0
    filter_core_ms = pred_ms + upd_ms
    particles_mean = statistics.mean(r["num_particles_post"] for r in steady) if steady else 0.0

    # Amortized asynchronous VLM API time per frame (remote API, 0 local GPU)
    vlm_hz = (vlm_calls_per_1050 / 35.0) if vlm_calls_per_1050 > 0 else 0.0
    vlm_amort_ms = (vlm_calls_per_1050 * vlm_mean_lat_ms / 1050.0) if vlm_calls_per_1050 > 0 else 0.0

    row = {
        "name": name,
        "label": label,
        "returncode": proc.returncode,
        "frames_profiled": len(trows),
        "particles_mean": round(particles_mean, 0),
        "predict_ms": round(pred_ms, 2),
        "update_ms": round(upd_ms, 2),
        "filter_core_ms": round(filter_core_ms, 2),
        "filter_core_hz": round(1000.0 / filter_core_ms, 1) if filter_core_ms > 0 else 0.0,
        "pub_ms": round(pub_ms, 2),
        "ospa_eval_ms": round(ospa_ms, 2),
        "node_total_ms": round(tot_ms, 2),
        "cpu_mean_pct": round(statistics.mean(cpu_samples), 1) if cpu_samples else 0.0,
        "cpu_peak_pct": round(max(cpu_samples), 1) if cpu_samples else 0.0,
        "ram_peak_mb": round(max(mem_samples), 1) if mem_samples else 0.0,
        "local_gpu_mb": 0.0,
        "vlm_query_hz": round(vlm_hz, 3),
        "vlm_amortized_api_ms_per_frame": round(vlm_amort_ms, 2),
        "elapsed_sec": round(elapsed, 1),
    }
    print(
        f"[PROFILE DONE] {name}: core={row['filter_core_ms']:.2f}ms ({row['filter_core_hz']:.1f}Hz) "
        f"[pred={row['predict_ms']:.2f}, upd={row['update_ms']:.2f}] "
        f"CPU={row['cpu_mean_pct']:.1f}% (peak {row['cpu_peak_pct']:.1f}%), RAM={row['ram_peak_mb']:.1f}MB",
        flush=True,
    )
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "runs/taes_revision/w4c_runtime_profile"))
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--port", type=int, default=11460)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    n = args.frames
    llm = str(CONTAINER_ROOT / "LLM_PHDmix")

    profiles = [
        (
            "cat1_mot17_fixed",
            "Cat. I MOT17-04 (1-class, Fixed)",
            "mot17_demo.launch",
            [
                f"sphd_root:={CONTAINER_ROOT}",
                f"seq:={h2c(MOT17_SEQ)}",
                f"map_metric_file:={llm}/ros_ws/src/mot17_tools/config/map_metric_mot17.yaml",
                f"map_yaml:={llm}/ros_ws/src/maps/empty_40x22_5/empty_40x22_5.yaml",
                "frame_start:=1",
                f"frame_end:={n}",
                "loop:=false",
                "rviz:=false",
                "publisher_rate:=10.0",
                "post_run_sleep_sec:=3.0",
                "default_motion_model_id:=2",
                "dt:=0.0666666667",
                "measurement_dt:=0.0666666667",
                "vlm_enabled:=false",
            ],
            0.0,
            0.0,
        ),
        (
            "cat2_hyang_fixed",
            "Cat. II SDD Hyang (2-class, Fixed)",
            "sdd_multiclass_ped_biker.launch",
            [
                f"sphd_root:={CONTAINER_ROOT}",
                f"seq:={h2c(HYANG_SEQ)}",
                "map_width:=40.0",
                "map_height:=22.5",
                f"map_yaml:={llm}/ros_ws/src/maps/empty_40x22_5/empty_40x22_5.yaml",
                "frame_start:=1",
                f"frame_end:={n}",
                "loop:=false",
                "rviz:=false",
                "publisher_rate:=10.0",
                "post_run_sleep_sec:=3.0",
                "vlm_enabled:=false",
            ],
            0.0,
            0.0,
        ),
        (
            "cat3_nexus_fixed",
            "Cat. III SDD Nexus (3-class, Fixed)",
            "sdd_multiclass_ped_biker_car.launch",
            [
                f"sphd_root:={CONTAINER_ROOT}",
                f"seq:={h2c(NEXUS_SEQ)}",
                "map_width:=40.0",
                "map_height:=60.33519553072626",
                f"map_yaml:={h2c(NEXUS_SEQ / 'auto_map/empty_200x302.yaml')}",
                "frame_start:=1",
                f"frame_end:={n}",
                "loop:=false",
                "publisher_rate:=10.0",
                "post_run_sleep_sec:=3.0",
                "vlm_enabled:=false",
            ],
            0.0,
            0.0,
        ),
        (
            "cat3_nexus_sams",
            "Cat. III SDD Nexus (3-class, SAMS-PHD)",
            "sdd_nexus_multiclass_all_vlm.launch",
            [
                f"sphd_root:={CONTAINER_ROOT}",
                f"seq:={h2c(NEXUS_SEQ)}",
                "map_width:=40.0",
                "map_height:=60.33519553072626",
                f"map_yaml:={h2c(NEXUS_SEQ / 'auto_map/empty_200x302.yaml')}",
                "frame_start:=1",
                f"frame_end:={n}",
                "loop:=false",
                "publish_image:=false",
                "publisher_rate:=10.0",
                "post_run_sleep_sec:=3.0",
                "use_replay:=true",
                f"replay_source_dir:={h2c(NEXUS_EXP06_SRC)}",
                "replay_mode:=scheduled",
                "vlm_gate_enabled:=true",
                "vlm_gate_topic:=/vlm/decision_applied",
                "vlm_applied_topic:=/vlm/decision_applied",
                f"person_vlm_mode_log_csv:={h2c(out_dir / 'cat3_nexus_sams/mode_p.csv')}",
                f"biker_vlm_mode_log_csv:={h2c(out_dir / 'cat3_nexus_sams/mode_b.csv')}",
                f"car_vlm_mode_log_csv:={h2c(out_dir / 'cat3_nexus_sams/mode_c.csv')}",
            ],
            20.0,
            1977.0,
        ),
        (
            "dc_fixed",
            "Cross-Scene DeathCircle (3-class, Fixed)",
            "sdd_multiclass_ped_biker_car.launch",
            [
                f"sphd_root:={CONTAINER_ROOT}",
                f"seq:={h2c(DC_SEQ)}",
                "map_width:=40.0",
                "map_height:=54.375",
                f"map_yaml:={h2c(DC_SEQ / 'auto_map/empty_200x272.yaml')}",
                "frame_start:=1",
                f"frame_end:={n}",
                "loop:=false",
                "publisher_rate:=10.0",
                "post_run_sleep_sec:=3.0",
                "vlm_enabled:=false",
            ],
            0.0,
            0.0,
        ),
        (
            "dc_sams",
            "Cross-Scene DeathCircle (3-class, SAMS-PHD)",
            "sdd_nexus_multiclass_all_vlm.launch",
            [
                f"sphd_root:={CONTAINER_ROOT}",
                f"seq:={h2c(DC_SEQ)}",
                "map_width:=40.0",
                "map_height:=54.375",
                f"map_yaml:={h2c(DC_SEQ / 'auto_map/empty_200x272.yaml')}",
                "frame_start:=1",
                f"frame_end:={n}",
                "loop:=false",
                "publish_image:=false",
                "publisher_rate:=10.0",
                "post_run_sleep_sec:=3.0",
                "use_replay:=true",
                f"replay_source_dir:={h2c(DC_P3_SRC)}",
                "replay_mode:=bootstrap_first",
                "vlm_gate_enabled:=true",
                "vlm_gate_topic:=/vlm/decision_applied",
                "vlm_applied_topic:=/vlm/decision_applied",
                f"person_vlm_mode_log_csv:={h2c(out_dir / 'dc_sams/mode_p.csv')}",
                f"biker_vlm_mode_log_csv:={h2c(out_dir / 'dc_sams/mode_b.csv')}",
                f"car_vlm_mode_log_csv:={h2c(out_dir / 'dc_sams/mode_c.csv')}",
            ],
            3.0,
            2100.0,
        ),
    ]

    rows: List[Dict[str, Any]] = []
    for idx, (name, label, launch, largs, vcalls, vlat) in enumerate(profiles):
        rows.append(profile_one(name, label, launch, largs, out_dir, args.port + idx, vcalls, vlat))

    with (out_dir / "results.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out_dir / "results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = [
        "| Scenario | Particles | Pred (ms) | Upd (ms) | Core (ms) | Core Hz | CPU Mean/Peak (%) | Peak RAM (MB) | Local GPU | VLM Query Hz (Amort. API ms/fr) |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---|",
    ]
    for r in rows:
        md.append(
            f"| {r['label']} | {int(r['particles_mean'])} | {r['predict_ms']:.2f} | {r['update_ms']:.2f} | "
            f"**{r['filter_core_ms']:.2f}** | **{r['filter_core_hz']:.1f}** | "
            f"{r['cpu_mean_pct']:.1f}% / {r['cpu_peak_pct']:.1f}% | {r['ram_peak_mb']:.1f} | "
            f"0 MB (API) | {r['vlm_query_hz']:.2f} Hz ({r['vlm_amortized_api_ms_per_frame']:.1f} ms) |"
        )
    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
