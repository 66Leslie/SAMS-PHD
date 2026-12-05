#!/usr/bin/env python3
"""Run replay-based safeguard ablations for the Nexus three-class setup."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional


ROOT = Path(__file__).resolve().parents[1]
ROS_WS = ROOT / "LLM_PHDmix" / "ros_ws"
DEFAULT_SEQ = ROOT / "data" / "SDD_MOT" / "train" / "SDD-35s-nexus-ann11-video3-ped-biker-car-f4050"
DEFAULT_OUT_DIR = ROOT / "runs" / "safeguard_ablation"
FILTER_CONFIG = ROOT / "LLM_PHDmix" / "ros_ws" / "src" / "phd_filter" / "config"
SENSOR_CONFIG = ROOT / "LLM_PHDmix" / "ros_ws" / "src" / "phd_sensor" / "config"
BASE_CONFIGS = {
    "sensor.yaml": SENSOR_CONFIG / "range_bearing_sensor_sdd_person_biker_car.yaml",
    "person_grw.yaml": FILTER_CONFIG / "grw_motion_model_mot17_person_loose.yaml",
    "person_cv.yaml": FILTER_CONFIG / "const_vel_motion_model_mot17.yaml",
    "biker_cv.yaml": FILTER_CONFIG / "const_vel_motion_model_mot17_biker_medium.yaml",
    "biker_grw.yaml": FILTER_CONFIG / "grw_motion_model_mot17.yaml",
    "car_cv.yaml": FILTER_CONFIG / "const_vel_motion_model_mot17_car_tight.yaml",
    "car_static.yaml": FILTER_CONFIG / "static_motion_model.yaml",
}

ORIGINAL_PRIORS = {
    "person_mode_min_priors": "[0.35,0.20]",
    "person_mode_max_priors": "[0.80,0.65]",
    "biker_mode_min_priors": "[0.15,0.55]",
    "biker_mode_max_priors": "[0.45,0.85]",
    "car_static_prior_cap": "0.80",
    "car_mode_min_priors": "[0.45,0.15]",
    "car_mode_max_priors": "[0.85,0.55]",
}

CASES = [
    {
        "case": "full_safeguard",
        "description": "projection + epsilon floors + confidence gate",
        "vlm_confidence_threshold": "0.80",
        **ORIGINAL_PRIORS,
    },
    {
        "case": "no_projection",
        "description": "remove projection box constraints and static prior cap; keep confidence gate",
        "vlm_confidence_threshold": "0.80",
        "person_mode_min_priors": "[0.0,0.0]",
        "person_mode_max_priors": "[1.0,1.0]",
        "biker_mode_min_priors": "[0.0,0.0]",
        "biker_mode_max_priors": "[1.0,1.0]",
        "car_static_prior_cap": "1.0",
        "car_mode_min_priors": "[0.0,0.0]",
        "car_mode_max_priors": "[1.0,1.0]",
    },
    {
        "case": "no_epsilon",
        "description": "remove epsilon floors but keep projection ceilings/cap and confidence gate",
        "vlm_confidence_threshold": "0.80",
        "person_mode_min_priors": "[0.0,0.0]",
        "person_mode_max_priors": ORIGINAL_PRIORS["person_mode_max_priors"],
        "biker_mode_min_priors": "[0.0,0.0]",
        "biker_mode_max_priors": ORIGINAL_PRIORS["biker_mode_max_priors"],
        "car_static_prior_cap": ORIGINAL_PRIORS["car_static_prior_cap"],
        "car_mode_min_priors": "[0.0,0.0]",
        "car_mode_max_priors": ORIGINAL_PRIORS["car_mode_max_priors"],
    },
    {
        "case": "no_confidence_gate",
        "description": "remove confidence gate but keep projection and epsilon floors",
        "vlm_confidence_threshold": "0.0",
        **ORIGINAL_PRIORS,
    },
]

OSPA_FIELDS = [
    "frames",
    "mean_ospa_all",
    "mean_ospa_person",
    "mean_ospa_biker",
    "mean_ospa_car",
    "final_ospa_all",
    "final_ospa_person",
    "final_ospa_biker",
    "final_ospa_car",
    "mean_gt_n",
    "min_gt_n",
    "max_gt_n",
    "mean_est_n",
    "min_est_n",
    "max_est_n",
]


def q(value: object) -> str:
    return shlex.quote(str(value))


def has_roscore() -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.2)
    try:
        return sock.connect_ex(("127.0.0.1", 11311)) == 0
    finally:
        sock.close()


def load_seq_context(seq: Path) -> Dict[str, str]:
    metric = seq / "auto_map" / "map_metric_auto.yaml"
    if not metric.is_file():
        raise FileNotFoundError(f"missing auto map yaml: {metric}")
    data: Dict[str, str] = {}
    for raw in metric.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        data[key.strip()] = value.strip().strip("'\"")
    map_yaml = data.get("map_yaml", "")
    map_path = Path(map_yaml)
    if not map_path.is_absolute():
        map_path = (metric.parent / map_yaml).resolve()
    elif not map_path.is_file():
        candidate = (metric.parent / map_path.name).resolve()
        if candidate.is_file():
            map_path = candidate
    return {
        "map_width": data.get("map_width", data.get("width", "40.0")),
        "map_height": data.get("map_height", data.get("height", "30.0")),
        "map_yaml": str(map_path),
    }


def parse_ospa(path: Path) -> Dict[str, Optional[float]]:
    rows: List[Dict[str, float]] = []
    columns: List[str] = []
    if not path.is_file():
        return {field: (0 if field == "frames" else None) for field in OSPA_FIELDS}

    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("# columns:"):
                columns = line.split(":", 1)[1].strip().split()
                continue
            if line.startswith("#") or not columns:
                continue
            parts = line.split()
            if len(parts) < len(columns):
                continue
            rows.append({name: float(value) for name, value in zip(columns, parts)})

    def mean(values: Iterable[float]) -> Optional[float]:
        vals = list(values)
        if not vals:
            return None
        return sum(vals) / float(len(vals))

    def col_mean(name: str) -> Optional[float]:
        return mean(row[name] for row in rows if name in row)

    def col_final(name: str) -> Optional[float]:
        if not rows or name not in rows[-1]:
            return None
        return rows[-1][name]

    def col_min(name: str) -> Optional[float]:
        vals = [row[name] for row in rows if name in row]
        return min(vals) if vals else None

    def col_max(name: str) -> Optional[float]:
        vals = [row[name] for row in rows if name in row]
        return max(vals) if vals else None

    return {
        "frames": len(rows),
        "mean_ospa_all": col_mean("ospa_all"),
        "mean_ospa_person": col_mean("ospa_person"),
        "mean_ospa_biker": col_mean("ospa_biker"),
        "mean_ospa_car": col_mean("ospa_car"),
        "final_ospa_all": col_final("ospa_all"),
        "final_ospa_person": col_final("ospa_person"),
        "final_ospa_biker": col_final("ospa_biker"),
        "final_ospa_car": col_final("ospa_car"),
        "mean_gt_n": col_mean("gt_n"),
        "min_gt_n": col_min("gt_n"),
        "max_gt_n": col_max("gt_n"),
        "mean_est_n": col_mean("est_n"),
        "min_est_n": col_min("est_n"),
        "max_est_n": col_max("est_n"),
    }


def start_roscore(log_path: Path) -> subprocess.Popen[str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = log_path.open("w", encoding="utf-8")
    cmd = [
        "bash",
        "-lc",
        "source /opt/ros/noetic/setup.bash && exec roscore",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
    )
    deadline = time.time() + 20.0
    while time.time() < deadline:
        if has_roscore():
            return proc
        if proc.poll() is not None:
            raise RuntimeError(f"roscore exited early with code {proc.returncode}")
        time.sleep(0.2)
    proc.terminate()
    raise RuntimeError("timed out waiting for roscore")


def stop_process(proc: Optional[subprocess.Popen[str]]) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)


def copy_base_configs(case_dir: Path) -> Dict[str, Path]:
    cfg_dir = case_dir / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    mapping = {}
    for name, src in BASE_CONFIGS.items():
        dst = cfg_dir / name
        dst.write_bytes(src.read_bytes())
        mapping[name] = dst
    return mapping


def build_launch_args(
    case_dir: Path,
    seq_ctx: Dict[str, str],
    settings: Dict[str, str],
    cfg: Dict[str, Path],
    timeout_sec: int,
    frame_end: int,
    replay_source: Path,
    seq: Path,
) -> str:
    ospa_path = case_dir / "ospa.txt"
    args = [
        "source /opt/ros/noetic/setup.bash",
        f"source {q(ROS_WS / 'devel' / 'setup.bash')}",
        f"export ROS_PACKAGE_PATH={q(ROOT / 'LLM_PHDmix' / 'ros_ws' / 'src')}:/opt/ros/noetic/share",
        f"export SPHD_ROOT={q(ROOT)}",
        "timeout "
        + f"{timeout_sec}s roslaunch mot17_tools sdd_nexus_multiclass_all_paramgen_exp6family_replay_init.launch "
        + " ".join(
            [
                f"sphd_root:={q(ROOT)}",
                f"replay_source_dir:={q(replay_source)}",
                f"seq:={q(seq)}",
                "frame_start:=1",
                f"frame_end:={frame_end}",
                f"map_width:={q(seq_ctx['map_width'])}",
                f"map_height:={q(seq_ctx['map_height'])}",
                f"map_yaml:={q(seq_ctx['map_yaml'])}",
                "publisher_rate:=10.0",
                "post_run_sleep_sec:=5.0",
                f"sensor_config_file:={q(cfg['sensor.yaml'])}",
                f"person_motion_config_file:={q(cfg['person_grw.yaml'])}",
                f"person_cv_motion_config_file:={q(cfg['person_cv.yaml'])}",
                f"biker_motion_config_file:={q(cfg['biker_cv.yaml'])}",
                f"biker_grw_motion_config_file:={q(cfg['biker_grw.yaml'])}",
                f"car_motion_config_file:={q(cfg['car_cv.yaml'])}",
                f"static_motion_config_file:={q(cfg['car_static.yaml'])}",
                "use_posterior_adaptation:=false",
                "wait_for_vlm_init:=true",
                "apply_mode_params:=true",
                "preserve_birth_rate:=true",
                f"vlm_confidence_threshold:={q(settings['vlm_confidence_threshold'])}",
                f"person_mode_min_priors:={q(settings['person_mode_min_priors'])}",
                f"person_mode_max_priors:={q(settings['person_mode_max_priors'])}",
                f"biker_mode_min_priors:={q(settings['biker_mode_min_priors'])}",
                f"biker_mode_max_priors:={q(settings['biker_mode_max_priors'])}",
                f"car_static_prior_cap:={q(settings['car_static_prior_cap'])}",
                f"car_mode_min_priors:={q(settings['car_mode_min_priors'])}",
                f"car_mode_max_priors:={q(settings['car_mode_max_priors'])}",
                f"ospa_filename:={q(ospa_path)}",
                f"person_vlm_apply_log_csv:={q(case_dir / 'vlm_apply_person.csv')}",
                f"biker_vlm_apply_log_csv:={q(case_dir / 'vlm_apply_biker.csv')}",
                f"car_vlm_apply_log_csv:={q(case_dir / 'vlm_apply_car.csv')}",
                f"person_adaptation_log_csv:={q(case_dir / 'posterior_person.csv')}",
                f"biker_adaptation_log_csv:={q(case_dir / 'posterior_biker.csv')}",
                f"car_adaptation_log_csv:={q(case_dir / 'posterior_car.csv')}",
            ]
        ),
    ]
    return " && ".join(args)


def run_case(
    case_dir: Path,
    case: Dict[str, str],
    seq_ctx: Dict[str, str],
    timeout_sec: int,
    frame_end: int,
    replay_source: Path,
    seq: Path,
) -> Dict[str, object]:
    cfg = copy_base_configs(case_dir)
    command = build_launch_args(
        case_dir, seq_ctx, case, cfg, timeout_sec, frame_end, replay_source, seq
    )
    (case_dir / "command.sh.txt").write_text(command + "\n", encoding="utf-8")
    log_path = case_dir / "run.log"
    start = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        log.write("$ bash -lc " + q(command) + "\n\n")
        log.flush()
        proc = subprocess.Popen(
            ["bash", "-lc", command],
            cwd=str(ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            preexec_fn=os.setsid,
        )
        code = proc.wait()
        log.write(f"\n[exit_code] {code}\n")
        log.write(f"[elapsed_sec] {time.time() - start:.3f}\n")

    summary = {
        "case": case["case"],
        "description": case["description"],
        "returncode": code,
        "vlm_confidence_threshold": float(case["vlm_confidence_threshold"]),
        "person_mode_min_priors": case["person_mode_min_priors"],
        "person_mode_max_priors": case["person_mode_max_priors"],
        "biker_mode_min_priors": case["biker_mode_min_priors"],
        "biker_mode_max_priors": case["biker_mode_max_priors"],
        "car_static_prior_cap": float(case["car_static_prior_cap"]),
        "car_mode_min_priors": case["car_mode_min_priors"],
        "car_mode_max_priors": case["car_mode_max_priors"],
        "replay_source_dir": str(replay_source),
        "run_dir": str(case_dir),
    }
    summary.update(parse_ospa(case_dir / "ospa.txt"))
    (case_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def write_summary_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    fieldnames = [
        "case",
        "description",
        "returncode",
        "mean_ospa_all",
        "mean_ospa_person",
        "mean_ospa_biker",
        "mean_ospa_car",
        "final_ospa_all",
        "final_ospa_person",
        "final_ospa_biker",
        "final_ospa_car",
        "frames",
        "mean_gt_n",
        "min_gt_n",
        "max_gt_n",
        "mean_est_n",
        "min_est_n",
        "max_est_n",
        "vlm_confidence_threshold",
        "person_mode_min_priors",
        "person_mode_max_priors",
        "biker_mode_min_priors",
        "biker_mode_max_priors",
        "car_static_prior_cap",
        "car_mode_min_priors",
        "car_mode_max_priors",
        "replay_source_dir",
        "run_dir",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--seq", default=str(DEFAULT_SEQ))
    parser.add_argument("--replay-source-dir", required=True)
    parser.add_argument("--timeout-sec", type=int, default=420)
    parser.add_argument("--frame-end", type=int, default=1050)
    parser.add_argument("--cases", nargs="*", default=[])
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    seq = Path(args.seq).resolve()
    replay_source = Path(args.replay_source_dir).resolve()
    if not replay_source.is_dir():
        raise SystemExit(f"replay source directory does not exist: {replay_source}")
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_ctx = load_seq_context(seq)

    started_roscore = False
    roscore_proc: Optional[subprocess.Popen[str]] = None
    if not has_roscore():
        roscore_proc = start_roscore(out_dir / "roscore.log")
        started_roscore = True

    try:
        selected = set(args.cases)
        chosen_cases = [case for case in CASES if not selected or case["case"] in selected]
        rows: List[Dict[str, object]] = []
        for case in chosen_cases:
            case_dir = out_dir / case["case"]
            case_dir.mkdir(parents=True, exist_ok=True)
            print(f"[run] {case['case']}", flush=True)
            rows.append(
                run_case(
                    case_dir,
                    case,
                    seq_ctx,
                    args.timeout_sec,
                    args.frame_end,
                    replay_source,
                    seq,
                )
            )
        write_summary_csv(out_dir / "summary.csv", rows)
        print(out_dir / "summary.csv")
        return 0
    finally:
        if started_roscore:
            stop_process(roscore_proc)


if __name__ == "__main__":
    raise SystemExit(main())
