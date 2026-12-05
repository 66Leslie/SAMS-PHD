#!/usr/bin/env python3
"""Task 1.5A (Option 2): Real SDD nexus controlled fault injection (R1) & bad-init recovery (R2)."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import queue
import re
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


REPO_ROOT = Path(__file__).resolve().parents[1]
DOCKER_RUNNER = REPO_ROOT / "LLM_PHDmix/docker/noetic/run_container.sh"
CONTAINER_ROOT = Path("/workspace/SPHD")
OUT_ROOT = REPO_ROOT / "runs/taes_revision/w3b_real_nexus"
NEXUS_SEQ = REPO_ROOT / "data/SDD_MOT/train/SDD-35s-nexus-ann11-video3-ped-biker-car-f4050"
NEXUS_EXP06_VLM_SRC = REPO_ROOT / "experiments/vlm_logs_sample/nexus_default_qwen38_flash"
PHD_FILTER_CFG = REPO_ROOT / "LLM_PHDmix/ros_ws/src/phd_filter/config"
PHD_SENSOR_CFG = REPO_ROOT / "LLM_PHDmix/ros_ws/src/phd_sensor/config"

# Deterministic fixed-frame R1 fault schedule (6 faults across all 3 fault categories):
# - 3x low-conf inverted car prior (conf=0.15 < 0.30, prior=[0.05, 0.95]) -> tests kappa_min
# - 1x high-conf extreme CV collapse on car (conf=1.00, active=[2], excl=[0]) -> tests eps_rho & T_max
# - 1x schema invalid mode_id ([9, 2]) + 1x malformed JSON -> tests schema validation
R1_FAULT_SCHEDULE = ";".join(
    [
        "f120:car:low_conf_inverted",
        "f260:car:high_conf_collapse_cv",
        "f420:car:schema_invalid_mode",
        "f560:car:low_conf_inverted",
        "f720:car:malformed_json",
        "f860:car:low_conf_inverted",
    ]
)


def h2c(p: Path) -> str:
    return str(CONTAINER_ROOT / p.resolve().relative_to(REPO_ROOT.resolve()))


def write_yaml_with_overrides(src: Path, dst: Path, overrides: Dict[str, float]) -> Path:
    lines = src.read_text(encoding="utf-8").splitlines()
    seen = set()
    out_lines = []
    for line in lines:
        m = re.match(r"^(\s*)([A-Za-z0-9_]+)\s*:(.*)$", line)
        if m and m.group(2) in overrides:
            key = m.group(2)
            out_lines.append(f"{m.group(1)}{key}: {overrides[key]}")
            seen.add(key)
        else:
            out_lines.append(line)
    for key, val in overrides.items():
        if key not in seen:
            out_lines.append(f"{key}: {val}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return dst


def make_b001_cfgs(cfg_dir: Path) -> Dict[str, Path]:
    cfg_dir.mkdir(parents=True, exist_ok=True)
    sensor_dst = cfg_dir / "sensor.yaml"
    shutil.copy2(PHD_SENSOR_CFG / "range_bearing_sensor_sdd_person_biker_car.yaml", sensor_dst)
    return {
        "sensor": sensor_dst,
        "person_grw": write_yaml_with_overrides(
            PHD_FILTER_CFG / "grw_motion_model_mot17_person_loose.yaml",
            cfg_dir / "person_grw.yaml",
            {"birth_rate": 0.01},
        ),
        "person_cv": write_yaml_with_overrides(
            PHD_FILTER_CFG / "const_vel_motion_model_mot17.yaml",
            cfg_dir / "person_cv.yaml",
            {"birth_rate": 0.01},
        ),
        "biker_cv": write_yaml_with_overrides(
            PHD_FILTER_CFG / "const_vel_motion_model_mot17_biker_medium.yaml",
            cfg_dir / "biker_cv.yaml",
            {"birth_rate": 0.01},
        ),
        "biker_grw": write_yaml_with_overrides(
            PHD_FILTER_CFG / "grw_motion_model_mot17.yaml",
            cfg_dir / "biker_grw.yaml",
            {"birth_rate": 0.01},
        ),
        "car_cv": write_yaml_with_overrides(
            PHD_FILTER_CFG / "const_vel_motion_model_mot17_car_tight.yaml",
            cfg_dir / "car_cv.yaml",
            {"birth_rate": 0.01},
        ),
        "car_static": write_yaml_with_overrides(
            PHD_FILTER_CFG / "static_motion_model.yaml",
            cfg_dir / "car_static.yaml",
            {"birth_rate": 0.0},
        ),
    }


def parse_ospa(path: Path) -> Dict[str, Any]:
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
    cutoff = rows[0].get("cutoff", 10.0)

    def summarize(ok: str, ek: str, gk: str) -> Dict[str, float]:
        n = len(rows)
        os_v = [r[ok] for r in rows]
        cd_v = [
            cutoff * abs(r[ek] - r[gk]) / max(r[ek], r[gk]) if max(r[ek], r[gk]) > 0 else 0.0
            for r in rows
        ]
        lc_v = [o - cd for o, cd in zip(os_v, cd_v)]
        return {
            "ospa": sum(os_v) / n,
            "loc": sum(lc_v) / n,
            "card": sum(cd_v) / n,
            "est_n": sum(r[ek] for r in rows) / n,
            "gt_n": sum(r[gk] for r in rows) / n,
        }

    out: Dict[str, Any] = {"frames": len(rows)}
    for prefix, ok, ek, gk in (
        ("all", "ospa_all", "est_n", "gt_n"),
        ("person", "ospa_person", "est_n_person", "gt_n_person"),
        ("biker", "ospa_biker", "est_n_biker", "gt_n_biker"),
        ("car", "ospa_car", "est_n_car", "gt_n_car"),
    ):
        if ok in rows[0]:
            for k, v in summarize(ok, ek, gk).items():
                out[f"{prefix}_{k}"] = v
    return out


def parse_logs(case_dir: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "total_queries": 0,
        "car_queries": 0,
        "scheduled_faults": 0,
        "kappa_discards_car": 0,
        "schema_rejects_car": 0,
        "schema_rejects_all_adapters": 0,
        "car_recovery_trigger_frame": None,
        "car_recovery_frame": None,
        "car_updates_applied": 0,
    }
    resp_p = case_dir / "responder.csv"
    if resp_p.is_file():
        with resp_p.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                sig = r.get("trigger_signal", "")
                if sig == "scheduled_fault":
                    out["scheduled_faults"] += 1
                    continue
                out["total_queries"] += 1
                if r.get("type") == "car":
                    out["car_queries"] += 1
                    deliv_f = int(float(r.get("deliver_frame", -1) or -1))
                    trig_f = int(float(r.get("trigger_frame", -1) or -1))
                    try:
                        pr = json.loads(r.get("prior", "[]"))
                    except Exception:
                        pr = []
                    if deliv_f > 1 and pr and pr[0] > 0.5 and out["car_recovery_frame"] is None:
                        out["car_recovery_trigger_frame"] = trig_f
                        out["car_recovery_frame"] = deliv_f

    for cls in ("person", "biker", "car"):
        adp_p = case_dir / f"mode_{cls}.csv"
        if not adp_p.is_file():
            continue
        with adp_p.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                msg = str(r.get("message", ""))
                ok = r.get("ok") == "1"
                if "below_confidence_threshold" in msg:
                    if cls == "car":
                        out["kappa_discards_car"] += 1
                elif "build_update_error" in msg or "schema_json_parse_error" in msg:
                    out["schema_rejects_all_adapters"] += 1
                    if cls == "car":
                        out["schema_rejects_car"] += 1
                elif ok and cls == "car":
                    out["car_updates_applied"] += 1
    return out


@dataclass
class NexusCase:
    name: str
    group: str
    note: str
    bootstrap_only: bool = False
    bad_car_init: bool = False
    delta_h: float = 0.15
    cooldown: int = 120
    max_silence: int = 150
    kappa_min: float = 0.3
    suppressed_prob: float = 0.001
    guided_stay: float = 0.995
    excluded_stay: float = 0.10
    fault_schedule: str = ""
    collapse_conf: float = 1.00


def build_cases(only_group: Optional[str] = None) -> List[NexusCase]:
    r1 = [
        NexusCase("r1_clean_default", "R1_guardrails", "Clean (0% fault, Default)", fault_schedule=""),
        NexusCase(
            "r1_fault_full_guardrails",
            "R1_guardrails",
            "Fault + Full Guardrails (k=0.3, eps=1e-3, T=0.995)",
            kappa_min=0.3,
            suppressed_prob=0.001,
            guided_stay=0.995,
            excluded_stay=0.10,
            fault_schedule=R1_FAULT_SCHEDULE,
        ),
        NexusCase(
            "r1_fault_no_conf_gate",
            "R1_guardrails",
            "Fault + No Conf. Gate (kappa_min=0.0)",
            kappa_min=0.0,
            suppressed_prob=0.001,
            guided_stay=0.995,
            excluded_stay=0.10,
            fault_schedule=R1_FAULT_SCHEDULE,
        ),
        NexusCase(
            "r1_fault_no_bounds",
            "R1_guardrails",
            "Fault + No Bounds (eps_rho=0, T_max=1.0)",
            kappa_min=0.3,
            suppressed_prob=0.0,
            guided_stay=1.0,
            excluded_stay=0.0,
            fault_schedule=R1_FAULT_SCHEDULE,
        ),
        NexusCase(
            "r1_fault_all_disabled",
            "R1_guardrails",
            "Fault + All Guardrails Disabled (k=0, eps=0, T=1.0)",
            kappa_min=0.0,
            suppressed_prob=0.0,
            guided_stay=1.0,
            excluded_stay=0.0,
            fault_schedule=R1_FAULT_SCHEDULE,
        ),
    ]

    r2 = [
        NexusCase(
            "r2_badinit_bootstrap_only",
            "R2_recovery",
            "Bootstrap-Only (bad car init [0.10,0.90], never refresh)",
            bootstrap_only=True,
            bad_car_init=True,
        ),
        # delta_H sweep (tau_cool=60, tau_max=300 so entropy trigger vs timeout is visible)
        NexusCase("r2_dH_0p08", "R2_deltaH", "delta_H=0.08", bad_car_init=True, delta_h=0.08, cooldown=60, max_silence=300),
        NexusCase("r2_dH_0p15", "R2_deltaH", "delta_H=0.15 (ref)", bad_car_init=True, delta_h=0.15, cooldown=60, max_silence=300),
        NexusCase("r2_dH_0p25", "R2_deltaH", "delta_H=0.25", bad_car_init=True, delta_h=0.25, cooldown=60, max_silence=300),
        NexusCase("r2_dH_0p40", "R2_deltaH", "delta_H=0.40", bad_car_init=True, delta_h=0.40, cooldown=60, max_silence=300),
        # tau_cool sweep (delta_H=0.15, tau_max=300; tau_cool=60 reuses r2_dH_0p15)
        NexusCase("r2_cool_30", "R2_cooldown", "tau_cool=30", bad_car_init=True, delta_h=0.15, cooldown=30, max_silence=300),
        NexusCase("r2_cool_120", "R2_cooldown", "tau_cool=120", bad_car_init=True, delta_h=0.15, cooldown=120, max_silence=300),
        NexusCase("r2_cool_240", "R2_cooldown", "tau_cool=240", bad_car_init=True, delta_h=0.15, cooldown=240, max_silence=300),
        # tau_max sweep (delta_H=0.15, tau_cool=60; tau_max=300 reuses r2_dH_0p15)
        NexusCase("r2_tmax_150", "R2_tmax", "tau_max=150 (Default)", bad_car_init=True, delta_h=0.15, cooldown=60, max_silence=150),
        NexusCase("r2_tmax_600", "R2_tmax", "tau_max=600", bad_car_init=True, delta_h=0.15, cooldown=60, max_silence=600),
        NexusCase("r2_tmax_900", "R2_tmax", "tau_max=900", bad_car_init=True, delta_h=0.15, cooldown=60, max_silence=900),
    ]

    all_cases = r1 + r2
    if only_group == "r1":
        return r1
    if only_group == "r2":
        return r2
    return all_cases


def run_case(c: NexusCase, cfg: Dict[str, Path], port: int) -> Dict[str, Any]:
    case_dir = OUT_ROOT / c.name
    case_dir.mkdir(parents=True, exist_ok=True)
    ospa_path = case_dir / "ospa.txt"
    log_path = case_dir / "run.log"

    launch_args = [
        f"sphd_root:={CONTAINER_ROOT}",
        f"seq:={h2c(NEXUS_SEQ)}",
        "frame_start:=1",
        "frame_end:=1050",
        "publisher_rate:=5.5",
        "post_run_sleep_sec:=5.0",
        "rng_seed:=0",
        f"ospa_filename:={h2c(ospa_path)}",
        f"sensor_config_file:={h2c(cfg['sensor'])}",
        f"person_motion_config_file:={h2c(cfg['person_grw'])}",
        f"person_cv_motion_config_file:={h2c(cfg['person_cv'])}",
        f"biker_motion_config_file:={h2c(cfg['biker_cv'])}",
        f"biker_grw_motion_config_file:={h2c(cfg['biker_grw'])}",
        f"car_motion_config_file:={h2c(cfg['car_cv'])}",
        f"static_motion_config_file:={h2c(cfg['car_static'])}",
        f"vlm_source_dir:={h2c(NEXUS_EXP06_VLM_SRC)}",
        f"bootstrap_only:={'true' if c.bootstrap_only else 'false'}",
        f"bad_car_init:={'true' if c.bad_car_init else 'false'}",
        "latency_frames:=60",
        f"fault_schedule:={c.fault_schedule}",
        f"collapse_conf:={c.collapse_conf}",
        f"vlm_confidence_threshold:={c.kappa_min}",
        f"suppressed_mode_prob:={c.suppressed_prob}",
        f"guided_stay_prob:={c.guided_stay}",
        f"excluded_stay_prob:={c.excluded_stay}",
        "baseline_anchor_alpha:=0.0",
        f"entropy_rise_threshold:={c.delta_h}",
        f"entropy_cooldown_frames:={c.cooldown}",
        f"entropy_max_silence_frames:={c.max_silence}",
        f"responder_log_csv:={h2c(case_dir / 'responder.csv')}",
        f"person_mode_log_csv:={h2c(case_dir / 'mode_person.csv')}",
        f"biker_mode_log_csv:={h2c(case_dir / 'mode_biker.csv')}",
        f"car_mode_log_csv:={h2c(case_dir / 'mode_car.csv')}",
        f"person_entropy_log_csv:={h2c(case_dir / 'entropy_person.csv')}",
        f"biker_entropy_log_csv:={h2c(case_dir / 'entropy_biker.csv')}",
        f"car_entropy_log_csv:={h2c(case_dir / 'entropy_car.csv')}",
    ]

    inner = " && ".join(
        [
            "source /opt/ros/noetic/setup.bash",
            "source /opt/sphd/devel/setup.bash",
            f"chmod +x {CONTAINER_ROOT}/LLM_PHDmix/ros_ws/src/mot17_tools/scripts/nexus_controlled_vlm_responder.py",
            f"timeout 360s roslaunch -p {port} {CONTAINER_ROOT}/LLM_PHDmix/ros_ws/src/mot17_tools/launch/nexus_controlled_fault_eval.launch "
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
    logs = parse_logs(case_dir)
    dur_sec = max(1e-6, metrics.get("frames", 1050) / 30.0)
    res = {
        "name": c.name,
        "group": c.group,
        "note": c.note,
        "returncode": proc.returncode,
        "elapsed_sec": round(elapsed, 1),
        "queries_hz_all": logs["total_queries"] / dur_sec,
        "queries_hz_car": logs["car_queries"] / dur_sec,
        **metrics,
        **logs,
    }
    (case_dir / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"[DONE] {c.name:28s} rc={proc.returncode} fr={metrics.get('frames',0)} "
        f"all={metrics.get('all_ospa',0):.3f} ({metrics.get('all_loc',0):.3f}/{metrics.get('all_card',0):.3f}) "
        f"car={metrics.get('car_ospa',0):.3f} q={logs['total_queries']}({logs['car_queries']}c) "
        f"kD={logs['kappa_discards_car']} sR={logs['schema_rejects_car']} rec={logs['car_recovery_frame']} ({elapsed:.1f}s)",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "r1", "r2"], default="all")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    cfg = make_b001_cfgs(OUT_ROOT / "_shared_b001_configs")
    cases = build_cases(None if args.only == "all" else args.only)

    ports: queue.Queue[int] = queue.Queue()
    for p in range(12311, 12311 + args.workers + 2):
        ports.put(p)

    def worker(c: NexusCase) -> Dict[str, Any]:
        port = ports.get()
        try:
            return run_case(c, cfg, port)
        finally:
            ports.put(port)

    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(worker, c) for c in cases]
        for f in futs:
            results.append(f.result())

    order = [c.name for c in cases]
    results.sort(key=lambda r: order.index(r["name"]))

    # Merge with existing results.json if running partial group
    out_json = OUT_ROOT / "results.json"
    existing: Dict[str, Dict[str, Any]] = {}
    if out_json.is_file() and args.only != "all":
        for row in json.loads(out_json.read_text(encoding="utf-8")):
            existing[row["name"]] = row
    for row in results:
        existing[row["name"]] = row
    full_order = [c.name for c in build_cases(None)]
    merged = [existing[k] for k in full_order if k in existing]
    out_json.write_text(json.dumps(merged, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
