#!/usr/bin/env python3
"""Run Workstream 3b (v2) synthetic regime-switching & deterministic fault-injection sweeps.

Outputs to `runs/taes_revision/w3b_synthetic_v2/` by default (preserving legacy `w3b_synthetic/`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import queue
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List


REPO_ROOT = Path(__file__).resolve().parents[1]
DOCKER_RUNNER = REPO_ROOT / "LLM_PHDmix/docker/noetic/run_container.sh"
CONTAINER_ROOT = Path("/workspace/SPHD")
SYNTH_SEQ = REPO_ROOT / "data/SYNTH_MOT/SYNTH-regime-switch-900-v2"
SYNTH_SENSOR = REPO_ROOT / "LLM_PHDmix/ros_ws/src/phd_sensor/config/range_bearing_sensor_synth_car.yaml"
LAUNCH_FILE = CONTAINER_ROOT / "LLM_PHDmix/ros_ws/src/mot17_tools/launch/synthetic_regime_switch_eval.launch"

# Deterministic 6-fault stress suite injected at identical fixed frames across all S2 configs:
#   - f60, f450, f720: low_conf_inverted (conf=0.25 < kappa_min=0.30) -> tests confidence gate
#   - f210: high_conf_collapse_static (conf=1.0, active=[0], excluded=[2], prior=[1.0]) -> tests eps_rho & T_max
#   - f520: schema_invalid_mode (active=[9, 2]) + f560: malformed_json -> tests schema/parser validation
DETERMINISTIC_FAULT_SCHEDULE = (
    "f60:low_conf_inverted;"
    "f210:high_conf_collapse_static;"
    "f450:low_conf_inverted;"
    "f520:schema_invalid_mode;"
    "f560:malformed_json;"
    "f720:low_conf_inverted"
)


def h2c(p: Path) -> str:
    return str(CONTAINER_ROOT / p.resolve().relative_to(REPO_ROOT.resolve()))


@dataclass
class SynthCase:
    name: str
    sweep: str
    car_multimode: bool = True
    use_vlm: bool = True
    bootstrap_only: bool = False
    delta_h: float = 0.15
    cooldown: int = 60
    max_silence: int = 150
    kappa_min: float = 0.3
    suppressed_prob: float = 0.001
    guided_stay: float = 0.995
    excluded_stay: float = 0.10
    fault_schedule: str = ""
    latency_frames: int = 30
    note: str = ""


def parse_synth_ospa(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {"frames": 0}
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
        rows.append({c: float(v) for c, v in zip(cols, parts)})
    if not rows:
        return {"frames": 0}

    def phase_stats(sub: List[Dict[str, float]]) -> Dict[str, float]:
        if not sub:
            return {"ospa": 0.0, "loc": 0.0, "card": 0.0, "est_n": 0.0}
        os_v, loc_v, card_v, en_v = [], [], [], []
        c = sub[0].get("cutoff", 10.0)
        for r in sub:
            n = max(r["est_n"], r["gt_n"])
            card = c * abs(r["est_n"] - r["gt_n"]) / n if n > 0 else 0.0
            os_v.append(r["ospa_all"])
            card_v.append(card)
            loc_v.append(r["ospa_all"] - card)
            en_v.append(r["est_n"])
        m = len(sub)
        return {
            "ospa": sum(os_v) / m,
            "loc": sum(loc_v) / m,
            "card": sum(card_v) / m,
            "est_n": sum(en_v) / m,
        }

    p_all = phase_stats(rows)
    p_a = phase_stats([r for r in rows if 1 <= r["frame"] <= 300])
    p_b = phase_stats([r for r in rows if 301 <= r["frame"] <= 600])
    p_c = phase_stats([r for r in rows if 601 <= r["frame"] <= 900])
    p_b_trans = phase_stats([r for r in rows if 301 <= r["frame"] <= 420])
    p_b_steady = phase_stats([r for r in rows if 421 <= r["frame"] <= 600])
    return {
        "frames": len(rows),
        "all_ospa": p_all["ospa"],
        "all_loc": p_all["loc"],
        "all_card": p_all["card"],
        "all_est_n": p_all["est_n"],
        "phaseA_ospa": p_a["ospa"],
        "phaseB_ospa": p_b["ospa"],
        "phaseB_trans_ospa": p_b_trans["ospa"],
        "phaseB_steady_ospa": p_b_steady["ospa"],
        "phaseC_ospa": p_c["ospa"],
    }


def parse_trigger_and_adapter_logs(case_dir: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "vlm_queries": 0,
        "scheduled_faults": 0,
        "entropy_triggers": 0,
        "timeout_triggers": 0,
        "kappa_discards": 0,
        "schema_rejects": 0,
        "updates_applied": 0,
        "first_phaseB_update_frame": None,
    }
    resp_p = case_dir / "responder.csv"
    if resp_p.is_file():
        with resp_p.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                out["vlm_queries"] += 1
                if r.get("fault_kind", "none") != "none":
                    out["scheduled_faults"] += 1
    ent_p = case_dir / "entropy.csv"
    if ent_p.is_file():
        with ent_p.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("triggered") == "1":
                    sig = r.get("signal", "")
                    if sig == "entropy_rise":
                        out["entropy_triggers"] += 1
                    elif sig == "timeout":
                        out["timeout_triggers"] += 1
    adp_p = case_dir / "adapter.csv"
    if adp_p.is_file():
        with adp_p.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                msg = str(r.get("message", ""))
                ok = r.get("ok") == "1"
                if "below_confidence_threshold" in msg:
                    out["kappa_discards"] += 1
                elif "build_update_error" in msg or "schema_json_parse_error" in msg:
                    out["schema_rejects"] += 1
                elif ok:
                    out["updates_applied"] += 1
                    fr = int(r.get("frame", -1))
                    if fr > 300 and out["first_phaseB_update_frame"] is None:
                        out["first_phaseB_update_frame"] = fr
    return out


def build_cases() -> List[SynthCase]:
    cases: List[SynthCase] = [
        # --- Baselines ---
        SynthCase("base_fixed_cv", "S1_baselines", car_multimode=False, use_vlm=False, note="Fixed CV single-model"),
        SynthCase("base_uniform", "S1_baselines", car_multimode=True, use_vlm=False, note="Uniform Multi-Mode [0.5, 0.5]"),
        SynthCase("base_bootstrap_only", "S1_baselines", bootstrap_only=True, note="VLM Bootstrap-Only (frame 1 only)"),

        # --- S1: Wide-Plateau Single-Variable Scans (0% fault) ---
        # Slice 1: delta_H sweep (tau_cool=60, tau_max=300 to isolate entropy-rise trigger)
        SynthCase("s1_dH_0p08", "S1_deltaH", delta_h=0.08, cooldown=60, max_silence=300, note="delta_H=0.08"),
        SynthCase("s1_dH_0p15", "S1_deltaH", delta_h=0.15, cooldown=60, max_silence=300, note="delta_H=0.15 (ref)"),
        SynthCase("s1_dH_0p25", "S1_deltaH", delta_h=0.25, cooldown=60, max_silence=300, note="delta_H=0.25"),
        SynthCase("s1_dH_0p40", "S1_deltaH", delta_h=0.40, cooldown=60, max_silence=300, note="delta_H=0.40"),

        # Slice 2: tau_cool sweep (delta_H=0.15, tau_max=300)
        SynthCase("s1_cool_30", "S1_cooldown", delta_h=0.15, cooldown=30, max_silence=300, note="tau_cool=30"),
        SynthCase("s1_cool_60", "S1_cooldown", delta_h=0.15, cooldown=60, max_silence=300, note="tau_cool=60 (ref)"),
        SynthCase("s1_cool_120", "S1_cooldown", delta_h=0.15, cooldown=120, max_silence=300, note="tau_cool=120"),
        SynthCase("s1_cool_240", "S1_cooldown", delta_h=0.15, cooldown=240, max_silence=300, note="tau_cool=240"),

        # Slice 3: tau_max sweep (delta_H=0.15, tau_cool=60)
        SynthCase("s1_tmax_150", "S1_tmax", delta_h=0.15, cooldown=60, max_silence=150, note="tau_max=150 (Default)"),
        SynthCase("s1_tmax_300", "S1_tmax", delta_h=0.15, cooldown=60, max_silence=300, note="tau_max=300"),
        SynthCase("s1_tmax_600", "S1_tmax", delta_h=0.15, cooldown=60, max_silence=600, note="tau_max=600"),
        SynthCase("s1_tmax_900", "S1_tmax", delta_h=0.15, cooldown=60, max_silence=900, note="tau_max=900 (entropy-only)"),

        # --- S2: Deterministic Fixed-Frame Fault Injection (6 faults across 3 classes) ---
        SynthCase(
            "s2_clean_default",
            "S2_guardrails",
            delta_h=0.15,
            cooldown=60,
            max_silence=150,
            fault_schedule="",
            note="Clean (0% fault, Default)",
        ),
        SynthCase(
            "s2_fault_full_guardrails",
            "S2_guardrails",
            delta_h=0.15,
            cooldown=60,
            max_silence=150,
            kappa_min=0.3,
            suppressed_prob=0.001,
            guided_stay=0.995,
            excluded_stay=0.10,
            fault_schedule=DETERMINISTIC_FAULT_SCHEDULE,
            note="Fault + Full Guardrails (k=0.3, eps=1e-3, T=0.995)",
        ),
        SynthCase(
            "s2_fault_no_conf_gate",
            "S2_guardrails",
            delta_h=0.15,
            cooldown=60,
            max_silence=150,
            kappa_min=0.0,
            suppressed_prob=0.001,
            guided_stay=0.995,
            excluded_stay=0.10,
            fault_schedule=DETERMINISTIC_FAULT_SCHEDULE,
            note="Fault + No Conf. Gate (kappa_min=0.0)",
        ),
        SynthCase(
            "s2_fault_no_bounds",
            "S2_guardrails",
            delta_h=0.15,
            cooldown=60,
            max_silence=150,
            kappa_min=0.3,
            suppressed_prob=0.0,
            guided_stay=1.0,
            excluded_stay=0.0,
            fault_schedule=DETERMINISTIC_FAULT_SCHEDULE,
            note="Fault + No Bounds (eps_rho=0, T_max=1.0)",
        ),
        SynthCase(
            "s2_fault_all_disabled",
            "S2_guardrails",
            delta_h=0.15,
            cooldown=60,
            max_silence=150,
            kappa_min=0.0,
            suppressed_prob=0.0,
            guided_stay=1.0,
            excluded_stay=0.0,
            fault_schedule=DETERMINISTIC_FAULT_SCHEDULE,
            note="Fault + All Guardrails Disabled",
        ),
    ]
    return cases


def run_case(c: SynthCase, out_root: Path, port: int, resume: bool = True) -> Dict[str, Any]:
    case_dir = out_root / c.name
    case_dir.mkdir(parents=True, exist_ok=True)
    ospa_path = case_dir / "ospa.txt"
    summary_path = case_dir / "summary.json"
    if resume and summary_path.is_file() and ospa_path.is_file():
        prev = json.loads(summary_path.read_text(encoding="utf-8"))
        if prev.get("returncode") == 0 and int(prev.get("frames", 0)) >= 900:
            print(f"[SKIP] {c.name}: OSPA={prev.get('all_ospa'):.4f}", flush=True)
            return prev

    launch_args = [
        f"sphd_root:={CONTAINER_ROOT}",
        f"seq:={h2c(SYNTH_SEQ)}",
        f"sensor_config_file:={h2c(SYNTH_SENSOR)}",
        "frame_start:=1",
        "frame_end:=900",
        "publisher_rate:=15.0",
        "post_run_sleep_sec:=3.0",
        f"car_multimode_enabled:={str(c.car_multimode).lower()}",
        f"use_synthetic_vlm:={str(c.use_vlm).lower()}",
        f"bootstrap_only:={str(c.bootstrap_only).lower()}",
        f"latency_frames:={c.latency_frames}",
        "fault_rate:=0.0",
        f"fault_schedule:={c.fault_schedule}",
        f"entropy_rise_threshold:={c.delta_h}",
        f"entropy_cooldown_frames:={c.cooldown}",
        f"entropy_max_silence_frames:={c.max_silence}",
        f"vlm_confidence_threshold:={c.kappa_min}",
        f"suppressed_mode_prob:={c.suppressed_prob}",
        f"guided_stay_prob:={c.guided_stay}",
        f"excluded_stay_prob:={c.excluded_stay}",
        f"ospa_filename:={h2c(ospa_path)}",
        f"responder_log_csv:={h2c(case_dir / 'responder.csv')}",
        f"adapter_log_csv:={h2c(case_dir / 'adapter.csv')}",
        f"entropy_log_csv:={h2c(case_dir / 'entropy.csv')}",
    ]
    inner = " && ".join(
        [
            "source /opt/ros/noetic/setup.bash",
            "source /opt/sphd/devel/setup.bash",
            f"timeout 240s roslaunch -p {port} {LAUNCH_FILE} "
            + " ".join(shlex.quote(a) for a in launch_args),
        ]
    )
    cmd = ["bash", str(DOCKER_RUNNER), "bash", "-lc", inner]
    env = os.environ.copy()
    env["ROS_MASTER_URI"] = f"http://127.0.0.1:{port}"
    t0 = time.time()
    print(f"[START port={port}] {c.name}", flush=True)
    with (case_dir / "run.log").open("w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
    elapsed = time.time() - t0
    stats = parse_synth_ospa(ospa_path)
    audit = parse_trigger_and_adapter_logs(case_dir)
    row = {
        "name": c.name,
        "sweep": c.sweep,
        "delta_h": c.delta_h,
        "cooldown": c.cooldown,
        "max_silence": c.max_silence,
        "fault_schedule": c.fault_schedule,
        "kappa_min": c.kappa_min,
        "suppressed_prob": c.suppressed_prob,
        "guided_stay": c.guided_stay,
        "excluded_stay": c.excluded_stay,
        "returncode": proc.returncode,
        "elapsed_sec": round(elapsed, 1),
        "note": c.note,
        **stats,
        **audit,
    }
    summary_path.write_text(json.dumps(row, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[DONE  port={port}] {c.name} rc={proc.returncode} OSPA={row.get('all_ospa', -1):.3f} "
        f"(A={row.get('phaseA_ospa', -1):.3f} B={row.get('phaseB_ospa', -1):.3f} C={row.get('phaseC_ospa', -1):.3f}) "
        f"q={row['vlm_queries']} k_disc={row['kappa_discards']} sch_rej={row['schema_rejects']} [{elapsed:.1f}s]",
        flush=True,
    )
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "runs/taes_revision/w3b_synthetic_v2"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--base-port", type=int, default=11470)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    if not (SYNTH_SEQ / "gt/gt.txt").is_file():
        subprocess.run([sys.executable, str(REPO_ROOT / "tools/generate_synthetic_regime_switch_seq.py")], check=True)

    cases = build_cases()
    port_q: queue.Queue[int] = queue.Queue()
    for i in range(max(1, args.workers)):
        port_q.put(args.base_port + i)

    def worker(c: SynthCase) -> Dict[str, Any]:
        port = port_q.get()
        try:
            return run_case(c, out_root, port, resume=not args.no_resume)
        finally:
            port_q.put(port)

    by_name: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(worker, c) for c in cases]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            by_name[r["name"]] = r

    rows = [by_name[c.name] for c in cases]
    with (out_root / "results.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out_root / "results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = [
        "| Config | OSPA (Loc/Card) | Phase A | Phase B | Phase C | Queries (Hz) | κ_min discards | Schema rejects |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        qhz = r["vlm_queries"] / 30.0
        md.append(
            f"| {r['note']} (`{r['name']}`) | **{r['all_ospa']:.3f}** ({r['all_loc']:.3f}/{r['all_card']:.3f}) | "
            f"{r['phaseA_ospa']:.3f} | {r['phaseB_ospa']:.3f} | {r['phaseC_ospa']:.3f} | "
            f"{r['vlm_queries']} ({qhz:.2f}) | {r['kappa_discards']} | {r['schema_rejects']} |"
        )
    (out_root / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
