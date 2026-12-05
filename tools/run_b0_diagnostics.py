#!/usr/bin/env python3
"""Task 1.5B: b_0 physical mechanism diagnostics on real SDD nexus (seed=0, 1050 frames)."""

from __future__ import annotations

import concurrent.futures
import csv
import json
import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List


REPO_ROOT = Path(__file__).resolve().parents[1]
DOCKER_RUNNER = REPO_ROOT / "LLM_PHDmix/docker/noetic/run_container.sh"
CONTAINER_ROOT = Path("/workspace/SPHD")
OUT_ROOT = REPO_ROOT / "runs/taes_revision/b0_diagnostics"
NEXUS_SEQ = REPO_ROOT / "data/SDD_MOT/train/SDD-35s-nexus-ann11-video3-ped-biker-car-f4050"
NEXUS_P2_VLM_SRC = REPO_ROOT / "runs/formal/20260603_revision_experiments/exp6_vlm_live_source"

PHD_FILTER_CFG = REPO_ROOT / "LLM_PHDmix/ros_ws/src/phd_filter/config"
PHD_SENSOR_CFG = REPO_ROOT / "LLM_PHDmix/ros_ws/src/phd_sensor/config"


def h2c(p: Path) -> str:
    return str(CONTAINER_ROOT / p.resolve().relative_to(REPO_ROOT.resolve()))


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

    def summarize(ospa_key: str, est_key: str, gt_key: str) -> Dict[str, float]:
        n = len(rows)
        os_v = [r[ospa_key] for r in rows]
        cd_v = [
            cutoff * abs(r[est_key] - r[gt_key]) / max(r[est_key], r[gt_key])
            if max(r[est_key], r[gt_key]) > 0
            else 0.0
            for r in rows
        ]
        lc_v = [o - cd for o, cd in zip(os_v, cd_v)]
        return {
            "ospa": sum(os_v) / n,
            "loc": sum(lc_v) / n,
            "card": sum(cd_v) / n,
            "est_n": sum(r[est_key] for r in rows) / n,
            "gt_n": sum(r[gt_key] for r in rows) / n,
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


def make_cfgs(
    case_dir: Path,
    birth_rate: float,
    static_birth_rate: float = 0.0,
    static_survival_prob: float | None = None,
) -> Dict[str, Path]:
    cfg_dir = case_dir / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    sensor_dst = cfg_dir / "sensor.yaml"
    shutil.copy2(PHD_SENSOR_CFG / "range_bearing_sensor_sdd_person_biker_car.yaml", sensor_dst)
    static_ov: Dict[str, float] = {"birth_rate": static_birth_rate}
    if static_survival_prob is not None:
        static_ov["survival_prob"] = static_survival_prob
    return {
        "sensor": sensor_dst,
        "person_grw": write_yaml_with_overrides(
            PHD_FILTER_CFG / "grw_motion_model_mot17_person_loose.yaml",
            cfg_dir / "person_grw.yaml",
            {"birth_rate": birth_rate},
        ),
        "person_cv": write_yaml_with_overrides(
            PHD_FILTER_CFG / "const_vel_motion_model_mot17.yaml",
            cfg_dir / "person_cv.yaml",
            {"birth_rate": birth_rate},
        ),
        "biker_cv": write_yaml_with_overrides(
            PHD_FILTER_CFG / "const_vel_motion_model_mot17_biker_medium.yaml",
            cfg_dir / "biker_cv.yaml",
            {"birth_rate": birth_rate},
        ),
        "biker_grw": write_yaml_with_overrides(
            PHD_FILTER_CFG / "grw_motion_model_mot17.yaml",
            cfg_dir / "biker_grw.yaml",
            {"birth_rate": birth_rate},
        ),
        "car_cv": write_yaml_with_overrides(
            PHD_FILTER_CFG / "const_vel_motion_model_mot17_car_tight.yaml",
            cfg_dir / "car_cv.yaml",
            {"birth_rate": birth_rate},
        ),
        "car_static": write_yaml_with_overrides(
            PHD_FILTER_CFG / "static_motion_model.yaml",
            cfg_dir / "car_static.yaml",
            static_ov,
        ),
    }


def make_clamped_surv_vlm_src(case_dir: Path, car_static_surv: float = 0.99) -> Path:
    dst_dir = case_dir / "vlm_src_clamped_surv"
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("vlm_person.csv", "vlm_biker.csv"):
        shutil.copy2(NEXUS_P2_VLM_SRC / fname, dst_dir / fname)
    # Copy vlm_car.csv with static.survival_prob replaced by car_static_surv
    src_car = NEXUS_P2_VLM_SRC / "vlm_car.csv"
    dst_car = dst_dir / "vlm_car.csv"
    with src_car.open("r", encoding="utf-8", newline="") as fin, dst_car.open(
        "w", encoding="utf-8", newline=""
    ) as fout:
        reader = csv.DictReader(fin)
        writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            raw = row["raw_content"].replace("\\n", "\n")
            desc = json.loads(raw)
            desc["mode_params"]["static"]["survival_prob"] = car_static_surv
            row["raw_content"] = json.dumps(desc)
            writer.writerow(row)
    return dst_dir


def run_case(case: Dict[str, Any], port: int) -> Dict[str, Any]:
    name = case["name"]
    case_dir = OUT_ROOT / name
    case_dir.mkdir(parents=True, exist_ok=True)
    ospa_path = case_dir / "ospa.txt"
    log_path = case_dir / "run.log"

    cfg = make_cfgs(
        case_dir,
        birth_rate=case["birth_rate"],
        static_birth_rate=case.get("static_birth_rate", 0.0),
        static_survival_prob=case.get("static_survival_prob"),
    )

    map_yaml = NEXUS_SEQ / "auto_map/empty_200x302.yaml"
    map_w = "40.0"
    map_h = "60.33519553072626"
    dt = "0.03333333333333333"

    common = [
        f"sphd_root:={CONTAINER_ROOT}",
        f"seq:={h2c(NEXUS_SEQ)}",
        "frame_start:=1",
        "frame_end:=1050",
        f"map_width:={map_w}",
        f"map_height:={map_h}",
        f"map_yaml:={h2c(map_yaml)}",
        f"dt:={dt}",
        "publisher_rate:=10.0",
        "post_run_sleep_sec:=5.0",
        "loop:=false",
        "publish_image:=false",
        "rng_seed:=0",
        f"ospa_filename:={h2c(ospa_path)}",
        f"sensor_config_file:={h2c(cfg['sensor'])}",
        f"person_motion_config_file:={h2c(cfg['person_grw'])}",
        f"biker_motion_config_file:={h2c(cfg['biker_cv'])}",
        f"car_motion_config_file:={h2c(cfg['car_cv'])}",
    ]

    if case["kind"] == "fixed":
        launch = "sdd_multiclass_ped_biker_car.launch"
        args = common + [
            "person_default_model_id:=1",
            "biker_default_model_id:=2",
            "car_default_model_id:=2",
            "vlm_enabled:=false",
            f"num_particles_birth:={case['num_particles_birth']}",
            "num_particles_birth_per_measurement:=10",
            "frac_birth_measurement:=0.3",
        ]
    else:
        launch = "sdd_nexus_multiclass_all_paramgen_exp6family_replay_init.launch"
        vlm_src = (
            make_clamped_surv_vlm_src(case_dir, case["clamped_static_surv"])
            if case.get("clamped_static_surv") is not None
            else NEXUS_P2_VLM_SRC
        )
        args = [
            f"sphd_root:={CONTAINER_ROOT}",
            f"replay_source_dir:={h2c(vlm_src)}",
            "replay_mode:=init_only",
            f"seq:={h2c(NEXUS_SEQ)}",
            "frame_start:=1",
            "frame_end:=1050",
            f"map_width:={map_w}",
            f"map_height:={map_h}",
            f"map_yaml:={h2c(map_yaml)}",
            "publisher_rate:=10.0",
            "post_run_sleep_sec:=5.0",
            "rng_seed:=0",
            f"ospa_filename:={h2c(ospa_path)}",
            f"sensor_config_file:={h2c(cfg['sensor'])}",
            f"person_motion_config_file:={h2c(cfg['person_grw'])}",
            f"biker_motion_config_file:={h2c(cfg['biker_cv'])}",
            f"car_motion_config_file:={h2c(cfg['car_cv'])}",
            f"person_cv_motion_config_file:={h2c(cfg['person_cv'])}",
            f"biker_grw_motion_config_file:={h2c(cfg['biker_grw'])}",
            f"static_motion_config_file:={h2c(cfg['car_static'])}",
            "use_posterior_adaptation:=false",
            "wait_for_vlm_init:=true",
            f"apply_mode_params:={str(case['apply_mode_params']).lower()}",
            "preserve_birth_rate:=true",
            "diag_strength_default:=0.90",
            "diag_strength_min:=0.70",
            "vlm_confidence_threshold:=0.0",
            f"person_vlm_apply_log_csv:={h2c(case_dir / 'vlm_apply_person.csv')}",
            f"biker_vlm_apply_log_csv:={h2c(case_dir / 'vlm_apply_biker.csv')}",
            f"car_vlm_apply_log_csv:={h2c(case_dir / 'vlm_apply_car.csv')}",
            f"person_adaptation_log_csv:={h2c(case_dir / 'posterior_person.csv')}",
            f"biker_adaptation_log_csv:={h2c(case_dir / 'posterior_biker.csv')}",
            f"car_adaptation_log_csv:={h2c(case_dir / 'posterior_car.csv')}",
        ]

    inner = " && ".join(
        [
            "source /opt/ros/noetic/setup.bash",
            "source /opt/sphd/devel/setup.bash",
            f"timeout 300s roslaunch -p {port} {CONTAINER_ROOT}/LLM_PHDmix/ros_ws/src/mot17_tools/launch/{launch} "
            + " ".join(shlex.quote(a) for a in args),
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
    car_apply_csv = case_dir / "vlm_apply_car.csv"
    car_apply_summary = ""
    if car_apply_csv.is_file():
        lines = car_apply_csv.read_text(encoding="utf-8").splitlines()
        if len(lines) >= 2:
            car_apply_summary = lines[1]

    res = {
        "name": name,
        "desc": case["desc"],
        "returncode": proc.returncode,
        "elapsed_sec": round(elapsed, 1),
        "car_apply_row": car_apply_summary,
        **metrics,
    }
    (case_dir / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"[DONE] {name:38s} rc={proc.returncode} frames={metrics.get('frames',0)} "
        f"all={metrics.get('all_ospa',0):.4f} ({metrics.get('all_loc',0):.4f}/{metrics.get('all_card',0):.4f}) "
        f"car={metrics.get('car_ospa',0):.4f} ({elapsed:.1f}s)",
        flush=True,
    )
    return res


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    cases = [
        {
            "name": "fixed_nb0_meas03",
            "desc": "Fixed Single-Model, global spontaneous birth off (num_particles_birth=0), meas-driven birth on (b=0.01, frac=0.3)",
            "kind": "fixed",
            "birth_rate": 0.01,
            "num_particles_birth": 0,
        },
        {
            "name": "fixed_br0_all",
            "desc": "Fixed Single-Model, birth_rate=0.0 in YAML (kills both global & meas-driven birth in C++)",
            "kind": "fixed",
            "birth_rate": 0.0,
            "num_particles_birth": 50,
        },
        {
            "name": "fullparam_b001_car_static_surv099",
            "desc": "Full-Param (b_0=0.01) with car_static survival_prob fixed at 0.99 (instead of 0.996/1.0), all other cov/surv edits kept",
            "kind": "fullparam",
            "birth_rate": 0.01,
            "static_birth_rate": 0.01,
            "static_survival_prob": 0.99,
            "clamped_static_surv": 0.99,
            "apply_mode_params": True,
        },
        {
            "name": "fullparam_b001_no_mode_params",
            "desc": "Full-Param (b_0=0.01) with apply_mode_params=false (no cov/surv overrides at all, only b_0=0.01 + priors/T)",
            "kind": "fullparam",
            "birth_rate": 0.01,
            "static_birth_rate": 0.01,
            "apply_mode_params": False,
        },
    ]

    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_case, c, 12111 + i) for i, c in enumerate(cases)]
        for f in futs:
            results.append(f.result())

    (OUT_ROOT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== Task 1.5B Summary ===")
    for r in results:
        print(
            f"{r['name']:36s} | All={r.get('all_ospa',0):.3f} ({r.get('all_loc',0):.3f}/{r.get('all_card',0):.3f}) "
            f"| Car={r.get('car_ospa',0):.3f} (est={r.get('car_est_n',0):.2f}/gt={r.get('car_gt_n',0):.2f}) "
            f"| Ped={r.get('person_ospa',0):.3f} | Bik={r.get('biker_ospa',0):.3f}"
        )


if __name__ == "__main__":
    main()
