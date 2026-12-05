#!/usr/bin/env python3
"""Parallel Docker runner & OSPA-decomposition analyzer for TAES Major Revision suites.

Runs isolated ROS Noetic containers on distinct ROS_MASTER_URI ports so multiple
1050-frame evaluations can execute cleanly in parallel with zero parameter leakage.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import os
import shlex
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
LLM_ROOT = REPO_ROOT / "LLM_PHDmix"
DOCKER_RUNNER = LLM_ROOT / "docker" / "noetic" / "run_container.sh"
CONTAINER_ROOT = Path("/workspace/SPHD")

NEXUS_SEQ = REPO_ROOT / "data/SDD_MOT/train/SDD-35s-nexus-ann11-video3-ped-biker-car-f4050"
DC_SEQ = REPO_ROOT / "data/SDD_MOT/train/SDD-35s-deathCircle-video1-ped-biker-car-f12450"

NEXUS_EXP06_VLM_SRC = REPO_ROOT / "experiments/vlm_logs_sample/nexus_default_qwen38_flash"
_NEXUS_P2_FORMAL = (
    REPO_ROOT / "runs/formal/20260603_revision_experiments/exp6_vlm_live_source"
)
NEXUS_P2_VLM_SRC = (
    NEXUS_EXP06_VLM_SRC
    if NEXUS_EXP06_VLM_SRC.is_dir()
    else _NEXUS_P2_FORMAL
)
_DC_P3_FORMAL = (
    REPO_ROOT
    / "runs/formal/20260604_p3_scene_conditioned_multiseq/deathCircle_video1_f12450/vlm_live_source_v2"
)
_DC_PUBLIC = REPO_ROOT / "experiments/vlm_logs_sample/deathcircle_default_qwen38_flash"
DC_P3_VLM_SRC = _DC_PUBLIC if _DC_PUBLIC.is_dir() else _DC_P3_FORMAL

SENSOR_CFG = REPO_ROOT / "LLM_PHDmix/ros_ws/src/phd_sensor/config/range_bearing_sensor_sdd_person_biker_car.yaml"
PERSON_GRW_CFG = REPO_ROOT / "LLM_PHDmix/ros_ws/src/phd_filter/config/grw_motion_model_mot17_person_loose.yaml"
PERSON_CV_CFG = REPO_ROOT / "LLM_PHDmix/ros_ws/src/phd_filter/config/const_vel_motion_model_mot17.yaml"
BIKER_CV_CFG = REPO_ROOT / "LLM_PHDmix/ros_ws/src/phd_filter/config/const_vel_motion_model_mot17_biker_medium.yaml"
BIKER_GRW_CFG = REPO_ROOT / "LLM_PHDmix/ros_ws/src/phd_filter/config/grw_motion_model_mot17.yaml"
CAR_CV_CFG = REPO_ROOT / "LLM_PHDmix/ros_ws/src/phd_filter/config/const_vel_motion_model_mot17_car_tight.yaml"
CAR_STATIC_CFG = REPO_ROOT / "LLM_PHDmix/ros_ws/src/phd_filter/config/static_motion_model.yaml"

MOTION_COV_KEYS = [
    "cov_xx",
    "cov_xy",
    "cov_yy",
    "cov_vxvx",
    "cov_vxvy",
    "cov_vyvy",
    "birth_cov_xx",
    "birth_cov_xy",
    "birth_cov_yy",
    "birth_cov_vxvx",
    "birth_cov_vxvy",
    "birth_cov_vyvy",
]


def host_to_container(path: Path) -> str:
    resolved = path.resolve()
    rel = resolved.relative_to(REPO_ROOT.resolve())
    return str(CONTAINER_ROOT / rel)


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"expected mapping yaml: {path}")
    return data


def dump_yaml(path: Path, data: Dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def resolve_seq_ctx(seq_path: Path) -> Dict[str, Any]:
    seq = seq_path.resolve()
    metric_path = seq / "auto_map" / "map_metric_auto.yaml"
    metric = load_yaml(metric_path)
    seqinfo: Dict[str, str] = {}
    for raw in (seq / "seqinfo.ini").read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("[") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        seqinfo[k.strip()] = v.strip()
    fps = float(seqinfo.get("frameRate", "30") or 30.0)
    map_yaml = Path(str(metric.get("map_yaml", "")))
    if not map_yaml.is_absolute():
        map_yaml = (metric_path.parent / map_yaml).resolve()
    elif not map_yaml.is_file():
        cand = (metric_path.parent / map_yaml.name).resolve()
        if cand.is_file():
            map_yaml = cand
    return {
        "seq": seq,
        "map_width": float(metric.get("map_width", metric.get("width", 40.0))),
        "map_height": float(metric.get("map_height", metric.get("height", 30.0))),
        "map_yaml": map_yaml,
        "dt": 1.0 / fps if fps > 0 else 0.0333333333,
    }


def _scale_deg_or_float(val: Any, scale: float) -> Any:
    if isinstance(val, (int, float)):
        return float(val) * scale
    s = str(val).strip()
    if s.startswith("deg(") and s.endswith(")"):
        inner = float(s[4:-1])
        return f"deg({inner * scale:.6f})"
    return float(s) * scale


def materialize_configs(
    case_dir: Path,
    birth_rate: float = 0.02,
    static_birth_rate: float = 0.0,
    motion_cov_scale: float = 1.0,
    survival_prob: Optional[float] = None,
    sensor_kappa: Optional[float] = None,
    sensor_noise_scale: float = 1.0,
) -> Dict[str, Path]:
    cfg_dir = case_dir / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    sensor = load_yaml(SENSOR_CFG)
    if sensor_kappa is not None:
        sensor["kappa"] = float(sensor_kappa)
    if abs(sensor_noise_scale - 1.0) > 1e-9:
        sensor["std_dev_rr"] = _scale_deg_or_float(sensor["std_dev_rr"], sensor_noise_scale)
        sensor["std_dev_bb"] = _scale_deg_or_float(sensor["std_dev_bb"], sensor_noise_scale)

    def prep_motion(src: Path, is_static: bool = False) -> Dict[str, Any]:
        d = load_yaml(src)
        if is_static:
            d["birth_rate"] = float(static_birth_rate)
            d.setdefault("survival_prob", 1.0)
            return d
        d["birth_rate"] = float(birth_rate)
        if survival_prob is not None and "survival_prob" in d:
            d["survival_prob"] = float(survival_prob)
        if abs(motion_cov_scale - 1.0) > 1e-9:
            for k in MOTION_COV_KEYS:
                if k in d and isinstance(d[k], (int, float)):
                    d[k] = float(d[k]) * motion_cov_scale
        return d

    files = {
        "sensor": (cfg_dir / "sensor.yaml", sensor),
        "person_grw": (cfg_dir / "person_grw.yaml", prep_motion(PERSON_GRW_CFG)),
        "person_cv": (cfg_dir / "person_cv.yaml", prep_motion(PERSON_CV_CFG)),
        "biker_cv": (cfg_dir / "biker_cv.yaml", prep_motion(BIKER_CV_CFG)),
        "biker_grw": (cfg_dir / "biker_grw.yaml", prep_motion(BIKER_GRW_CFG)),
        "car_cv": (cfg_dir / "car_cv.yaml", prep_motion(CAR_CV_CFG)),
        "car_static": (cfg_dir / "car_static.yaml", prep_motion(CAR_STATIC_CFG, is_static=True)),
    }
    out: Dict[str, Path] = {}
    for k, (path, data) in files.items():
        dump_yaml(path, data)
        out[k] = path
    return out


def parse_ospa_full(path: Path) -> Dict[str, Any]:
    """Compute exact Schuhmacher (2008) OSPA = Loc + Card overall and per-class."""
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

    def decomp(ospa_vals: List[float], est_ns: List[float], gt_ns: List[float], e_ds: List[float], e_cs: List[float], cutoff: float) -> Dict[str, float]:
        locs: List[float] = []
        cards: List[float] = []
        max_add_err = 0.0
        for o, en, gn, ed, ec in zip(ospa_vals, est_ns, gt_ns, e_ds, e_cs):
            n = max(en, gn)
            if n <= 0:
                loc = 0.0
                card = 0.0
            else:
                card = cutoff * abs(en - gn) / n
                loc = o - card
                # Cross-check with raw e_d + e_c
                recon = (ed + ec) / n
                max_add_err = max(max_add_err, abs(recon - o))
            locs.append(loc)
            cards.append(card)
        m = len(ospa_vals)
        return {
            "ospa": sum(ospa_vals) / m,
            "loc": sum(locs) / m,
            "card": sum(cards) / m,
            "est_n": sum(est_ns) / m,
            "gt_n": sum(gt_ns) / m,
            "card_bias": (sum(est_ns) - sum(gt_ns)) / m,
            "max_add_err": max_add_err,
        }

    cutoff = rows[0].get("cutoff", 10.0)
    res: Dict[str, Any] = {"frames": len(rows)}
    overall = decomp(
        [r["ospa_all"] for r in rows],
        [r["est_n"] for r in rows],
        [r["gt_n"] for r in rows],
        [r["ospa_d"] for r in rows],
        [r["ospa_c"] for r in rows],
        cutoff,
    )
    for k, v in overall.items():
        res[f"all_{k}"] = v

    for cls in ("person", "biker", "car"):
        if f"ospa_{cls}" not in rows[0]:
            continue
        has_decomp = f"est_n_{cls}" in rows[0]
        all_o = [r[f"ospa_{cls}"] for r in rows]
        res[f"{cls}_ospa"] = sum(all_o) / len(all_o)
        if has_decomp:
            cls_stats = decomp(
                all_o,
                [r[f"est_n_{cls}"] for r in rows],
                [r[f"gt_n_{cls}"] for r in rows],
                [r[f"ospa_d_{cls}"] for r in rows],
                [r[f"ospa_c_{cls}"] for r in rows],
                cutoff,
            )
            for k, v in cls_stats.items():
                res[f"{cls}_{k}"] = v
            # Also compute over GT-present frames for class cls
            gt_rows = [r for r in rows if r[f"gt_n_{cls}"] > 0]
            if gt_rows:
                gt_stats = decomp(
                    [r[f"ospa_{cls}"] for r in gt_rows],
                    [r[f"est_n_{cls}"] for r in gt_rows],
                    [r[f"gt_n_{cls}"] for r in gt_rows],
                    [r[f"ospa_d_{cls}"] for r in gt_rows],
                    [r[f"ospa_c_{cls}"] for r in gt_rows],
                    cutoff,
                )
                res[f"{cls}_gt_frames"] = len(gt_rows)
                res[f"{cls}_gt_ospa"] = gt_stats["ospa"]
                res[f"{cls}_gt_loc"] = gt_stats["loc"]
                res[f"{cls}_gt_card"] = gt_stats["card"]
    return res


@dataclass
class RunSpec:
    name: str
    group: str
    scene: str  # "nexus" or "deathcircle"
    kind: str  # "fixed", "uniform", "sams_replay", "fullparam_replay", "nonvlm_postadapt", "handtuned"
    birth_rate: float = 0.02
    static_birth_rate: float = 0.0
    motion_cov_scale: float = 1.0
    survival_prob: Optional[float] = None
    sensor_kappa: Optional[float] = None
    sensor_noise_scale: float = 1.0
    rng_seed: int = 0
    replay_source: Optional[Path] = None
    replay_mode: str = "scheduled"
    apply_mode_params: bool = False
    preserve_birth_rate: bool = True
    diag_strength_default: float = 0.90
    diag_strength_min: float = 0.70
    uncapped_priors: bool = False
    use_scene_prior_bounds: bool = False
    update_mode_params: bool = False
    frame_end: int = 1050
    publisher_rate: float = 10.0
    post_run_sleep_sec: float = 5.0
    timeout_sec: int = 360
    record_timing: bool = False
    extra_note: str = ""


def build_launch_and_args(spec: RunSpec, case_dir: Path, cfg: Dict[str, Path]) -> Tuple[str, List[str]]:
    seq_ctx = resolve_seq_ctx(NEXUS_SEQ if spec.scene == "nexus" else DC_SEQ)
    ospa_path = case_dir / "ospa.txt"
    timing_path = case_dir / "timing.csv"

    common = [
        f"sphd_root:={CONTAINER_ROOT}",
        f"seq:={host_to_container(seq_ctx['seq'])}",
        "frame_start:=1",
        f"frame_end:={spec.frame_end}",
        f"map_width:={seq_ctx['map_width']}",
        f"map_height:={seq_ctx['map_height']}",
        f"map_yaml:={host_to_container(seq_ctx['map_yaml'])}",
        f"dt:={seq_ctx['dt']}",
        f"publisher_rate:={spec.publisher_rate}",
        f"post_run_sleep_sec:={spec.post_run_sleep_sec}",
        "loop:=false",
        "publish_image:=false",
        f"rng_seed:={spec.rng_seed}",
        f"ospa_filename:={host_to_container(ospa_path)}",
        f"sensor_config_file:={host_to_container(cfg['sensor'])}",
        f"person_motion_config_file:={host_to_container(cfg['person_grw'])}",
        f"biker_motion_config_file:={host_to_container(cfg['biker_cv'])}",
        f"car_motion_config_file:={host_to_container(cfg['car_cv'])}",
    ]
    if spec.record_timing:
        common.append(f"timing_filename:={host_to_container(timing_path)}")

    mm_cfgs = [
        f"person_cv_motion_config_file:={host_to_container(cfg['person_cv'])}",
        f"biker_grw_motion_config_file:={host_to_container(cfg['biker_grw'])}",
        f"static_motion_config_file:={host_to_container(cfg['car_static'])}",
    ]

    if spec.kind == "fixed":
        return "sdd_multiclass_ped_biker_car.launch", common + [
            "person_default_model_id:=1",
            "biker_default_model_id:=2",
            "car_default_model_id:=2",
            "vlm_enabled:=false",
        ]

    if spec.kind == "uniform":
        return "sdd_nexus_multiclass_all_fixed_uniform_prior.launch", common + mm_cfgs + [
            "person_default_model_id:=1",
            "biker_default_model_id:=2",
            "car_default_model_id:=2",
            "person_mode_priors:=[0.5,0.5]",
            "biker_mode_priors:=[0.5,0.5]",
            "car_mode_priors:=[0.5,0.5]",
            "person_transition_matrix:=[0.97,0.03,0.03,0.97]",
            "biker_transition_matrix:=[0.97,0.03,0.03,0.97]",
            "car_transition_matrix:=[0.97,0.03,0.03,0.97]",
        ]

    if spec.kind == "handtuned":
        return "sdd_nexus_multiclass_all_fixed_uniform_prior.launch", common + mm_cfgs + [
            "person_default_model_id:=1",
            "biker_default_model_id:=2",
            "car_default_model_id:=2",
            "person_mode_priors:=[0.6,0.4]",
            "biker_mode_priors:=[0.3,0.7]",
            "car_mode_priors:=[0.9,0.1]",
            "person_transition_matrix:=[0.97,0.03,0.03,0.97]",
            "biker_transition_matrix:=[0.97,0.03,0.03,0.97]",
            "car_transition_matrix:=[0.97,0.03,0.03,0.97]",
        ]

    if spec.kind == "sams_replay":
        assert spec.replay_source is not None
        return "sdd_nexus_multiclass_all_vlm.launch", common + mm_cfgs + [
            "person_default_model_id:=1",
            "biker_default_model_id:=2",
            "car_default_model_id:=2",
            "use_replay:=true",
            f"replay_source_dir:={host_to_container(spec.replay_source)}",
            f"replay_mode:={spec.replay_mode}",
            "replay_min_subscribers:=3",
            "vlm_gate_enabled:=true",
            "vlm_gate_topic:=/vlm/decision_applied",
            "vlm_applied_topic:=/vlm/decision_applied",
            f"person_vlm_mode_log_csv:={host_to_container(case_dir / 'vlm_mode_person.csv')}",
            f"biker_vlm_mode_log_csv:={host_to_container(case_dir / 'vlm_mode_biker.csv')}",
            f"car_vlm_mode_log_csv:={host_to_container(case_dir / 'vlm_mode_car.csv')}",
        ]

    if spec.kind == "fullparam_replay":
        assert spec.replay_source is not None
        args = [
            f"sphd_root:={CONTAINER_ROOT}",
            f"replay_source_dir:={host_to_container(spec.replay_source)}",
            f"replay_mode:={spec.replay_mode}",
            f"seq:={host_to_container(seq_ctx['seq'])}",
            "frame_start:=1",
            f"frame_end:={spec.frame_end}",
            f"map_width:={seq_ctx['map_width']}",
            f"map_height:={seq_ctx['map_height']}",
            f"map_yaml:={host_to_container(seq_ctx['map_yaml'])}",
            f"publisher_rate:={spec.publisher_rate}",
            f"post_run_sleep_sec:={spec.post_run_sleep_sec}",
            f"rng_seed:={spec.rng_seed}",
            f"ospa_filename:={host_to_container(ospa_path)}",
            f"sensor_config_file:={host_to_container(cfg['sensor'])}",
            f"person_motion_config_file:={host_to_container(cfg['person_grw'])}",
            f"biker_motion_config_file:={host_to_container(cfg['biker_cv'])}",
            f"car_motion_config_file:={host_to_container(cfg['car_cv'])}",
        ] + mm_cfgs + [
            "use_posterior_adaptation:=false",
            "wait_for_vlm_init:=true",
            f"apply_mode_params:={str(spec.apply_mode_params).lower()}",
            f"preserve_birth_rate:={str(spec.preserve_birth_rate).lower()}",
            f"diag_strength_default:={spec.diag_strength_default}",
            f"diag_strength_min:={spec.diag_strength_min}",
            "vlm_confidence_threshold:=0.0",
            f"person_vlm_apply_log_csv:={host_to_container(case_dir / 'vlm_apply_person.csv')}",
            f"biker_vlm_apply_log_csv:={host_to_container(case_dir / 'vlm_apply_biker.csv')}",
            f"car_vlm_apply_log_csv:={host_to_container(case_dir / 'vlm_apply_car.csv')}",
            f"person_adaptation_log_csv:={host_to_container(case_dir / 'posterior_person.csv')}",
            f"biker_adaptation_log_csv:={host_to_container(case_dir / 'posterior_biker.csv')}",
            f"car_adaptation_log_csv:={host_to_container(case_dir / 'posterior_car.csv')}",
        ]
        if spec.record_timing:
            args.append(f"timing_filename:={host_to_container(timing_path)}")
        if spec.uncapped_priors:
            args += [
                "person_mode_min_priors:=[0.0,0.0]",
                "person_mode_max_priors:=[1.0,1.0]",
                "biker_mode_min_priors:=[0.0,0.0]",
                "biker_mode_max_priors:=[1.0,1.0]",
                "car_static_prior_cap:=1.0",
                "car_mode_min_priors:=[0.0,0.0]",
                "car_mode_max_priors:=[1.0,1.0]",
            ]
        return "sdd_nexus_multiclass_all_paramgen_exp6family_replay_init.launch", args

    if spec.kind == "nonvlm_postadapt":
        return "sdd_nexus_multiclass_all_paramgen_exp6family.launch", common + mm_cfgs + [
            "person_default_model_id:=1",
            "biker_default_model_id:=2",
            "car_default_model_id:=2",
            "use_vlm_param_init:=false",
            "wait_for_vlm_init:=false",
            "use_posterior_adaptation:=true",
            "adaptation_learning_mode:=rule",
            "adaptation_use_telemetry:=true",
            "adaptation_enable_reset:=false",
            f"adaptation_use_scene_prior_bounds:={str(spec.use_scene_prior_bounds).lower()}",
            f"adaptation_update_mode_params:={str(spec.update_mode_params).lower()}",
            "person_mode_priors:=[0.5,0.5]",
            "biker_mode_priors:=[0.5,0.5]",
            "car_mode_priors:=[0.5,0.5]",
            "person_transition_matrix:=[0.97,0.03,0.03,0.97]",
            "biker_transition_matrix:=[0.97,0.03,0.03,0.97]",
            "car_transition_matrix:=[0.97,0.03,0.03,0.97]",
            f"person_adaptation_log_csv:={host_to_container(case_dir / 'posterior_person.csv')}",
            f"biker_adaptation_log_csv:={host_to_container(case_dir / 'posterior_biker.csv')}",
            f"car_adaptation_log_csv:={host_to_container(case_dir / 'posterior_car.csv')}",
        ]

    raise ValueError(f"unknown spec kind: {spec.kind}")


def run_one(spec: RunSpec, out_root: Path, port: int, resume: bool = True) -> Dict[str, Any]:
    case_dir = out_root / spec.name
    case_dir.mkdir(parents=True, exist_ok=True)
    ospa_path = case_dir / "ospa.txt"
    summary_path = case_dir / "summary.json"

    if resume and summary_path.is_file() and ospa_path.is_file():
        prev = json.loads(summary_path.read_text(encoding="utf-8"))
        if prev.get("returncode") == 0 and int(prev.get("frames", 0)) >= spec.frame_end:
            print(f"[SKIP] {spec.name}: all_ospa={prev.get('all_ospa'):.4f}", flush=True)
            return prev

    cfg = materialize_configs(
        case_dir,
        birth_rate=spec.birth_rate,
        static_birth_rate=spec.static_birth_rate,
        motion_cov_scale=spec.motion_cov_scale,
        survival_prob=spec.survival_prob,
        sensor_kappa=spec.sensor_kappa,
        sensor_noise_scale=spec.sensor_noise_scale,
    )
    launch, launch_args = build_launch_and_args(spec, case_dir, cfg)
    inner = " && ".join(
        [
            "source /opt/ros/noetic/setup.bash",
            "source /opt/sphd/devel/setup.bash",
            f"timeout {spec.timeout_sec}s roslaunch -p {port} mot17_tools {launch} "
            + " ".join(shlex.quote(a) for a in launch_args),
        ]
    )
    cmd = ["bash", str(DOCKER_RUNNER), "bash", "-lc", inner]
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

    stats = parse_ospa_full(ospa_path)
    row: Dict[str, Any] = {
        "name": spec.name,
        "group": spec.group,
        "scene": spec.scene,
        "kind": spec.kind,
        "birth_rate": spec.birth_rate,
        "static_birth_rate": spec.static_birth_rate,
        "motion_cov_scale": spec.motion_cov_scale,
        "sensor_kappa": spec.sensor_kappa,
        "sensor_noise_scale": spec.sensor_noise_scale,
        "rng_seed": spec.rng_seed,
        "replay_mode": spec.replay_mode if "replay" in spec.kind else "",
        "returncode": proc.returncode,
        "elapsed_sec": round(elapsed, 2),
        "note": spec.extra_note,
    }
    row.update(stats)
    summary_path.write_text(json.dumps(row, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ospa_s = f"{row['all_ospa']:.4f}" if isinstance(row.get("all_ospa"), float) else "ERR"
    loc_s = f"{row['all_loc']:.4f}" if isinstance(row.get("all_loc"), float) else "ERR"
    card_s = f"{row['all_card']:.4f}" if isinstance(row.get("all_card"), float) else "ERR"
    print(
        f"[DONE  port={port}] {spec.name} rc={proc.returncode} frames={row.get('frames')} "
        f"OSPA={ospa_s} (Loc={loc_s}, Card={card_s}) [{elapsed:.1f}s]",
        flush=True,
    )
    return row


def get_suite_specs(suite: str, frame_end: int) -> List[RunSpec]:
    if suite == "w1_w2":
        return [
            # --- NEXUS W1: Unified Baselines & Full-Param -> Effective-Subset Mechanistic Study ---
            RunSpec("nexus_fixed_b002", "w1_nexus_b002", "nexus", "fixed", birth_rate=0.02, frame_end=frame_end, extra_note="Ref fixed single-model (person=GRW,biker=CV,car=CV)"),
            RunSpec("nexus_uniform_b002", "w1_nexus_b002", "nexus", "uniform", birth_rate=0.02, static_birth_rate=0.0, frame_end=frame_end, extra_note="Uniform multi-mode [0.5,0.5], T_diag=0.97"),
            RunSpec("nexus_handtuned_b002", "w1_nexus_b002", "nexus", "handtuned", birth_rate=0.02, static_birth_rate=0.0, frame_end=frame_end, extra_note="Hand-tuned scene prior (person 0.6/0.4, biker 0.3/0.7, car 0.9/0.1)"),
            RunSpec("nexus_nonvlm_postadapt_b002", "w2_nexus_ablation", "nexus", "nonvlm_postadapt", birth_rate=0.02, static_birth_rate=0.0, use_scene_prior_bounds=False, update_mode_params=False, frame_end=frame_end, extra_note="Non-VLM posterior-adaptive Prior+T (scene-agnostic bounds [0.05,0.95])"),
            RunSpec("nexus_vlm_bootstrap_b002", "w2_nexus_ablation", "nexus", "sams_replay", birth_rate=0.02, static_birth_rate=0.0, replay_source=NEXUS_EXP06_VLM_SRC, replay_mode="bootstrap_first", frame_end=frame_end, extra_note="VLM Bootstrap-Only (frame 1 only, 3 calls)"),
            RunSpec("nexus_sams_scheduled_b002", "w1_nexus_b002", "nexus", "sams_replay", birth_rate=0.02, static_birth_rate=0.0, replay_source=NEXUS_EXP06_VLM_SRC, replay_mode="scheduled", frame_end=frame_end, extra_note="SAMS-PHD Default (Prior+T, 19 arrival-frame-aligned qwen3.8-flash calls)"),

            # --- NEXUS b=0.01: Clean Strong-Baseline & Mechanistic Deconstruction of P2 (1.29m) vs Default (0.75m) ---
            RunSpec("nexus_fixed_b001", "w1_nexus_b001", "nexus", "fixed", birth_rate=0.01, frame_end=frame_end, extra_note="Clean fixed single-model birth=0.01 (resolves 0.89 vs 1.37 leak)"),
            RunSpec("nexus_uniform_b001", "w1_nexus_b001", "nexus", "uniform", birth_rate=0.01, static_birth_rate=0.0, frame_end=frame_end, extra_note="Uniform multi-mode birth=0.01"),
            RunSpec("nexus_fullparam_p2_b001", "w1_nexus_mech", "nexus", "fullparam_replay", birth_rate=0.01, static_birth_rate=0.01, replay_source=NEXUS_P2_VLM_SRC, replay_mode="init_only", apply_mode_params=True, preserve_birth_rate=True, diag_strength_default=0.90, uncapped_priors=False, frame_end=frame_end, extra_note="Full-param P2 exact (static_birth=0.01, T_diag=0.90, cap=0.80, cov+surv)"),
            RunSpec("nexus_fullparam_static0_b001", "w1_nexus_mech", "nexus", "fullparam_replay", birth_rate=0.01, static_birth_rate=0.0, replay_source=NEXUS_P2_VLM_SRC, replay_mode="init_only", apply_mode_params=True, preserve_birth_rate=True, diag_strength_default=0.90, uncapped_priors=False, frame_end=frame_end, extra_note="Mech Step 1: set static_birth=0.0 (removes static ghost births)"),
            RunSpec("nexus_fullparam_static0_highT_uncap_b001", "w1_nexus_mech", "nexus", "fullparam_replay", birth_rate=0.01, static_birth_rate=0.0, replay_source=NEXUS_P2_VLM_SRC, replay_mode="init_only", apply_mode_params=True, preserve_birth_rate=True, diag_strength_default=0.97, diag_strength_min=0.97, uncapped_priors=True, frame_end=frame_end, extra_note="Mech Step 2: static_birth=0.0 + T_diag>=0.97 + uncapped prior + cov/surv"),
            RunSpec("nexus_fullparam_priorT_only_b001", "w1_nexus_mech", "nexus", "fullparam_replay", birth_rate=0.01, static_birth_rate=0.0, replay_source=NEXUS_P2_VLM_SRC, replay_mode="init_only", apply_mode_params=False, preserve_birth_rate=True, diag_strength_default=0.97, diag_strength_min=0.97, uncapped_priors=True, frame_end=frame_end, extra_note="Mech Step 3: Prior+T only on P2 VLM src (apply_mode_params=false)"),
            RunSpec("nexus_nonvlm_postadapt_b001", "w2_nexus_ablation_b001", "nexus", "nonvlm_postadapt", birth_rate=0.01, static_birth_rate=0.0, use_scene_prior_bounds=False, update_mode_params=False, frame_end=frame_end, extra_note="Non-VLM posterior-adaptive Prior+T birth=0.01"),
            RunSpec("nexus_vlm_bootstrap_b001", "w2_nexus_ablation_b001", "nexus", "sams_replay", birth_rate=0.01, static_birth_rate=0.0, replay_source=NEXUS_EXP06_VLM_SRC, replay_mode="bootstrap_first", frame_end=frame_end, extra_note="VLM Bootstrap-Only birth=0.01"),
            RunSpec("nexus_sams_scheduled_b001", "w1_nexus_b001", "nexus", "sams_replay", birth_rate=0.01, static_birth_rate=0.0, replay_source=NEXUS_EXP06_VLM_SRC, replay_mode="scheduled", frame_end=frame_end, extra_note="SAMS-PHD Default (Prior+T) birth=0.01"),

            # --- DEATHCIRCLE W1 & W2: Unified Baselines, Full-Param vs SAMS-PHD, Non-VLM Ablation ---
            RunSpec("dc_fixed_b002", "w1_dc", "deathcircle", "fixed", birth_rate=0.02, frame_end=frame_end, extra_note="DeathCircle fixed single-model birth=0.02"),
            RunSpec("dc_fixed_b001", "w1_dc", "deathcircle", "fixed", birth_rate=0.01, frame_end=frame_end, extra_note="DeathCircle fixed single-model birth=0.01"),
            RunSpec("dc_uniform_b001", "w1_dc", "deathcircle", "uniform", birth_rate=0.01, static_birth_rate=0.0, frame_end=frame_end, extra_note="DeathCircle uniform multi-mode birth=0.01"),
            RunSpec("dc_nonvlm_postadapt_b001", "w2_dc_ablation", "deathcircle", "nonvlm_postadapt", birth_rate=0.01, static_birth_rate=0.0, use_scene_prior_bounds=False, update_mode_params=False, frame_end=frame_end, extra_note="DeathCircle Non-VLM posterior-adaptive Prior+T birth=0.01"),
            RunSpec("dc_fullparam_p3_b001", "w1_dc", "deathcircle", "fullparam_replay", birth_rate=0.01, static_birth_rate=0.01, replay_source=DC_P3_VLM_SRC, replay_mode="init_only", apply_mode_params=True, preserve_birth_rate=True, diag_strength_default=0.90, uncapped_priors=False, frame_end=frame_end, extra_note="DeathCircle Full-param P3 exact (static_birth=0.01)"),
            RunSpec("dc_sams_p3src_b001", "w1_dc", "deathcircle", "sams_replay", birth_rate=0.01, static_birth_rate=0.0, replay_source=DC_P3_VLM_SRC, replay_mode="bootstrap_first", frame_end=frame_end, extra_note="DeathCircle SAMS-PHD Default (Prior+T, static_birth=0.0, P3 VLM src)"),
            RunSpec("dc_sams_p3src_b002", "w1_dc", "deathcircle", "sams_replay", birth_rate=0.02, static_birth_rate=0.0, replay_source=DC_P3_VLM_SRC, replay_mode="bootstrap_first", frame_end=frame_end, extra_note="DeathCircle SAMS-PHD Default birth=0.02"),
        ]

    if suite == "w3a_seeds":
        specs: List[RunSpec] = []
        for seed in (1, 2, 3, 4):
            # Nexus b=0.02 (4 methods)
            specs.append(RunSpec(f"nexus_fixed_b002_s{seed}", "seed_nexus_b002_fixed", "nexus", "fixed", birth_rate=0.02, rng_seed=seed, frame_end=frame_end))
            specs.append(RunSpec(f"nexus_uniform_b002_s{seed}", "seed_nexus_b002_uniform", "nexus", "uniform", birth_rate=0.02, static_birth_rate=0.0, rng_seed=seed, frame_end=frame_end))
            specs.append(RunSpec(f"nexus_nonvlm_b002_s{seed}", "seed_nexus_b002_nonvlm", "nexus", "nonvlm_postadapt", birth_rate=0.02, static_birth_rate=0.0, use_scene_prior_bounds=False, update_mode_params=False, rng_seed=seed, frame_end=frame_end))
            specs.append(RunSpec(f"nexus_sams_b002_s{seed}", "seed_nexus_b002_sams", "nexus", "sams_replay", birth_rate=0.02, static_birth_rate=0.0, replay_source=NEXUS_EXP06_VLM_SRC, replay_mode="scheduled", rng_seed=seed, frame_end=frame_end))
            # Nexus b=0.01 (2 methods: strong fixed vs SAMS)
            specs.append(RunSpec(f"nexus_fixed_b001_s{seed}", "seed_nexus_b001_fixed", "nexus", "fixed", birth_rate=0.01, rng_seed=seed, frame_end=frame_end))
            specs.append(RunSpec(f"nexus_sams_b001_s{seed}", "seed_nexus_b001_sams", "nexus", "sams_replay", birth_rate=0.01, static_birth_rate=0.0, replay_source=NEXUS_EXP06_VLM_SRC, replay_mode="scheduled", rng_seed=seed, frame_end=frame_end))
            # DeathCircle b=0.01 (3 methods: fixed, uniform, SAMS)
            specs.append(RunSpec(f"dc_fixed_b001_s{seed}", "seed_dc_b001_fixed", "deathcircle", "fixed", birth_rate=0.01, rng_seed=seed, frame_end=frame_end))
            specs.append(RunSpec(f"dc_uniform_b001_s{seed}", "seed_dc_b001_uniform", "deathcircle", "uniform", birth_rate=0.01, static_birth_rate=0.0, rng_seed=seed, frame_end=frame_end))
            specs.append(RunSpec(f"dc_sams_b001_s{seed}", "seed_dc_b001_sams", "deathcircle", "sams_replay", birth_rate=0.01, static_birth_rate=0.0, replay_source=DC_P3_VLM_SRC, replay_mode="bootstrap_first", rng_seed=seed, frame_end=frame_end))
        return specs

    if suite == "w4a_table4":
        # Matched Table IV perturbations for BOTH Fixed and SAMS-PHD on Nexus
        # (Reference and birth=0.01 are reused from w1_w2)
        perturbations = [
            ("cov_x0p5", dict(birth_rate=0.02, motion_cov_scale=0.5), "Motion & birth cov x0.5"),
            ("cov_x2p0", dict(birth_rate=0.02, motion_cov_scale=2.0), "Motion & birth cov x2.0"),
            ("birth_0p04", dict(birth_rate=0.04), "Birth rate 0.04 (2x)"),
            ("kappa_0p005", dict(birth_rate=0.02, sensor_kappa=0.005), "Clutter kappa=0.005 (0.5x)"),
            ("kappa_0p020", dict(birth_rate=0.02, sensor_kappa=0.020), "Clutter kappa=0.020 (2x)"),
            ("sensor_noise_x2p0", dict(birth_rate=0.02, sensor_noise_scale=2.0), "Sensor std_dev (r,b) x2.0"),
        ]
        specs = []
        for pname, kwargs, desc in perturbations:
            specs.append(RunSpec(f"t4_fixed_{pname}", f"t4_{pname}", "nexus", "fixed", frame_end=frame_end, extra_note=f"Fixed: {desc}", **kwargs))
            specs.append(RunSpec(f"t4_sams_{pname}", f"t4_{pname}", "nexus", "sams_replay", static_birth_rate=0.0, replay_source=NEXUS_EXP06_VLM_SRC, replay_mode="scheduled", frame_end=frame_end, extra_note=f"SAMS-PHD: {desc}", **kwargs))
        return specs

    raise ValueError(f"unknown suite: {suite}")


def write_outputs(out_root: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    # Collect union of keys preserving order
    fieldnames: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    csv_path = out_root / "results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    md_lines = [
        "| Name | Scene | Frames | OSPA | Loc | Card | Est n | GT n | Person (L/C) | Biker (L/C) | Car (L/C) | Note |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|",
    ]
    for r in rows:
        def fmt(k: str) -> str:
            v = r.get(k)
            return f"{v:.3f}" if isinstance(v, (int, float)) else "-"
        p_s = f"{fmt('person_ospa')} ({fmt('person_loc')}/{fmt('person_card')})"
        b_s = f"{fmt('biker_ospa')} ({fmt('biker_loc')}/{fmt('biker_card')})"
        c_s = f"{fmt('car_ospa')} ({fmt('car_loc')}/{fmt('car_card')})"
        md_lines.append(
            f"| {r['name']} | {r['scene']} | {r.get('frames', 0)} | **{fmt('all_ospa')}** | "
            f"{fmt('all_loc')} | {fmt('all_card')} | {fmt('all_est_n')} | {fmt('all_gt_n')} | "
            f"{p_s} | {b_s} | {c_s} | {r.get('note', '')} |"
        )
    (out_root / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (out_root / "results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["w1_w2", "w3a_seeds", "w4a_table4"], required=True)
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--base-port", type=int, default=11410)
    parser.add_argument("--frame-end", type=int, default=1050)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--only", default="", help="comma-separated subset of spec names")
    args = parser.parse_args()

    out_root = Path(args.out_dir).resolve() if args.out_dir else (REPO_ROOT / "runs/taes_revision" / args.suite)
    out_root.mkdir(parents=True, exist_ok=True)

    specs = get_suite_specs(args.suite, args.frame_end)
    if args.only:
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        specs = [s for s in specs if s.name in wanted]
        if not specs:
            raise SystemExit("no specs matched --only")

    print(f"Suite={args.suite}: {len(specs)} runs, workers={args.workers}, out={out_root}", flush=True)
    t_suite = time.time()

    # Use a slot pool of distinct ROS master ports so concurrent containers never collide.
    import queue
    port_q: queue.Queue[int] = queue.Queue()
    for i in range(max(1, args.workers)):
        port_q.put(args.base_port + i)

    def worker(spec: RunSpec) -> Dict[str, Any]:
        port = port_q.get()
        try:
            return run_one(spec, out_root, port, resume=not args.no_resume)
        finally:
            port_q.put(port)

    results_by_name: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(worker, spec): spec for spec in specs}
        for fut in concurrent.futures.as_completed(futs):
            row = fut.result()
            results_by_name[row["name"]] = row

    ordered_rows = [results_by_name[s.name] for s in specs]
    write_outputs(out_root, ordered_rows)
    print(f"\nSuite {args.suite} finished in {time.time() - t_suite:.1f}s -> {out_root / 'summary.md'}", flush=True)
    print((out_root / "summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
