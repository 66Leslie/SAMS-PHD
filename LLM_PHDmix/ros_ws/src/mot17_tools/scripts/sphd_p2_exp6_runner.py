#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import yaml


REPO_ROOT = Path(__file__).resolve().parents[5]
LLM_ROOT = REPO_ROOT / "LLM_PHDmix"
DOCKER_RUNNER = LLM_ROOT / "docker" / "noetic" / "run_container.sh"
CONTAINER_ROOT = Path("/workspace/SPHD")

DEFAULT_SEQ = REPO_ROOT / "data/SDD_MOT/train/SDD-35s-nexus-ann11-video3-ped-biker-car-f4050"
DEFAULT_DT = 0.0333333333

SENSOR_CFG = REPO_ROOT / "LLM_PHDmix/ros_ws/src/phd_sensor/config/range_bearing_sensor_sdd_person_biker_car.yaml"
PERSON_GRW_CFG = REPO_ROOT / "LLM_PHDmix/ros_ws/src/phd_filter/config/grw_motion_model_mot17_person_loose.yaml"
PERSON_CV_CFG = REPO_ROOT / "LLM_PHDmix/ros_ws/src/phd_filter/config/const_vel_motion_model_mot17.yaml"
BIKER_CV_CFG = REPO_ROOT / "LLM_PHDmix/ros_ws/src/phd_filter/config/const_vel_motion_model_mot17_biker_medium.yaml"
BIKER_GRW_CFG = REPO_ROOT / "LLM_PHDmix/ros_ws/src/phd_filter/config/grw_motion_model_mot17.yaml"
CAR_CV_CFG = REPO_ROOT / "LLM_PHDmix/ros_ws/src/phd_filter/config/const_vel_motion_model_mot17_car_tight.yaml"
CAR_STATIC_CFG = REPO_ROOT / "LLM_PHDmix/ros_ws/src/phd_filter/config/static_motion_model.yaml"

OSPA_FIELDNAMES = [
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


def host_to_container(path: Path) -> str:
    resolved = path.resolve()
    try:
        rel = resolved.relative_to(REPO_ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"path must be inside repo root: {resolved}") from exc
    return str(CONTAINER_ROOT / rel)


def mean(values: Iterable[float]) -> Optional[float]:
    vals = list(values)
    if not vals:
        return None
    return sum(vals) / float(len(vals))


def parse_ospa(path: Path) -> Dict[str, Optional[float]]:
    rows: List[Dict[str, float]] = []
    columns: List[str] = []
    if not path.is_file():
        return {
            "frames": 0,
            "mean_ospa_all": None,
            "mean_ospa_person": None,
            "mean_ospa_biker": None,
            "mean_ospa_car": None,
            "final_ospa_all": None,
            "final_ospa_person": None,
            "final_ospa_biker": None,
            "final_ospa_car": None,
            "mean_gt_n": None,
            "min_gt_n": None,
            "max_gt_n": None,
            "mean_est_n": None,
            "min_est_n": None,
            "max_est_n": None,
        }

    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("# columns:"):
                columns = line.split(":", 1)[1].strip().split()
                continue
            if line.startswith("#"):
                continue
            parts = line.split()
            if not columns or len(parts) < len(columns):
                continue
            rows.append({col: float(val) for col, val in zip(columns, parts)})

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


def write_command_file(path: Path, cmd: List[str]) -> None:
    path.write_text(" ".join(q(part) for part in cmd) + "\n", encoding="utf-8")


def build_inner_roslaunch(launch: str, launch_args: List[str], timeout_sec: int) -> str:
    return " && ".join(
        [
            "source /opt/ros/noetic/setup.bash",
            "source /opt/sphd/devel/setup.bash",
            f"timeout {timeout_sec}s roslaunch mot17_tools {launch} " + " ".join(launch_args),
        ]
    )


def build_docker_command(
    inner: str, preserve_env: bool = False, use_sudo: bool = False
) -> List[str]:
    cmd: List[str] = []
    if use_sudo:
        cmd.extend(["sudo", "-S"])
        if preserve_env:
            cmd.append("-E")
    cmd.extend(["bash", str(DOCKER_RUNNER), "bash", "-lc", inner])
    return cmd


def run_command(cmd: List[str], log_path: Path, sudo_password: Optional[str], cwd: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        log.write("$ " + " ".join(q(part) for part in cmd) + "\n\n")
        log.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdin=subprocess.PIPE if sudo_password else None,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if sudo_password:
            try:
                proc.stdin.write(sudo_password + "\n")  # type: ignore[union-attr]
                proc.stdin.flush()  # type: ignore[union-attr]
                proc.stdin.close()  # type: ignore[union-attr]
            except BrokenPipeError:
                pass
        code = proc.wait()
        log.write(f"\n[exit_code] {code}\n")
        log.write(f"[elapsed_sec] {time.time() - start:.3f}\n")
    return code


def allowed_types_filter_seen(log_path: Path) -> bool:
    if not log_path.is_file():
        return False
    return "Allowed types filter: ['car']" in log_path.read_text(encoding="utf-8", errors="ignore")


def load_yaml(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"expected mapping yaml: {path}")
    return data


def dump_yaml(path: Path, data: Dict[str, object]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def load_seqinfo(path: Path) -> Dict[str, str]:
    info: Dict[str, str] = {}
    with (path / "seqinfo.ini").open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("[") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            info[key.strip()] = value.strip()
    return info


def resolve_sequence_context(seq_path: Path) -> Dict[str, object]:
    seq = seq_path.resolve()
    metric_path = seq / "auto_map" / "map_metric_auto.yaml"
    if not metric_path.is_file():
        raise RuntimeError(f"missing map metric yaml: {metric_path}")
    metric = load_yaml(metric_path)
    seqinfo = load_seqinfo(seq)
    frame_rate = float(seqinfo.get("frameRate", "30") or 30.0)
    map_yaml_raw = str(metric.get("map_yaml", ""))
    map_yaml = Path(map_yaml_raw)
    if not map_yaml.is_absolute():
        map_yaml = (metric_path.parent / map_yaml).resolve()
    elif not map_yaml.is_file():
        candidate = (metric_path.parent / map_yaml.name).resolve()
        if candidate.is_file():
            map_yaml = candidate
    dt = (1.0 / frame_rate) if frame_rate > 0.0 else DEFAULT_DT
    return {
        "seq": seq,
        "map_width": float(metric.get("map_width", metric.get("width", 40.0))),
        "map_height": float(metric.get("map_height", metric.get("height", 30.0))),
        "map_yaml": map_yaml,
        "dt": dt,
    }


def materialize_tuned_configs(out_dir: Path, birth_rate: float) -> Dict[str, Path]:
    cfg_dir = out_dir / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    person_grw = load_yaml(PERSON_GRW_CFG)
    person_grw["birth_rate"] = float(birth_rate)
    person_cv = load_yaml(PERSON_CV_CFG)
    person_cv["birth_rate"] = float(birth_rate)
    biker_cv = load_yaml(BIKER_CV_CFG)
    biker_cv["birth_rate"] = float(birth_rate)
    biker_grw = load_yaml(BIKER_GRW_CFG)
    biker_grw["birth_rate"] = float(birth_rate)
    car_cv = load_yaml(CAR_CV_CFG)
    car_cv["birth_rate"] = float(birth_rate)
    car_static = load_yaml(CAR_STATIC_CFG)
    car_static["birth_rate"] = float(birth_rate)
    car_static.setdefault("survival_prob", 1.0)
    sensor = load_yaml(SENSOR_CFG)

    bundle = {
        "sensor": cfg_dir / "sensor.yaml",
        "person_grw": cfg_dir / "person_grw.yaml",
        "person_cv": cfg_dir / "person_cv.yaml",
        "biker_cv": cfg_dir / "biker_cv.yaml",
        "biker_grw": cfg_dir / "biker_grw.yaml",
        "car_cv": cfg_dir / "car_cv.yaml",
        "car_static": cfg_dir / "car_static.yaml",
    }
    dump_yaml(bundle["sensor"], sensor)
    dump_yaml(bundle["person_grw"], person_grw)
    dump_yaml(bundle["person_cv"], person_cv)
    dump_yaml(bundle["biker_cv"], biker_cv)
    dump_yaml(bundle["biker_grw"], biker_grw)
    dump_yaml(bundle["car_cv"], car_cv)
    dump_yaml(bundle["car_static"], car_static)

    manifest = {
        "birth_rate": float(birth_rate),
        "base_files": {
            "sensor": str(SENSOR_CFG),
            "person_grw": str(PERSON_GRW_CFG),
            "person_cv": str(PERSON_CV_CFG),
            "biker_cv": str(BIKER_CV_CFG),
            "biker_grw": str(BIKER_GRW_CFG),
            "car_cv": str(CAR_CV_CFG),
            "car_static": str(CAR_STATIC_CFG),
        },
    }
    (cfg_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return bundle


def format_two_mode_prior(first_prior: float) -> str:
    return f"[{first_prior:.1f}, {1.0 - first_prior:.1f}]"


def format_transition(p_self: float) -> str:
    off = 1.0 - p_self
    return f"[{p_self:.2f}, {off:.2f}, {off:.2f}, {p_self:.2f}]"


def exp6_launch_args(
    seq_ctx: Dict[str, object],
    tuned: Dict[str, Path],
    ospa_path: Path,
    frame_end: int,
    publisher_rate: float,
    post_run_sleep_sec: float,
    person_priors: str,
    biker_priors: str,
    car_priors: str,
    transition: str,
) -> List[str]:
    return [
        f"sphd_root:={CONTAINER_ROOT}",
        f"seq:={host_to_container(seq_ctx['seq'])}",
        "frame_start:=1",
        f"frame_end:={frame_end}",
        f"map_width:={seq_ctx['map_width']}",
        f"map_height:={seq_ctx['map_height']}",
        f"map_yaml:={host_to_container(seq_ctx['map_yaml'])}",
        f"dt:={seq_ctx['dt']}",
        f"publisher_rate:={publisher_rate}",
        f"post_run_sleep_sec:={post_run_sleep_sec}",
        "loop:=false",
        "publish_image:=false",
        f"sensor_config_file:={host_to_container(tuned['sensor'])}",
        f"person_motion_config_file:={host_to_container(tuned['person_grw'])}",
        f"person_cv_motion_config_file:={host_to_container(tuned['person_cv'])}",
        f"biker_motion_config_file:={host_to_container(tuned['biker_cv'])}",
        f"biker_grw_motion_config_file:={host_to_container(tuned['biker_grw'])}",
        f"car_motion_config_file:={host_to_container(tuned['car_cv'])}",
        f"static_motion_config_file:={host_to_container(tuned['car_static'])}",
        "person_default_model_id:=1",
        "biker_default_model_id:=2",
        "car_default_model_id:=2",
        "use_vlm_param_init:=false",
        "wait_for_vlm_init:=false",
        "use_posterior_adaptation:=false",
        f"person_mode_priors:={q(person_priors)}",
        f"biker_mode_priors:={q(biker_priors)}",
        f"car_mode_priors:={q(car_priors)}",
        f"person_transition_matrix:={q(transition)}",
        f"biker_transition_matrix:={q(transition)}",
        f"car_transition_matrix:={q(transition)}",
        f"ospa_filename:={host_to_container(ospa_path)}",
    ]


def replay_launch_args(
    seq_ctx: Dict[str, object],
    tuned: Dict[str, Path],
    ospa_path: Path,
    frame_end: int,
    publisher_rate: float,
    post_run_sleep_sec: float,
    replay_source_dir: Path,
    run_dir: Path,
    apply_mode_params: bool,
    preserve_birth_rate: bool,
) -> List[str]:
    return [
        f"sphd_root:={CONTAINER_ROOT}",
        f"replay_source_dir:={host_to_container(replay_source_dir)}",
        f"seq:={host_to_container(seq_ctx['seq'])}",
        "frame_start:=1",
        f"frame_end:={frame_end}",
        f"map_width:={seq_ctx['map_width']}",
        f"map_height:={seq_ctx['map_height']}",
        f"map_yaml:={host_to_container(seq_ctx['map_yaml'])}",
        f"publisher_rate:={publisher_rate}",
        f"post_run_sleep_sec:={post_run_sleep_sec}",
        f"sensor_config_file:={host_to_container(tuned['sensor'])}",
        f"person_motion_config_file:={host_to_container(tuned['person_grw'])}",
        f"person_cv_motion_config_file:={host_to_container(tuned['person_cv'])}",
        f"biker_motion_config_file:={host_to_container(tuned['biker_cv'])}",
        f"biker_grw_motion_config_file:={host_to_container(tuned['biker_grw'])}",
        f"car_motion_config_file:={host_to_container(tuned['car_cv'])}",
        f"static_motion_config_file:={host_to_container(tuned['car_static'])}",
        "use_posterior_adaptation:=false",
        "wait_for_vlm_init:=true",
        f"preserve_birth_rate:={str(bool(preserve_birth_rate)).lower()}",
        f"apply_mode_params:={str(bool(apply_mode_params)).lower()}",
        "vlm_confidence_threshold:=0.0",
        f"ospa_filename:={host_to_container(ospa_path)}",
        f"person_vlm_apply_log_csv:={host_to_container(run_dir / 'vlm_apply_person.csv')}",
        f"biker_vlm_apply_log_csv:={host_to_container(run_dir / 'vlm_apply_biker.csv')}",
        f"car_vlm_apply_log_csv:={host_to_container(run_dir / 'vlm_apply_car.csv')}",
        f"person_adaptation_log_csv:={host_to_container(run_dir / 'posterior_person.csv')}",
        f"biker_adaptation_log_csv:={host_to_container(run_dir / 'posterior_biker.csv')}",
        f"car_adaptation_log_csv:={host_to_container(run_dir / 'posterior_car.csv')}",
    ]


def live_launch_args(
    seq_ctx: Dict[str, object],
    tuned: Dict[str, Path],
    ospa_path: Path,
    frame_end: int,
    publisher_rate: float,
    post_run_sleep_sec: float,
    run_dir: Path,
    apply_mode_params: bool,
    preserve_birth_rate: bool,
    vlm_model: str,
) -> List[str]:
    return [
        f"sphd_root:={CONTAINER_ROOT}",
        f"seq:={host_to_container(seq_ctx['seq'])}",
        "frame_start:=1",
        f"frame_end:={frame_end}",
        f"map_width:={seq_ctx['map_width']}",
        f"map_height:={seq_ctx['map_height']}",
        f"map_yaml:={host_to_container(seq_ctx['map_yaml'])}",
        f"dt:={seq_ctx['dt']}",
        f"publisher_rate:={publisher_rate}",
        f"post_run_sleep_sec:={post_run_sleep_sec}",
        "loop:=false",
        "publish_image:=true",
        f"sensor_config_file:={host_to_container(tuned['sensor'])}",
        f"person_motion_config_file:={host_to_container(tuned['person_grw'])}",
        f"person_cv_motion_config_file:={host_to_container(tuned['person_cv'])}",
        f"biker_motion_config_file:={host_to_container(tuned['biker_cv'])}",
        f"biker_grw_motion_config_file:={host_to_container(tuned['biker_grw'])}",
        f"car_motion_config_file:={host_to_container(tuned['car_cv'])}",
        f"static_motion_config_file:={host_to_container(tuned['car_static'])}",
        "use_vlm_param_init:=true",
        "use_posterior_adaptation:=false",
        "wait_for_vlm_init:=true",
        f"preserve_birth_rate:={str(bool(preserve_birth_rate)).lower()}",
        f"apply_mode_params:={str(bool(apply_mode_params)).lower()}",
        "vlm_confidence_threshold:=0.0",
        f"vlm_model:={vlm_model}",
        f"ospa_filename:={host_to_container(ospa_path)}",
        f"person_vlm_log_csv:={host_to_container(run_dir / 'vlm_person.csv')}",
        f"biker_vlm_log_csv:={host_to_container(run_dir / 'vlm_biker.csv')}",
        f"car_vlm_log_csv:={host_to_container(run_dir / 'vlm_car.csv')}",
        f"person_vlm_apply_log_csv:={host_to_container(run_dir / 'vlm_apply_person.csv')}",
        f"biker_vlm_apply_log_csv:={host_to_container(run_dir / 'vlm_apply_biker.csv')}",
        f"car_vlm_apply_log_csv:={host_to_container(run_dir / 'vlm_apply_car.csv')}",
        f"person_adaptation_log_csv:={host_to_container(run_dir / 'posterior_person.csv')}",
        f"biker_adaptation_log_csv:={host_to_container(run_dir / 'posterior_biker.csv')}",
        f"car_adaptation_log_csv:={host_to_container(run_dir / 'posterior_car.csv')}",
    ]


def fixed_local_grid(args: argparse.Namespace) -> int:
    if not DOCKER_RUNNER.is_file():
        raise SystemExit(f"missing Docker runner: {DOCKER_RUNNER}")

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_ctx = resolve_sequence_context(Path(args.seq))
    tuned = materialize_tuned_configs(out_dir, args.birth_rate)
    results_path = out_dir / "results.csv"
    best_path = out_dir / "best.json"
    sudo_password = (
        (os.environ.get(args.sudo_password_env, "") or None) if args.sudo else None
    )

    rows: List[Dict[str, object]] = []
    run_idx = 0
    for person_grw_prior in args.person_grw_priors:
        for biker_grw_prior in args.biker_grw_priors:
            for car_static_prior in args.car_static_priors:
                for p_self in args.p_self_values:
                    run_idx += 1
                    case_name = (
                        f"person_grw_{person_grw_prior:.1f}_"
                        f"biker_grw_{biker_grw_prior:.1f}_"
                        f"car_static_{car_static_prior:.1f}_"
                        f"pself_{p_self:.2f}"
                    )
                    case_dir = out_dir / case_name
                    case_dir.mkdir(parents=True, exist_ok=True)
                    ospa_path = case_dir / "ospa.txt"
                    transition = format_transition(p_self)
                    person_priors = format_two_mode_prior(person_grw_prior)
                    biker_priors = format_two_mode_prior(biker_grw_prior)
                    car_priors = format_two_mode_prior(car_static_prior)
                    launch_args = exp6_launch_args(
                        seq_ctx,
                        tuned,
                        ospa_path,
                        args.frame_end,
                        args.publisher_rate,
                        args.post_run_sleep_sec,
                        person_priors,
                        biker_priors,
                        car_priors,
                        transition,
                    )
                    inner = build_inner_roslaunch(
                        "sdd_nexus_multiclass_all_paramgen_exp6family.launch",
                        launch_args,
                        args.timeout_sec,
                    )
                    cmd = build_docker_command(inner, use_sudo=args.sudo)
                    write_command_file(case_dir / "command.sh.txt", cmd)

                    returncode: object = ""
                    if args.run:
                        print(f"[{run_idx}] running {case_name}", flush=True)
                        returncode = run_command(cmd, case_dir / "run.log", sudo_password, LLM_ROOT)
                    else:
                        print(f"[{run_idx}] planned {case_name}", flush=True)

                    row: Dict[str, object] = {
                        "case": case_name,
                        "person_grw_prior": person_grw_prior,
                        "biker_grw_prior": biker_grw_prior,
                        "car_static_prior": car_static_prior,
                        "p_self": p_self,
                        "transition_matrix": transition,
                        "birth_rate": args.birth_rate,
                        "returncode": returncode,
                        "allowed_types_filter_seen": allowed_types_filter_seen(case_dir / "run.log"),
                        "case_dir": str(case_dir),
                    }
                    row.update(parse_ospa(ospa_path))
                    rows.append(row)

    fieldnames = [
        "case",
        "person_grw_prior",
        "biker_grw_prior",
        "car_static_prior",
        "p_self",
        "transition_matrix",
        "birth_rate",
        "returncode",
        "allowed_types_filter_seen",
        *OSPA_FIELDNAMES,
        "case_dir",
    ]
    with results_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    valid = [row for row in rows if row.get("returncode") == 0 and isinstance(row.get("mean_ospa_all"), (float, int))]
    best = min(valid, key=lambda row: float(row["mean_ospa_all"])) if valid else None
    best_path.write_text(json.dumps(best or {}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {results_path}")
    print(f"wrote {best_path}")
    return 0


def replay_condition(args: argparse.Namespace) -> int:
    if not DOCKER_RUNNER.is_file():
        raise SystemExit(f"missing Docker runner: {DOCKER_RUNNER}")

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_ctx = resolve_sequence_context(Path(args.seq))
    tuned = materialize_tuned_configs(out_dir, args.birth_rate)
    sudo_password = (
        (os.environ.get(args.sudo_password_env, "") or None) if args.sudo else None
    )
    ospa_path = out_dir / "ospa.txt"
    launch_args = replay_launch_args(
        seq_ctx,
        tuned,
        ospa_path,
        args.frame_end,
        args.publisher_rate,
        args.post_run_sleep_sec,
        Path(args.replay_source_dir).resolve(),
        out_dir,
        args.apply_mode_params,
        args.preserve_birth_rate,
    )
    inner = build_inner_roslaunch(
        "sdd_nexus_multiclass_all_paramgen_exp6family_replay_init.launch",
        launch_args,
        args.timeout_sec,
    )
    cmd = build_docker_command(inner, use_sudo=args.sudo)
    write_command_file(out_dir / "command.sh.txt", cmd)
    returncode: object = ""
    if args.run:
        returncode = run_command(cmd, out_dir / "run.log", sudo_password, LLM_ROOT)
    stats = parse_ospa(ospa_path)
    if args.apply_mode_params and args.preserve_birth_rate:
        condition = "vlm_prior_transition_mode_params_replay_birth_fixed"
    elif args.apply_mode_params:
        condition = "vlm_replay_full_params"
    else:
        condition = "vlm_prior_transition_replay_only"
    summary = {
        "condition": condition,
        "birth_rate": args.birth_rate,
        "apply_mode_params": bool(args.apply_mode_params),
        "preserve_birth_rate": bool(args.preserve_birth_rate),
        "replay_source_dir": str(Path(args.replay_source_dir).resolve()),
        "returncode": returncode,
        "allowed_types_filter_seen": allowed_types_filter_seen(out_dir / "run.log"),
    }
    summary.update(stats)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_dir / 'summary.json'}")
    return 0


def live_condition(args: argparse.Namespace) -> int:
    if not DOCKER_RUNNER.is_file():
        raise SystemExit(f"missing Docker runner: {DOCKER_RUNNER}")
    if args.run and not os.environ.get(args.api_key_env, "").strip():
        raise SystemExit(
            f"{args.api_key_env} is missing in current shell; live VLM init would time out and fall back"
        )

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_ctx = resolve_sequence_context(Path(args.seq))
    tuned = materialize_tuned_configs(out_dir, args.birth_rate)
    sudo_password = (
        (os.environ.get(args.sudo_password_env, "") or None) if args.sudo else None
    )
    ospa_path = out_dir / "ospa.txt"
    launch_args = live_launch_args(
        seq_ctx,
        tuned,
        ospa_path,
        args.frame_end,
        args.publisher_rate,
        args.post_run_sleep_sec,
        out_dir,
        args.apply_mode_params,
        args.preserve_birth_rate,
        args.vlm_model,
    )
    inner = build_inner_roslaunch(
        "sdd_nexus_multiclass_all_paramgen_exp6family.launch",
        launch_args,
        args.timeout_sec,
    )
    cmd = build_docker_command(inner, preserve_env=True, use_sudo=args.sudo)
    write_command_file(out_dir / "command.sh.txt", cmd)
    returncode: object = ""
    if args.run:
        returncode = run_command(cmd, out_dir / "run.log", sudo_password, LLM_ROOT)
    stats = parse_ospa(ospa_path)
    if args.apply_mode_params and args.preserve_birth_rate:
        condition = "vlm_live_full_params_birth_fixed"
    elif args.apply_mode_params:
        condition = "vlm_live_full_params"
    else:
        condition = "vlm_live_prior_transition_only"
    summary = {
        "condition": condition,
        "birth_rate": args.birth_rate,
        "apply_mode_params": bool(args.apply_mode_params),
        "preserve_birth_rate": bool(args.preserve_birth_rate),
        "vlm_model": args.vlm_model,
        "returncode": returncode,
        "allowed_types_filter_seen": allowed_types_filter_seen(out_dir / "run.log"),
    }
    summary.update(stats)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_dir / 'summary.json'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="P2 runner for nexus Exp6 comparisons.")
    sub = parser.add_subparsers(dest="command", required=True)

    grid = sub.add_parser("fixed-local-grid")
    grid.add_argument("--out-dir", required=True)
    grid.add_argument("--seq", default=str(DEFAULT_SEQ), help="MOT/SDD sequence directory")
    grid.add_argument("--frame-end", type=int, default=1050)
    grid.add_argument("--publisher-rate", type=float, default=10.0)
    grid.add_argument("--post-run-sleep-sec", type=float, default=5.0)
    grid.add_argument("--timeout-sec", type=int, default=300)
    grid.add_argument("--birth-rate", type=float, default=0.01)
    grid.add_argument("--person-grw-priors", nargs="+", type=float, default=[0.5, 0.7])
    grid.add_argument("--biker-grw-priors", nargs="+", type=float, default=[0.5, 0.7])
    grid.add_argument("--car-static-priors", nargs="+", type=float, default=[0.9, 1.0])
    grid.add_argument("--p-self-values", nargs="+", type=float, default=[0.80, 0.85, 0.90])
    grid.add_argument("--sudo", action="store_true", help="prefix Docker runner with sudo -S")
    grid.add_argument("--sudo-password-env", default="SPHD_SUDO_PASSWORD")
    grid.add_argument("--run", action="store_true")
    grid.set_defaults(func=fixed_local_grid)

    replay = sub.add_parser("replay-condition")
    replay.add_argument("--out-dir", required=True)
    replay.add_argument("--replay-source-dir", required=True)
    replay.add_argument("--seq", default=str(DEFAULT_SEQ), help="MOT/SDD sequence directory")
    replay.add_argument("--frame-end", type=int, default=1050)
    replay.add_argument("--publisher-rate", type=float, default=10.0)
    replay.add_argument("--post-run-sleep-sec", type=float, default=5.0)
    replay.add_argument("--timeout-sec", type=int, default=300)
    replay.add_argument("--birth-rate", type=float, default=0.01)
    replay.add_argument("--sudo", action="store_true", help="prefix Docker runner with sudo -S")
    replay.add_argument("--sudo-password-env", default="SPHD_SUDO_PASSWORD")
    replay.add_argument("--run", action="store_true")
    replay.add_argument(
        "--apply-mode-params",
        action="store_true",
        help="apply VLM-generated per-mode motion parameters in addition to priors/transitions",
    )
    replay.add_argument(
        "--no-preserve-birth-rate",
        dest="preserve_birth_rate",
        action="store_false",
        help="allow VLM-generated mode parameters to change birth_rate",
    )
    replay.set_defaults(preserve_birth_rate=True)
    replay.set_defaults(func=replay_condition)

    live = sub.add_parser("live-condition")
    live.add_argument("--out-dir", required=True)
    live.add_argument("--seq", default=str(DEFAULT_SEQ), help="MOT/SDD sequence directory")
    live.add_argument("--frame-end", type=int, default=1050)
    live.add_argument("--publisher-rate", type=float, default=10.0)
    live.add_argument("--post-run-sleep-sec", type=float, default=5.0)
    live.add_argument("--timeout-sec", type=int, default=300)
    live.add_argument("--birth-rate", type=float, default=0.01)
    live.add_argument("--vlm-model", default=os.environ.get("VLM_MODEL", "qwen3.8-flash"))
    live.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    live.add_argument("--sudo", action="store_true", help="prefix Docker runner with sudo -S -E")
    live.add_argument("--sudo-password-env", default="SPHD_SUDO_PASSWORD")
    live.add_argument("--run", action="store_true")
    live.add_argument(
        "--apply-mode-params",
        action="store_true",
        help="apply VLM-generated per-mode motion parameters in addition to priors/transitions",
    )
    live.add_argument(
        "--no-preserve-birth-rate",
        dest="preserve_birth_rate",
        action="store_false",
        help="allow VLM-generated mode parameters to change birth_rate",
    )
    live.set_defaults(preserve_birth_rate=True)
    live.set_defaults(func=live_condition)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
