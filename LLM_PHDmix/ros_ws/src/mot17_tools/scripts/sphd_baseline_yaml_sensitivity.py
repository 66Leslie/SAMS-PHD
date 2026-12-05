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
from typing import Dict, Iterable, List, Optional, Tuple

import yaml


REPO_ROOT = Path(__file__).resolve().parents[5]
LLM_ROOT = REPO_ROOT / "LLM_PHDmix"
DOCKER_RUNNER = LLM_ROOT / "docker" / "noetic" / "run_container.sh"
CONTAINER_ROOT = Path("/workspace/SPHD")

BASELINE_LAUNCH = "sdd_multiclass_ped_biker_car.launch"
DEFAULT_SEQ = REPO_ROOT / "data/SDD_MOT/train/SDD-35s-nexus-ann11-video3-ped-biker-car-f4050"
DEFAULT_DT = 0.0333333333

PERSON_CFG = REPO_ROOT / "LLM_PHDmix/ros_ws/src/phd_filter/config/grw_motion_model_mot17_person_loose.yaml"
BIKER_CFG = REPO_ROOT / "LLM_PHDmix/ros_ws/src/phd_filter/config/const_vel_motion_model_mot17_biker_medium.yaml"
CAR_CFG = REPO_ROOT / "LLM_PHDmix/ros_ws/src/phd_filter/config/const_vel_motion_model_mot17_car_tight.yaml"
SENSOR_CFG = REPO_ROOT / "LLM_PHDmix/ros_ws/src/phd_sensor/config/range_bearing_sensor_sdd_person_biker_car.yaml"

MOTION_KEYS = [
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

RESULT_FIELDS = [
    "case",
    "description",
    "profile",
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
    "delta_vs_reference_all",
    "returncode",
    "allowed_types_filter_seen",
    "run_dir",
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
            row = {col: float(val) for col, val in zip(columns, parts)}
            rows.append(row)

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


def scale_motion_covs(data: Dict[str, object], scale: float) -> None:
    for key in MOTION_KEYS:
        if key in data and isinstance(data[key], (float, int)):
            data[key] = float(data[key]) * scale


def set_existence_params(data: Dict[str, object], survival_prob: float, birth_rate: float) -> None:
    if "survival_prob" in data:
        data["survival_prob"] = float(survival_prob)
    if "birth_rate" in data:
        data["birth_rate"] = float(birth_rate)


def set_sensor_kappa(data: Dict[str, object], kappa: float) -> None:
    data["kappa"] = float(kappa)


def motion_cfg_bundle() -> Dict[str, Dict[str, object]]:
    return {
        "person": load_yaml(PERSON_CFG),
        "biker": load_yaml(BIKER_CFG),
        "car": load_yaml(CAR_CFG),
        "sensor": load_yaml(SENSOR_CFG),
    }


def build_cases() -> List[Dict[str, object]]:
    return [
        {
            "case": "reference",
            "description": "paper baseline yaml as-is",
        },
        {
            "case": "motion_tighter_x0p5",
            "description": "all motion and birth covariances scaled by 0.5x",
            "motion_scale": 0.5,
        },
        {
            "case": "motion_looser_x2p0",
            "description": "all motion and birth covariances scaled by 2.0x",
            "motion_scale": 2.0,
        },
        {
            "case": "existence_conservative",
            "description": "lower birth and higher survival across classes",
            "survival_prob": 0.998,
            "birth_rate": 0.01,
        },
        {
            "case": "existence_loose",
            "description": "higher birth and lower survival across classes",
            "survival_prob": 0.990,
            "birth_rate": 0.04,
        },
        {
            "case": "birth_low_only",
            "description": "lower birth rate only, survival unchanged",
            "survival_prob": 0.995,
            "birth_rate": 0.01,
        },
        {
            "case": "birth_high_only",
            "description": "higher birth rate only, survival unchanged",
            "survival_prob": 0.995,
            "birth_rate": 0.04,
        },
        {
            "case": "survival_high_only",
            "description": "higher survival only, birth rate unchanged",
            "survival_prob": 0.998,
            "birth_rate": 0.02,
        },
        {
            "case": "survival_low_only",
            "description": "lower survival only, birth rate unchanged",
            "survival_prob": 0.990,
            "birth_rate": 0.02,
        },
        {
            "case": "sensor_kappa_low",
            "description": "lower clutter intensity kappa=0.005",
            "sensor_kappa": 0.005,
        },
        {
            "case": "sensor_kappa_high",
            "description": "higher clutter intensity kappa=0.020",
            "sensor_kappa": 0.020,
        },
    ]


def generate_case_configs(case_dir: Path, spec: Dict[str, object]) -> Dict[str, Path]:
    configs = motion_cfg_bundle()

    if "motion_scale" in spec:
        scale = float(spec["motion_scale"])
        scale_motion_covs(configs["person"], scale)
        scale_motion_covs(configs["biker"], scale)
        scale_motion_covs(configs["car"], scale)

    if "survival_prob" in spec or "birth_rate" in spec:
        survival_prob = float(spec.get("survival_prob", 0.995))
        birth_rate = float(spec.get("birth_rate", 0.02))
        set_existence_params(configs["person"], survival_prob, birth_rate)
        set_existence_params(configs["biker"], survival_prob, birth_rate)
        set_existence_params(configs["car"], survival_prob, birth_rate)

    if "sensor_kappa" in spec:
        set_sensor_kappa(configs["sensor"], float(spec["sensor_kappa"]))

    config_dir = case_dir / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)

    person_out = config_dir / "person.yaml"
    biker_out = config_dir / "biker.yaml"
    car_out = config_dir / "car.yaml"
    sensor_out = config_dir / "sensor.yaml"
    manifest_out = config_dir / "manifest.json"

    dump_yaml(person_out, configs["person"])
    dump_yaml(biker_out, configs["biker"])
    dump_yaml(car_out, configs["car"])
    dump_yaml(sensor_out, configs["sensor"])

    manifest = {
        "case": spec["case"],
        "description": spec["description"],
        "base_files": {
            "person": str(PERSON_CFG),
            "biker": str(BIKER_CFG),
            "car": str(CAR_CFG),
            "sensor": str(SENSOR_CFG),
        },
        "overrides": {
            k: v
            for k, v in spec.items()
            if k not in {"case", "description"}
        },
    }
    manifest_out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "person": person_out,
        "biker": biker_out,
        "car": car_out,
        "sensor": sensor_out,
    }


def build_inner_roslaunch(launch_args: List[str], timeout_sec: int) -> str:
    return " && ".join(
        [
            "source /opt/ros/noetic/setup.bash",
            "source /opt/sphd/devel/setup.bash",
            f"timeout {timeout_sec}s roslaunch mot17_tools {BASELINE_LAUNCH} " + " ".join(launch_args),
        ]
    )


def build_docker_command(inner: str, use_sudo: bool = False) -> List[str]:
    cmd: List[str] = []
    if use_sudo:
        cmd.extend(["sudo", "-S"])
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


def write_command_file(path: Path, cmd: List[str]) -> None:
    path.write_text(" ".join(q(part) for part in cmd) + "\n", encoding="utf-8")


def allowed_types_filter_seen(log_path: Path) -> bool:
    if not log_path.is_file():
        return False
    return "Allowed types filter: ['car']" in log_path.read_text(encoding="utf-8", errors="ignore")


def build_case_row(
    spec: Dict[str, object],
    profile: str,
    run_dir: Path,
    ospa_stats: Dict[str, Optional[float]],
    returncode: object,
    filter_seen: bool,
    ref_mean_all: Optional[float],
) -> Dict[str, object]:
    row: Dict[str, object] = {
        "case": spec["case"],
        "description": spec["description"],
        "profile": profile,
        "returncode": returncode,
        "allowed_types_filter_seen": filter_seen,
        "run_dir": str(run_dir),
    }
    for key in [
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
    ]:
        row[key] = ospa_stats.get(key)
    mean_all = row.get("mean_ospa_all")
    if isinstance(mean_all, (float, int)) and isinstance(ref_mean_all, (float, int)):
        row["delta_vs_reference_all"] = float(mean_all) - float(ref_mean_all)
    else:
        row["delta_vs_reference_all"] = None
    return row


def write_summary(out_dir: Path, rows: List[Dict[str, object]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.csv"
    with results_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    ranked = [
        row for row in rows
        if row.get("returncode") == 0 and isinstance(row.get("mean_ospa_all"), (float, int))
    ]
    ranked.sort(key=lambda row: float(row["mean_ospa_all"]))
    summary = {
        "best_case_by_mean_ospa_all": ranked[0] if ranked else None,
        "reference_case": next((row for row in rows if row["case"] == "reference"), None),
        "num_cases": len(rows),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def profile_settings(name: str) -> Tuple[int, int, float, int]:
    if name == "smoke":
        return 120, 10, 5.0, 120
    if name == "full":
        return 1050, 10, 5.0, 300
    raise ValueError(f"unknown profile: {name}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run baseline yaml sensitivity for the paper SPHD baseline.")
    parser.add_argument("--out-dir", required=True, help="output directory under runs/formal")
    parser.add_argument("--seq", default=str(DEFAULT_SEQ), help="MOT/SDD sequence directory")
    parser.add_argument("--profile", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--run", action="store_true", help="execute commands instead of only materializing them")
    parser.add_argument("--cases", default="", help="comma-separated subset of case names")
    parser.add_argument("--sudo", action="store_true", help="prefix Docker runner with sudo -S")
    parser.add_argument("--sudo-password-env", default="SPHD_SUDO_PASSWORD")
    args = parser.parse_args()

    if not DOCKER_RUNNER.is_file():
        raise SystemExit(f"missing Docker runner: {DOCKER_RUNNER}")

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_ctx = resolve_sequence_context(Path(args.seq))

    cases = build_cases()
    if args.cases:
        wanted = {item.strip() for item in args.cases.split(",") if item.strip()}
        cases = [case for case in cases if case["case"] in wanted]
        if not cases:
            raise SystemExit("no cases matched --cases")

    frame_end, publisher_rate, post_run_sleep_sec, timeout_sec = profile_settings(args.profile)
    sudo_password = (
        (os.environ.get(args.sudo_password_env, "") or None) if args.sudo else None
    )

    rows: List[Dict[str, object]] = []
    ref_mean_all: Optional[float] = None
    for spec in cases:
        case_name = str(spec["case"])
        case_dir = out_dir / case_name
        case_dir.mkdir(parents=True, exist_ok=True)
        configs = generate_case_configs(case_dir, spec)
        ospa_path = case_dir / "ospa.txt"
        log_path = case_dir / "run.log"

        launch_args = [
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
            "person_default_model_id:=1",
            "biker_default_model_id:=2",
            "car_default_model_id:=2",
            f"sensor_config_file:={host_to_container(configs['sensor'])}",
            f"person_motion_config_file:={host_to_container(configs['person'])}",
            f"biker_motion_config_file:={host_to_container(configs['biker'])}",
            f"car_motion_config_file:={host_to_container(configs['car'])}",
            f"ospa_filename:={host_to_container(ospa_path)}",
        ]
        inner = build_inner_roslaunch(launch_args, timeout_sec)
        cmd = build_docker_command(inner, use_sudo=args.sudo)
        write_command_file(case_dir / "command.sh.txt", cmd)

        returncode: object = ""
        if args.run:
            returncode = run_command(cmd, log_path, sudo_password, LLM_ROOT)

        ospa_stats = parse_ospa(ospa_path)
        filter_seen = allowed_types_filter_seen(log_path)
        if case_name == "reference" and isinstance(ospa_stats.get("mean_ospa_all"), (float, int)):
            ref_mean_all = float(ospa_stats["mean_ospa_all"])  # type: ignore[index]
        row = build_case_row(spec, args.profile, case_dir, ospa_stats, returncode, filter_seen, ref_mean_all)
        rows.append(row)
        print(f"{case_name}: mean_ospa_all={row['mean_ospa_all']} returncode={returncode}")

    if ref_mean_all is not None:
        for row in rows:
            mean_all = row.get("mean_ospa_all")
            if isinstance(mean_all, (float, int)):
                row["delta_vs_reference_all"] = float(mean_all) - ref_mean_all

    write_summary(out_dir, rows)
    print(f"wrote {out_dir / 'results.csv'}")
    print(f"wrote {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
