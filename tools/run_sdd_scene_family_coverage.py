#!/usr/bin/env python3
"""Run SAMS-PHD coverage experiments across SDD scene families."""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


ROOT = Path(__file__).resolve().parents[1]
LLM_ROOT = ROOT / "LLM_PHDmix"
DOCKER_RUNNER = LLM_ROOT / "docker" / "noetic" / "run_container.sh"
CONTAINER_ROOT = Path("/workspace/SPHD")
SDD_VIDEO = ROOT / "data" / "stanford_drone_dataset" / "video"
SDD_ANN = ROOT / "data" / "stanford_drone_dataset" / "annotations"
SDD_MOT = ROOT / "data" / "SDD_MOT" / "train"
ART_ROOT = ROOT / "runs" / "sdd_scene_family_coverage"


@dataclass(frozen=True)
class SceneCase:
    family: str
    video: str
    frame_start: int
    out_length: int
    seq_name: str


SCENES = [
    SceneCase("bookstore", "video2", 811, 1050, "SDD-35s-bookstore-video2-ped-biker-f811"),
    SceneCase("coupa", "video1", 1672, 1050, "SDD-35s-coupa-video1-ped-biker-f1672"),
    SceneCase("deathCircle", "video1", 11491, 1050, "SDD-35s-deathCircle-video1-ped-biker-f11491"),
    SceneCase("gates", "video3", 491, 1050, "SDD-35s-gates-video3-ped-biker-f491"),
    SceneCase("hyang", "video0", 5322, 1050, "SDD-35s-hyang-video0-ped-biker-f5322"),
    SceneCase("little", "video3", 5761, 1050, "SDD-35s-little-video3-ped-biker-f5761"),
    SceneCase("nexus", "video1", 11631, 1050, "SDD-35s-nexus-video1-ped-biker-f11631"),
    SceneCase("quad", "video1", 0, 509, "SDD-quad-video1-ped-biker-f0"),
]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    sudo_uid = os.environ.get("SUDO_UID")
    sudo_gid = os.environ.get("SUDO_GID")
    if sudo_uid and sudo_gid and os.geteuid() == 0:
        os.chown(path, int(sudo_uid), int(sudo_gid))


def host_to_container(path: Path) -> str:
    resolved = path.resolve()
    try:
        rel = resolved.relative_to(ROOT)
    except ValueError as exc:
        raise RuntimeError(f"path is outside repo root and cannot be mounted into container: {resolved}") from exc
    return str(CONTAINER_ROOT / rel)


def run_cmd(cmd: List[str], log_path: Path | None = None, timeout: int | None = None) -> int:
    if log_path is None:
        proc = subprocess.run(cmd, cwd=str(ROOT), text=True, timeout=timeout)
    else:
        ensure_dir(log_path.parent)
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.run(
                cmd,
                cwd=str(ROOT),
                text=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout,
            )
    return int(proc.returncode)


def convert_scene(scene: SceneCase, force: bool, extract_images: bool) -> Path:
    seq = SDD_MOT / scene.seq_name
    has_gt = seq.joinpath("gt", "gt.txt").is_file()
    has_images = any(seq.joinpath("img1").glob("*.jpg"))
    if has_gt and (has_images or not extract_images) and not force:
        return seq
    cmd = [
        "python3",
        str(ROOT / "LLM_PHDmix/ros_ws/src/mot17_tools/scripts/sdd_to_mot.py"),
        "--video",
        str(SDD_VIDEO / scene.family / scene.video / "video.mp4"),
        "--ann",
        str(SDD_ANN / scene.family / scene.video / "annotations.txt"),
        "--out-seq",
        str(seq),
        "--overwrite",
        "--frame-start",
        str(scene.frame_start),
        "--out-length",
        str(scene.out_length),
        "--stride",
        "1",
        "--classes",
        "Pedestrian,Biker",
    ]
    if not extract_images:
        cmd.append("--no-images")
    rc = run_cmd(cmd, ART_ROOT / "logs" / f"convert_{scene.family}.log", timeout=240)
    if rc != 0:
        raise RuntimeError(f"conversion failed for {scene.family}: {seq}")
    return seq


def parse_seq_stats(seq: Path) -> Dict[str, float]:
    gt = seq / "gt" / "gt.txt"
    frames = set()
    cls_counts: Dict[str, int] = {}
    with gt.open("r", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if len(row) < 8:
                continue
            frames.add(int(float(row[0])))
            cls = str(int(float(row[7])))
            cls_counts[cls] = cls_counts.get(cls, 0) + 1
    return {
        "gt_frames": float(max(frames) if frames else 0),
        "gt_rows_person": float(cls_counts.get("1", 0)),
        "gt_rows_biker": float(cls_counts.get("2", 0)),
    }


def load_seqinfo(seq: Path) -> Dict[str, str]:
    info: Dict[str, str] = {}
    with (seq / "seqinfo.ini").open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("[") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            info[key.strip()] = value.strip()
    return info


def load_metric_yaml(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            key, value = line.split(":", 1)
            out[key.strip()] = value.strip()
    return out


def ensure_seq_map(seq: Path, force: bool) -> Dict[str, object]:
    metric_path = seq / "auto_map" / "map_metric_auto.yaml"
    if not metric_path.is_file() or force:
        cmd = [
            "python3",
            str(ROOT / "LLM_PHDmix/ros_ws/src/mot17_tools/scripts/prepare_seq_map.py"),
            "--seq-path",
            str(seq),
        ]
        rc = run_cmd(cmd, ART_ROOT / "logs" / f"prepare_map_{seq.name}.log", timeout=240)
        if rc != 0:
            raise RuntimeError(f"map preparation failed for {seq}")
    metric = load_metric_yaml(metric_path)
    map_yaml_raw = metric.get("map_yaml", "")
    map_yaml = Path(map_yaml_raw)
    if not map_yaml.is_absolute():
        map_yaml = (metric_path.parent / map_yaml).resolve()
    seqinfo = load_seqinfo(seq)
    frame_rate = float(seqinfo.get("frameRate", "30") or 30.0)
    dt = (1.0 / frame_rate) if frame_rate > 0.0 else 0.0333333333
    return {
        "map_width": float(metric.get("map_width", metric.get("width", "40.0"))),
        "map_height": float(metric.get("map_height", metric.get("height", "30.0"))),
        "map_yaml": map_yaml,
        "dt": dt,
    }


def parse_ospa(path: Path) -> Dict[str, float]:
    header: List[str] | None = None
    rows: List[Dict[str, float]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith("# columns:"):
                header = line.split(":", 1)[1].strip().split()
                continue
            if line.startswith("#"):
                continue
            if header is None:
                continue
            values = line.split()
            if len(values) < len(header):
                continue
            rows.append({key: float(value) for key, value in zip(header, values)})
    if not rows:
        raise RuntimeError(f"no OSPA rows parsed from {path}")
    out = {"frames": float(len(rows))}
    for key in ["ospa_all", "ospa_person", "ospa_biker"]:
        vals = [row[key] for row in rows if key in row]
        out[f"mean_{key}"] = sum(vals) / len(vals) if vals else float("nan")
    out["mean_gt_n"] = sum(row.get("gt_n", 0.0) for row in rows) / len(rows)
    out["mean_est_n"] = sum(row.get("est_n", 0.0) for row in rows) / len(rows)
    return out


def roslaunch_scene(
    scene: SceneCase,
    seq: Path,
    seq_ctx: Dict[str, object],
    run_root: Path,
    timeout: int,
    sensor_config_file: Path | None,
    person_motion_config_file: Path | None,
    biker_motion_config_file: Path | None,
    publisher_rate: float,
    post_run_sleep_sec: float,
    birth_rate: float,
    num_particles_birth: int,
    num_particles_birth_per_measurement: int,
    frac_birth_measurement: float,
    person_default_model_id: int,
    biker_default_model_id: int,
    vlm_enabled: bool,
    vlm_start_frame: int,
    vlm_frame_stride: int,
    vlm_model: str,
    vlm_fallback_models: str,
    docker_sudo: bool,
) -> Dict[str, float]:
    case_dir = run_root / scene.family
    ensure_dir(case_dir)
    ospa = case_dir / "ospa.txt"
    log = case_dir / "roslaunch.log"
    extra_args = ""
    if sensor_config_file is not None:
        extra_args += f" sensor_config_file:='{host_to_container(sensor_config_file)}'"
    if person_motion_config_file is not None:
        extra_args += f" person_motion_config_file:='{host_to_container(person_motion_config_file)}'"
    if biker_motion_config_file is not None:
        extra_args += f" biker_motion_config_file:='{host_to_container(biker_motion_config_file)}'"
    vlm_arg = "true" if vlm_enabled else "false"
    if vlm_enabled:
        extra_args += (
            f" publish_image:=true"
            f" vlm_start_frame:={vlm_start_frame} vlm_frame_stride:={vlm_frame_stride}"
            f" vlm_min_hold_frames:={vlm_frame_stride} vlm_reapply_when_same:=true"
            f" vlm_model:='{vlm_model}' vlm_fallback_models:='{vlm_fallback_models}'"
            f" vlm_person_log_csv:='{host_to_container(case_dir / 'vlm_person.csv')}'"
            f" vlm_biker_log_csv:='{host_to_container(case_dir / 'vlm_biker.csv')}'"
        )
    shell = f"""
set -e
source /opt/ros/noetic/setup.bash
source /opt/sphd/devel/setup.bash
roslaunch /workspace/SPHD/LLM_PHDmix/ros_ws/src/mot17_tools/launch/sdd_multiclass_ped_biker.launch \\
  sphd_root:='{CONTAINER_ROOT}' \\
  seq:='{host_to_container(seq)}' \\
  frame_start:=1 frame_end:=-1 loop:=false rviz:=false publish_image:=false publish_empty_target_frame_marker:=true \\
  map_width:={seq_ctx['map_width']} map_height:={seq_ctx['map_height']} map_yaml:='{host_to_container(Path(str(seq_ctx['map_yaml'])))}' \\
  dt:={seq_ctx['dt']} publisher_rate:={publisher_rate} post_run_sleep_sec:={post_run_sleep_sec} \\
  person_default_model_id:={person_default_model_id} biker_default_model_id:={biker_default_model_id} \\
  vlm_enabled:={vlm_arg} ospa_peak_threshold:=1e-5 birth_rate:={birth_rate} \\
  num_particles_birth:={num_particles_birth} num_particles_birth_per_measurement:={num_particles_birth_per_measurement} \\
  frac_birth_measurement:={frac_birth_measurement}{extra_args} \\
  ospa_filename:='{host_to_container(ospa)}'
"""
    cmd = ["bash", str(DOCKER_RUNNER), "bash", "-lc", shell]
    if docker_sudo:
        cmd = ["sudo", "-E"] + cmd
    rc = run_cmd(cmd, log, timeout=timeout)
    stats: Dict[str, float] = {"returncode": float(rc)}
    if ospa.is_file():
        stats.update(parse_ospa(ospa))
    return stats


def roslaunch_scene_paramgen(
    scene: SceneCase,
    seq: Path,
    seq_ctx: Dict[str, object],
    run_root: Path,
    timeout: int,
    publisher_rate: float,
    post_run_sleep_sec: float,
    birth_rate: float,
    num_particles_birth: int,
    num_particles_birth_per_measurement: int,
    frac_birth_measurement: float,
    person_default_model_id: int,
    biker_default_model_id: int,
    use_vlm_param_init: bool,
    wait_for_vlm_init: bool,
    preserve_birth_rate: bool,
    apply_mode_params: bool,
    vlm_start_frame: int,
    vlm_frame_stride: int,
    vlm_model: str,
    vlm_timeout_sec: float,
    docker_sudo: bool,
) -> Dict[str, float]:
    case_dir = run_root / scene.family
    ensure_dir(case_dir)
    ospa = case_dir / "ospa.txt"
    log = case_dir / "roslaunch.log"
    bool_text = lambda value: "true" if value else "false"
    shell = f"""
set -e
source /opt/ros/noetic/setup.bash
source /opt/sphd/devel/setup.bash
roslaunch /workspace/SPHD/LLM_PHDmix/ros_ws/src/mot17_tools/launch/sdd_multiclass_ped_biker_paramgen.launch \\
  sphd_root:='{CONTAINER_ROOT}' \\
  seq:='{host_to_container(seq)}' \\
  frame_start:=1 frame_end:=-1 loop:=false rviz:=false publish_empty_target_frame_marker:=true \\
  map_width:={seq_ctx['map_width']} map_height:={seq_ctx['map_height']} map_yaml:='{host_to_container(Path(str(seq_ctx['map_yaml'])))}' \\
  dt:={seq_ctx['dt']} publisher_rate:={publisher_rate} post_run_sleep_sec:={post_run_sleep_sec} \\
  person_default_model_id:={person_default_model_id} biker_default_model_id:={biker_default_model_id} \\
  ospa_peak_threshold:=1e-5 birth_rate:={birth_rate} \\
  num_particles_birth:={num_particles_birth} num_particles_birth_per_measurement:={num_particles_birth_per_measurement} \\
  frac_birth_measurement:={frac_birth_measurement} \\
  use_vlm_param_init:={bool_text(use_vlm_param_init)} wait_for_vlm_init:={bool_text(wait_for_vlm_init)} \\
  preserve_birth_rate:={bool_text(preserve_birth_rate)} apply_mode_params:={bool_text(apply_mode_params)} \\
  publish_image:={bool_text(use_vlm_param_init)} vlm_start_frame:={vlm_start_frame} vlm_frame_stride:={vlm_frame_stride} \\
  vlm_min_hold_frames:={vlm_frame_stride} vlm_confidence_threshold:=0.0 vlm_model:='{vlm_model}' vlm_timeout_sec:={vlm_timeout_sec} \\
  ospa_filename:='{host_to_container(ospa)}' \\
  person_vlm_log_csv:='{host_to_container(case_dir / 'vlm_person.csv')}' \\
  biker_vlm_log_csv:='{host_to_container(case_dir / 'vlm_biker.csv')}' \\
  person_vlm_apply_log_csv:='{host_to_container(case_dir / 'vlm_apply_person.csv')}' \\
  biker_vlm_apply_log_csv:='{host_to_container(case_dir / 'vlm_apply_biker.csv')}'
"""
    cmd = ["bash", str(DOCKER_RUNNER), "bash", "-lc", shell]
    if docker_sudo:
        cmd = ["sudo", "-E"] + cmd
    rc = run_cmd(cmd, log, timeout=timeout)
    stats: Dict[str, float] = {"returncode": float(rc)}
    if ospa.is_file():
        stats.update(parse_ospa(ospa))
    return stats


def write_summary(rows: List[Dict[str, object]], run_root: Path, artifact_stem: str) -> None:
    ensure_dir(ART_ROOT / "data")
    fields = [
        "condition",
        "family",
        "video",
        "frame_start",
        "seq",
        "run_dir",
        "returncode",
        "frames",
        "gt_frames",
        "gt_rows_person",
        "gt_rows_biker",
        "mean_ospa_all",
        "mean_ospa_person",
        "mean_ospa_biker",
        "mean_gt_n",
        "mean_est_n",
    ]
    for path in [run_root / "summary.csv", ART_ROOT / "data" / f"{artifact_stem}_summary.csv"]:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    tex_lines = [
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"Scene family & Clip & Frames & Person rows & Biker rows & GT/frame & Mean OSPA \\",
        r"\midrule",
    ]
    for row in rows:
        mean_ospa = row.get("mean_ospa_all", "")
        mean_gt_n = row.get("mean_gt_n", "")
        ospa_text = "--" if mean_ospa == "" else f"{float(mean_ospa):.2f}"
        gt_text = "--" if mean_gt_n == "" else f"{float(mean_gt_n):.1f}"
        tex_lines.append(
            " & ".join(
                [
                    str(row["family"]),
                    f"{row['video']}:f{row['frame_start']}",
                    f"{int(float(row['gt_frames']))}",
                    f"{int(float(row['gt_rows_person']))}",
                    f"{int(float(row['gt_rows_biker']))}",
                    gt_text,
                    ospa_text,
                ]
            )
            + r" \\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (ART_ROOT / "data" / f"{artifact_stem}_table.tex").write_text(
        "\n".join(tex_lines) + "\n", encoding="utf-8"
    )
    for row in rows:
        family = str(row["family"])
        src = Path(str(row["run_dir"])) / "ospa.txt"
        if src.is_file():
            shutil.copy2(src, ART_ROOT / "data" / f"ospa_{artifact_stem}_{family}.txt")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-convert", action="store_true")
    parser.add_argument("--force-map", action="store_true")
    parser.add_argument("--skip-runs", action="store_true")
    parser.add_argument("--extract-images", action="store_true", help="Extract SDD image frames for live VLM runs")
    parser.add_argument("--timeout-sec", type=int, default=240)
    parser.add_argument("--scene", action="append", default=[], help="Restrict runs to one or more scene family names")
    parser.add_argument("--condition", default="fixed", help="Condition label stored in the summary CSV")
    parser.add_argument(
        "--launch-kind",
        choices=["fixed", "paramgen"],
        default="fixed",
        help="Use the original fixed/single-selector launch or the full SAMS-PHD paramgen launch",
    )
    parser.add_argument("--artifact-stem", default="sdd_scene_family_coverage", help="Stem for copied artifact files")
    parser.add_argument("--docker-sudo", action="store_true", help="Prefix Docker runner commands with sudo -E")
    parser.add_argument("--sensor-config-file", default="", help="Override sensor config yaml")
    parser.add_argument("--person-motion-config-file", default="", help="Override person motion config yaml")
    parser.add_argument("--biker-motion-config-file", default="", help="Override biker motion config yaml")
    parser.add_argument("--person-default-model-id", type=int, default=1)
    parser.add_argument("--biker-default-model-id", type=int, default=2)
    parser.add_argument("--publisher-rate", type=float, default=10.0)
    parser.add_argument("--post-run-sleep-sec", type=float, default=5.0)
    parser.add_argument("--birth-rate", type=float, default=0.01)
    parser.add_argument("--num-particles-birth", type=int, default=50)
    parser.add_argument("--num-particles-birth-per-measurement", type=int, default=10)
    parser.add_argument("--frac-birth-measurement", type=float, default=0.3)
    parser.add_argument("--vlm-enabled", action="store_true")
    parser.add_argument("--vlm-start-frame", type=int, default=2)
    parser.add_argument("--vlm-frame-stride", type=int, default=598)
    parser.add_argument("--vlm-model", default="qwen3.8-flash")
    parser.add_argument("--vlm-fallback-models", default="")
    parser.add_argument("--vlm-timeout-sec", type=float, default=60.0)
    parser.add_argument("--no-wait-for-vlm-init", action="store_true")
    parser.add_argument("--allow-vlm-birth-rate", action="store_true")
    parser.add_argument("--no-apply-mode-params", action="store_true")
    args = parser.parse_args()

    ensure_dir(ART_ROOT)
    run_root = ROOT / "runs" / "formal" / f"{time.strftime('%Y%m%d_%H%M%S')}_sdd_scene_family_coverage_{args.condition}"
    ensure_dir(run_root)

    selected = set(args.scene)
    scenes = [scene for scene in SCENES if not selected or scene.family in selected]
    if selected and len(scenes) != len(selected):
        missing = sorted(selected.difference({scene.family for scene in scenes}))
        raise RuntimeError(f"unknown scene family names: {', '.join(missing)}")

    sensor_config_file = Path(args.sensor_config_file).resolve() if args.sensor_config_file else None
    person_motion_config_file = Path(args.person_motion_config_file).resolve() if args.person_motion_config_file else None
    biker_motion_config_file = Path(args.biker_motion_config_file).resolve() if args.biker_motion_config_file else None

    rows: List[Dict[str, object]] = []
    for scene in scenes:
        seq = convert_scene(scene, force=args.force_convert, extract_images=args.extract_images or args.vlm_enabled)
        seq_ctx = ensure_seq_map(seq, force=args.force_map)
        row: Dict[str, object] = {
            "condition": args.condition,
            "family": scene.family,
            "video": scene.video,
            "frame_start": scene.frame_start,
            "seq": str(seq.relative_to(ROOT)),
            "run_dir": str((run_root / scene.family).relative_to(ROOT)),
        }
        row.update(parse_seq_stats(seq))
        if args.skip_runs:
            row.update({"returncode": "", "frames": "", "mean_ospa_all": "", "mean_ospa_person": "", "mean_ospa_biker": "", "mean_gt_n": "", "mean_est_n": ""})
        else:
            if args.launch_kind == "paramgen":
                row.update(
                    roslaunch_scene_paramgen(
                        scene,
                        seq,
                        seq_ctx,
                        run_root,
                        timeout=args.timeout_sec,
                        publisher_rate=args.publisher_rate,
                        post_run_sleep_sec=args.post_run_sleep_sec,
                        birth_rate=args.birth_rate,
                        num_particles_birth=args.num_particles_birth,
                        num_particles_birth_per_measurement=args.num_particles_birth_per_measurement,
                        frac_birth_measurement=args.frac_birth_measurement,
                        person_default_model_id=args.person_default_model_id,
                        biker_default_model_id=args.biker_default_model_id,
                        use_vlm_param_init=args.vlm_enabled,
                        wait_for_vlm_init=args.vlm_enabled and not args.no_wait_for_vlm_init,
                        preserve_birth_rate=not args.allow_vlm_birth_rate,
                        apply_mode_params=not args.no_apply_mode_params,
                        vlm_start_frame=args.vlm_start_frame,
                        vlm_frame_stride=args.vlm_frame_stride,
                        vlm_model=args.vlm_model,
                        vlm_timeout_sec=args.vlm_timeout_sec,
                        docker_sudo=args.docker_sudo,
                    )
                )
            else:
                row.update(
                    roslaunch_scene(
                        scene,
                        seq,
                        seq_ctx,
                        run_root,
                        timeout=args.timeout_sec,
                        sensor_config_file=sensor_config_file,
                        person_motion_config_file=person_motion_config_file,
                        biker_motion_config_file=biker_motion_config_file,
                        publisher_rate=args.publisher_rate,
                        post_run_sleep_sec=args.post_run_sleep_sec,
                        birth_rate=args.birth_rate,
                        num_particles_birth=args.num_particles_birth,
                        num_particles_birth_per_measurement=args.num_particles_birth_per_measurement,
                        frac_birth_measurement=args.frac_birth_measurement,
                        person_default_model_id=args.person_default_model_id,
                        biker_default_model_id=args.biker_default_model_id,
                        vlm_enabled=args.vlm_enabled,
                        vlm_start_frame=args.vlm_start_frame,
                        vlm_frame_stride=args.vlm_frame_stride,
                        vlm_model=args.vlm_model,
                        vlm_fallback_models=args.vlm_fallback_models,
                        docker_sudo=args.docker_sudo,
                    )
                )
        rows.append(row)
        write_summary(rows, run_root, args.artifact_stem)

    print(run_root)
    print(ART_ROOT / "data" / f"{args.artifact_stem}_summary.csv")


if __name__ == "__main__":
    main()
