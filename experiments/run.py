#!/usr/bin/env python3
"""Paper-ordered entry point for SAMS-PHD experiments.

The default action is read-only: list experiments, show metadata, run
preflight checks, or print the exact command. Execution requires --execute.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List

import yaml


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "experiments" / "paper_manifest.yaml"
DOCKER_RUNNER = ROOT / "LLM_PHDmix" / "docker" / "noetic" / "run_container.sh"
CONTAINER_ROOT = Path("/workspace/SPHD")
PROMPT_IN_CONTAINER = (
    CONTAINER_ROOT / "experiments" / "prompts" / "scene_only_mode_descriptor_v1.txt"
)


def load_manifest() -> Dict[str, Any]:
    with MANIFEST_PATH.open("r", encoding="utf-8") as handle:
        manifest = yaml.safe_load(handle)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("experiments"), list):
        raise RuntimeError("invalid paper manifest: %s" % MANIFEST_PATH)
    return manifest


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def command_output(command: List[str]) -> str:
    try:
        result = subprocess.run(
            command,
            cwd=str(ROOT),
            text=True,
            capture_output=True,
            check=False,
        )
    except OSError:
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def experiments_by_id() -> Dict[str, Dict[str, Any]]:
    return {str(item["id"]): item for item in load_manifest()["experiments"]}


def print_list() -> int:
    items = sorted(experiments_by_id().values(), key=lambda item: int(item["order"]))
    for item in items:
        print("%02d  %-28s  %s" % (
            int(item["order"]), item["id"], item["paper_section"]
        ))
    return 0


def print_show(experiment_id: str) -> int:
    item = experiments_by_id().get(experiment_id)
    if item is None:
        raise SystemExit("unknown experiment id: %s" % experiment_id)
    print(yaml.safe_dump(item, sort_keys=False, allow_unicode=True).rstrip())
    return 0


def port_open(port: int) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.2)
    try:
        return sock.connect_ex(("127.0.0.1", port)) == 0
    finally:
        sock.close()


def iter_dataset_paths(value: Any) -> Iterable[Path]:
    if isinstance(value, str) and value.startswith("data/"):
        yield ROOT / value
    elif isinstance(value, list):
        for element in value:
            yield from iter_dataset_paths(element)
    elif isinstance(value, dict):
        for element in value.values():
            yield from iter_dataset_paths(element)


def preflight() -> int:
    manifest = load_manifest()
    checks: List[tuple[str, bool, str]] = []
    checks.append(("repo", ROOT.is_dir(), str(ROOT)))
    checks.append(("manifest", MANIFEST_PATH.is_file(), str(MANIFEST_PATH)))
    checks.append(("docker runner", DOCKER_RUNNER.is_file(), str(DOCKER_RUNNER)))
    docker_image = command_output([
        "docker", "image", "inspect", "sphd:noetic", "--format", "{{.Id}}"
    ])
    checks.append((
        "docker image",
        bool(docker_image),
        docker_image or "sphd:noetic unavailable (missing image or Docker permission)",
    ))
    checks.append(("neutral prompt", (ROOT / manifest["default_live_prompt"]).is_file(), manifest["default_live_prompt"]))
    checks.append(("roscore", port_open(11311), "127.0.0.1:11311"))

    seen = set()
    for experiment in manifest["experiments"]:
        for dataset in iter_dataset_paths(experiment):
            dataset = dataset.resolve()
            if dataset in seen:
                continue
            seen.add(dataset)
            checks.append(("dataset", dataset.is_dir(), str(dataset)))

    for label, ok, detail in checks:
        print("[%s] %-16s %s" % ("OK" if ok else "MISSING", label, detail))

    required_ok = all(ok for label, ok, _ in checks if label != "roscore")
    return 0 if required_ok else 2


def common_paths() -> Dict[str, str]:
    root = str(CONTAINER_ROOT)
    llm = str(CONTAINER_ROOT / "LLM_PHDmix")
    return {
        "root": root,
        "llm": llm,
        "mot17": root + "/data/MOT17/train/MOT17-04-FRCNN",
        "hyang": root + "/data/SDD_MOT/train/SDD-35s-hyang-video2-ped-biker",
        "nexus": root + "/data/SDD_MOT/train/SDD-35s-nexus-ann11-video3-ped-biker-car-f4050",
        "deathcircle": root + "/data/SDD_MOT/train/SDD-35s-deathCircle-video1-ped-biker-car-f12450",
    }


def prepare_replay_configs(
    out_dir: Path,
    birth_rate: float = 0.01,
    static_birth_rate: float = 0.0,
    write_files: bool = False,
) -> Dict[str, str]:
    """Return container paths for standardized (b=0.01, b_0=0) motion configs.

    When write_files=True (--execute), writes the standardized YAMLs into
    out_dir/configs/; in dry-run mode returns the target container paths without
    modifying the filesystem.
    """
    cfg_dir = out_dir / "configs"
    src_map = {
        "sensor": ROOT / "LLM_PHDmix/ros_ws/src/phd_sensor/config/range_bearing_sensor_sdd_person_biker_car.yaml",
        "person_grw": ROOT / "LLM_PHDmix/ros_ws/src/phd_filter/config/grw_motion_model_mot17_person_loose.yaml",
        "person_cv": ROOT / "LLM_PHDmix/ros_ws/src/phd_filter/config/const_vel_motion_model_mot17.yaml",
        "biker_cv": ROOT / "LLM_PHDmix/ros_ws/src/phd_filter/config/const_vel_motion_model_mot17_biker_medium.yaml",
        "biker_grw": ROOT / "LLM_PHDmix/ros_ws/src/phd_filter/config/grw_motion_model_mot17.yaml",
        "car_cv": ROOT / "LLM_PHDmix/ros_ws/src/phd_filter/config/const_vel_motion_model_mot17_car_tight.yaml",
        "car_static": ROOT / "LLM_PHDmix/ros_ws/src/phd_filter/config/static_motion_model.yaml",
    }
    if write_files:
        cfg_dir.mkdir(parents=True, exist_ok=True)
        for key, src_path in src_map.items():
            with src_path.open("r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle)
            if key == "car_static":
                data["birth_rate"] = float(static_birth_rate)
                data.setdefault("survival_prob", 1.0)
            elif key != "sensor":
                data["birth_rate"] = float(birth_rate)
            with (cfg_dir / f"{key}.yaml").open("w", encoding="utf-8") as handle:
                yaml.safe_dump(data, handle, sort_keys=False)
    rel_cfg_dir = cfg_dir.relative_to(ROOT.resolve())
    return {key: str(CONTAINER_ROOT / rel_cfg_dir / f"{key}.yaml") for key in src_map}


def base_args(experiment_id: str, frame_end: int, out_file: str) -> tuple[str, List[str]]:
    p = common_paths()
    common = [
        "sphd_root:=" + p["root"],
        "frame_start:=1",
        "frame_end:=%d" % frame_end,
        "loop:=false",
        "publisher_rate:=10",
        "post_run_sleep_sec:=5",
        "ospa_filename:=" + out_file,
    ]
    if experiment_id in ("cat1-controlled", "cat1-detector"):
        args = common + [
            "rviz:=false",
            "seq:=" + p["mot17"],
            "map_metric_file:=" + p["llm"] + "/ros_ws/src/mot17_tools/config/map_metric_mot17.yaml",
            "map_yaml:=" + p["llm"] + "/ros_ws/src/maps/empty_40x22_5/empty_40x22_5.yaml",
            "default_motion_model_id:=2",
            "dt:=0.0666666667",
            "measurement_dt:=0.0666666667",
        ]
        if experiment_id == "cat1-detector":
            args += [
                "measurement_source:=det_frontend",
                "det_file:=" + p["mot17"] + "/det/det.txt",
                "frontend_det_conf_min:=0.5",
                "sync_image_to_processed_frame:=true",
                "wait_for_processed_frame:=true",
            ]
        return "mot17_demo.launch", args

    if experiment_id == "cat2-two-class":
        return "sdd_multiclass_ped_biker.launch", common + [
            "rviz:=false",
            "seq:=" + p["hyang"],
            "map_width:=40.0",
            "map_height:=22.5",
            "map_yaml:=" + p["llm"] + "/ros_ws/src/maps/empty_40x22_5/empty_40x22_5.yaml",
            "person_default_model_id:=1",
            "biker_default_model_id:=2",
        ]

    if experiment_id == "cat3-car-only":
        return "sdd_nexus_car_only_multimode.launch", common + [
            "seq:=" + p["nexus"],
            "publish_image:=true",
            "car_default_model_id:=2",
        ]

    if experiment_id == "cat3-car-only-adaptation":
        return "sdd_nexus_multiclass_car_vlm.launch", common + [
            "seq:=" + p["nexus"],
            "publish_image:=true",
            "person_default_model_id:=1",
            "biker_default_model_id:=2",
            "car_default_model_id:=2",
        ]

    if experiment_id == "cat3-all-class":
        return "sdd_nexus_multiclass_all_vlm.launch", common + [
            "seq:=" + p["nexus"],
            "publish_image:=true",
            "person_default_model_id:=1",
            "biker_default_model_id:=2",
            "car_default_model_id:=2",
        ]

    raise SystemExit(
        "%s is an analysis/sweep experiment; use the runner shown by `show`" % experiment_id
    )


def condition_args(
    experiment_id: str,
    condition: str,
    vlm_model: str,
    container_out: Path,
) -> List[str]:
    prompt = str(PROMPT_IN_CONTAINER)
    out = str(container_out)
    if experiment_id in ("cat1-controlled", "cat1-detector", "cat2-two-class"):
        if condition == "baseline":
            return ["vlm_enabled:=false"]
        if condition == "live":
            live_args = [
                "vlm_enabled:=true",
                "vlm_model:=" + vlm_model,
                "vlm_api_key_env:=DASHSCOPE_API_KEY",
                "vlm_gate_enabled:=true",
            ]
            if experiment_id == "cat2-two-class":
                live_args += [
                    "vlm_person_log_csv:=" + out + "/vlm_selector_person.csv",
                    "vlm_biker_log_csv:=" + out + "/vlm_selector_biker.csv",
                ]
            else:
                live_args += ["vlm_log_csv:=" + out + "/vlm_selector.csv"]
            return live_args

    if experiment_id == "cat3-car-only":
        if condition == "baseline":
            return ["car_multimode_enabled:=false", "car_vlm_guidance_enabled:=false"]
        if condition == "uniform":
            return ["car_multimode_enabled:=true", "car_vlm_guidance_enabled:=false"]
        if condition == "live":
            return [
                "car_multimode_enabled:=true",
                "car_vlm_guidance_enabled:=true",
                "car_entropy_feedback_enabled:=true",
                "car_vlm_model:=" + vlm_model,
                "car_vlm_instruction_file:=" + prompt,
                "car_vlm_log_csv:=" + out + "/vlm_selector_car.csv",
                "car_vlm_mode_log_csv:=" + out + "/vlm_mode_car.csv",
                "car_entropy_log_csv:=" + out + "/entropy_car.csv",
            ]

    if experiment_id == "cat3-car-only-adaptation":
        if condition == "baseline":
            return ["car_multimode_enabled:=false", "car_vlm_guidance_enabled:=false"]
        if condition == "live":
            return [
                "car_multimode_enabled:=true",
                "car_vlm_guidance_enabled:=true",
                "car_entropy_feedback_enabled:=true",
                "car_vlm_model:=" + vlm_model,
                "car_vlm_instruction_file:=" + prompt,
                "car_vlm_log_csv:=" + out + "/vlm_selector_car.csv",
                "car_vlm_mode_log_csv:=" + out + "/vlm_mode_car.csv",
                "car_entropy_log_csv:=" + out + "/entropy_car.csv",
            ]

    if experiment_id == "cat3-all-class":
        if condition == "live":
            return [
                "vlm_model:=" + vlm_model,
                "person_vlm_instruction_file:=" + prompt,
                "biker_vlm_instruction_file:=" + prompt,
                "car_vlm_instruction_file:=" + prompt,
                "person_vlm_log_csv:=" + out + "/vlm_selector_person.csv",
                "person_vlm_mode_log_csv:=" + out + "/vlm_mode_person.csv",
                "person_entropy_log_csv:=" + out + "/entropy_person.csv",
                "biker_vlm_log_csv:=" + out + "/vlm_selector_biker.csv",
                "biker_vlm_mode_log_csv:=" + out + "/vlm_mode_biker.csv",
                "biker_entropy_log_csv:=" + out + "/entropy_biker.csv",
                "car_vlm_log_csv:=" + out + "/vlm_selector_car.csv",
                "car_vlm_mode_log_csv:=" + out + "/vlm_mode_car.csv",
                "car_entropy_log_csv:=" + out + "/entropy_car.csv",
            ]

    raise SystemExit("unsupported condition %r for %s" % (condition, experiment_id))


def build_command(args: argparse.Namespace) -> List[str]:
    if args.condition == "replay":
        if args.experiment != "cat3-all-class":
            raise SystemExit("replay dispatch is currently defined for cat3-all-class")
        scene = str(getattr(args, "scene", "nexus") or "nexus").strip().lower()
        if scene not in ("nexus", "deathcircle"):
            raise SystemExit("unsupported --scene %r for replay (expected nexus or deathCircle)" % scene)
        default_replay_src = (
            ROOT / "experiments/vlm_logs_sample/nexus_default_qwen38_flash"
            if scene == "nexus"
            else ROOT / "experiments/vlm_logs_sample/deathcircle_default_qwen38_flash"
        )
        replay_source = (
            Path(args.replay_source_dir).resolve()
            if args.replay_source_dir
            else default_replay_src.resolve()
        )
        if not replay_source.is_dir():
            raise SystemExit("replay source directory does not exist: %s" % replay_source)
        try:
            rel_replay = replay_source.relative_to(ROOT.resolve())
        except ValueError as exc:
            raise SystemExit("--replay-source-dir must be inside the repository") from exc

        host_out = Path(args.out_dir).resolve()
        try:
            rel_out = host_out.relative_to(ROOT.resolve())
        except ValueError as exc:
            raise SystemExit("--out-dir must be inside the repository") from exc

        container_out = CONTAINER_ROOT / rel_out
        container_replay = CONTAINER_ROOT / rel_replay
        frame_end = 20 if args.profile == "smoke" else 1050
        p = common_paths()
        seq_container = p["nexus"] if scene == "nexus" else p["deathcircle"]
        seq_host = ROOT / ("data/SDD_MOT/train/SDD-35s-nexus-ann11-video3-ped-biker-car-f4050" if scene == "nexus" else "data/SDD_MOT/train/SDD-35s-deathCircle-video1-ped-biker-car-f12450")

        # Resolve map metadata from auto_map if dataset is present locally; otherwise use container auto_map path
        map_width = 40.0
        map_height = 55.6 if scene == "nexus" else 52.8
        map_yaml_container = seq_container + "/auto_map/map_auto.yaml"
        metric_host = seq_host / "auto_map" / "map_metric_auto.yaml"
        if metric_host.is_file():
            metric = yaml.safe_load(metric_host.read_text(encoding="utf-8")) or {}
            map_width = float(metric.get("map_width", metric.get("width", map_width)))
            map_height = float(metric.get("map_height", metric.get("height", map_height)))
            myaml = Path(str(metric.get("map_yaml", "")))
            if myaml.name:
                map_yaml_container = seq_container + "/auto_map/" + myaml.name

        cfgs = prepare_replay_configs(
            host_out,
            birth_rate=float(getattr(args, "birth_rate", 0.01)),
            static_birth_rate=float(getattr(args, "static_birth_rate", 0.0)),
            write_files=bool(args.execute),
        )
        launch_args = [
            "sphd_root:=" + p["root"],
            "seq:=" + seq_container,
            "frame_start:=1",
            "frame_end:=%d" % frame_end,
            "map_width:=%.6g" % map_width,
            "map_height:=%.6g" % map_height,
            "map_yaml:=" + map_yaml_container,
            "dt:=0.0333333333",
            "publisher_rate:=10",
            "post_run_sleep_sec:=5",
            "loop:=false",
            "publish_image:=false",
            "rng_seed:=%d" % int(getattr(args, "rng_seed", 0)),
            "ospa_filename:=" + str(container_out / "ospa.txt"),
            "sensor_config_file:=" + cfgs["sensor"],
            "person_motion_config_file:=" + cfgs["person_grw"],
            "person_cv_motion_config_file:=" + cfgs["person_cv"],
            "biker_motion_config_file:=" + cfgs["biker_cv"],
            "biker_grw_motion_config_file:=" + cfgs["biker_grw"],
            "car_motion_config_file:=" + cfgs["car_cv"],
            "static_motion_config_file:=" + cfgs["car_static"],
            "person_default_model_id:=1",
            "biker_default_model_id:=2",
            "car_default_model_id:=2",
            "use_replay:=true",
            "replay_source_dir:=" + str(container_replay),
            "replay_mode:=" + str(getattr(args, "replay_mode", "scheduled")),
            "replay_min_subscribers:=3",
            "vlm_gate_enabled:=true",
            "vlm_gate_topic:=/vlm/decision_applied",
            "vlm_applied_topic:=/vlm/decision_applied",
            "person_vlm_mode_log_csv:=" + str(container_out / "vlm_mode_person.csv"),
            "biker_vlm_mode_log_csv:=" + str(container_out / "vlm_mode_biker.csv"),
            "car_vlm_mode_log_csv:=" + str(container_out / "vlm_mode_car.csv"),
        ]
        inner = " && ".join([
            "source /opt/ros/noetic/setup.bash",
            "source /opt/sphd/devel/setup.bash",
            "(rosparam delete /mot17_publisher_multiclass/allowed_types 2>/dev/null || true)",
            "timeout %ds roslaunch mot17_tools sdd_nexus_multiclass_all_vlm.launch %s" % (
                args.timeout_sec,
                " ".join(shlex.quote(item) for item in launch_args),
            ),
        ])
        cmd = ["bash", str(DOCKER_RUNNER), "bash", "-lc", inner]
        if args.sudo:
            cmd = ["sudo", "-E"] + cmd
        return cmd

    frame_end = 20 if args.profile == "smoke" else (
        1057 if args.experiment == "cat2-two-class" else 1050
    )
    host_out = Path(args.out_dir).resolve()
    try:
        rel_out = host_out.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise SystemExit("--out-dir must be inside the repository") from exc
    container_out = CONTAINER_ROOT / rel_out
    ospa_file = str(container_out / "ospa.txt")
    launch, launch_args = base_args(args.experiment, frame_end, ospa_file)
    launch_args += condition_args(args.experiment, args.condition, args.vlm_model, container_out)
    inner = " && ".join([
        "source /opt/ros/noetic/setup.bash",
        "source /opt/sphd/devel/setup.bash",
        "(rosparam delete /mot17_publisher_multiclass/allowed_types 2>/dev/null || true)",
        "timeout %ds roslaunch mot17_tools %s %s" % (
            args.timeout_sec,
            shlex.quote(launch),
            " ".join(shlex.quote(item) for item in launch_args),
        ),
    ])
    cmd = ["bash", str(DOCKER_RUNNER), "bash", "-lc", inner]
    if args.sudo:
        cmd = ["sudo", "-E"] + cmd
    return cmd


def command_action(args: argparse.Namespace) -> int:
    cmd = build_command(args)
    print(shlex.join(cmd))
    if not args.execute:
        return 0

    out_dir = Path(args.out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit("refusing to overwrite non-empty output directory: %s" % out_dir)
    if args.condition == "live" and not os.environ.get("DASHSCOPE_API_KEY", "").strip():
        raise SystemExit("live execution requires DASHSCOPE_API_KEY in the environment")
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_path = ROOT / "experiments/prompts/scene_only_mode_descriptor_v1.txt"
    git_commit = command_output(["git", "rev-parse", "HEAD"])
    git_status = command_output(["git", "status", "--porcelain=v1", "--untracked-files=all"])
    docker_image_id = command_output([
        "docker", "image", "inspect", "sphd:noetic", "--format", "{{.Id}}"
    ])
    provenance = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment": args.experiment,
        "condition": args.condition,
        "profile": args.profile,
        "manifest": str(MANIFEST_PATH.relative_to(ROOT)),
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "command": cmd,
        "git_commit": git_commit or None,
        "git_dirty": bool(git_status),
        "docker_image": "sphd:noetic",
        "docker_image_id": docker_image_id or None,
        "vlm_model": args.vlm_model if args.condition == "live" else None,
        "prompt": str(PROMPT_IN_CONTAINER) if args.condition == "live" else None,
        "prompt_sha256": sha256_file(prompt_path) if args.condition == "live" else None,
        "replay_source_dir": str(Path(args.replay_source_dir).resolve()) if args.replay_source_dir else None,
    }
    (out_dir / "run_manifest.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    log_name = "runner.log" if args.condition == "replay" else "run.log"
    with (out_dir / log_name).open("w", encoding="utf-8") as log:
        completed = subprocess.run(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
    return int(completed.returncode)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="subcommand", required=True)
    sub.add_parser("list", help="list experiments in manuscript order")
    show = sub.add_parser("show", help="show one manifest entry")
    show.add_argument("experiment")
    sub.add_parser("preflight", help="check local datasets, Docker runner, and prompt profiles")

    command = sub.add_parser("command", help="print a command; add --execute to run it")
    command.add_argument("experiment", choices=list(experiments_by_id()))
    command.add_argument("--condition", choices=["baseline", "uniform", "live", "replay"], required=True)
    command.add_argument("--profile", choices=["smoke", "paper"], default="smoke")
    command.add_argument("--out-dir", required=True)
    command.add_argument("--replay-source-dir")
    command.add_argument(
        "--scene",
        choices=["nexus", "deathCircle"],
        default="nexus",
        help="Target 3-class scene for cat3-all-class replay (nexus or deathCircle)",
    )
    command.add_argument(
        "--replay-mode",
        choices=["scheduled", "bootstrap_first", "init_only"],
        default="scheduled",
        help="Replay scheduling mode (default: scheduled arrival-frame-aligned)",
    )
    command.add_argument("--rng-seed", type=int, default=0, help="Particle filter RNG seed (default: 0)")
    command.add_argument("--birth-rate", type=float, default=0.01, help="Dynamic birth rate b (default: 0.01)")
    command.add_argument("--static-birth-rate", type=float, default=0.0, help="Static birth rate b_0 (default: 0.0)")
    command.add_argument(
        "--vlm-model",
        default=os.environ.get("VLM_MODEL", "qwen3.8-flash"),
        help="VLM model name for live runs (defaults to $VLM_MODEL or qwen3.8-flash)",
    )
    command.add_argument("--timeout-sec", type=int, default=300)
    command.add_argument("--sudo", action="store_true", help="run Docker through sudo -E")
    command.add_argument("--execute", action="store_true", help="execute after recording provenance")
    return parser


def main() -> int:
    args = make_parser().parse_args()
    if args.subcommand == "list":
        return print_list()
    if args.subcommand == "show":
        return print_show(args.experiment)
    if args.subcommand == "preflight":
        return preflight()
    if args.subcommand == "command":
        return command_action(args)
    raise AssertionError(args.subcommand)


if __name__ == "__main__":
    raise SystemExit(main())
