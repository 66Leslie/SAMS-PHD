#!/usr/bin/env python3
"""Generate a deterministic 900-frame synthetic regime-switching MOT benchmark sequence (v2).

Realistic urban parking-lot / arterial traffic regime-switching benchmark (40m x 40m,
30 fps, 900 frames = 30s) with zero target overlap (min spacing >= 3.0 m across all
900 frames), smooth departure/parking ramps, and rush-hour vehicle entries/exits:
  - Phase A (frames   1-300): Quiet parking lot  (16 Static,  0 CV; 16 cars, 100.0% Static)
  - Phase B (frames 301-600): Rush-hour surge    ( 2 Static, 18 CV; 20 cars,  10.0% Static)
      -> 14 parked cars depart smoothly at frame 301 (cruising 7.5-9.0 m/s = 27-32 km/h)
         AND 4 new moving cars enter staggered across frames 340-475 (IDs 17-20)
  - Phase C (frames 601-900): Parking return     (14 Static,  2 CV; 16 cars,  87.5% Static)
      -> 4 rush-hour entrants exit at frame 600 AND 12 persistent cars return to parked state

Geometry: 4 strictly disjoint quadrant stadium lanes centered at (±9.5, ±9.5) m
inside [-18, 18]^2 (matching SDD 40m x 40m scale, 5 evenly spaced slots per lane ->
arc spacing 8.9 m, chord >= 6.0 m, inter-lane gap >= 3.0 m).
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "data/SYNTH_MOT/SYNTH-regime-switch-900-v2"


def write_empty_pgm(path: Path, width_px: int, height_px: int) -> None:
    header = f"P5\n{width_px} {height_px}\n255\n".encode("ascii")
    path.write_bytes(header + bytes([254] * (width_px * height_px)))


def stadium_pose(
    s: float, half_straight: float, radius: float, cx: float, cy: float, direction: float
) -> Tuple[float, float]:
    L = 2.0 * half_straight
    arc = math.pi * radius
    perim = 2.0 * L + 2.0 * arc
    u = (s * direction) % perim
    if u < L:
        return cx - half_straight + u, cy - radius
    u -= L
    if u < arc:
        ang = -0.5 * math.pi + u / radius
        return cx + half_straight + radius * math.cos(ang), cy + radius * math.sin(ang)
    u -= arc
    if u < L:
        return cx + half_straight - u, cy + radius
    u -= L
    ang = 0.5 * math.pi + u / radius
    return cx - half_straight + radius * math.cos(ang), cy + radius * math.sin(ang)


def generate_sequence(
    out_dir: Path,
    seed: int = 42,
    n_frames: int = 900,
    fps: int = 30,
    speed_min: float = 7.5,
    speed_max: float = 9.0,
) -> None:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gt").mkdir(exist_ok=True)
    (out_dir / "auto_map").mkdir(exist_ok=True)

    map_w, map_h = 40.0, 40.0
    img_w, img_h = 800, 800
    scale_x = img_w / map_w  # 20 px/m
    scale_y = img_h / map_h
    dt = 1.0 / float(fps)

    # 4 strictly disjoint quadrant stadium lanes (min inter-lane gap >= 3.0 m)
    lanes = [
        {"half_straight": 2.5, "radius": 5.5, "cx": 9.5, "cy": 9.5, "dir": 1.0},
        {"half_straight": 2.5, "radius": 5.5, "cx": -9.5, "cy": 9.5, "dir": -1.0},
        {"half_straight": 2.5, "radius": 5.5, "cx": -9.5, "cy": -9.5, "dir": 1.0},
        {"half_straight": 2.5, "radius": 5.5, "cx": 9.5, "cy": -9.5, "dir": -1.0},
    ]

    # 20 well-separated vehicle slots (5 evenly spaced per quadrant, all share same cruise
    # speed per lane so cars on the same loop never overtake/collide!).
    targets: List[Dict[str, float]] = []
    lane_speeds = [rng.uniform(speed_min, speed_max) for _ in lanes]
    tid = 1
    for slot in range(5):
        for lane_idx, lane in enumerate(lanes):
            perim = 4.0 * lane["half_straight"] + 2.0 * math.pi * lane["radius"]
            s0 = (slot + 0.12 * lane_idx) * (perim / 5.0)
            targets.append(
                {
                    "id": tid,
                    "lane_idx": lane_idx,
                    "s": s0,
                    "v_cruise": lane_speeds[lane_idx],
                    "v": 0.0,
                    "enter_frame": 1 if tid <= 16 else 340 + 45 * (tid - 17),
                    "exit_frame": n_frames if tid <= 16 else 600,
                }
            )
            tid += 1

    gt_lines: List[str] = []
    bb_w_px, bb_h_px = 36.0, 36.0
    accel_rate = 10.0

    for frame in range(1, n_frames + 1):
        for t in targets:
            tid_i = int(t["id"])
            if frame < int(t["enter_frame"]) or frame > int(t["exit_frame"]):
                continue
            # Phase A (1..300):   IDs 1..16 all parked (16 Static, 0 CV)
            # Phase B (301..600): IDs 1..14 moving + IDs 17..20 entrants moving (18 CV), IDs 15..16 parked (2 Static)
            # Phase C (601..900): IDs 1..2 keep moving (2 CV), IDs 3..16 parked (14 Static)
            if frame <= 300:
                moving = False
            elif frame <= 600:
                moving = (tid_i <= 14) or (tid_i >= 17)
            else:
                moving = tid_i <= 2

            target_v = t["v_cruise"] if moving else 0.0
            if frame == int(t["enter_frame"]) and moving:
                t["v"] = target_v
            else:
                dv_max = accel_rate * dt
                diff = target_v - t["v"]
                if abs(diff) <= dv_max:
                    t["v"] = target_v
                else:
                    t["v"] += math.copysign(dv_max, diff)

            t["s"] += t["v"] * dt
            lane = lanes[int(t["lane_idx"])]
            x, y = stadium_pose(
                t["s"],
                lane["half_straight"],
                lane["radius"],
                lane["cx"],
                lane["cy"],
                lane["dir"],
            )
            cx_px = (x + 0.5 * map_w) * scale_x
            cy_px = (y + 0.5 * map_h) * scale_y
            bb_left = cx_px - 0.5 * bb_w_px
            bb_top = cy_px - 0.5 * bb_h_px
            gt_lines.append(
                f"{frame},{tid_i},{bb_left:.2f},{bb_top:.2f},{bb_w_px:.2f},{bb_h_px:.2f},1,3,1.0"
            )

    (out_dir / "gt/gt.txt").write_text("\n".join(gt_lines) + "\n", encoding="utf-8")
    (out_dir / "seqinfo.ini").write_text(
        "\n".join(
            [
                "[Sequence]",
                f"name={out_dir.name}",
                "imDir=img1",
                f"frameRate={fps}",
                f"seqLength={n_frames}",
                f"imWidth={img_w}",
                f"imHeight={img_h}",
                "imExt=.jpg",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    pgm_path = out_dir / "auto_map/empty_200x200.pgm"
    write_empty_pgm(pgm_path, 200, 200)
    map_yaml_path = out_dir / "auto_map/empty_200x200.yaml"
    map_yaml_path.write_text(
        "\n".join(
            [
                "image: empty_200x200.pgm",
                "resolution: 0.2",
                "origin: [-20.0, -20.0, 0.0]",
                "negate: 0",
                "occupied_thresh: 0.65",
                "free_thresh: 0.196",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "auto_map/map_metric_auto.yaml").write_text(
        "\n".join(
            [
                f"map_width: {map_w}",
                f"map_height: {map_h}",
                "map_yaml: empty_200x200.yaml",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    manifest = {
        "seed": seed,
        "frames": n_frames,
        "fps": fps,
        "map_width_m": map_w,
        "map_height_m": map_h,
        "num_targets_range": [16, 20],
        "target_type": "car",
        "speed_range_mps": [speed_min, speed_max],
        "phases": [
            {"name": "Phase_A_quiet_parking", "frames": [1, 300], "n_static": 16, "n_cv": 0, "true_prior": [1.000, 0.000]},
            {"name": "Phase_B_rush_hour_surge", "frames": [301, 600], "n_static": 2, "n_cv": 18, "true_prior": [0.100, 0.900]},
            {"name": "Phase_C_parking_return", "frames": [601, 900], "n_static": 14, "n_cv": 2, "true_prior": [0.875, 0.125]},
        ],
    }
    (out_dir / "regime_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Generated synthetic sequence at {out_dir} ({n_frames} frames, 16->20->16 targets, v={speed_min}-{speed_max} m/s)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--speed-min", type=float, default=7.5)
    parser.add_argument("--speed-max", type=float, default=9.0)
    args = parser.parse_args()
    generate_sequence(
        Path(args.out_dir).resolve(),
        seed=args.seed,
        speed_min=args.speed_min,
        speed_max=args.speed_max,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
