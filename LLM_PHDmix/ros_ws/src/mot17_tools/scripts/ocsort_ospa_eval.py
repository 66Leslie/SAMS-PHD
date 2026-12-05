#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import types
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment


REPO_ROOT = Path(__file__).resolve().parents[5]
THIRD_PARTY_ROOT = REPO_ROOT / "third_party" / "ocsort_min"
if str(THIRD_PARTY_ROOT) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY_ROOT))


def _install_filterpy_shim() -> None:
    try:
        import filterpy.common  # type: ignore  # noqa: F401
        import filterpy.stats  # type: ignore  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    filterpy_mod = types.ModuleType("filterpy")
    common_mod = types.ModuleType("filterpy.common")
    stats_mod = types.ModuleType("filterpy.stats")

    def reshape_z(z, dim_z: int, ndim: int):
        arr = np.asarray(z)
        if ndim == 1:
            return arr.reshape(dim_z)
        return arr.reshape(dim_z, 1)

    def pretty_str(label: str, value) -> str:
        return f"{label} = {value}"

    def logpdf(x, mean=None, cov=1.0, allow_singular: bool = True) -> float:
        vec = np.asarray(x, dtype=float).reshape(-1)
        mu = np.zeros_like(vec) if mean is None else np.asarray(mean, dtype=float).reshape(-1)
        sigma = np.asarray(cov, dtype=float)
        if sigma.ndim == 0:
            sigma = np.array([[float(sigma)]], dtype=float)
        elif sigma.ndim == 1:
            sigma = np.diag(sigma)

        diff = vec - mu
        if allow_singular:
            inv = np.linalg.pinv(sigma)
            sign, logdet = np.linalg.slogdet(sigma)
            if sign <= 0:
                eigvals = np.linalg.eigvalsh(sigma)
                positive = eigvals[eigvals > 1e-15]
                logdet = float(np.log(positive).sum()) if positive.size else -math.inf
        else:
            inv = np.linalg.inv(sigma)
            sign, logdet = np.linalg.slogdet(sigma)
            if sign <= 0:
                raise np.linalg.LinAlgError("covariance matrix must be positive definite")
        mahal = float(diff.T @ inv @ diff)
        dim = max(1, vec.size)
        return float(-0.5 * (dim * math.log(2.0 * math.pi) + logdet + mahal))

    common_mod.reshape_z = reshape_z
    common_mod.pretty_str = pretty_str
    stats_mod.logpdf = logpdf
    filterpy_mod.common = common_mod
    filterpy_mod.stats = stats_mod
    sys.modules.setdefault("filterpy", filterpy_mod)
    sys.modules.setdefault("filterpy.common", common_mod)
    sys.modules.setdefault("filterpy.stats", stats_mod)


_install_filterpy_shim()

from ocsort_tracker.ocsort import OCSort  # type: ignore  # noqa: E402


CLASS_ID_TO_NAME = {1: "person", 2: "biker", 3: "car"}
CLASS_ORDER = ["person", "biker", "car"]


def load_seqinfo(seq_path: Path) -> Dict[str, str]:
    info: Dict[str, str] = {}
    with (seq_path / "seqinfo.ini").open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("[") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            info[key.strip()] = value.strip()
    return info


def load_map_metric(seq_path: Path) -> Dict[str, float]:
    metric_path = seq_path / "auto_map" / "map_metric_auto.yaml"
    with metric_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise RuntimeError(f"invalid map metric yaml: {metric_path}")
    return {
        "map_width": float(raw["map_width"]),
        "map_height": float(raw["map_height"]),
    }


def load_sensor_config(sensor_config_path: Path) -> Dict[str, object]:
    with sensor_config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise RuntimeError(f"invalid sensor config yaml: {sensor_config_path}")
    return raw


def load_gt_boxes(seq_path: Path, frame_end: int) -> Dict[int, Dict[str, List[np.ndarray]]]:
    gt_path = seq_path / "gt" / "gt.txt"
    data: Dict[int, Dict[str, List[np.ndarray]]] = {}
    with gt_path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if len(row) < 8:
                continue
            frame = int(float(row[0]))
            if frame < 1 or frame > frame_end:
                continue
            x = float(row[2])
            y = float(row[3])
            w = float(row[4])
            h = float(row[5])
            cls_id = int(float(row[7]))
            cls_name = CLASS_ID_TO_NAME.get(cls_id)
            if cls_name is None:
                continue
            data.setdefault(frame, {k: [] for k in CLASS_ORDER})
            data[frame][cls_name].append(np.array([x, y, x + w, y + h], dtype=float))
    return data


def load_det_boxes(det_path: Path, frame_end: int, det_conf_min: float) -> Dict[int, Dict[str, List[np.ndarray]]]:
    data: Dict[int, Dict[str, List[np.ndarray]]] = {}
    with det_path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if len(row) < 6:
                continue
            try:
                frame = int(float(row[0]))
                conf = float(row[6]) if len(row) > 6 else 1.0
                cls_id = int(float(row[7])) if len(row) > 7 else 1
                x = float(row[2])
                y = float(row[3])
                w = float(row[4])
                h = float(row[5])
            except ValueError:
                continue
            if frame < 1 or frame > frame_end or conf < det_conf_min:
                continue
            cls_name = CLASS_ID_TO_NAME.get(cls_id)
            if cls_name is None:
                continue
            data.setdefault(frame, {k: [] for k in CLASS_ORDER})
            data[frame][cls_name].append(np.array([x, y, x + w, y + h], dtype=float))
    return data


def bbox_center_to_map_xy(box: Sequence[float], img_w: float, img_h: float, map_width: float, map_height: float) -> np.ndarray:
    cx_pix = 0.5 * (float(box[0]) + float(box[2]))
    cy_pix = 0.5 * (float(box[1]) + float(box[3]))
    scale_x = img_w / map_width
    scale_y = img_h / map_height
    x = cx_pix / scale_x - 0.5 * map_width
    y = cy_pix / scale_y - 0.5 * map_height
    return np.array([x, y], dtype=float)


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def parse_angle_value(value: object) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        raw = value.strip()
        if raw.startswith("deg(") and raw.endswith(")"):
            return math.radians(float(raw[4:-1]))
        if raw.startswith("rad(") and raw.endswith(")"):
            return float(raw[4:-1])
        return float(raw)
    raise ValueError(f"unsupported angle value: {value!r}")


def parse_det_prob_curve(sensor_cfg: Dict[str, object]) -> List[Tuple[float, float]]:
    raw = sensor_cfg.get("det_prob", [])
    curve: List[Tuple[float, float]] = []
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            if "range" not in item or "prob" not in item:
                continue
            curve.append((float(item["range"]), clamp(float(item["prob"]), 0.0, 1.0)))
    curve.sort(key=lambda x: x[0])
    return curve


def interp_det_prob(curve: Sequence[Tuple[float, float]], r: float) -> float:
    if not curve:
        return 1.0
    if r <= curve[0][0]:
        return curve[0][1]
    if r >= curve[-1][0]:
        return curve[-1][1]
    for idx in range(len(curve) - 1):
        r0, p0 = curve[idx]
        r1, p1 = curve[idx + 1]
        if r0 <= r <= r1:
            frac = 0.0 if abs(r1 - r0) < 1e-12 else (r - r0) / (r1 - r0)
            return p0 + frac * (p1 - p0)
    return curve[-1][1]


def make_noisy_detections(
    boxes: Sequence[np.ndarray],
    *,
    img_w: float,
    img_h: float,
    map_width: float,
    map_height: float,
    rng: random.Random,
    bbox_jitter_px: float,
    miss_rate_scale: float,
    det_prob_curve: Sequence[Tuple[float, float]],
) -> np.ndarray:
    dets: List[List[float]] = []
    for box in boxes:
        x1, y1, x2, y2 = [float(v) for v in box]
        w = max(1e-6, x2 - x1)
        h = max(1e-6, y2 - y1)
        cx = x1 + 0.5 * w
        cy = y1 + 0.5 * h
        if bbox_jitter_px > 0.0:
            cx += rng.gauss(0.0, bbox_jitter_px)
            cy += rng.gauss(0.0, bbox_jitter_px)

        map_xy = bbox_center_to_map_xy(
            [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h],
            img_w,
            img_h,
            map_width,
            map_height,
        )
        r = float(np.linalg.norm(map_xy))
        p_det = clamp(interp_det_prob(det_prob_curve, r), 0.0, 1.0)
        p_miss = clamp((1.0 - p_det) * miss_rate_scale, 0.0, 1.0)
        if rng.random() < p_miss:
            continue

        dets.append([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h, 1.0])

    if not dets:
        return np.empty((0, 5), dtype=float)
    return np.asarray(dets, dtype=float)


def ospa_distance(points_a: List[np.ndarray], points_b: List[np.ndarray], cutoff: float = 10.0, order: int = 1) -> float:
    m = len(points_a)
    n = len(points_b)
    if m == 0 and n == 0:
        return 0.0
    if m == 0 or n == 0:
        return cutoff

    a = np.stack(points_a, axis=0)
    b = np.stack(points_b, axis=0)
    dists = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    dists = np.minimum(dists, cutoff)

    rows, cols = linear_sum_assignment(dists)
    match_cost = float(dists[rows, cols].sum())
    card = max(m, n)
    penalty = (card - min(m, n)) * (cutoff ** order)
    total = (match_cost ** order if order != 1 else match_cost) + penalty
    return float((total / card) ** (1.0 / order))


def write_ospa_log(path: Path, rows: List[Dict[str, float]]) -> None:
    columns = [
        "time_sec",
        "frame",
        "ospa_all",
        "ospa_person",
        "ospa_biker",
        "ospa_car",
        "gt_n",
        "est_n",
    ]
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# columns: " + " ".join(columns) + "\n")
        for row in rows:
            handle.write(
                "{time_sec:.9f} {frame:d} {ospa_all:.9f} {ospa_person:.9f} {ospa_biker:.9f} {ospa_car:.9f} {gt_n:d} {est_n:d}\n".format(
                    **row
                )
            )


def mean(vals: Sequence[float]) -> float:
    return float(sum(vals) / len(vals)) if vals else float("nan")


def run_tracker(
    seq_path: Path,
    out_dir: Path,
    frame_end: int,
    det_thresh: float,
    max_age: int,
    min_hits: int,
    iou_threshold: float,
    delta_t: int,
    inertia: float,
    det_input_mode: str,
    det_file: Path | None,
    det_conf_min: float,
    sensor_config_path: Path | None,
    bbox_jitter_px: float,
    miss_rate_scale: float,
    seed: int,
) -> Dict[str, object]:
    seqinfo = load_seqinfo(seq_path)
    img_w = float(seqinfo["imWidth"])
    img_h = float(seqinfo["imHeight"])
    metric = load_map_metric(seq_path)
    map_width = metric["map_width"]
    map_height = metric["map_height"]
    sensor_cfg = load_sensor_config(sensor_config_path) if sensor_config_path else {}
    det_prob_curve = parse_det_prob_curve(sensor_cfg) if sensor_cfg else [(0.0, 1.0), (60.0, 1.0)]
    rng = random.Random(seed)

    gt_boxes = load_gt_boxes(seq_path, frame_end)
    det_boxes: Dict[int, Dict[str, List[np.ndarray]]] = {}
    if det_input_mode.startswith("det_txt"):
        if det_file is None:
            raise RuntimeError("--det-file is required for det_txt modes")
        det_boxes = load_det_boxes(det_file, frame_end, det_conf_min)
    trackers = {
        cls: OCSort(
            det_thresh=det_thresh,
            max_age=max_age,
            min_hits=min_hits,
            iou_threshold=iou_threshold,
            delta_t=delta_t,
            inertia=inertia,
        )
        for cls in CLASS_ORDER
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    track_rows: List[List[object]] = []
    ospa_rows: List[Dict[str, float]] = []
    class_ospa_values: Dict[str, List[float]] = {cls: [] for cls in CLASS_ORDER}

    for frame in range(1, frame_end + 1):
        frame_gt = gt_boxes.get(frame, {k: [] for k in CLASS_ORDER})
        frame_det = det_boxes.get(frame, {k: [] for k in CLASS_ORDER})
        frame_est_points: Dict[str, List[np.ndarray]] = {k: [] for k in CLASS_ORDER}
        frame_gt_points: Dict[str, List[np.ndarray]] = {k: [] for k in CLASS_ORDER}

        for cls in CLASS_ORDER:
            boxes = frame_gt.get(cls, [])
            if det_input_mode == "gt":
                dets = np.array([[b[0], b[1], b[2], b[3], 1.0] for b in boxes], dtype=float)
                if dets.size == 0:
                    dets = np.empty((0, 5), dtype=float)
            elif det_input_mode == "noisy_gt":
                dets = make_noisy_detections(
                    boxes,
                    img_w=img_w,
                    img_h=img_h,
                    map_width=map_width,
                    map_height=map_height,
                    rng=rng,
                    bbox_jitter_px=bbox_jitter_px,
                    miss_rate_scale=miss_rate_scale,
                    det_prob_curve=det_prob_curve,
                )
            elif det_input_mode == "det_txt":
                det_boxes_for_class = frame_det.get(cls, [])
                dets = np.array([[b[0], b[1], b[2], b[3], 1.0] for b in det_boxes_for_class], dtype=float)
                if dets.size == 0:
                    dets = np.empty((0, 5), dtype=float)
            elif det_input_mode == "det_txt_frontend_noise":
                dets = make_noisy_detections(
                    frame_det.get(cls, []),
                    img_w=img_w,
                    img_h=img_h,
                    map_width=map_width,
                    map_height=map_height,
                    rng=rng,
                    bbox_jitter_px=bbox_jitter_px,
                    miss_rate_scale=miss_rate_scale,
                    det_prob_curve=det_prob_curve,
                )
            else:
                raise RuntimeError(f"unsupported det_input_mode: {det_input_mode}")
            tracks = trackers[cls].update(dets, (img_h, img_w), (img_h, img_w))

            for box in boxes:
                frame_gt_points[cls].append(bbox_center_to_map_xy(box, img_w, img_h, map_width, map_height))

            for trk in tracks:
                box = trk[:4]
                trk_id = int(trk[4])
                center = bbox_center_to_map_xy(box, img_w, img_h, map_width, map_height)
                frame_est_points[cls].append(center)
                track_rows.append([frame, cls, trk_id, float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(center[0]), float(center[1])])

        ospa_person = ospa_distance(frame_gt_points["person"], frame_est_points["person"])
        ospa_biker = ospa_distance(frame_gt_points["biker"], frame_est_points["biker"])
        ospa_car = ospa_distance(frame_gt_points["car"], frame_est_points["car"])

        all_gt = frame_gt_points["person"] + frame_gt_points["biker"] + frame_gt_points["car"]
        all_est = frame_est_points["person"] + frame_est_points["biker"] + frame_est_points["car"]
        ospa_all = ospa_distance(all_gt, all_est)

        if frame_gt_points["person"]:
            class_ospa_values["person"].append(ospa_person)
        if frame_gt_points["biker"]:
            class_ospa_values["biker"].append(ospa_biker)
        if frame_gt_points["car"]:
            class_ospa_values["car"].append(ospa_car)

        ospa_rows.append(
            {
                "time_sec": float(frame) / 30.0,
                "frame": frame,
                "ospa_all": ospa_all,
                "ospa_person": ospa_person,
                "ospa_biker": ospa_biker,
                "ospa_car": ospa_car,
                "gt_n": len(all_gt),
                "est_n": len(all_est),
            }
        )

    with (out_dir / "tracks.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "class", "track_id", "x1", "y1", "x2", "y2", "map_x", "map_y"])
        writer.writerows(track_rows)

    write_ospa_log(out_dir / "ospa.txt", ospa_rows)
    summary = {
        "sequence": str(seq_path),
        "frames": frame_end,
        "det_input": det_input_mode,
        "det_file": str(det_file) if det_file else None,
        "det_conf_min": det_conf_min,
        "sensor_config": str(sensor_config_path) if sensor_config_path else None,
        "bbox_jitter_px": bbox_jitter_px,
        "miss_rate_scale": miss_rate_scale,
        "seed": seed,
        "tracker": "OC-SORT",
        "det_thresh": det_thresh,
        "max_age": max_age,
        "min_hits": min_hits,
        "iou_threshold": iou_threshold,
        "delta_t": delta_t,
        "inertia": inertia,
        "mean_ospa_all": mean([r["ospa_all"] for r in ospa_rows]),
        "mean_ospa_person": mean(class_ospa_values["person"]),
        "mean_ospa_biker": mean(class_ospa_values["biker"]),
        "mean_ospa_car": mean(class_ospa_values["car"]),
        "final_ospa_all": ospa_rows[-1]["ospa_all"],
        "final_ospa_person": ospa_rows[-1]["ospa_person"],
        "final_ospa_biker": ospa_rows[-1]["ospa_biker"],
        "final_ospa_car": ospa_rows[-1]["ospa_car"],
        "mean_gt_n": mean([r["gt_n"] for r in ospa_rows]),
        "mean_est_n": mean([r["est_n"] for r in ospa_rows]),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run OC-SORT on an SDD/MOT sequence and evaluate center-based OSPA in the SPHD map coordinate system.")
    parser.add_argument("--seq", required=True, help="Sequence directory")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--frame-end", type=int, default=1050)
    parser.add_argument("--det-input-mode", choices=["gt", "noisy_gt", "det_txt", "det_txt_frontend_noise"], default="noisy_gt")
    parser.add_argument("--det-file", default="", help="MOT-style det.txt for det_txt modes")
    parser.add_argument("--det-conf-min", type=float, default=0.5)
    parser.add_argument("--sensor-config", default=str(REPO_ROOT / "LLM_PHDmix" / "ros_ws" / "src" / "phd_sensor" / "config" / "range_bearing_sensor_sdd_person_biker_car.yaml"))
    parser.add_argument("--bbox-jitter-px", type=float, default=1.5)
    parser.add_argument("--miss-rate-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--det-thresh", type=float, default=0.5)
    parser.add_argument("--max-age", type=int, default=30)
    parser.add_argument("--min-hits", type=int, default=3)
    parser.add_argument("--iou-threshold", type=float, default=0.3)
    parser.add_argument("--delta-t", type=int, default=3)
    parser.add_argument("--inertia", type=float, default=0.2)
    args = parser.parse_args()

    summary = run_tracker(
        seq_path=Path(args.seq).resolve(),
        out_dir=Path(args.out_dir).resolve(),
        frame_end=args.frame_end,
        det_thresh=args.det_thresh,
        max_age=args.max_age,
        min_hits=args.min_hits,
        iou_threshold=args.iou_threshold,
        delta_t=args.delta_t,
        inertia=args.inertia,
        det_input_mode=args.det_input_mode,
        det_file=Path(args.det_file).resolve() if args.det_file else None,
        det_conf_min=args.det_conf_min,
        sensor_config_path=Path(args.sensor_config).resolve() if args.sensor_config else None,
        bbox_jitter_px=args.bbox_jitter_px,
        miss_rate_scale=args.miss_rate_scale,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
