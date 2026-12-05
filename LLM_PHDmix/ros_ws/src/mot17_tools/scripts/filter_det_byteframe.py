#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, Iterable, List, Sequence, Tuple

import numpy as np


DetRow = Tuple[int, int, float, float, float, float, float, int]


def load_det_rows(det_path: Path) -> List[DetRow]:
    rows: List[DetRow] = []
    with det_path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if len(row) < 8:
                continue
            try:
                frame = int(float(row[0]))
                track_id = int(float(row[1]))
                left = float(row[2])
                top = float(row[3])
                width = float(row[4])
                height = float(row[5])
                conf = float(row[6])
                cls = int(float(row[7]))
            except ValueError:
                continue
            rows.append((frame, track_id, left, top, width, height, conf, cls))
    return rows


def tlwh_to_tlbr(row: DetRow) -> np.ndarray:
    _, _, left, top, width, height, _, _ = row
    return np.array([left, top, left + width, top + height], dtype=float)


def iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    tl = np.maximum(box[:2], boxes[:, :2])
    br = np.minimum(box[2:], boxes[:, 2:])
    wh = np.clip(br - tl, a_min=0.0, a_max=None)
    inter = wh[:, 0] * wh[:, 1]
    area_a = (box[2] - box[0]) * (box[3] - box[1])
    area_b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = np.maximum(area_a + area_b - inter, 1e-9)
    return inter / union


def nms_rows(rows: Sequence[DetRow], iou_thresh: float) -> List[DetRow]:
    if not rows:
        return []
    boxes = np.asarray([tlwh_to_tlbr(r) for r in rows], dtype=float)
    scores = np.asarray([r[6] for r in rows], dtype=float)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        overlaps = iou(boxes[i], boxes[order[1:]])
        remain = overlaps <= iou_thresh
        order = order[1:][remain]
    return [rows[i] for i in keep]


def write_rows(out_path: Path, rows: Iterable[DetRow]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        for row in rows:
            writer.writerow(row)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Apply ByteTrack-style frame-level detection filtering: per-class score threshold + NMS, no track association."
    )
    parser.add_argument("--in-det", required=True, help="Input MOT-style det.txt")
    parser.add_argument("--out-det", required=True, help="Output filtered det.txt")
    parser.add_argument("--score-thresh", type=float, default=0.5, help="Keep detections with score >= threshold before NMS")
    parser.add_argument("--nms-iou-thresh", type=float, default=0.7, help="Per-class frame-level NMS IoU threshold")
    args = parser.parse_args()

    in_det = Path(args.in_det).resolve()
    out_det = Path(args.out_det).resolve()
    rows = load_det_rows(in_det)

    by_frame_cls: DefaultDict[Tuple[int, int], List[DetRow]] = defaultdict(list)
    total_before = 0
    for row in rows:
        total_before += 1
        if row[6] < args.score_thresh:
            continue
        by_frame_cls[(row[0], row[7])].append(row)

    filtered: List[DetRow] = []
    after_score = sum(len(v) for v in by_frame_cls.values())
    for _, group in sorted(by_frame_cls.items()):
        filtered.extend(nms_rows(group, args.nms_iou_thresh))
    filtered.sort(key=lambda r: (r[0], r[7], -r[6], r[2], r[3]))

    write_rows(out_det, filtered)

    summary: Dict[str, float | int | str] = {
        "input_det": str(in_det),
        "output_det": str(out_det),
        "score_thresh": args.score_thresh,
        "nms_iou_thresh": args.nms_iou_thresh,
        "total_before": total_before,
        "after_score_thresh": after_score,
        "after_nms": len(filtered),
        "removed_by_score": total_before - after_score,
        "removed_by_nms": after_score - len(filtered),
    }
    (out_det.parent / "byteframe_filter_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
