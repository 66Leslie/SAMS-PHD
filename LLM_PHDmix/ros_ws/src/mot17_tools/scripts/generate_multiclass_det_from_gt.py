#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple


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


def load_gt(seq_path: Path, frame_start: int, frame_end: int) -> Dict[int, List[Tuple[float, float, float, float, int]]]:
    gt_path = seq_path / "gt" / "gt.txt"
    data: Dict[int, List[Tuple[float, float, float, float, int]]] = {}
    with gt_path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if len(row) < 8:
                continue
            frame = int(float(row[0]))
            if frame < frame_start or frame > frame_end:
                continue
            conf = float(row[6]) if len(row) > 6 else 1.0
            if conf <= 0.0:
                continue
            cls = int(float(row[7]))
            data.setdefault(frame, []).append(
                (
                    float(row[2]),
                    float(row[3]),
                    float(row[4]),
                    float(row[5]),
                    cls,
                )
            )
    return data


def parse_confusion_matrix(raw: str) -> Dict[int, List[float]]:
    parsed = json.loads(raw)
    out: Dict[int, List[float]] = {}
    for key, probs in parsed.items():
        cls = int(key)
        values = [float(x) for x in probs]
        s = sum(values)
        if s <= 0.0:
            raise ValueError(f"invalid confusion row for class {cls}: {values}")
        out[cls] = [x / s for x in values]
    return out


def sample_class(rng: random.Random, true_cls: int, confusion: Dict[int, List[float]]) -> int:
    probs = confusion.get(true_cls)
    if not probs:
        return true_cls
    choices = [1, 2, 3][: len(probs)]
    u = rng.random()
    cdf = 0.0
    for cls, p in zip(choices, probs):
        cdf += p
        if u <= cdf:
            return cls
    return choices[-1]


def sample_poisson(rng: random.Random, lam: float) -> int:
    if lam <= 0.0:
        return 0
    threshold = math.exp(-lam)
    k = 0
    product = 1.0
    while product > threshold:
        k += 1
        product *= rng.random()
    return k - 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a deterministic multiclass detector-style det.txt from GT.")
    parser.add_argument("--seq", required=True, help="Sequence directory")
    parser.add_argument("--out-det", required=True, help="Output det file")
    parser.add_argument("--frame-start", type=int, default=1)
    parser.add_argument("--frame-end", type=int, default=-1)
    parser.add_argument("--keep-prob", type=float, default=0.90, help="Per-GT box keep probability before frontend noise")
    parser.add_argument("--true-conf", type=float, default=0.90)
    parser.add_argument("--fp-per-frame", type=float, default=0.20, help="Poisson lambda for false positives per frame")
    parser.add_argument("--fp-conf-min", type=float, default=0.35)
    parser.add_argument("--fp-conf-max", type=float, default=0.65)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--confusion-matrix",
        default='{"1":[0.90,0.08,0.02],"2":[0.08,0.87,0.05],"3":[0.03,0.07,0.90]}',
        help="JSON map from true class id to probabilities over detected classes [1,2,3]",
    )
    args = parser.parse_args()

    seq_path = Path(args.seq).resolve()
    out_det = Path(args.out_det).resolve()
    out_det.parent.mkdir(parents=True, exist_ok=True)

    seqinfo = load_seqinfo(seq_path)
    frame_end = args.frame_end if args.frame_end > 0 else int(seqinfo["seqLength"])
    img_w = float(seqinfo["imWidth"])
    img_h = float(seqinfo["imHeight"])
    gt = load_gt(seq_path, args.frame_start, frame_end)
    confusion = parse_confusion_matrix(args.confusion_matrix)
    rng = random.Random(args.seed)

    rows: List[List[object]] = []
    kept_true = 0
    fp_total = 0
    for frame in range(args.frame_start, frame_end + 1):
        boxes = gt.get(frame, [])
        for x, y, w, h, true_cls in boxes:
            if rng.random() > args.keep_prob:
                continue
            det_cls = sample_class(rng, true_cls, confusion)
            rows.append([frame, -1, x, y, w, h, args.true_conf, det_cls])
            kept_true += 1

        fp_n = sample_poisson(rng, args.fp_per_frame)
        for _ in range(fp_n):
            w = rng.uniform(28.0, 90.0)
            h = rng.uniform(40.0, 140.0)
            x = rng.uniform(0.0, max(0.0, img_w - w))
            y = rng.uniform(0.0, max(0.0, img_h - h))
            conf = rng.uniform(args.fp_conf_min, args.fp_conf_max)
            cls = rng.choice([1, 2, 3])
            rows.append([frame, -1, x, y, w, h, conf, cls])
            fp_total += 1

    with out_det.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows(rows)

    summary = {
        "sequence": str(seq_path),
        "out_det": str(out_det),
        "frame_start": args.frame_start,
        "frame_end": frame_end,
        "keep_prob": args.keep_prob,
        "true_conf": args.true_conf,
        "fp_per_frame": args.fp_per_frame,
        "seed": args.seed,
        "kept_true_boxes": kept_true,
        "false_positive_boxes": fp_total,
        "total_rows": len(rows),
    }
    (out_det.parent / "det_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
