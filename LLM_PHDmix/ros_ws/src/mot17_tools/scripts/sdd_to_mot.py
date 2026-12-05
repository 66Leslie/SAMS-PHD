#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shlex
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float


@dataclass(frozen=True)
class AnnotationLayout:
    frame_col: int
    track_col: int
    name: str


def _parse_classes(s: str) -> List[str]:
    if not s:
        return []
    out: List[str] = []
    seen: Set[str] = set()
    for c in s.split(","):
        label = c.strip()
        if not label or label in seen:
            continue
        seen.add(label)
        out.append(label)
    return out


def _ensure_empty_dir(path: str, overwrite: bool) -> None:
    if os.path.exists(path):
        if not overwrite:
            raise RuntimeError(f"Output already exists: {path} (use --overwrite)")
        for root, dirs, files in os.walk(path, topdown=False):
            for name in files:
                os.unlink(os.path.join(root, name))
            for name in dirs:
                os.rmdir(os.path.join(root, name))
        os.rmdir(path)
    os.makedirs(path, exist_ok=True)


def _load_video_info(video_path: str) -> VideoInfo:
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid video resolution: {width}x{height}")
    if fps <= 0.0:
        fps = 30.0
    return VideoInfo(width=width, height=height, fps=fps)


def _max_frame_in_annotations(ann_path: str, frame_col: int) -> int:
    max_frame = -1
    with open(ann_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = shlex.split(line)
            if len(parts) <= frame_col:
                continue
            try:
                frame = int(parts[frame_col])
            except Exception:
                continue
            if frame > max_frame:
                max_frame = frame
    if max_frame < 0:
        raise RuntimeError(f"No frames found in annotations: {ann_path}")
    return max_frame


def _resolve_annotation_layout(ann_path: str, ann_layout: str) -> AnnotationLayout:
    if ann_layout == "frame_col1":
        return AnnotationLayout(frame_col=0, track_col=5, name=ann_layout)
    if ann_layout == "frame_col6":
        return AnnotationLayout(frame_col=5, track_col=0, name=ann_layout)
    if ann_layout != "auto":
        raise ValueError(f"Unsupported ann-layout: {ann_layout}")

    # Auto-detect between:
    # A) col1=frame, col6=track_id
    # B) col1=track_id, col6=frame
    uniq0: Set[int] = set()
    uniq5: Set[int] = set()
    max0 = -1
    max5 = -1
    with open(ann_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = shlex.split(line)
            if len(parts) < 6:
                continue
            try:
                v0 = int(parts[0])
                v5 = int(parts[5])
            except Exception:
                continue
            uniq0.add(v0)
            uniq5.add(v5)
            if v0 > max0:
                max0 = v0
            if v5 > max5:
                max5 = v5

    if max0 < 0 or max5 < 0:
        raise RuntimeError(f"Failed to infer annotation layout: {ann_path}")

    # Frame column usually has much larger cardinality/range than track_id.
    if len(uniq0) > len(uniq5):
        return AnnotationLayout(frame_col=0, track_col=5, name="auto->frame_col1")
    if len(uniq5) > len(uniq0):
        return AnnotationLayout(frame_col=5, track_col=0, name="auto->frame_col6")
    if max0 >= max5:
        return AnnotationLayout(frame_col=0, track_col=5, name="auto->frame_col1")
    return AnnotationLayout(frame_col=5, track_col=0, name="auto->frame_col6")


def extract_images(
    *,
    video_path: str,
    out_img_dir: str,
    frame_start: int,
    frame_end: int,
    stride: int,
    jpeg_quality: int,
) -> int:
    import cv2

    if frame_start < 0:
        raise ValueError("--frame-start must be >= 0")
    if frame_end < frame_start:
        raise ValueError("--frame-end must be >= --frame-start")
    if stride <= 0:
        raise ValueError("--stride must be >= 1")

    os.makedirs(out_img_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_start)

    out_idx = 0
    orig_idx = frame_start
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]

    while orig_idx <= frame_end:
        ok, frame = cap.read()
        if not ok:
            break
        if (orig_idx - frame_start) % stride == 0:
            out_idx += 1
            out_path = os.path.join(out_img_dir, f"{out_idx:06d}.jpg")
            ok2 = cv2.imwrite(out_path, frame, encode_params)
            if not ok2:
                raise RuntimeError(f"Failed to write image: {out_path}")
        orig_idx += 1

    cap.release()
    return out_idx


def convert_annotations(
    *,
    ann_path: str,
    out_gt_path: str,
    frame_start: int,
    frame_end: int,
    stride: int,
    class_filter: Set[str],
    label_to_class_id_seed: Dict[str, int],
    drop_lost: bool,
    drop_generated: bool,
    remap_ids: bool,
    dedupe: bool,
    ann_scale_x: float,
    ann_scale_y: float,
    ann_offset_x: float,
    ann_offset_y: float,
    frame_col: int,
    track_col: int,
) -> Tuple[int, int, Dict[str, int]]:
    if stride <= 0:
        raise ValueError("--stride must be >= 1")

    os.makedirs(os.path.dirname(out_gt_path), exist_ok=True)

    id_map: Dict[int, int] = {}
    next_id = 1
    rows_written = 0
    unique_ids: Set[int] = set()
    seen: Set[Tuple[int, float, float, float, float]] = set()
    label_to_class_id: Dict[str, int] = dict(label_to_class_id_seed)
    next_class_id = max(label_to_class_id.values(), default=0) + 1

    with open(ann_path, "r", encoding="utf-8") as f_in, open(out_gt_path, "w", encoding="utf-8") as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            parts = shlex.split(line)
            if len(parts) < 10:
                continue
            frame = int(parts[frame_col])
            if frame < frame_start or frame > frame_end:
                continue
            if (frame - frame_start) % stride != 0:
                continue

            x1 = float(parts[1]) * ann_scale_x + ann_offset_x
            y1 = float(parts[2]) * ann_scale_y + ann_offset_y
            x2 = float(parts[3]) * ann_scale_x + ann_offset_x
            y2 = float(parts[4]) * ann_scale_y + ann_offset_y
            track_id = int(parts[track_col])
            lost = int(parts[6])
            occluded = int(parts[7])
            generated = int(parts[8])
            label = str(parts[9])

            if class_filter and label not in class_filter:
                continue
            if drop_lost and lost != 0:
                continue
            if drop_generated and generated != 0:
                continue

            w = x2 - x1
            h = y2 - y1
            if w <= 0.0 or h <= 0.0:
                continue

            out_frame = (frame - frame_start) // stride + 1  # MOT is 1-indexed
            if dedupe:
                key = (out_frame, round(x1, 3), round(y1, 3), round(w, 3), round(h, 3))
                if key in seen:
                    continue
                seen.add(key)
            if remap_ids:
                if track_id not in id_map:
                    id_map[track_id] = next_id
                    next_id += 1
                out_id = id_map[track_id]
            else:
                out_id = track_id

            # MOT17 gt format (9 cols):
            # frame,id,bb_left,bb_top,bb_width,bb_height,conf,class,visibility
            conf = 1
            cls = label_to_class_id.get(label)
            if cls is None:
                cls = next_class_id
                label_to_class_id[label] = cls
                next_class_id += 1
            vis = 0.5 if occluded else 1.0
            f_out.write(f"{out_frame},{out_id},{x1:.3f},{y1:.3f},{w:.3f},{h:.3f},{conf},{cls},{vis:.5f}\n")
            rows_written += 1
            unique_ids.add(out_id)

    return rows_written, len(unique_ids), label_to_class_id


def write_seqinfo(
    *,
    out_seq_dir: str,
    name: str,
    im_dir: str,
    frame_rate: float,
    seq_length: int,
    width: int,
    height: int,
    im_ext: str,
) -> None:
    path = os.path.join(out_seq_dir, "seqinfo.ini")
    with open(path, "w", encoding="utf-8") as f:
        f.write("[Sequence]\n")
        f.write(f"name={name}\n")
        f.write(f"imDir={im_dir}\n")
        f.write(f"frameRate={int(round(frame_rate))}\n")
        f.write(f"seqLength={int(seq_length)}\n")
        f.write(f"imWidth={int(width)}\n")
        f.write(f"imHeight={int(height)}\n")
        f.write(f"imExt={im_ext}\n")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Convert Stanford Drone Dataset (SDD) video+annotations into MOTChallenge-style sequence."
    )
    ap.add_argument("--video", required=True, help="Path to SDD .mp4 (e.g. .../video.mp4)")
    ap.add_argument("--ann", required=True, help="Path to SDD annotations.txt")
    ap.add_argument("--out-seq", required=True, help="Output sequence directory (will create img1/, gt/, seqinfo.ini)")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite out-seq if it exists")
    ap.add_argument("--frame-start", type=int, default=0, help="Original video frame start (0-indexed, inclusive)")
    ap.add_argument("--frame-end", type=int, default=-1, help="Original video frame end (0-indexed, inclusive). -1=auto")
    ap.add_argument(
        "--out-length",
        type=int,
        default=-1,
        help="Number of frames to export after applying stride (sets frame_end automatically).",
    )
    ap.add_argument("--stride", type=int, default=1, help="Keep 1 out of every N frames")
    ap.add_argument("--no-images", action="store_true", help="Do not extract images (still writes gt/gt.txt + seqinfo.ini)")
    ap.add_argument("--jpeg-quality", type=int, default=90, help="JPEG quality when extracting images")
    ap.add_argument(
        "--classes",
        default="Pedestrian",
        help='Comma-separated SDD labels to keep (default: "Pedestrian"). Empty=keep all.',
    )
    ap.add_argument("--keep-lost", action="store_true", help="Keep rows with lost=1 (default: drop)")
    ap.add_argument("--keep-generated", action="store_true", help="Keep rows with generated=1 (default: drop)")
    ap.add_argument("--no-remap-ids", action="store_true", help="Keep original SDD track IDs (default: remap to 1..N)")
    ap.add_argument("--no-dedupe", action="store_true", help="Do not deduplicate identical boxes within the same frame")
    ap.add_argument("--ann-scale-x", type=float, default=1.0, help="Scale factor applied to annotation x coords")
    ap.add_argument("--ann-scale-y", type=float, default=1.0, help="Scale factor applied to annotation y coords")
    ap.add_argument("--ann-offset-x", type=float, default=0.0, help="Offset applied to annotation x coords after scaling")
    ap.add_argument("--ann-offset-y", type=float, default=0.0, help="Offset applied to annotation y coords after scaling")
    ap.add_argument(
        "--ann-layout",
        choices=["auto", "frame_col1", "frame_col6"],
        default="auto",
        help="Annotation layout: auto-detect, or force frame in col1 / col6.",
    )
    args = ap.parse_args()

    video_info = _load_video_info(args.video)
    layout = _resolve_annotation_layout(args.ann, args.ann_layout)

    import cv2

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {args.video}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    ann_max_frame = _max_frame_in_annotations(args.ann, layout.frame_col)

    frame_end = args.frame_end
    if frame_end < 0:
        # SDD annotations in this repo are indexed by their own frame counter; default to the annotation range
        # to avoid extracting a massive number of images with empty GT.
        frame_end = ann_max_frame

    if args.out_length is not None and int(args.out_length) > 0:
        desired_end = args.frame_start + max(1, int(args.stride)) * (int(args.out_length) - 1)
        if desired_end > ann_max_frame:
            raise RuntimeError(
                f"--out-length {args.out_length} exceeds annotation coverage: "
                f"frame_start={args.frame_start} stride={args.stride} -> need frame_end={desired_end}, "
                f"but annotations only go to {ann_max_frame} (0-indexed)."
            )
        frame_end = desired_end

    if total_frames > 0:
        frame_end = min(frame_end, total_frames - 1)

    _ensure_empty_dir(args.out_seq, args.overwrite)
    out_img_dir = os.path.join(args.out_seq, "img1")
    out_gt_path = os.path.join(args.out_seq, "gt", "gt.txt")

    classes = _parse_classes(args.classes)
    class_filter = set(classes)
    label_to_class_id_seed = {label: i + 1 for i, label in enumerate(classes)}
    drop_lost = not args.keep_lost
    drop_generated = not args.keep_generated
    remap_ids = not args.no_remap_ids
    dedupe = not args.no_dedupe

    if args.no_images:
        os.makedirs(out_img_dir, exist_ok=True)
        extracted = (frame_end - args.frame_start) // max(1, args.stride) + 1
    else:
        extracted = extract_images(
            video_path=args.video,
            out_img_dir=out_img_dir,
            frame_start=args.frame_start,
            frame_end=frame_end,
            stride=args.stride,
            jpeg_quality=args.jpeg_quality,
        )

    rows_written, num_ids, class_map = convert_annotations(
        ann_path=args.ann,
        out_gt_path=out_gt_path,
        frame_start=args.frame_start,
        frame_end=frame_end,
        stride=args.stride,
        class_filter=class_filter,
        label_to_class_id_seed=label_to_class_id_seed,
        drop_lost=drop_lost,
        drop_generated=drop_generated,
        remap_ids=remap_ids,
        dedupe=dedupe,
        ann_scale_x=float(args.ann_scale_x),
        ann_scale_y=float(args.ann_scale_y),
        ann_offset_x=float(args.ann_offset_x),
        ann_offset_y=float(args.ann_offset_y),
        frame_col=layout.frame_col,
        track_col=layout.track_col,
    )

    seq_name = os.path.basename(os.path.normpath(args.out_seq))
    eff_fps = float(video_info.fps) / max(1, int(args.stride))
    write_seqinfo(
        out_seq_dir=args.out_seq,
        name=seq_name,
        im_dir="img1",
        frame_rate=eff_fps,
        seq_length=extracted,
        width=video_info.width,
        height=video_info.height,
        im_ext=".jpg",
    )

    print(f"[OK] out_seq={args.out_seq}")
    print(f"[OK] video={args.video} ({video_info.width}x{video_info.height} fps={video_info.fps:.3f})")
    print(f"[OK] frames: start={args.frame_start} end={frame_end} stride={args.stride} -> extracted={extracted}")
    print(f"[OK] gt rows={rows_written} unique_ids={num_ids} classes={classes if classes else '[ALL]'}")
    print(f"[OK] class_map={{{', '.join(f'{k}:{v}' for k, v in sorted(class_map.items(), key=lambda kv: kv[1]))}}}")
    print(f"[OK] ann_layout={layout.name} (frame_col={layout.frame_col + 1}, track_col={layout.track_col + 1})")
    print(
        "[OK] ann_transform: "
        f"scale_x={float(args.ann_scale_x):.6f} scale_y={float(args.ann_scale_y):.6f} "
        f"offset_x={float(args.ann_offset_x):.3f} offset_y={float(args.ann_offset_y):.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
