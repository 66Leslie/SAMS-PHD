#!/usr/bin/env python3
import argparse
import math
import os
from pathlib import Path


def load_seqinfo(seq_path: Path):
    info = {}
    with (seq_path / "seqinfo.ini").open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("["):
                continue
            if "=" in line:
                key, value = line.split("=", 1)
                info[key.strip()] = value.strip()
    return info


def write_empty_pgm(path: Path, width_cells: int, height_cells: int) -> None:
    header = f"P5\n{width_cells} {height_cells}\n255\n".encode("ascii")
    payload = bytes([254]) * (width_cells * height_cells)
    with path.open("wb") as handle:
        handle.write(header)
        handle.write(payload)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate an aspect-ratio-consistent empty map and map-metric YAML from seqinfo.ini."
    )
    parser.add_argument("--seq-path", required=True, help="MOT/SDD sequence directory containing seqinfo.ini")
    parser.add_argument("--fixed-width", type=float, default=40.0, help="Reference map width to preserve")
    parser.add_argument("--resolution", type=float, default=0.2, help="Map resolution in map-units per cell")
    parser.add_argument("--out-dir", default="", help="Output directory; default is <seq-path>/auto_map")
    args = parser.parse_args()

    seq_path = Path(args.seq_path).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else seq_path / "auto_map"
    out_dir.mkdir(parents=True, exist_ok=True)

    seqinfo = load_seqinfo(seq_path)
    img_w = float(seqinfo.get("imWidth", 0.0))
    img_h = float(seqinfo.get("imHeight", 0.0))
    if img_w <= 0.0 or img_h <= 0.0:
        raise RuntimeError(f"invalid image size from {seq_path / 'seqinfo.ini'}")

    map_width = float(args.fixed_width)
    map_height = map_width * img_h / img_w
    origin_x = -0.5 * map_width
    origin_y = -0.5 * map_height

    width_cells = int(math.ceil(map_width / args.resolution))
    height_cells = int(math.ceil(map_height / args.resolution))

    pgm_name = f"empty_{width_cells}x{height_cells}.pgm"
    yaml_name = f"empty_{width_cells}x{height_cells}.yaml"
    metric_name = "map_metric_auto.yaml"

    pgm_path = out_dir / pgm_name
    yaml_path = out_dir / yaml_name
    metric_path = out_dir / metric_name

    write_empty_pgm(pgm_path, width_cells, height_cells)
    yaml_path.write_text(
        "\n".join(
            [
                f"image: {pgm_name}",
                f"resolution: {args.resolution}",
                f"origin: [{origin_x}, {origin_y}, 0.0]",
                "negate: 0",
                "occupied_thresh: 0.65",
                "free_thresh: 0.196",
                "",
            ]
        ),
        encoding="utf-8",
    )
    metric_path.write_text(
        "\n".join(
            [
                f"width: {map_width}",
                f"height: {map_height}",
                f"origin_x: {origin_x}",
                f"origin_y: {origin_y}",
                f"map_width: {map_width}",
                f"map_height: {map_height}",
                f"map_yaml: {yaml_path}",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print(f"seq={seq_path}")
    print(f"image_size={img_w}x{img_h}")
    print(f"map_size={map_width:.6f}x{map_height:.6f}")
    print(f"resolution={args.resolution}")
    print(f"metric_yaml={metric_path}")
    print(f"map_yaml={yaml_path}")
    print("roslaunch_args=" + " ".join(
        [
            f"map_width:={map_width}",
            f"map_height:={map_height}",
            f"map_yaml:={yaml_path}",
        ]
    ))


if __name__ == "__main__":
    main()
