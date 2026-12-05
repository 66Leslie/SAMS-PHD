#!/usr/bin/env python3
"""Plot multiclass OSPA traces in the white-grid style used by triplet plots."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_ospa(path: Path):
    header_cols = None
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                if s.startswith("# columns:"):
                    header_cols = s.split(":", 1)[1].strip().split()
                continue
            rows.append([float(x) for x in s.split()])
    if not rows:
        raise ValueError(f"no data rows in {path}")
    data = np.asarray(rows, dtype=float)
    return header_cols, data


def centered_moving_average(y: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return y.astype(float, copy=True)
    out = np.empty_like(y, dtype=float)
    half = window // 2
    n = len(y)
    for idx in range(n):
        start = max(0, idx - half)
        end = min(n, idx + half + 1)
        out[idx] = float(np.mean(y[start:end]))
    return out


def resolve_columns(header_cols, args_cols, num_cols):
    if not header_cols:
        raise ValueError(
            "OSPA log has no '# columns:' header; cannot resolve named columns"
        )
    index_map = {name: i for i, name in enumerate(header_cols)}
    resolved = []
    for name in args_cols:
        if name not in index_map:
            raise ValueError(f"column '{name}' not found in header: {header_cols}")
        idx = index_map[name]
        if idx >= num_cols:
            raise ValueError(
                f"column '{name}' index={idx} exceeds data width={num_cols}"
            )
        resolved.append((name, idx))
    return resolved


def main():
    parser = argparse.ArgumentParser(
        description="Plot multiclass OSPA from one log (raw + smooth, white grid)."
    )
    parser.add_argument("--ospa", required=True, help="path to OSPA txt log")
    parser.add_argument("--out", required=True, help="output image path")
    parser.add_argument(
        "--columns",
        default="ospa_all,ospa_person,ospa_biker",
        help="comma-separated column names to plot",
    )
    parser.add_argument(
        "--title",
        default="SDD OSPA: all vs person vs biker",
        help="figure title",
    )
    parser.add_argument(
        "--smooth", type=int, default=15, help="centered smoothing window"
    )
    args = parser.parse_args()

    ospa_path = Path(args.ospa)
    out_path = Path(args.out)
    plot_cols = [x.strip() for x in args.columns.split(",") if x.strip()]
    if not plot_cols:
        raise ValueError("--columns is empty")

    header_cols, data = parse_ospa(ospa_path)
    resolved = resolve_columns(header_cols, plot_cols, data.shape[1])

    if "frame" in header_cols:
        x = data[:, header_cols.index("frame")]
        xlabel = "frame"
    else:
        x = np.arange(data.shape[0], dtype=float)
        xlabel = "index"

    fig, ax = plt.subplots(figsize=(12.8, 6.6), dpi=130, facecolor="white")
    ax.set_facecolor("white")

    raw_palette = [
        "#4C72B0",
        "#DD8452",
        "#55A868",
        "#8172B3",
        "#937860",
    ]
    smooth_palette = [
        "#1F77B4",
        "#D62728",
        "#2CA02C",
        "#9467BD",
        "#8C564B",
    ]

    y_all = []
    for i, (name, idx) in enumerate(resolved):
        y = data[:, idx]
        y_all.append(y)
        label = name.replace("ospa_", "")
        ax.plot(
            x,
            y,
            color=raw_palette[i % len(raw_palette)],
            alpha=0.16,
            linewidth=0.8,
            label=f"{label} raw",
        )

    for i, (name, idx) in enumerate(resolved):
        y = data[:, idx]
        y_sm = centered_moving_average(y, args.smooth)
        label = name.replace("ospa_", "")
        ax.plot(
            x,
            y_sm,
            color=smooth_palette[i % len(smooth_palette)],
            linewidth=2.0,
            label=f"{label} smooth(w={args.smooth})",
        )

    all_y = np.concatenate(y_all)
    ymin = float(np.min(all_y))
    ymax = float(np.max(all_y))
    padding = 0.05 * (ymax - ymin) if ymax > ymin else 0.5

    ax.set_title(args.title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("OSPA")
    ax.set_ylim(ymin - padding, ymax + padding)
    ax.grid(True, color="#C8C8C8", linewidth=0.8, alpha=0.9)
    ax.legend(loc="upper right", ncol=2, frameon=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, facecolor="white")
    print(str(out_path))


if __name__ == "__main__":
    main()
