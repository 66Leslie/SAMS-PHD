#!/usr/bin/env python3
"""Plot one OSPA column from multiple logs on a single figure."""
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
    return header_cols, np.asarray(rows, dtype=float)


def centered_moving_average(y: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return y.astype(float, copy=True)
    out = np.empty_like(y, dtype=float)
    half = window // 2
    n = len(y)
    for idx in range(n):
        radius = min(half, idx, n - 1 - idx)
        start = idx - radius
        end = idx + radius + 1
        out[idx] = float(np.mean(y[start:end]))
    return out


def resolve_column(header_cols, column_name, num_cols):
    if not header_cols:
        raise ValueError("missing '# columns:' header")
    if column_name not in header_cols:
        raise ValueError(f"column '{column_name}' not found in header: {header_cols}")
    idx = header_cols.index(column_name)
    if idx >= num_cols:
        raise ValueError(
            f"column '{column_name}' index={idx} exceeds data width={num_cols}"
        )
    return idx


def pick_x(header_cols, data):
    if header_cols and "frame" in header_cols:
        return data[:, header_cols.index("frame")], "frame"
    return np.arange(data.shape[0], dtype=float), "index"


def parse_series_specs(specs):
    series = []
    for spec in specs:
        if ":" not in spec:
            raise ValueError(f"invalid --series spec '{spec}', expected label:path")
        label, path = spec.split(":", 1)
        label = label.strip()
        path = path.strip()
        if not label or not path:
            raise ValueError(f"invalid --series spec '{spec}', expected label:path")
        series.append((label, Path(path)))
    return series


def parse_color_specs(specs):
    colors = {}
    for spec in specs:
        if ":" not in spec:
            raise ValueError(f"invalid --color spec '{spec}', expected label:#RRGGBB")
        label, color = spec.split(":", 1)
        label = label.strip()
        color = color.strip()
        if not label or not color:
            raise ValueError(f"invalid --color spec '{spec}', expected label:#RRGGBB")
        colors[label] = color
    return colors


def main():
    parser = argparse.ArgumentParser(description="Plot one OSPA column for many logs.")
    parser.add_argument(
        "--series",
        action="append",
        required=True,
        help="repeatable, format label:path/to/ospa.txt",
    )
    parser.add_argument("--column", default="ospa_all")
    parser.add_argument("--out", required=True, help="output image path")
    parser.add_argument("--smooth", type=int, default=15)
    parser.add_argument("--title", default="OSPA compare")
    parser.add_argument("--ylim-max", type=float, default=None)
    parser.add_argument(
        "--show-raw",
        action="store_true",
        help="overlay faint raw traces in addition to smoothed curves",
    )
    parser.add_argument(
        "--color",
        action="append",
        default=[],
        help="repeatable, format label:#RRGGBB",
    )
    args = parser.parse_args()

    series_specs = parse_series_specs(args.series)
    color_map = parse_color_specs(args.color)
    loaded = []
    cutoff_value = None
    n = None
    xlabel = None

    for label, path in series_specs:
        header_cols, data = parse_ospa(path)
        col_idx = resolve_column(header_cols, args.column, data.shape[1])
        x, current_xlabel = pick_x(header_cols, data)
        if n is None:
            n = len(x)
            xlabel = current_xlabel
        else:
            n = min(n, len(x))
            if xlabel != current_xlabel:
                xlabel = "index"
        if header_cols and "cutoff" in header_cols:
            cutoff_idx = header_cols.index("cutoff")
            if cutoff_idx < data.shape[1]:
                candidate = float(np.max(data[:, cutoff_idx]))
                cutoff_value = candidate if cutoff_value is None else max(
                    cutoff_value, candidate
                )
        loaded.append(
            {
                "label": label,
                "path": path,
                "x": x,
                "y": data[:, col_idx],
            }
        )

    for item in loaded:
        item["x"] = item["x"][:n]
        item["y"] = item["y"][:n]
        item["mean"] = float(np.mean(item["y"]))
        item["smooth"] = centered_moving_average(item["y"], args.smooth)

    fig, ax = plt.subplots(figsize=(13.5, 6.2), dpi=130, facecolor="white")
    ax.set_facecolor("white")
    palette = plt.get_cmap("tab10")

    all_y = []
    for i, item in enumerate(loaded):
        color = color_map.get(item["label"], palette(i % 10))
        all_y.append(item["y"])
        if args.show_raw:
            ax.plot(
                item["x"],
                item["y"],
                color=color,
                alpha=0.12,
                linewidth=0.8,
            )
        ax.plot(
            item["x"],
            item["smooth"],
            color=color,
            linewidth=2.0,
            label=f"{item['label']} ({item['mean']:.3f})",
        )

    all_y = np.concatenate(all_y)
    ymin = float(np.min(all_y))
    ymax = float(np.max(all_y))
    padding = 0.06 * (ymax - ymin) if ymax > ymin else 0.5

    ax.set_title(args.title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(args.column.replace("ospa_", ""))
    if args.ylim_max is not None:
        ax.set_ylim(0.0, args.ylim_max)
    elif cutoff_value is not None and cutoff_value > 0.0:
        ax.set_ylim(0.0, cutoff_value)
    else:
        ax.set_ylim(ymin - padding, ymax + padding)
    ax.grid(True, color="#D4D4D4", linewidth=0.8, alpha=0.9)
    ax.legend(loc="upper right", ncol=1, frameon=True, fontsize=10)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, facecolor="white")
    print(str(out_path))


if __name__ == "__main__":
    main()
