#!/usr/bin/env python3
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_ospa(path: Path):
    arr = np.loadtxt(path)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] < 3:
        raise ValueError(f"invalid ospa file (need >=3 cols): {path}")
    return arr[:, 1], arr[:, 2]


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


def main():
    parser = argparse.ArgumentParser(description="Plot baseline/gate/no-gate OSPA on one figure.")
    parser.add_argument("--baseline", required=True, help="path to ospa_baseline.txt")
    parser.add_argument("--gate", required=True, help="path to ospa_vlm_gate.txt")
    parser.add_argument("--nogate", required=True, help="path to ospa_vlm_nogate.txt")
    parser.add_argument("--out", required=True, help="output image path")
    parser.add_argument("--smooth", type=int, default=15, help="centered smoothing window")
    parser.add_argument("--title", default="MOT17 OSPA: baseline vs VLM gate vs VLM no-gate")
    args = parser.parse_args()

    series = {
        "baseline": load_ospa(Path(args.baseline)),
        "vlm_gate": load_ospa(Path(args.gate)),
        "vlm_nogate": load_ospa(Path(args.nogate)),
    }

    n = min(len(values[1]) for values in series.values())
    for key, (frame, ospa) in list(series.items()):
        series[key] = (frame[:n], ospa[:n])

    fig, ax = plt.subplots(figsize=(12.8, 6.6), dpi=130, facecolor="white")
    ax.set_facecolor("white")

    raw_colors = {"baseline": "#4C72B0", "vlm_gate": "#DD8452", "vlm_nogate": "#55A868"}
    smooth_colors = {"baseline": "#1F77B4", "vlm_gate": "#D62728", "vlm_nogate": "#2CA02C"}

    for key in ["baseline", "vlm_gate", "vlm_nogate"]:
        frame, ospa = series[key]
        ax.plot(frame, ospa, color=raw_colors[key], alpha=0.16, linewidth=0.8, label=f"{key} raw")

    for key in ["baseline", "vlm_gate", "vlm_nogate"]:
        frame, ospa = series[key]
        smoothed = centered_moving_average(ospa, args.smooth)
        ax.plot(
            frame,
            smoothed,
            color=smooth_colors[key],
            linewidth=2.0,
            label=f"{key} smooth(w={args.smooth})",
        )

    all_y = np.concatenate([series[key][1] for key in series])
    ymin = float(np.min(all_y))
    ymax = float(np.max(all_y))
    padding = 0.05 * (ymax - ymin) if ymax > ymin else 0.5

    ax.set_title(args.title)
    ax.set_xlabel("frame")
    ax.set_ylabel("OSPA")
    ax.set_ylim(ymin - padding, ymax + padding)
    ax.grid(True, color="#C8C8C8", linewidth=0.8, alpha=0.9)
    ax.legend(loc="upper right", ncol=2, frameon=True)

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, facecolor="white")
    print(str(output))


if __name__ == "__main__":
    main()
