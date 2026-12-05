#!/usr/bin/env python3
"""Generate IEEE TAES Figure 9 (detector-derived OSPA trajectories on SDD nexus).

Four-way comparison using the strictly aligned p_D = 0.81 calibrated Table VI runs
(SPHD fixed, SAMS-PHD) alongside ByteTrack and OC-SORT on identical simulated
bounding-box detections (frames 2-1050).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[1]
PD081_DIR = REPO_ROOT / "runs/taes_revision/w5_table6_det_aligned_pd081"
FIXED_OSPA = PD081_DIR / "nexus_fixed_det_aligned/ospa.txt"
SAMS_OSPA = REPO_ROOT / "results_qwen38_flash_unified/table6_det_sweep/pd081/nexus/ospa.txt"
BYTETRACK_OSPA = REPO_ROOT / "runs/formal/20260606_bytetrack_det_compare/bytetrack_det_txt_full/ospa.txt"
OCSORT_OSPA = REPO_ROOT / "runs/formal/20260605_local_ros_ocsort_det_compare/ocsort_det_txt_full/ospa.txt"
OUT_PDF = REPO_ROOT / "figures/revision_p4_live_detector_ocsort_threeway.pdf"
MANUSCRIPT_PDF = None  # Optional external export path
PREVIEW_PNG = REPO_ROOT / "figures/previews/fig9_det_threeway.png"


def load_series(path: Path, fmin: int = 2, fmax: int = 1050) -> tuple[np.ndarray, np.ndarray]:
    cols = []
    frames = []
    vals = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("# columns:"):
            cols = line.split(":", 1)[1].strip().split()
            continue
        if line.startswith("#") or not cols:
            continue
        parts = line.split()
        if len(parts) < len(cols):
            continue
        row = dict(zip(cols, parts))
        fr = int(round(float(row["frame"])))
        if fmin <= fr <= fmax:
            frames.append(fr)
            vals.append(float(row["ospa_all"]))
    return np.asarray(frames, dtype=float), np.asarray(vals, dtype=float)


def causal_ma(y: np.ndarray, window: int = 31) -> np.ndarray:
    out = np.empty_like(y, dtype=float)
    csum = np.cumsum(np.insert(y, 0, 0.0))
    for i in range(len(y)):
        lo = max(0, i - window + 1)
        out[i] = (csum[i + 1] - csum[lo]) / float(i - lo + 1)
    return out


def main() -> None:
    ff, fy = load_series(FIXED_OSPA)
    sf, sy = load_series(SAMS_OSPA)
    bf, by = load_series(BYTETRACK_OSPA)
    of, oy = load_series(OCSORT_OSPA)

    print(
        f"Table VI f2-1050 means: Fixed={fy.mean():.4f} ({len(fy)}f), "
        f"SAMS={sy.mean():.4f} ({len(sy)}f), ByteTrack={by.mean():.4f} ({len(by)}f), "
        f"OC-SORT={oy.mean():.4f} ({len(oy)}f)"
    )

    tf = (ff - 2.0) / 30.0
    ts = (sf - 2.0) / 30.0
    tb = (bf - 2.0) / 30.0
    to = (of - 2.0) / 30.0

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 7.5,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 6.4,
            "axes.linewidth": 0.72,
            "axes.edgecolor": "#2F343A",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    c_fixed = "#0072B2"
    c_sams = "#D55E00"
    c_bt = "#6A3D9A"
    c_oc = "#009E73"
    c_grid = "#E2E6EA"

    fig, ax = plt.subplots(figsize=(3.467, 2.22))
    fig.subplots_adjust(left=0.135, right=0.985, top=0.80, bottom=0.185)

    # Raw faded traces
    ax.plot(to, oy, color=c_oc, lw=0.45, alpha=0.20, zorder=1)
    ax.plot(tf, fy, color=c_fixed, lw=0.45, alpha=0.22, zorder=2)
    ax.plot(tb, by, color=c_bt, lw=0.45, alpha=0.20, zorder=2)
    ax.plot(ts, sy, color=c_sams, lw=0.45, alpha=0.24, zorder=3)

    # Smoothed causal 31-frame trajectories
    ax.plot(tf, causal_ma(fy, 31), color=c_fixed, lw=1.30, label="SPHD fixed", zorder=5)
    ax.plot(ts, causal_ma(sy, 31), color=c_sams, lw=1.40, label="SAMS-PHD", zorder=7)
    ax.plot(tb, causal_ma(by, 31), color=c_bt, lw=1.25, ls="--", label="ByteTrack", zorder=6)
    ax.plot(to, causal_ma(oy, 31), color=c_oc, lw=1.30, label="OC-SORT", zorder=4)

    ax.set_xlim(0.0, 35.0)
    ax.set_ylim(0.0, 10.0)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.text(
        0.97,
        0.94,
        "cutoff = 10 m",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.4,
        color="#555B62",
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("OSPA (m)")
    ax.grid(True, linestyle="-", color=c_grid, lw=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.49, 1.02),
        ncol=2,
        frameon=False,
        handlelength=1.45,
        columnspacing=1.25,
        handletextpad=0.40,
        labelspacing=0.22,
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    MANUSCRIPT_PDF.parent.mkdir(parents=True, exist_ok=True)
    PREVIEW_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF)
    fig.savefig(MANUSCRIPT_PDF)
    fig.savefig(PREVIEW_PNG, dpi=240)
    plt.close(fig)
    print(f"Wrote {OUT_PDF}, {MANUSCRIPT_PDF}, and {PREVIEW_PNG}")


if __name__ == "__main__":
    main()
