#!/usr/bin/env python3
"""Generate unclipped [0, 10] m OSPA trajectory panels for Figs. 3 and 4(a)-(c) in unified style."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[1]
RAW = REPO_ROOT / "_archive/docs/paper_latex/overleaf/experiment_results_raw"
Q38 = REPO_ROOT / "results_qwen38_flash_unified"
W1 = REPO_ROOT / "runs/taes_revision/w1_w2"
FIG_DIRS = [
    REPO_ROOT / "figures",
]
PREVIEW_DIR = REPO_ROOT / "figures/previews"


def load_ospa_series(path: Path, col: str = "ospa_all") -> Tuple[np.ndarray, np.ndarray]:
    cols: List[str] = []
    frames: List[float] = []
    vals: List[float] = []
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
        frames.append(float(row["frame"]))
        vals.append(float(row[col]))
    return np.asarray(frames, dtype=float), np.asarray(vals, dtype=float)


def causal_ma(y: np.ndarray, window: int = 31) -> np.ndarray:
    out = np.empty_like(y, dtype=float)
    csum = np.cumsum(np.insert(y, 0, 0.0))
    for i in range(len(y)):
        lo = max(0, i - window + 1)
        out[i] = (csum[i + 1] - csum[lo]) / float(i - lo + 1)
    return out


def plot_curve_panel(
    out_name: str,
    series_list: List[Tuple[str, Path, str, float, int]],
    ylabel: str = "OSPA (m)",
    fps: float = 30.0,
    metric_col: str = "ospa_all",
) -> None:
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

    fig, ax = plt.subplots(figsize=(3.467, 2.167))
    fig.subplots_adjust(left=0.135, right=0.985, top=0.84, bottom=0.19)

    max_t = 35.0
    for label, path, color, lw, z in series_list:
        fr, y = load_ospa_series(path, col=metric_col)
        t = (fr - 1.0) / fps
        max_t = max(max_t, float(t[-1]) if len(t) else 35.0)
        ax.plot(t, y, color=color, lw=0.45, alpha=0.25, zorder=z)
        ax.plot(t, causal_ma(y, 31), color=color, lw=lw, label=label, zorder=z + 3)
        print(f"  {out_name} [{label}]: n={len(y)}, mean={y.mean():.4f}")

    ax.set_xlim(0.0, max_t)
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
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="-", color="#E2E6EA", lw=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ncol = len(series_list)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.48, 1.03),
        ncol=ncol,
        frameon=False,
        handlelength=1.25,
        columnspacing=0.85,
        handletextpad=0.35,
    )

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    for fdir in FIG_DIRS:
        fdir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fdir / f"{out_name}.pdf")
    fig.savefig(PREVIEW_DIR / f"{out_name}.png", dpi=220)
    plt.close(fig)


def main() -> None:
    c_fixed = "#0072B2"
    c_sams = "#D55E00"
    c_unif = "#009E73"

    # Fig. 3(a): MOT17-04 controlled
    plot_curve_panel(
        "exp_01_person_gt_curve",
        [
            ("Fixed prior", RAW / "I_single_class_multi_target/exp_01_single_class_person_gt/ospa_baseline_gt.txt", c_fixed, 1.35, 1),
            ("SAMS-PHD", Q38 / "cat1_mot17/mot17_controlled/ospa.txt", c_sams, 1.40, 2),
        ],
    )
    # Fig. 3(b): MOT17-04 Faster R-CNN
    plot_curve_panel(
        "exp_02_person_detector_curve",
        [
            ("Fixed prior", RAW / "I_single_class_multi_target/exp_02_single_class_person_det/ospa_baseline_det.txt", c_fixed, 1.35, 1),
            ("SAMS-PHD", Q38 / "cat1_mot17/mot17_frcnn/ospa.txt", c_sams, 1.40, 2),
        ],
    )
    # Fig. 3(c): SDD hyang two-class
    plot_curve_panel(
        "exp_03_person_biker_curve",
        [
            ("Fixed prior", RAW / "II_multi_class_multi_target/exp_03_multiclass_person_biker/ospa_baseline_person_biker.txt", c_fixed, 1.35, 1),
            ("SAMS-PHD", Q38 / "cat2_hyang/hyang_online/ospa.txt", c_sams, 1.40, 2),
        ],
    )
    # Fig. 4(a): SDD nexus car-only class-internal motion heterogeneity (b=0.02, b_0=0, qwen3.8-flash)
    f4 = Q38 / "fig4_b002_b0_0"
    plot_curve_panel(
        "exp_04_car_internal_curve",
        [
            ("Fixed CV", f4 / "fig4a_fixed_cv/ospa.txt", c_fixed, 1.35, 1),
            ("Uniform Static/CV", f4 / "fig4a_uniform_mm/ospa.txt", c_unif, 1.30, 2),
            ("SAMS-PHD", f4 / "fig4a_sams_live/ospa.txt", c_sams, 1.40, 3),
        ],
        ylabel="Car OSPA (m)",
        metric_col="ospa_car",
    )
    # Fig. 4(b): SDD nexus three-class car-only VLM adaptation (b=0.02, b_0=0, qwen3.8-flash)
    plot_curve_panel(
        "exp_05_car_only_adapted_curve",
        [
            ("Fixed prior", W1 / "nexus_fixed_b002/ospa.txt", c_fixed, 1.35, 1),
            ("Car-only VLM", f4 / "fig4b_car_vlm_live/ospa.txt", c_sams, 1.40, 2),
        ],
        ylabel="Overall OSPA (m)",
    )
    # Fig. 4(c): SDD nexus three-class all-class VLM (b=0.02, b_0=0, qwen3.8-flash)
    plot_curve_panel(
        "exp_06_07_all_class_ablation_curve",
        [
            ("Fixed", W1 / "nexus_fixed_b002/ospa.txt", c_fixed, 1.35, 1),
            ("Uniform MM", W1 / "nexus_uniform_b002/ospa.txt", c_unif, 1.30, 2),
            ("SAMS-PHD", Q38 / "table5_perturbations/t5_ref_b002/ospa.txt", c_sams, 1.40, 3),
        ],
        ylabel="Overall OSPA (m)",
    )


if __name__ == "__main__":
    main()
