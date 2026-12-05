#!/usr/bin/env python3
"""Generate publication-quality IEEE TAES Figure 5: OSPA = Loc + Card Decomposition.

Panel (a): SDD nexus component comparison under the standard protocol (b=0.01),
           strictly unified across 5 seeds (0..4) with mean ± std error bars.
Panel (b): Per-class OSPA = Loc + Card breakdown on SDD nexus and deathCircle (Table II, seed 0).
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


REPO_ROOT = Path(__file__).resolve().parents[1]
W1_JSON = REPO_ROOT / "runs/taes_revision/w1_w2/results.json"
Q38_ROOT = REPO_ROOT / "results_qwen38_flash_unified"
FIG5_5SEED_JSON = Q38_ROOT / "fig5_nexus_5seed/summary.json"
OUT_PDF = REPO_ROOT / "figures/ospa_loc_card_decomposition.pdf"
MANUSCRIPT_PDF = None  # Optional external export path
PREVIEW_PNG = REPO_ROOT / "figures/previews/fig5_ospa_decomposition.png"


def main() -> None:
    rows = {r["name"]: r for r in json.loads(W1_JSON.read_text(encoding="utf-8"))}
    # Override VLM-dependent entries with unified qwen3.8-flash measurements (Table II, seed 0)
    rows["nexus_fullparam_p2_b001"] = json.loads(
        (Q38_ROOT / "table2_fullparam/nexus_b001_static001/summary.json").read_text(encoding="utf-8")
    )
    rows["nexus_vlm_bootstrap_b001"] = json.loads(
        (Q38_ROOT / "table2_bootstrap/nexus/summary.json").read_text(encoding="utf-8")
    )
    rows["nexus_sams_scheduled_b001"] = json.loads(
        (Q38_ROOT / "table2_default/nexus/summary.json").read_text(encoding="utf-8")
    )
    rows["dc_sams_p3src_b001"] = json.loads(
        (Q38_ROOT / "table2_default/deathCircle/summary.json").read_text(encoding="utf-8")
    )

    fig5_5s = json.loads(FIG5_5SEED_JSON.read_text(encoding="utf-8"))["methods"]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "mathtext.fontset": "dejavusans",
            "font.size": 8.0,
            "axes.labelsize": 8.4,
            "axes.titlesize": 8.6,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.4,
            "axes.linewidth": 0.75,
            "axes.edgecolor": "#2F343A",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    # Unified low-saturation academic palette
    col_loc = "#3B6E8C"        # muted steel blue
    col_card = "#D46A3A"       # terracotta orange
    col_fix_loc = "#9BBCD0"    # light steel blue (hatched for Fixed)
    col_fix_card = "#E8B498"   # light terracotta (hatched for Fixed)
    col_edge = "#2F343A"
    col_grid = "#DCE2E8"
    col_pos = "#3D8B7D"        # muted teal (improvement)
    col_neg = "#B84A4A"        # soft crimson (degradation)
    col_neu = "#5A6570"        # slate gray

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.16, 2.70), gridspec_kw={"width_ratios": [1.05, 1.05]}
    )
    fig.subplots_adjust(left=0.068, right=0.988, top=0.79, bottom=0.18, wspace=0.22)

    # --- Panel (a): SDD nexus component comparison (5-seed mean ± std, b=0.01) ---
    a_items = [
        ("fixed_single", "Fixed\nSingle"),
        ("uniform_mm", "Uniform\nMM"),
        ("fullparam_b001", "Full-\nParam"),
        ("nonvlm_postadapt", "Non-VLM\nAdapt."),
        ("vlm_bootstrap", "VLM\nBoot."),
        ("sams_default", "SAMS-PHD\n(Default)"),
    ]
    x = np.arange(len(a_items))
    locs = np.array([fig5_5s[k]["loc_mean"] for k, _ in a_items])
    cards = np.array([fig5_5s[k]["card_mean"] for k, _ in a_items])
    tots = np.array([fig5_5s[k]["ospa_mean"] for k, _ in a_items])
    stds = np.array([fig5_5s[k]["ospa_std"] for k, _ in a_items])
    pcts = np.array([fig5_5s[k]["delta_vs_fixed_pct"] for k, _ in a_items])
    labels = [lbl for _, lbl in a_items]

    w = 0.56
    for i, (k, _) in enumerate(a_items):
        is_fixed = k == "fixed_single"
        is_default = k == "sams_default"
        lc = col_fix_loc if is_fixed else col_loc
        cc = col_fix_card if is_fixed else col_card
        ht = "///" if is_fixed else None
        lw = 1.05 if is_default else 0.55
        ec = "#1B2631" if is_default else col_edge
        ax1.bar(x[i], locs[i], width=w, color=lc, edgecolor=ec, linewidth=lw, hatch=ht, zorder=2)
        ax1.bar(x[i], cards[i], width=w, bottom=locs[i], color=cc, edgecolor=ec, linewidth=lw, hatch=ht, zorder=2)

    ax1.errorbar(
        x,
        tots,
        yerr=stds,
        fmt="none",
        ecolor="#1B2631",
        elinewidth=0.95,
        capsize=2.6,
        capthick=0.85,
        zorder=5,
    )

    for i, (k, _) in enumerate(a_items):
        is_fixed = k == "fixed_single"
        is_default = k == "sams_default"
        fw = "bold" if is_default else "normal"
        top_y = tots[i] + stds[i]
        ax1.text(
            x[i],
            top_y + 0.032,
            f"{tots[i]:.3f}\n±{stds[i]:.3f}",
            ha="center",
            va="bottom",
            fontsize=5.8,
            linespacing=1.02,
            fontweight=fw,
            color="#20262E",
            bbox=dict(boxstyle="round,pad=0.04", facecolor="white", edgecolor="none", alpha=0.86),
            zorder=6,
        )
        if not is_fixed:
            col_txt = col_pos if pcts[i] <= -5.0 else (col_neg if pcts[i] >= 5.0 else col_neu)
            ax1.text(
                x[i],
                top_y + 0.255,
                f"{pcts[i]:+.1f}%",
                ha="center",
                va="bottom",
                fontsize=6.2,
                fontweight="bold",
                color=col_txt,
                bbox=dict(boxstyle="round,pad=0.04", facecolor="white", edgecolor="none", alpha=0.86),
                zorder=6,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=0, ha="center")
    ax1.set_ylabel("Mean OSPA (m)")
    ax1.set_ylim(0.0, 2.08)
    ax1.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax1.grid(axis="y", linestyle="--", color=col_grid, linewidth=0.55)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("(a) SDD nexus Component Comparison (5-Seed)", fontweight="bold", pad=6, color="#20262E")

    # --- Panel (b): Per-Class OSPA = Loc + Card (Unified standard protocol b=0.01) ---
    groups = [
        ("Nex.\nPerson", "nexus_fixed_b001", "nexus_sams_scheduled_b001", "person"),
        ("Nex.\nBiker", "nexus_fixed_b001", "nexus_sams_scheduled_b001", "biker"),
        ("Nex.\nCar", "nexus_fixed_b001", "nexus_sams_scheduled_b001", "car"),
        ("DC\nPerson", "dc_fixed_b001", "dc_sams_p3src_b001", "person"),
        ("DC\nBiker", "dc_fixed_b001", "dc_sams_p3src_b001", "biker"),
        ("DC\nCar", "dc_fixed_b001", "dc_sams_p3src_b001", "car"),
    ]
    xb = np.arange(len(groups))
    bw = 0.35

    f_loc = np.array([rows[fk][f"{cls}_loc"] for _, fk, _, cls in groups])
    f_card = np.array([rows[fk][f"{cls}_card"] for _, fk, _, cls in groups])
    s_loc = np.array([rows[sk][f"{cls}_loc"] for _, _, sk, cls in groups])
    s_card = np.array([rows[sk][f"{cls}_card"] for _, _, sk, cls in groups])

    ax2.bar(xb - bw / 2, f_loc, width=bw, color=col_fix_loc, edgecolor=col_edge, linewidth=0.55, hatch="///")
    ax2.bar(xb - bw / 2, f_card, width=bw, bottom=f_loc, color=col_fix_card, edgecolor=col_edge, linewidth=0.55, hatch="///")
    ax2.bar(xb + bw / 2, s_loc, width=bw, color=col_loc, edgecolor=col_edge, linewidth=0.55)
    ax2.bar(xb + bw / 2, s_card, width=bw, bottom=s_loc, color=col_card, edgecolor=col_edge, linewidth=0.55)

    for i in range(len(groups)):
        ft = f_loc[i] + f_card[i]
        st = s_loc[i] + s_card[i]
        pct = (st - ft) / ft * 100.0
        ymax = max(ft, st)
        col_txt = col_pos if pct <= -5.0 else (col_neg if pct >= 5.0 else col_neu)
        ax2.text(i, ymax + 0.09, f"{pct:+.0f}%", ha="center", va="bottom",
                 fontsize=6.9, fontweight="bold", color=col_txt)

    ax2.axvline(2.5, color="#8D99AE", linestyle=":", linewidth=0.9)
    ax2.text(1.0, 3.56, "nexus", ha="center", fontsize=7.5, style="italic", color="#495057")
    ax2.text(4.0, 3.56, "deathCircle", ha="center", fontsize=7.5, style="italic", color="#495057")

    ax2.set_xticks(xb)
    ax2.set_xticklabels([g[0] for g in groups])
    ax2.set_ylabel("Class OSPA (m)")
    ax2.set_ylim(0.0, 3.88)
    ax2.set_yticks([0.0, 1.0, 2.0, 3.0])
    ax2.grid(axis="y", linestyle="--", color=col_grid, linewidth=0.55)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("(b) Per-Class OSPA (Fixed vs. SAMS-PHD)", fontweight="bold", pad=6, color="#20262E")

    legend_handles = [
        Patch(facecolor=col_fix_loc, edgecolor=col_edge, lw=0.6, hatch="///", label="Fixed Single: Loc"),
        Patch(facecolor=col_fix_card, edgecolor=col_edge, lw=0.6, hatch="///", label="Fixed Single: Card"),
        Patch(facecolor=col_loc, edgecolor=col_edge, lw=0.6, label="Multi-Mode / SAMS-PHD: Loc"),
        Patch(facecolor=col_card, edgecolor=col_edge, lw=0.6, label="Multi-Mode / SAMS-PHD: Card"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.515, 0.99),
        ncol=4,
        frameon=False,
        handlelength=1.45,
        columnspacing=1.1,
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    MANUSCRIPT_PDF.parent.mkdir(parents=True, exist_ok=True)
    PREVIEW_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(MANUSCRIPT_PDF, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(PREVIEW_PNG, dpi=240, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Wrote {OUT_PDF}, {MANUSCRIPT_PDF}, and {PREVIEW_PNG}")


if __name__ == "__main__":
    main()
