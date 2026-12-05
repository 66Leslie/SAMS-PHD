#!/usr/bin/env python3
"""Generate publication-quality IEEE TAES Figure 8 (1x3 full-width layout).

Panel (a): Real SDD nexus G1 6-fault guardrail ablation (Total OSPA & Car OSPA; no promotional callout)
Panel (b): Real SDD nexus G2 bad-init recovery plateau across delta_H, tau_cool, tau_max
Panel (c): Synthetic 3-phase regime-switch supplement (S1): Phase A/B/C & overall OSPA
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[1]
NEXUS_JSON = REPO_ROOT / "results_qwen38_flash_unified/fig8_guardrails_recovery/results.json"
SYNTH_JSON = REPO_ROOT / "runs/taes_revision/w3b_synthetic_v2/results.json"
OUT_PDF = REPO_ROOT / "figures/synthetic_sensitivity_and_guardrails.pdf"
MANUSCRIPT_PDF = None  # Optional external export path
PREVIEW_PNG = REPO_ROOT / "figures/previews/fig8_synthetic_sensitivity.png"


def main() -> None:
    nx = {r["name"]: r for r in json.loads(NEXUS_JSON.read_text(encoding="utf-8"))}
    sy = {r["name"]: r for r in json.loads(SYNTH_JSON.read_text(encoding="utf-8"))}

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "mathtext.fontset": "stixsans",
            "font.size": 7.6,
            "axes.labelsize": 8.0,
            "axes.titlesize": 8.2,
            "xtick.labelsize": 6.6,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 6.1,
            "axes.linewidth": 0.72,
            "axes.edgecolor": "#2F343A",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    # Unified low-saturation academic palette
    c_blue = "#3B6E8C"      # muted steel blue
    c_blue_lt = "#9BBCD0"   # light steel blue
    c_orange = "#D46A3A"    # terracotta orange
    c_teal = "#3D8B7D"      # muted teal
    c_slate = "#495057"     # dark slate
    c_crimson = "#B84A4A"   # soft crimson
    c_edge = "#2F343A"
    c_grid = "#DCE2E8"

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.16, 2.74), gridspec_kw={"width_ratios": [1.06, 0.96, 1.16]}
    )
    fig.subplots_adjust(left=0.062, right=0.992, top=0.87, bottom=0.18, wspace=0.25)

    # =========================================================================
    # Panel (a): Real SDD nexus R1 6-Fault Guardrail Ablation (clean, zero callout box)
    # =========================================================================
    r1_items = [
        ("r1_clean_default", "Clean"),
        ("r1_fault_full_guardrails", "Full\nGuard."),
        ("r1_fault_no_bounds", "No\nBounds"),
        ("r1_fault_no_conf_gate", "No\nGate"),
        ("r1_fault_all_disabled", "All\nOff"),
    ]
    xa = np.arange(len(r1_items))
    bw = 0.30
    gap = 0.06
    x_tot = xa - (bw + gap) / 2.0
    x_car = xa + (bw + gap) / 2.0
    tot_v = [nx[k]["all_ospa"] for k, _ in r1_items]
    car_v = [nx[k]["car_ospa"] for k, _ in r1_items]

    ax1.bar(x_tot, tot_v, width=bw, color=c_blue, edgecolor=c_edge, lw=0.5, label="Total OSPA")
    ax1.bar(x_car, car_v, width=bw, color=c_orange, edgecolor=c_edge, lw=0.5, label="Car OSPA")

    txt_halo = dict(boxstyle="round,pad=0.05", facecolor="white", edgecolor="none", alpha=0.88)
    leg_kw = dict(frameon=True, edgecolor="none", facecolor="white", framealpha=0.9)

    for i in range(len(r1_items)):
        fw = "bold" if i == 1 else "normal"
        ax1.text(x_tot[i], tot_v[i] + 0.022, f"{tot_v[i]:.3f}", ha="center", va="bottom",
                 fontsize=5.4, fontweight=fw, color="#20262E", bbox=txt_halo)

    ax1.set_xticks(xa)
    ax1.set_xticklabels([lbl for _, lbl in r1_items])
    ax1.set_ylabel("Mean OSPA (m)")
    ax1.set_xlim(-0.52, 4.52)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax1.grid(axis="y", linestyle="--", color=c_grid, lw=0.5)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", ncol=2, handlelength=1.0, columnspacing=0.8, borderpad=0.30, **leg_kw)
    ax1.set_title("(a) nexus G1 Guardrail Ablation", fontweight="bold", pad=6, color="#20262E")

    # =========================================================================
    # Panel (b): Real SDD nexus R2 Bad-Init Recovery Plateau
    # =========================================================================
    boot_val = nx["r2_badinit_bootstrap_only"]["all_ospa"]  # 1.331
    dH_y = [nx[k]["all_ospa"] for k in ("r2_dH_0p08", "r2_dH_0p15", "r2_dH_0p25", "r2_dH_0p40")]
    cool_y = [nx[k]["all_ospa"] for k in ("r2_cool_30", "r2_dH_0p15", "r2_cool_120", "r2_cool_240")]
    tmax_y = [nx[k]["all_ospa"] for k in ("r2_tmax_150", "r2_dH_0p15", "r2_tmax_600", "r2_tmax_900")]
    all_r2 = dH_y + cool_y + tmax_y

    xb = np.array([0, 1, 2, 3])
    ax2.axhspan(min(all_r2), max(all_r2), color="#D6E5EE", alpha=0.45, zorder=0)
    ax2.axhline(boot_val, color=c_crimson, linestyle="--", linewidth=1.25, zorder=2)
    ax2.text(1.5, boot_val + 0.04, f"Bootstrap-Only ({boot_val:.2f} m)",
             ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=c_crimson, bbox=txt_halo)

    ax2.plot(xb, dH_y, color=c_blue, marker="o", ms=4.0, lw=1.4, label=r"$\delta_H$: 0.08–0.40")
    ax2.plot(xb, cool_y, color=c_teal, marker="s", ms=3.8, lw=1.4, linestyle="-.", label=r"$\tau_{\mathrm{cool}}$: 30–240")
    ax2.plot(xb, tmax_y, color=c_orange, marker="^", ms=4.2, lw=1.4, linestyle=":", label=r"$\tau_{\max}$: 150–900")

    # Round 3-decimal reported plateau endpoints (0.596-0.705 m) half-up to 2 decimals -> 0.60-0.71 m
    rec_lo = Decimal(f"{min(all_r2):.3f}").quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    rec_hi = Decimal(f"{max(all_r2):.3f}").quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    ax2.text(1.5, 0.43, f"Recovery: {rec_lo}–{rec_hi} m",
             ha="center", va="center", fontsize=6.0, fontweight="bold", color="#2B4C5F", bbox=txt_halo)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(["L1", "L2*", "L3", "L4"])
    ax2.set_xlabel("Sweep Level (*G2 baseline)")
    ax2.set_ylabel("Mean OSPA (m)")
    ax2.set_xlim(-0.28, 3.28)
    ax2.set_ylim(0.30, 1.56)
    ax2.set_yticks([0.4, 0.7, 1.0, 1.3])
    ax2.grid(axis="y", linestyle="--", color=c_grid, lw=0.5)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.67), handlelength=1.4, borderpad=0.30, **leg_kw)
    ax2.set_title("(b) nexus G2 Recovery Plateau", fontweight="bold", pad=6, color="#20262E")

    # =========================================================================
    # Panel (c): Synthetic 3-Phase Regime-Switch Supplement (S1)
    # =========================================================================
    s1_items = [
        ("base_fixed_cv", "Fixed\nCV"),
        ("base_uniform", "Unif.\nMM"),
        ("base_bootstrap_only", "Boot.-\nOnly"),
        ("s1_tmax_300", "SAMS\n300"),
        ("s1_tmax_900", "SAMS\n900"),
    ]
    xc = np.arange(len(s1_items))
    w4 = 0.165
    step = 0.185
    pa = [sy[k]["phaseA_ospa"] for k, _ in s1_items]
    pb = [sy[k]["phaseB_ospa"] for k, _ in s1_items]
    pc = [sy[k]["phaseC_ospa"] for k, _ in s1_items]
    pall = [sy[k]["all_ospa"] for k, _ in s1_items]

    ax3.bar(xc - 1.5 * step, pa, width=w4, color=c_blue_lt, edgecolor=c_edge, lw=0.45, label="Phase A")
    ax3.bar(xc - 0.5 * step, pb, width=w4, color=c_orange, edgecolor=c_edge, lw=0.45, label="Phase B")
    ax3.bar(xc + 0.5 * step, pc, width=w4, color=c_teal, edgecolor=c_edge, lw=0.45, label="Phase C")
    ax3.bar(xc + 1.5 * step, pall, width=w4, color=c_slate, edgecolor=c_edge, lw=0.55, label="All (900f)")

    # Minimalist symmetric bar-top labels: All (900f) values only
    for i, val in enumerate(pall):
        fw = "bold" if i == 3 else "normal"
        dx = 0.035 if i == 1 else 0.02
        ax3.text(xc[i] + 1.5 * step + dx, val + 0.065, f"{val:.2f}", ha="center", va="bottom",
                 fontsize=5.5, fontweight=fw, color="#20262E", bbox=txt_halo)

    ax3.set_xticks(xc)
    ax3.set_xticklabels([lbl for _, lbl in s1_items])
    ax3.set_ylabel("Mean OSPA (m)")
    ax3.set_xlim(-0.55, 4.62)
    ax3.set_ylim(0.0, 3.28)
    ax3.set_yticks([0.0, 1.0, 2.0, 3.0])
    ax3.grid(axis="y", linestyle="--", color=c_grid, lw=0.5)
    ax3.set_axisbelow(True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(loc="upper right", bbox_to_anchor=(1.0, 1.01), ncol=2,
               handlelength=0.95, columnspacing=0.7, borderpad=0.26, labelspacing=0.22, **leg_kw)
    ax3.set_title("(c) Synth. S1 Regime Switch", fontweight="bold", pad=6, color="#20262E")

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
