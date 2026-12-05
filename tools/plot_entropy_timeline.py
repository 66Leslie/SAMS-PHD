#!/usr/bin/env python3
"""Generate publication-quality IEEE TAES Figure 6: Per-Class Entropy & Trigger Timeline.

Wide 1x3 full-width layout (Person | Biker | Car) with shared y-axes, crisp math-mode
Greek symbols ($\widehat{H}_t^c$, $\Delta H_t^c$, $\delta_H = 0.15$), consistent
faded-raw + bold-smoothed curves in BOTH upper ($\widehat{H}_t^c$) and lower
($\Delta H_t^c$) panels, and trigger markers placed accurately on smoothed curves.
"""

from __future__ import annotations

import csv
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


REPO_ROOT = Path(__file__).resolve().parents[1]
ENTROPY_ROOT = REPO_ROOT / "results_qwen38_flash_unified/table2_default/nexus"
OUT_PDF = REPO_ROOT / "figures/exp_06_entropy_trigger_timeline.pdf"
MANUSCRIPT_PDF = None  # Optional external export path
PREVIEW_PNG = REPO_ROOT / "figures/previews/fig6_entropy_timeline.png"


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def unique_frame_rows(rows: Iterable[Dict[str, str]]) -> List[Dict[str, str]]:
    by_frame: "OrderedDict[int, Dict[str, str]]" = OrderedDict()
    for row in rows:
        frame_raw = row.get("frame", "").strip()
        if not frame_raw:
            continue
        frame = int(float(frame_raw))
        if frame not in by_frame or row.get("triggered", "0").strip() == "1":
            by_frame[frame] = row
    return list(by_frame.values())


def unique_trigger_rows(rows: Iterable[Dict[str, str]]) -> List[Dict[str, str]]:
    by_frame: "OrderedDict[int, Dict[str, str]]" = OrderedDict()
    for row in rows:
        if row.get("triggered", "0").strip() != "1":
            continue
        frame_raw = row.get("frame", "").strip()
        if not frame_raw:
            continue
        frame = int(float(frame_raw))
        if frame not in by_frame:
            by_frame[frame] = row
    return list(by_frame.values())


def display_trigger_signal(row: Dict[str, str]) -> str:
    return row.get("signal", "trigger").strip() or "trigger"


def moving_average_segmented(
    frames: Sequence[int],
    values: Sequence[float],
    window: int = 15,
    gap_threshold: int = 45,
    reset_after_frames: Set[int] | None = None,
    causal: bool = False,
) -> tuple[List[float], List[float], Dict[int, float]]:
    """Smooth within each continuous segment (never smearing across gaps or H_ref resets)."""
    if not frames:
        return [], [], {}
    reset_set = reset_after_frames or set()
    segments: List[List[tuple[int, float]]] = [[(frames[0], values[0])]]
    for prev_f, f, v in zip(frames[:-1], frames[1:], values[1:]):
        if (f - prev_f) > gap_threshold or (prev_f in reset_set):
            segments.append([(f, v)])
        else:
            segments[-1].append((f, v))

    out_x: List[float] = []
    out_y: List[float] = []
    val_by_frame: Dict[int, float] = {}
    half = window // 2
    for seg_idx, seg in enumerate(segments):
        if seg_idx > 0:
            # Break cleanly on real gaps; connect smoothly only if adjacent
            prev_end_f = segments[seg_idx - 1][-1][0]
            if (seg[0][0] - prev_end_f) > gap_threshold:
                out_x.append(float("nan"))
                out_y.append(float("nan"))
        n = len(seg)
        seg_vals = [v for _, v in seg]
        for i, (f, _) in enumerate(seg):
            if causal:
                s = max(0, i - window + 1)
                e = i + 1
            else:
                s = max(0, i - half)
                e = min(n, i + half + 1)
            sm = sum(seg_vals[s:e]) / float(e - s)
            out_x.append(float(f))
            out_y.append(sm)
            val_by_frame[f] = sm
    return out_x, out_y, val_by_frame


def break_on_gaps(frames: Sequence[int], values: Sequence[float], gap_threshold: int = 45) -> tuple[List[float], List[float]]:
    if not frames:
        return [], []
    ox, oy = [float(frames[0])], [float(values[0])]
    for pf, f, v in zip(frames[:-1], frames[1:], values[1:]):
        if (f - pf) > gap_threshold:
            ox.append(float("nan"))
            oy.append(float("nan"))
        ox.append(float(f))
        oy.append(float(v))
    return ox, oy


def missing_intervals(rows: Sequence[Dict[str, str]], min_len: int = 12) -> List[tuple[int, int]]:
    intervals: List[tuple[int, int]] = []
    start: int | None = None
    prev: int | None = None
    for row in rows:
        frame_raw = row.get("frame", "").strip()
        if not frame_raw:
            continue
        frame = int(float(frame_raw))
        missing = not row.get("entropy", "").strip()
        if missing:
            if start is None:
                start = frame
            prev = frame
            continue
        if start is not None and prev is not None and (prev - start + 1) >= min_len:
            intervals.append((start, prev))
        start = None
        prev = None
    if start is not None and prev is not None and (prev - start + 1) >= min_len:
        intervals.append((start, prev))
    return intervals


def cooldown_skip_frames(selector_csv: Path) -> Set[int]:
    """Return frame indices where the VLM selector logged a cooldown skip (no API call)."""
    skips: Set[int] = set()
    if not selector_csv.is_file():
        return skips
    for row in read_csv_rows(selector_csv):
        if "cooldown: skip" in row.get("message", ""):
            fr = row.get("frame", "").strip()
            if fr:
                skips.add(int(float(fr)))
    return skips


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "mathtext.fontset": "stixsans",
            "font.size": 8.0,
            "axes.labelsize": 8.2,
            "axes.titlesize": 8.8,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 6.8,
            "axes.linewidth": 0.72,
            "axes.edgecolor": "#2F343A",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    # Unified curve colors matching the top legend 1:1 across all three panels
    col_H = "#2B5B84"          # steel navy for H_t^c (identical in all panels & legend)
    col_dH = "#495057"         # charcoal slate for Delta H_t^c (identical in all panels & legend)
    class_titles = {
        "person": "(a) Person",
        "biker": "(b) Biker",
        "car": "(c) Car",
    }
    sig_colors = {
        "entropy_rise": "#C0392B",  # crisp crimson
        "timeout": "#2A8C7E",       # muted teal (distinct from navy H_t^c curve)
    }
    sig_markers = {
        "entropy_rise": "^",
        "timeout": "s",
    }

    fig = plt.figure(figsize=(7.16, 2.86))
    outer = fig.add_gridspec(1, 3, left=0.075, right=0.990, top=0.77, bottom=0.140, wspace=0.11)

    for idx, cls in enumerate(["person", "biker", "car"]):
        inner = outer[idx].subgridspec(2, 1, height_ratios=[1.95, 1.25], hspace=0.09)
        ax = fig.add_subplot(inner[0])
        ax_d = fig.add_subplot(inner[1], sharex=ax)

        raw_rows = read_csv_rows(ENTROPY_ROOT / f"entropy_{cls}.csv")
        skip_frames = cooldown_skip_frames(ENTROPY_ROOT / f"vlm_selector_{cls}.csv")
        frame_rows = unique_frame_rows(raw_rows)
        triggers = unique_trigger_rows(raw_rows)
        trig_frames = {int(float(r["frame"])) for r in triggers}

        for st, en in missing_intervals(frame_rows):
            ax.axvspan(st, en, color="#CBD5E1", alpha=0.34, linewidth=0.0, zorder=0)
            ax_d.axvspan(st, en, color="#CBD5E1", alpha=0.34, linewidth=0.0, zorder=0)

        # Upper panel: normalized entropy (faded raw + bold 15-frame causal segmented average)
        ent_rows = [r for r in frame_rows if r.get("entropy", "").strip()]
        frames = [int(float(r["frame"])) for r in ent_rows]
        ent_vals = [float(r["entropy"]) for r in ent_rows]
        rx, ry = break_on_gaps(frames, ent_vals)
        sx, sy, _ = moving_average_segmented(
            frames, ent_vals, window=15, reset_after_frames=trig_frames, causal=True
        )

        ax.plot(rx, ry, color=col_H, linewidth=0.68, alpha=0.26, zorder=2)
        ax.plot(sx, sy, color=col_H, linewidth=1.55, zorder=3)

        # Lower panel: Delta H_t^c (identical 15-frame causal segmented smoothing as upper panel)
        d_rows = [r for r in frame_rows if r.get("entropy_delta_from_last_vlm", "").strip()]
        d_frames = [int(float(r["frame"])) for r in d_rows]
        d_vals = [float(r["entropy_delta_from_last_vlm"]) for r in d_rows]
        drx, dry = break_on_gaps(d_frames, d_vals)
        dsx, dsy, _ = moving_average_segmented(
            d_frames, d_vals, window=15, reset_after_frames=trig_frames, causal=True
        )

        ax_d.axhline(0.0, color="#9AA5B1", linewidth=0.65, zorder=1)
        ax_d.axhline(0.15, color=sig_colors["entropy_rise"], linewidth=0.90, linestyle="--", zorder=2)
        ax_d.plot(drx, dry, color="#8D99AE", linewidth=0.65, alpha=0.34, zorder=2)
        ax_d.plot(dsx, dsy, color=col_dH, linewidth=1.40, alpha=0.95, zorder=3)

        # Place trigger markers at exact instantaneous trigger states
        # Cooldown-skipped triggers (e.g., frame 8) use hollow triangles to distinguish from real API calls
        for row in triggers:
            fr = int(float(row["frame"]))
            ev = float(row["entropy"])
            sig = display_trigger_signal(row)
            col = sig_colors.get(sig, "#6C757D")
            mk = sig_markers.get(sig, "o")
            is_skip = fr in skip_frames
            if is_skip:
                ax.axvline(fr, color=col, linewidth=0.70, alpha=0.28, linestyle=":", zorder=1)
                ax.scatter([fr], [ev], marker="^", s=30, facecolor="white", edgecolor=col, linewidth=1.15, zorder=6)
                ax_d.axvline(fr, color=col, linewidth=0.65, alpha=0.22, linestyle=":", zorder=1)
            else:
                ax.axvline(fr, color=col, linewidth=0.75, alpha=0.36, linestyle="--", zorder=1)
                ax.scatter([fr], [ev], marker=mk, s=28, color=col, edgecolor="white", linewidth=0.55, zorder=5)
                ax_d.axvline(fr, color=col, linewidth=0.68, alpha=0.25, linestyle="--", zorder=1)
                d_raw = row.get("entropy_delta_from_last_vlm", "").strip()
                if d_raw:
                    dv = float(d_raw)
                    ax_d.scatter([fr], [dv], marker=mk, s=24, color=col, edgecolor="white", linewidth=0.55, zorder=5)

        ax.set_xlim(0, 1055)
        ax.set_ylim(-0.04, 1.06)
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.grid(True, linestyle="--", color="#E2E8F0", linewidth=0.5, zorder=0)
        ax.set_title(class_titles[cls], fontweight="bold", pad=5, color="#20262E")
        ax.tick_params(labelbottom=False, length=2.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax_d.set_ylim(-0.74, 0.62)
        ax_d.set_yticks([-0.5, 0.0, 0.5])
        ax_d.set_xticks([0, 300, 600, 900])
        ax_d.set_xlabel("Frame")
        ax_d.grid(True, linestyle="--", color="#E2E8F0", linewidth=0.5, zorder=0)
        ax_d.tick_params(length=2.5)
        ax_d.spines["top"].set_visible(False)
        ax_d.spines["right"].set_visible(False)

        if idx == 0:
            ax.set_ylabel(r"Entropy $\widehat{H}_t^c$")
            ax_d.set_ylabel(r"$\Delta H_t^c$")
        else:
            ax.tick_params(labelleft=False)
            ax_d.tick_params(labelleft=False)

    legend_handles = [
        Line2D([0], [0], color=col_H, lw=1.55, label=r"Smoothed $\widehat{H}_t^c$"),
        Line2D([0], [0], color=col_dH, lw=1.40, label=r"Smoothed $\Delta H_t^c$"),
        Line2D([0], [0], color=sig_colors["entropy_rise"], lw=0.90, ls="--", label=r"$\delta_H = 0.15$"),
        Patch(facecolor="#CBD5E1", alpha=0.45, edgecolor="#94A3B8", lw=0.5, label="Zero mass"),
        Line2D([0], [0], color=sig_colors["entropy_rise"], marker="^", ls="None", ms=5.0, label="Entropy rise"),
        Line2D([0], [0], color="white", markeredgecolor=sig_colors["entropy_rise"], markeredgewidth=1.15, marker="^", ls="None", ms=5.0, label="Cooldown skip"),
        Line2D([0], [0], color=sig_colors["timeout"], marker="s", ls="None", ms=4.5, label="Timeout"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.525, 0.995),
        ncol=4,
        frameon=False,
        handlelength=1.35,
        columnspacing=1.15,
        labelspacing=0.30,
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
