#!/usr/bin/env python3
"""Overlay two OSPA logs (baseline vs experiment) for named columns."""
import argparse
import csv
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
        # Use a symmetric, progressively growing window near the boundaries.
        # Example for window=15: sizes become 1,3,5,...,15 at the left edge,
        # stay 15 in the middle, then shrink symmetrically near the right edge.
        radius = min(half, idx, n - 1 - idx)
        start = idx - radius
        end = idx + radius + 1
        out[idx] = float(np.mean(y[start:end]))
    return out


def resolve_columns(header_cols, asked_cols, num_cols):
    if not header_cols:
        raise ValueError("missing '# columns:' header; cannot resolve named columns")
    index_map = {name: i for i, name in enumerate(header_cols)}
    resolved = []
    for name in asked_cols:
        if name not in index_map:
            raise ValueError(f"column '{name}' not found in header: {header_cols}")
        idx = index_map[name]
        if idx >= num_cols:
            raise ValueError(f"column '{name}' index={idx} exceeds data width={num_cols}")
        resolved.append((name, idx))
    return resolved


def pick_x(header_cols, data):
    if header_cols and "frame" in header_cols:
        return data[:, header_cols.index("frame")], "frame"
    return np.arange(data.shape[0], dtype=float), "index"


def parse_decision_specs(specs):
    out = []
    for spec in specs:
        if ":" not in spec:
            raise ValueError(f"invalid --decision spec '{spec}', expected type:path")
        target_type, path = spec.split(":", 1)
        target_type = target_type.strip()
        path = path.strip()
        if not target_type or not path:
            raise ValueError(f"invalid --decision spec '{spec}', expected type:path")
        out.append((target_type, Path(path)))
    return out


def parse_default_models(specs):
    out = {}
    for spec in specs:
        if ":" not in spec:
            raise ValueError(f"invalid --default-model spec '{spec}', expected type:model_id")
        target_type, model_id = spec.split(":", 1)
        out[target_type.strip()] = int(model_id.strip())
    return out


def load_inference_rows(inference_specs):
    rows = []
    for target_type, path in inference_specs:
        with path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if (row.get("ok") or "").strip() != "1":
                    continue
                frame_s = (row.get("frame") or "").strip()
                infer_ms_s = (row.get("infer_ms") or "").strip()
                end_time_s = (row.get("time_sec") or "").strip()
                model_s = (row.get("chosen_model_id") or "").strip()
                if not frame_s or not infer_ms_s or not end_time_s or not model_s:
                    continue
                rows.append(
                    {
                        "type": target_type,
                        "start_frame": int(frame_s),
                        "end_time_sec": float(end_time_s),
                        "infer_ms": float(infer_ms_s),
                        "model_id": int(model_s),
                    }
                )
    return rows


def load_decisions(decision_specs):
    decisions = {}
    for target_type, path in decision_specs:
        rows = []
        with path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if (row.get("ok") or "").strip() != "1":
                    continue
                frame_s = (row.get("frame") or "").strip()
                model_s = (row.get("chosen_model_id") or "").strip()
                if not frame_s or not model_s:
                    continue
                rows.append((int(frame_s), int(model_s)))
        dedup = {}
        for frame, model_id in rows:
            dedup[frame] = model_id
        decisions[target_type] = sorted(dedup.items())
    return decisions


def build_intervals(frame_min, frame_max, decisions, default_models):
    breakpoints = {int(frame_min)}
    for items in decisions.values():
        for frame, _model_id in items:
            if frame_min <= frame <= frame_max:
                breakpoints.add(frame)
    starts = sorted(breakpoints)
    if not starts:
        return []

    state = dict(default_models)
    indices = {target_type: 0 for target_type in decisions}
    intervals = []

    for i, start in enumerate(starts):
        for target_type, items in decisions.items():
            idx = indices[target_type]
            while idx < len(items) and items[idx][0] <= start:
                state[target_type] = items[idx][1]
                idx += 1
            indices[target_type] = idx
        end = (starts[i + 1] - 1) if i + 1 < len(starts) else int(frame_max)
        intervals.append((int(start), int(end), dict(state)))
    return intervals


def format_state_label(state):
    parts = []
    for target_type in sorted(state):
        parts.append(f"{target_type}={model_name(state[target_type])}")
    return ", ".join(parts)


def map_time_to_frame(times, frames, query_time):
    idx = int(np.searchsorted(times, query_time, side="right") - 1)
    idx = max(0, min(idx, len(times) - 1))
    return int(frames[idx])


def model_name(model_id):
    mapping = {
        0: "Static",
        1: "GRW",
        2: "CV",
        -1: "?",
    }
    return mapping.get(int(model_id), str(model_id))


def main():
    parser = argparse.ArgumentParser(description="Plot baseline vs experiment OSPA overlays.")
    parser.add_argument("--baseline", required=True, help="path to baseline OSPA txt")
    parser.add_argument("--experiment", required=True, help="path to experiment OSPA txt")
    parser.add_argument("--out", required=True, help="output image path")
    parser.add_argument("--columns", default="ospa_all,ospa_person,ospa_biker,ospa_car")
    parser.add_argument("--smooth", type=int, default=15)
    parser.add_argument("--title", default="OSPA compare: baseline vs experiment")
    parser.add_argument("--baseline-label", default="baseline")
    parser.add_argument("--experiment-label", default="experiment")
    parser.add_argument("--decision", action="append", default=[], help="repeatable, format type:path/to/vlm.csv")
    parser.add_argument("--default-model", action="append", default=[], help="repeatable, format type:model_id")
    parser.add_argument("--inference", action="append", default=[], help="repeatable, format type:path/to/vlm.csv")
    args = parser.parse_args()

    baseline_path = Path(args.baseline)
    exp_path = Path(args.experiment)
    out_path = Path(args.out)

    plot_cols = [x.strip() for x in args.columns.split(",") if x.strip()]
    if not plot_cols:
        raise ValueError("--columns is empty")

    b_header, b_data = parse_ospa(baseline_path)
    e_header, e_data = parse_ospa(exp_path)

    b_cols = resolve_columns(b_header, plot_cols, b_data.shape[1])
    e_cols = resolve_columns(e_header, plot_cols, e_data.shape[1])

    x_b, xlabel_b = pick_x(b_header, b_data)
    x_e, xlabel_e = pick_x(e_header, e_data)
    xlabel = "frame" if xlabel_b == "frame" and xlabel_e == "frame" else "index"

    n = min(len(x_b), len(x_e))
    x_b = x_b[:n]
    x_e = x_e[:n]

    n_panels = len(plot_cols)
    fig, axes = plt.subplots(
        n_panels,
        1,
        figsize=(13.5, max(3.2 * n_panels, 5.0)),
        dpi=130,
        facecolor="white",
        sharex=True,
    )
    if n_panels == 1:
        axes = [axes]

    baseline_color = "#1F77B4"
    experiment_color = "#D62728"
    interval_colors = ["#E8F1FB", "#FDEBD2", "#E8F6EC", "#F8E8F1", "#EFEAFB"]
    inference_colors = {
        "person": "#7AA6DA",
        "biker": "#E59A52",
    }

    intervals = []
    if args.decision:
        if xlabel != "frame":
            raise ValueError("--decision requires frame-based OSPA logs")
        decision_specs = parse_decision_specs(args.decision)
        decisions = load_decisions(decision_specs)
        default_models = parse_default_models(args.default_model)
        for target_type in decisions:
            default_models.setdefault(target_type, -1)
        frame_min = int(min(np.min(x_b), np.min(x_e)))
        frame_max = int(max(np.max(x_b), np.max(x_e)))
        intervals = build_intervals(frame_min, frame_max, decisions, default_models)

    inference_rows = []
    if args.inference:
        if xlabel != "frame":
            raise ValueError("--inference requires frame-based OSPA logs")
        inference_specs = parse_decision_specs(args.inference)
        inference_rows = load_inference_rows(inference_specs)
        exp_times = e_data[:n, e_header.index("time_sec")] if e_header and "time_sec" in e_header else None
        exp_frames = x_e
        if exp_times is None:
            raise ValueError("--inference requires experiment log with time_sec header")
        state_before = dict(default_models)
        for row in sorted(inference_rows, key=lambda x: (x["type"], x["start_frame"])):
            row["prev_model_id"] = state_before.get(row["type"], -1)
            state_before[row["type"]] = row["model_id"]
        for row in inference_rows:
            start_time = row["end_time_sec"] - row["infer_ms"] / 1000.0
            row["start_time_sec"] = start_time
            row["end_frame"] = map_time_to_frame(exp_times, exp_frames, row["end_time_sec"])

    cutoff_value = None
    for header, data in ((b_header, b_data), (e_header, e_data)):
        if header and "cutoff" in header:
            cutoff_idx = header.index("cutoff")
            if cutoff_idx < data.shape[1]:
                candidate = float(np.max(data[:n, cutoff_idx]))
                cutoff_value = candidate if cutoff_value is None else max(cutoff_value, candidate)

    for i, col in enumerate(plot_cols):
        ax = axes[i]
        ax.set_facecolor("white")
        b_idx = b_cols[i][1]
        e_idx = e_cols[i][1]

        b_y = b_data[:n, b_idx]
        e_y = e_data[:n, e_idx]

        short = col.replace("ospa_", "")
        ax.plot(x_b, b_y, color=baseline_color, alpha=0.15, linewidth=0.8, label=f"{args.baseline_label} raw")
        ax.plot(x_e, e_y, color=experiment_color, alpha=0.15, linewidth=0.8, label=f"{args.experiment_label} raw")

        b_sm = centered_moving_average(b_y, args.smooth)
        e_sm = centered_moving_average(e_y, args.smooth)
        ax.plot(x_b, b_sm, color=baseline_color, linewidth=2.0, label=f"{args.baseline_label} smooth")
        ax.plot(x_e, e_sm, color=experiment_color, linewidth=2.0, label=f"{args.experiment_label} smooth")

        ymin = float(min(np.min(b_y), np.min(e_y)))
        ymax = float(max(np.max(b_y), np.max(e_y)))
        padding = 0.08 * (ymax - ymin) if ymax > ymin else 0.5

        if intervals:
            for j, (start, end, state) in enumerate(intervals):
                ax.axvspan(start, end, color=interval_colors[j % len(interval_colors)], alpha=0.18, lw=0)

        if inference_rows and short in ("person", "biker"):
            panel_rows = [row for row in inference_rows if row["type"] == short]
            top_y = ymax + padding * 0.1
            for k, row in enumerate(panel_rows):
                color = inference_colors.get(row["type"], "#888888")
                ax.axvspan(row["start_frame"], row["end_frame"], color=color, alpha=0.14, lw=0)
                ax.axvline(row["start_frame"], color=color, alpha=0.6, linewidth=1.0, linestyle="--")
                ax.axvline(row["end_frame"], color=color, alpha=0.9, linewidth=1.2)
                y_text = top_y - (k % 4) * (padding * 0.28)
                ax.text(
                    0.5 * (row["start_frame"] + row["end_frame"]),
                    y_text,
                    f"{model_name(row['prev_model_id'])}->{model_name(row['model_id'])} ({row['start_frame']}->{row['end_frame']})",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="#333333",
                    bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": color, "alpha": 0.85},
                )

        ax.set_ylabel(short)
        if cutoff_value is not None and cutoff_value > 0.0:
            ax.set_ylim(0.0, cutoff_value)
        else:
            ax.set_ylim(ymin - padding, ymax + padding)
        ax.grid(True, color="#D4D4D4", linewidth=0.8, alpha=0.9)
        ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=9)

    axes[-1].set_xlabel(xlabel)
    fig.suptitle(args.title, fontsize=14)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.savefig(out_path, facecolor="white")
    print(str(out_path))


if __name__ == "__main__":
    main()
