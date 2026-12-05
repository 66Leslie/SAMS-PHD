#!/usr/bin/env python3
"""Aggregate all TAES Major Revision experiment suites into verified paper-ready tables & JSON."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Dict, List


REPO_ROOT = Path(__file__).resolve().parents[1]
REV_DIR = REPO_ROOT / "runs/taes_revision"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def mean_std(vals: List[float]) -> Dict[str, float]:
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": m, "std": s, "min": min(vals), "max": max(vals), "n": len(vals)}


def main() -> None:
    w1 = load_json(REV_DIR / "w1_w2/results.json") or []
    w3a = load_json(REV_DIR / "w3a_seeds/results.json") or []
    w4a = load_json(REV_DIR / "w4a_table4/results.json") or []
    w3b = load_json(REV_DIR / "w3b_synthetic/results.json") or []
    w3c = load_json(REV_DIR / "w3c_vlm_stability/summary.json")
    w4c = load_json(REV_DIR / "w4c_runtime/results.json") or []

    w1_map = {r["name"]: r for r in w1}
    w3a_map = {r["name"]: r for r in w3a}
    w4a_map = {r["name"]: r for r in w4a}

    # --- 1. 5-Seed Statistics (seed=0 from w1_w2 + seeds 1..4 from w3a_seeds) ---
    seed_groups = [
        ("Nexus b=0.02 — Fixed Single-Model", "nexus_fixed_b002", [f"nexus_fixed_b002_s{i}" for i in range(1, 5)]),
        ("Nexus b=0.02 — Uniform Multi-Mode", "nexus_uniform_b002", [f"nexus_uniform_b002_s{i}" for i in range(1, 5)]),
        ("Nexus b=0.02 — Non-VLM Post-Adapt", "nexus_nonvlm_postadapt_b002", [f"nexus_nonvlm_b002_s{i}" for i in range(1, 5)]),
        ("Nexus b=0.02 — SAMS-PHD Default", "nexus_sams_scheduled_b002", [f"nexus_sams_b002_s{i}" for i in range(1, 5)]),
        ("Nexus b=0.01 — Fixed Single-Model", "nexus_fixed_b001", [f"nexus_fixed_b001_s{i}" for i in range(1, 5)]),
        ("Nexus b=0.01 — SAMS-PHD Default", "nexus_sams_scheduled_b001", [f"nexus_sams_b001_s{i}" for i in range(1, 5)]),
        ("DeathCircle b=0.01 — Fixed Single-Model", "dc_fixed_b001", [f"dc_fixed_b001_s{i}" for i in range(1, 5)]),
        ("DeathCircle b=0.01 — Uniform Multi-Mode", "dc_uniform_b001", [f"dc_uniform_b001_s{i}" for i in range(1, 5)]),
        ("DeathCircle b=0.01 — SAMS-PHD Default", "dc_sams_p3src_b001", [f"dc_sams_b001_s{i}" for i in range(1, 5)]),
    ]

    seed_summary: List[Dict[str, Any]] = []
    for label, s0_key, s14_keys in seed_groups:
        recs = []
        if s0_key in w1_map:
            recs.append(w1_map[s0_key])
        for k in s14_keys:
            if k in w3a_map:
                recs.append(w3a_map[k])
        if not recs:
            continue
        seed_summary.append(
            {
                "label": label,
                "n_seeds": len(recs),
                "ospa": mean_std([r["all_ospa"] for r in recs]),
                "loc": mean_std([r["all_loc"] for r in recs]),
                "card": mean_std([r["all_card"] for r in recs]),
                "per_seed_ospa": [round(r["all_ospa"], 4) for r in recs],
            }
        )

    # Check per-seed win rates
    def win_rate(better_lbl: str, worse_lbl: str) -> str:
        b = next((x for x in seed_summary if x["label"] == better_lbl), None)
        w = next((x for x in seed_summary if x["label"] == worse_lbl), None)
        if not b or not w or b["n_seeds"] != w["n_seeds"]:
            return "n/a"
        wins = sum(1 for bv, wv in zip(b["per_seed_ospa"], w["per_seed_ospa"]) if bv < wv)
        return f"{wins}/{b['n_seeds']}"

    # --- 2. Matched Table IV (Fixed vs SAMS-PHD under identical perturbations) ---
    t4_pairs = [
        ("Reference (b=0.02, cov x1, kappa=0.010, noise x1)", w1_map.get("nexus_fixed_b002"), w1_map.get("nexus_sams_scheduled_b002")),
        ("Motion & birth cov x0.5", w4a_map.get("t4_fixed_cov_x0p5"), w4a_map.get("t4_sams_cov_x0p5")),
        ("Motion & birth cov x2.0", w4a_map.get("t4_fixed_cov_x2p0"), w4a_map.get("t4_sams_cov_x2p0")),
        ("Birth rate b=0.01 (0.5x)", w1_map.get("nexus_fixed_b001"), w1_map.get("nexus_sams_scheduled_b001")),
        ("Birth rate b=0.04 (2.0x)", w4a_map.get("t4_fixed_birth_0p04"), w4a_map.get("t4_sams_birth_0p04")),
        ("Clutter kappa=0.005 (0.5x)", w4a_map.get("t4_fixed_kappa_0p005"), w4a_map.get("t4_sams_kappa_0p005")),
        ("Clutter kappa=0.020 (2.0x)", w4a_map.get("t4_fixed_kappa_0p020"), w4a_map.get("t4_sams_kappa_0p020")),
        ("Sensor std_dev (r,b) x2.0", w4a_map.get("t4_fixed_sensor_noise_x2p0"), w4a_map.get("t4_sams_sensor_noise_x2p0")),
    ]
    t4_summary = []
    for label, fr, sr in t4_pairs:
        if fr and sr:
            delta_pct = (sr["all_ospa"] - fr["all_ospa"]) / fr["all_ospa"] * 100.0
            t4_summary.append(
                {
                    "perturbation": label,
                    "fixed_ospa": fr["all_ospa"],
                    "fixed_loc": fr["all_loc"],
                    "fixed_card": fr["all_card"],
                    "sams_ospa": sr["all_ospa"],
                    "sams_loc": sr["all_loc"],
                    "sams_card": sr["all_card"],
                    "delta_pct": delta_pct,
                }
            )

    out_json = {
        "seed_summary": seed_summary,
        "seed_win_rates": {
            "nexus_b002_sams_vs_fixed": win_rate("Nexus b=0.02 — SAMS-PHD Default", "Nexus b=0.02 — Fixed Single-Model"),
            "nexus_b002_sams_vs_uniform": win_rate("Nexus b=0.02 — SAMS-PHD Default", "Nexus b=0.02 — Uniform Multi-Mode"),
            "nexus_b002_sams_vs_nonvlm": win_rate("Nexus b=0.02 — SAMS-PHD Default", "Nexus b=0.02 — Non-VLM Post-Adapt"),
            "nexus_b001_sams_vs_fixed": win_rate("Nexus b=0.01 — SAMS-PHD Default", "Nexus b=0.01 — Fixed Single-Model"),
            "dc_b001_sams_vs_fixed": win_rate("DeathCircle b=0.01 — SAMS-PHD Default", "DeathCircle b=0.01 — Fixed Single-Model"),
        },
        "table4_matched": t4_summary,
        "w3b_synthetic": w3b,
        "w4c_runtime": w4c,
    }
    (REV_DIR / "aggregated_summary.json").write_text(json.dumps(out_json, indent=2) + "\n", encoding="utf-8")

    # Markdown report
    lines = ["# TAES Major Revision — Aggregated Verified Results\n"]
    lines.append("## 1. 5-Seed Multi-Seed Variability (mean ± std)\n")
    lines.append("| Configuration | Seeds | OSPA (m) | Loc (m) | Card (m) | Per-Seed OSPA |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for s in seed_summary:
        lines.append(
            f"| {s['label']} | {s['n_seeds']} | **{s['ospa']['mean']:.3f} ± {s['ospa']['std']:.3f}** | "
            f"{s['loc']['mean']:.3f} ± {s['loc']['std']:.3f} | {s['card']['mean']:.3f} ± {s['card']['std']:.3f} | "
            f"{s['per_seed_ospa']} |"
        )
    lines.append("\nWin rates: " + json.dumps(out_json["seed_win_rates"]) + "\n")

    lines.append("## 2. Matched Table IV Perturbation Study (Fixed vs SAMS-PHD)\n")
    lines.append("| Perturbation | Fixed OSPA (Loc/Card) | SAMS-PHD OSPA (Loc/Card) | Relative Gain |")
    lines.append("|---|---:|---:|---:|")
    for r in t4_summary:
        lines.append(
            f"| {r['perturbation']} | {r['fixed_ospa']:.3f} ({r['fixed_loc']:.2f}/{r['fixed_card']:.2f}) | "
            f"**{r['sams_ospa']:.3f}** ({r['sams_loc']:.2f}/{r['sams_card']:.2f}) | **{r['delta_pct']:+.1f}%** |"
        )

    if w3b:
        lines.append("\n## 3. W3b Synthetic Regime-Switch & Fault-Injection\n")
        lines.append("| Name | Sweep | All OSPA | Phase A | Phase B | Phase C | Queries | Kappa Disc. | Updates |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in w3b:
            lines.append(
                f"| {r['name']} | {r['sweep']} | **{r['all_ospa']:.3f}** | {r['phaseA_ospa']:.3f} | "
                f"{r['phaseB_ospa']:.3f} | {r['phaseC_ospa']:.3f} | {r.get('vlm_queries',0)} | "
                f"{r.get('kappa_discards',0)} | {r.get('updates_applied',0)} |"
            )

    if w4c:
        lines.append("\n## 4. W4c Computational Cost & Runtime Profiling\n")
        lines.append("| Config | Frames | Predict (ms) | Update (ms) | Core Total (ms) | Rate (Hz) | CPU % | Peak RAM (MB) | Local GPU |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in w4c:
            lines.append(
                f"| {r.get('label', r['name'])} | {r.get('frames',0)} | {r.get('predict_ms_mean',0):.2f} | "
                f"{r.get('update_ms_mean',0):.2f} | {r.get('core_ms_mean',0):.2f} | {r.get('core_hz',0):.1f} | "
                f"{r.get('cpu_pct_mean',0):.1f}% | {r.get('mem_mb_peak',0):.1f} | 0% (cloud API) |"
            )

    (REV_DIR / "aggregated_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {REV_DIR / 'aggregated_summary.md'}")


if __name__ == "__main__":
    main()
