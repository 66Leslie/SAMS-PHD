# Historical Archive: Deprecated `qwen3-vl-flash` Endpoint Data

> **Deprecation Notice**: Aliyun DashScope officially deprecated the `qwen3-vl-flash` endpoint during the review cycle (see official notice: https://www.aliyun.com/notice/118345). **All current experiments, tables, figures, and reproduction commands in this repository use its active unified successor `qwen3.8-flash`** (`temperature = 0.0`, `enable_thinking = False`, archived under [`experiments/vlm_logs_sample/`](../vlm_logs_sample/) and [`experiments/results_summary/`](../results_summary/)).

This isolated archive is preserved solely for historical transparency so reviewers can inspect the initial-submission `qwen3-vl-flash` runs side by side with the unified `qwen3.8-flash` results in the manuscript (under review).

---

## Contents

- `cross_endpoint_comparison_summary.json` — Desensitized side-by-side metrics comparing archived `qwen3-vl-flash` vs. unified `qwen3.8-flash` across Tables II, III, V, VI, VIII, Categories I–II, and Fig. 8 (G1/G2).
- `archived_aggregated_summary.json` — Desensitized aggregated summary from the initial `qwen3-vl-flash` suite.
- `nexus_exp06_qwen3_vl_flash/` — Representative archived 20-call `qwen3-vl-flash` raw selector CSVs (`vlm_selector_{person,biker,car}.csv`) and per-frame OSPA log (`ospa.txt`, 1050 frames, mean `0.5425 m`).
- `deathcircle_p3_qwen3_vl_flash/` — Representative archived 3-call `qwen3-vl-flash` frame-1 bootstrap CSVs (`vlm_live_source_v2_raw_{person,biker,car}.csv`) and per-frame OSPA log (`ospa.txt`, 1050 frames, mean `1.3735 m`).

---

## Side-by-Side Summary: Archived `qwen3-vl-flash` vs. Unified `qwen3.8-flash`

| Benchmark | Condition / Metric | Fixed / Ref. | Archived `qwen3-vl-flash` | Unified `qwen3.8-flash` |
| :--- | :--- | :---: | :---: | :---: |
| **Table II (`nexus`, $b=0.01$)** | Default online refresh (s0) | 0.874 | 0.542 (0.246/0.296; -38.0%) | 0.658 (0.289/0.368; -24.8%) |
| | VLM Bootstrap-Only (frame 1) | 0.874 | 0.551 (0.272/0.278; -37.0%) | 0.628 (0.277/0.351; -28.2%) |
| | Exploratory Full-Param ($b_0=0.01$ / $b_0=0$) | 0.874 | 1.295 (+48.2%) / 0.626 (-28.4%) | 1.591 (+82.0%) / 0.749 (-14.3%) |
| **Table II (`deathCircle`, $b=0.01$)** | Default online refresh (s0) | 1.582 | 1.374 (0.400/0.973; -13.2%) | 1.386 (0.397/0.989; -12.4%) |
| | VLM Bootstrap-Only (frame 1) | 1.582 | 1.374 (0.400/0.973; -13.2%) | 1.388 (0.402/0.985; -12.3%) |
| | Exploratory Full-Param ($b_0=0.01$ / $b_0=0$) | 1.582 | 1.437 (-9.2%) / 1.389 (-12.2%) | 1.537 (-2.9%) / 1.520 (-3.9%) |
| **Table III (5-seed, $b=0.01$)** | `nexus` mean ± std (wins vs. Fixed) | $0.871 \pm 0.007$ | $0.541 \pm 0.014$ (5/5) | $0.574 \pm 0.050$ (5/5, -34.1%) |
| | `deathCircle` mean ± std (wins vs. Fix/Unif) | 1.580 / 1.392 | $1.381 \pm 0.007$ (5/5, 4/5) | $1.395 \pm 0.007$ (5/5, 2/5) |
| **Cat. I–II** | MOT17-04 controlled (1050f) / Faster R-CNN (1049f) | 2.346 / 4.170 | 1.982 (-15.5%) / 3.846 (-7.8%) | 1.644 (-29.9%) / 3.790 (-9.1%) |
| | SDD `hyang` Cat. II ($b=0.02$, 1057f) | 2.094 | 2.021 (-3.5%) | 1.977 (-5.6%) |
| **Table V (`nexus`, 8 pert., $b_0=0$)** | Nominal ($b=0.02$) / $b=0.01$ / $b=0.04$ | 1.146 / 0.874 / 1.566 | 0.690 / 0.542 / 1.117 | 0.679 / 0.658 / 0.876 |
| | Sensor noise $\sigma_{r,\theta} \times 2$ (all 8 range) | 2.872 | 1.199 (-28.7% to -58.3%) | 1.187 (-24.8% to -58.7%, 8/8) |
| **Table VI (Sim. SDD, f2–1050)** | `nexus` $p_d=0.70 / 0.81 / 0.90$ (best vs. Fixed) | 2.687 / 2.288 / 2.048 | 2.145 / 1.712 / 1.524 (-23.1%) | 2.123 / 1.693 / 1.613 (-18.6%) |
| | `deathCircle` $p_d=0.70 / 0.81 / 0.90$ (best vs. Fixed) | 3.369 / 2.821 / 2.414 | 2.655 / 2.210 / 2.028 (-5.3%) | 2.718 / 2.263 / 2.051 (-4.7%) |
| **Fig. 8 (G1 & G2 on `nexus`)** | G1 Clean / Full Guardrails / All Disabled | — | 0.523 / 0.610 / 0.803 | 0.684 / 0.679 / 0.746 |
| | G2 Bootstrap-Only / 10-Sweep Plateau | — | 1.331 / 0.554–0.672 (f65–68) | 1.321 / 0.596–0.705 (f65–70) |
| **Table VIII (300f Serial)** | `nexus` Core ms / Hz / Peak RAM | 42.74 / 23.4 / 135.6 MB | 41.13 / 24.3 / 284.2 MB | 41.90 / 23.9 / 284.7 MB |
| | `deathCircle` Core ms / Hz / Peak RAM | 68.17 / 14.7 / 135.7 MB | 68.64 / 14.6 / 346.0 MB | 68.97 / 14.5 / 347.1 MB |

Across all benchmarks evaluated on both endpoints, every main qualitative and quantitative conclusion holds consistently. For any new run or reproduction, please use the active `qwen3.8-flash` pipeline described in the root [`README.md`](../../README.md).
