# SAMS-PHD

Official code, ROS Noetic Docker environment, strict zero-shot VLM prompt templates, complete desensitized **184-call unified `qwen3.8-flash` live log archive**, core experiment summaries, and evaluation/plotting suite for:

> **SAMS-PHD: Scene-Aware Multi-Mode Semantic PHD Filtering for Multi-Target Tracking** *(manuscript under review)*  
> Xuewen Zhao, Philip Dames, and Jun Chen

---

## 1. Overview & Architecture

**SAMS-PHD** calibrates the prediction-side motion-mode priors and transition matrices of a recursive Bayesian multi-target tracker online using low-rate visual scene context while keeping the sensor measurement update strictly invariant:

1. **Zero-Shot Scene-Motion Descriptor (`qwen3.8-flash`)**: At sub-hertz rates (frame-1 bootstrap, staleness timeout $\tau_{\max}$, or posterior mode-entropy rise $\widehat{H}_{t-1}^c > \widehat{H}_{\mathrm{ref}}^c + \delta_H$), an asynchronous VLM query (`qwen3.8-flash`, `temperature=0.0`, `enable_thinking=False`) receives a single overhead snapshot, the target class name, and concise kinematic definitions of the candidate motion library $\mathcal{L} = \{\text{Static}, \text{GRW}, \text{CV}\}$, returning a strict JSON descriptor $d_t^c = \{\mathcal{A}_t^c, \pi_t^c, \beta_t^c, \kappa_t^c, r_t^c\}$.
2. **Deterministic Constrained Adapter (`vlm_mode_transition_adapter.py`)**: Enforces strict list-schema validation (rejecting malformed or dictionary-formatted `prior` payloads back to neutral defaults), confidence gating ($\kappa_t^c \ge \kappa_{\min} = 0.30$), positive-floor simplex-box projection ($\epsilon_\rho = 10^{-3}$), confidence-weighted anchor blending ($\alpha_{\mathrm{anc}} = 0.35$), and row-stochastic transition bounds ($T_{\min} = 0.005, T_{\max} = 0.995$), compiling valid class-conditioned parameters $\Lambda_t^c = \{\rho_t^c, T_t^c\} \in \Omega_c$.
3. **Mode-Augmented Semantic PHD Recursion**: Calibrated $(\rho_t^c, T_t^c)$ enter exclusively surviving-particle mode switching and newborn-particle mode allocation on the prediction side under the standardized filter protocol ($b = 0.01, b_0 = 0$; note that the base dynamic motion YAML files under `phd_filter/config/` carry a nominal `birth_rate: 0.02` reference center, which is overridden to `b = 0.01, b_0 = 0` by the launch/runner scripts in all standard evaluations); the geometric–semantic measurement likelihood, detection probability $p_d$, clutter intensity $\gamma$, and missed-detection update remain identical to fixed Semantic PHD (SPHD).
4. **Arrival-Frame-Aligned Offline Replay (`vlm_decision_replay.py`)**: Replays logged `qwen3.8-flash` descriptors at the exact frame on which the asynchronous response arrived during live execution (resolved from each replay directory's `ospa.txt` and `vlm_mode_*.csv`), reproducing seed-0 live runs on **1050/1050 frames (`0.000 m` max difference)**.

### Coordinate Frame & Evaluation Metric

- **Normalized 2-D tracking plane**: Image coordinates are mapped onto a normalized 2-D tracking plane via isotropic linear pixel-to-meter scaling with nominal width **40.0 m** preserving image aspect ratio ($48.0\text{ px/m}$ on MOT17-04 and SDD `hyang`; $17.9\text{--}49.2\text{ px/m}$ across remaining SDD scenes) rather than camera-calibrated physical ground-plane projection. All reported values in `m` denote nominal map-coordinate units on this unified evaluation plane, and all relative percentage reductions are scale-invariant.
- **Exact additive OSPA decomposition**: Tracking error is evaluated using OSPA with cutoff $c_{\mathrm{ospa}} = 10\text{ m}$ and order $p = 1$ (lower is better), where per-frame $\mathrm{OSPA} = \mathrm{Loc} + \mathrm{Card}$ holds to machine precision ($< 5 \times 10^{-10}$).

### Repository Layout

```text
SAMS-PHD/
├── CITATION.cff                     # Citation metadata (v2.0.0)
├── LICENSE                          # MIT License
├── README.md                        # Setup, unified qwen3.8-flash results, and reproduction commands
├── experiments/
│   ├── paper_manifest.yaml          # Machine-readable paper table/figure & experiment manifest
│   ├── run.py                       # Unified dry-run / execution CLI
│   ├── prompts/                     # Strict zero-shot VLM prompt templates (default & full-param ablation)
│   ├── results_summary/             # Desensitized JSON summaries aligned with Tables II–VIII & Figs. 3–9
│   └── vlm_logs_sample/             # Complete desensitized 184-call qwen3.8-flash live log archive
├── LLM_PHDmix/
│   ├── docker/noetic/               # Self-contained ROS Noetic Docker environment
│   └── ros_ws/src/                  # 5 ROS packages: maps, phd_msgs, phd_sensor, phd_filter, mot17_tools
└── tools/                           # Table II–VIII runners, S1 synthetic benchmark, verify_paper_numbers.py & plots
```

Raw datasets (MOT17, SDD), full simulation binaries, manuscripts, and third-party external tracker checkouts are not redistributed in this repository.

---

## 2. Core Paper Results (Unified `qwen3.8-flash`, Tables II–VIII)

### Table II — Component Ablations & Per-Class OSPA on SDD `nexus` and `deathCircle` ($b = 0.01, b_0 = 0$, seed 0)

| Scene | Variant | OSPA (m) | Loc / Card (m) | $\Delta$ vs. Fixed | Est. $n$ | Person / Biker / Car (m) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `nexus` (1050f, GT $n=30.53$) | Fixed single-model (GRW/CV/CV) | 0.874 | 0.300 / 0.574 | — | 32.25 | 2.350 / 1.100 / 0.660 |
| `nexus` | Uniform multi-mode $[0.5, 0.5]$ | 1.185 | 0.220 / 0.965 | +35.5% | 33.84 | 1.211 / 1.032 / 1.179 |
| `nexus` | Non-VLM posterior-adaptive ($\rho, T$) | 0.641 | 0.218 / 0.423 | -26.7% | 31.74 | 1.413 / 0.794 / 0.526 |
| `nexus` | Exploratory Full-Param ($b_0=0.01$ / matched $b_0=0$) | 1.591 / 0.749 | 0.201 / 1.390 | +82.0% | 35.57 | 1.692 / 1.275 / 1.559 |
| `nexus` | VLM Bootstrap-Only (frame 1, 3 calls) | **0.628** | 0.277 / 0.351 | **-28.2%** | 31.27 | 1.268 / 0.983 / 0.541 |
| `nexus` | **SAMS-PHD (Default, 19 calls)** | 0.658 | 0.289 / 0.368 | -24.8% | 31.44 | 1.316 / 0.896 / 0.580 |
| `deathCircle` (1050f, GT $n=51.40$) | Fixed single-model (GRW/CV/CV) | 1.582 | 0.558 / 1.024 | — | 48.78 | 3.074 / 1.583 / 0.740 |
| `deathCircle` | Uniform multi-mode $[0.5, 0.5]$ | 1.388 | 0.396 / 0.992 | -12.3% | 45.92 | 1.494 / 1.590 / 0.606 |
| `deathCircle` | Non-VLM posterior-adaptive ($\rho, T$) | 1.394 | 0.436 / 0.958 | -11.9% | 46.39 | 1.831 / 1.588 / 0.527 |
| `deathCircle` | Exploratory Full-Param ($b_0=0.01$ / matched $b_0=0$) | 1.537 / 1.520 | 0.537 / 1.000 | -2.9% | 49.23 | 2.130 / 1.799 / 0.794 |
| `deathCircle` | VLM Bootstrap-Only (frame 1, 3 calls) | 1.388 | 0.402 / 0.985 | -12.3% | 46.23 | 1.542 / 1.613 / 0.648 |
| `deathCircle` | **SAMS-PHD (Default, 24 calls)** | **1.386** | 0.397 / 0.989 | **-12.4%** | 46.26 | 1.535 / 1.601 / 0.611 |

### Table III — Five-Seed Variability (Boost MT19937 seeds 0–4, $b = 0.01, b_0 = 0$)

| Scene | Variant | OSPA (m) | Loc (m) | Card (m) |
| :--- | :--- | :---: | :---: | :---: |
| `nexus` | Fixed single-model | $0.871 \pm 0.007$ | $0.298 \pm 0.004$ | $0.573 \pm 0.003$ |
| `nexus` | Uniform multi-mode | $1.157 \pm 0.029$ | $0.231 \pm 0.008$ | $0.926 \pm 0.035$ |
| `nexus` | Full-Param ($b_0=0.01$) | $1.569 \pm 0.038$ | $0.206 \pm 0.004$ | $1.362 \pm 0.040$ |
| `nexus` | Non-VLM adaptive | $0.643 \pm 0.010$ | $0.226 \pm 0.005$ | $0.418 \pm 0.008$ |
| `nexus` | VLM Bootstrap-Only | **$0.552 \pm 0.045$** | $0.265 \pm 0.008$ | $0.286 \pm 0.038$ |
| `nexus` | **SAMS-PHD Default** | $0.574 \pm 0.050$ | $0.269 \pm 0.013$ | $0.305 \pm 0.040$ |
| `deathCircle` | Fixed single-model | $1.580 \pm 0.009$ | $0.557 \pm 0.006$ | $1.023 \pm 0.011$ |
| `deathCircle` | Uniform multi-mode | **$1.392 \pm 0.006$** | $0.394 \pm 0.004$ | $0.998 \pm 0.009$ |
| `deathCircle` | **SAMS-PHD Default** | $1.395 \pm 0.007$ | $0.406 \pm 0.005$ | $0.989 \pm 0.007$ |

SAMS-PHD Default beats Fixed on **5/5 seeds** on both scenes (and beats Uniform on 2/5 seeds on `deathCircle`). Arrival-frame-aligned replay matches seed-0 live runs on 1050/1050 frames (`0.000 m` max diff).

### Table IV — Unified `qwen3.8-flash` 184-Call Query Audit & Repeated-Query Stability

- **Grand Total (184 live `qwen3.8-flash` calls)**: **184/184 (100.0%)** valid JSON, **178/184 (96.74%)** strict list-schema accepted, **6/184 (3.26%)** safe schema fallback to neutral `[0.50, 0.50]`, and **1/184 (0.54%)** $\kappa_{\min} = 0.30$ discard (ultra-sparse `coupa/biker`, $\kappa = 0.00$, reverted to neutral; $\min \kappa = 0.60$ across accepted calls).
- **Table IV(a) — 104 Task Calls (30 fps, sub-hertz `0.029–0.686 Hz` total; `0.028–0.229 Hz/class`)**:
  - Cat. I MOT17-04 controlled / Faster R-CNN: 1 / 1 calls (`0.029 Hz`, mean lat. `3.18 / 3.35 s`, $\min \kappa = 0.95$).
  - Cat. II SDD `hyang` online two-class: 4 calls (`0.114 Hz`, mean lat. `2.00 s`, $\min \kappa = 0.85$).
  - Cat. III `nexus` car-only / 3-cls car-VLM: 7 / 8 calls (`0.200 / 0.229 Hz`, mean lat. `2.21 / 2.12 s`, 1 schema fallback).
  - Cat. III `nexus` Default online: 19 calls (`0.543 Hz`, mean lat. `1.80 s`, $\min \kappa = 0.90$, 0 fallbacks).
  - Cross-Scene `deathCircle` Default online: 24 calls (`0.686 Hz`, mean lat. `2.06 s`, $\min \kappa = 0.60$, 2 schema fallbacks).
  - Table II Full-Param init `nexus` / `deathCircle`: 3 / 3 calls (`0.086 Hz`, mean lat. `3.37 / 4.23 s`, $\min \kappa = 0.60$).
  - Table VII 8 SDD scene families bootstrap: 18 calls (`0.057–0.118 Hz`, mean lat. `2.86 s`, $\min \kappa = 0.90$, 1 schema fallback on `little/person`).
  - Sec. V-F 8 ultra-sparse clips bootstrap: 16 calls (`0.057–0.118 Hz`, mean lat. `2.47 s`, 1 $\kappa_{\min}$ discard on `coupa/biker`).
- **Table IV(b) — 80-Call Repeated-Query Stability (`qwen3.8-flash`, `temperature=0.0`, `enable_thinking=False`, 20 repeats $\times$ 4 cases)**:
  - `nexus/car` (`[Static, CV]`): 100% JSON / 100% schema, 100% Static (20/20), prior $[0.990 \pm 0.021, 0.010 \pm 0.021]$, $\kappa = 0.983 \pm 0.025$, lat. `1.89 / 2.30 s` (mean / P95).
  - `nexus/person` (`[GRW, CV]`): 100% JSON / 95% schema (1 dict-prior fallback), 100% balanced $[0.500, 0.500]$ (19/19), $\kappa = 0.900$, lat. `2.48 / 6.25 s`.
  - `deathCircle/car` (`[Static, CV]`): 100% JSON / 100% schema, 100% balanced $[0.500, 0.500]$ (20/20), $\kappa = 0.900$, lat. `2.33 / 2.84 s`.
  - `hyang/person` (`[GRW, CV]`): 100% JSON / 95% schema (1 dict-prior fallback), 100% balanced $[0.500, 0.500]$ (19/19), $\kappa = 0.884 \pm 0.069$, lat. `2.47 / 3.32 s`.

### Table V — Matched Parameter-Perturbation Check on SDD `nexus`

Across the nominal perturbation center ($b=0.02, \gamma=0.01$: `0.679` vs. `1.146 m`, **-40.8%**) and 7 symmetric perturbations (motion/birth covariance $\times 0.5 / \times 2.0$, birth rate $b \in \{0.01, 0.04\}$, clutter $\gamma \in \{0.005, 0.020\}$, and sensor noise $\sigma_{r,\theta} \times 2$), SAMS-PHD reduces OSPA by **-24.8% to -58.7%** (`1.187` vs. `2.872 m` under $2\times$ sensor noise).

### Table VI — Four-Level $p_d$ Sensitivity Sweep on Simulated SDD Detections (Frames 2–1050)

| Scene | Sensor $p_d$ | Fixed OSPA (m) | SAMS-PHD OSPA (m) | $\Delta$ vs. Fixed | Reference Trackers |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `nexus` | 0.70 / 0.81 / 0.90 / $[0.95, 0.99]$ | 2.687 / 2.288 / 2.048 / **1.981** | 2.123 / 1.693 / **1.613** / 3.047 | -21.0% / **-26.0%** / -21.3% / +53.8% | ByteTrack: 1.669; OC-SORT: 4.699 |
| `deathCircle` | 0.70 / 0.81 / 0.90 / $[0.95, 0.99]$ | 3.369 / 2.821 / 2.414 / **2.142** | 2.718 / 2.263 / 2.051 / **2.041** | -19.3% / **-19.8%** / -15.0% / -4.7% | ByteTrack: **1.743**; OC-SORT: 4.892 |

### Table VII — Unified Cross-Scene Generalization Across All 8 SDD Scene Families (`qwen3.8-flash`, 100% Frame-1 Bootstrap)

| Scene (Classes, Frames, GT/f) | Fixed (m) | Uniform $[0.5, 0.5]$ (m) | SAMS-PHD (m) | $\Delta$ vs. Fixed | $\Delta$ vs. Uniform |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `deathCircle` (P+B+C, 1050, 51.4) | 1.582 | **1.388** | **1.388** | -12.3% | 0.0% |
| `nexus` (P+B+C, 1050, 30.5) | 0.874 | 1.185 | **0.535** | **-38.8%** | **-54.8%** |
| *Sub-mean: 3-class ($n=2$)* | *1.228* | *1.286* | ***0.961*** | *-25.6% (-21.7%)* | ***-27.4% (-25.3%)*** |
| `gates` (P+B, 1050, 33.1) | 1.820 | **0.947** | 0.988 | -45.7% | +4.3% |
| `little`† (P+B, 1050, 18.0) | 1.751 | **1.022** | 1.040 | -40.6% | +1.7% |
| `hyang` (P+B, 1057, 22.2) | 1.934 | **1.609** | 1.619 | -16.2% | +0.6% |
| `quad` (P+B, 509, 12.2) | 2.357 | **0.993** | 1.100 | -53.3% | +10.9% |
| `bookstore` (P+B, 1050, 27.3) | 1.852 | **0.846** | 0.884 | -52.3% | +4.5% |
| `coupa` (P+B, 1050, 10.6) | 2.055 | 1.869 | **1.826** | -11.1% | -2.3% |
| *Sub-mean: 2-class ($n=6$)* | *1.962* | ***1.214*** | *1.243* | *-36.6% (-36.6%)* | *+3.3% (+2.4%)* |
| **Overall Mean (8)** | **1.778** | **1.232** | **1.173** | **-33.8% (-34.1%)** | **-4.4% (-4.9%)** |

† `little/person` returned a dictionary-formatted `prior` payload, rejected by strict list-schema validation and reverted cleanly to neutral $[0.50, 0.50]$ ($T_{\mathrm{diag}}=0.970$).

### Table VIII — End-to-End Serial Runtime & Resource Profiling (300 frames/run, 0 MB / 0% Local GPU)

| Scenario / Variant | Particles | Core Predict + Update (ms) | Throughput (Hz) | Active Cores (Avg/Pk) | Peak RAM | VLM Rate (Amort.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Cat. I MOT17-04 (1-cls, Fixed) | 11,933 | 55.13 | 18.1 | 0.62 / 0.94 | 110.1 MB | 0.00 Hz (0.0 ms) |
| Cat. II `hyang` (2-cls, Fixed) | 1,912 | 10.32 | 96.9 | 0.26 / 0.92 | 111.7 MB | 0.00 Hz (0.0 ms) |
| Cat. III `nexus` (3-cls, Fixed) | 12,000 | 42.74 | 23.4 | 0.68 / 0.99 | 135.6 MB | 0.00 Hz (0.0 ms) |
| **Cat. III `nexus` (SAMS-PHD)** | 12,000 | **41.90** | **23.9** | 0.76 / 1.90 | 284.7 MB | 0.54 Hz (32.5 ms) |
| Cross-Scene `deathCircle` (Fixed) | 12,000 | 68.17 | 14.7 | 0.90 / 1.04 | 135.7 MB | 0.00 Hz (0.0 ms) |
| **Cross-Scene `deathCircle` (SAMS-PHD)** | 12,000 | **68.97** | **14.5** | 1.00 / 2.31 | 347.1 MB | 0.69 Hz (47.0 ms) |

---

## 3. Installation (Docker ROS Noetic)

The supported execution environment is **Linux with Docker** (host ROS is not required). Build artifacts and ROS state are stored inside named Docker volumes rather than the source tree:

```bash
cd LLM_PHDmix
bash docker/noetic/build_image.sh
bash docker/noetic/build_workspace.sh
```

If Docker requires elevated privileges, prefix commands with `sudo` (and use `sudo -E` when forwarding environment variables).

---

## 4. Live VLM Configuration, Prompts, and Desensitized 184-Call Archive

Live VLM runs use the DashScope OpenAI-compatible API with **`qwen3.8-flash`** (`temperature=0.0`, `enable_thinking=False`). Credentials are read exclusively from the `DASHSCOPE_API_KEY` environment variable (and optional `VLM_MODEL` override) and are never stored in the repository or written to any log:

```bash
# Securely prompt and export your DashScope API key in the current shell session
read -rs DASHSCOPE_API_KEY && export DASHSCOPE_API_KEY
```

Zero-shot prompt templates under [`experiments/prompts/`](experiments/prompts/):
- [`scene_only_mode_descriptor_v1.txt`](experiments/prompts/scene_only_mode_descriptor_v1.txt) — default zero-shot descriptor prompt.
- [`scene_only_paramgen_v1.txt`](experiments/prompts/scene_only_paramgen_v1.txt) — optional full-parameter ablation prompt.

Complete desensitized 184-call `qwen3.8-flash` live archive under [`experiments/vlm_logs_sample/`](experiments/vlm_logs_sample/) (see [`experiments/vlm_logs_sample/README.md`](experiments/vlm_logs_sample/README.md) for the full ledger):
- `cat1_mot17_qwen38_flash/` (2 calls) & `cat2_hyang_qwen38_flash/` (4 calls)
- `cat3_nexus_car_qwen38_flash/` (15 calls: 7 car-only + 8 three-class car-VLM)
- `nexus_default_qwen38_flash/` (19 calls) & `deathcircle_default_qwen38_flash/` (24 calls) — arrival-frame-aligned replay sources
- `table2_fullparam_qwen38_flash/` (6 calls: 3 `nexus` + 3 `deathCircle`)
- `table7_qwen38_flash_8families/` (18 calls across all 8 SDD scene families)
- `ultra_sparse_8clips_qwen38_flash/` (16 calls across 8 ultra-sparse SDD clips)
- `live_stability_qwen38_flash/` (80 calls: 20 repeats $\times$ 4 cases for Table IV(b))

> **Historical Endpoint Archive**: For transparency across the review cycle, desensitized summaries and representative logs from the deprecated initial-submission endpoint are preserved separately under [`experiments/archived_qwen3_vl_flash/`](experiments/archived_qwen3_vl_flash/). All current benchmarks and reproduction commands use the unified active `qwen3.8-flash` pipeline.

---

## 5. Verification & Reproduction Commands (Tables II–VIII & Figures 3–9)

### Offline Verification (No Docker or Dataset Required)

Verify the 184-call `qwen3.8-flash` archive, Tables II–VIII result summaries, manifest, and README consistency:

```bash
python3 tools/verify_paper_numbers.py
```

Inspect the manifest and preflight status (read-only unless `--execute` is supplied):

```bash
python3 experiments/run.py preflight
python3 experiments/run.py list
python3 experiments/run.py show cat3-all-class
```

### Arrival-Frame-Aligned Offline Replay (`experiments/run.py`)

Both `nexus` and `deathCircle` replay directories include `ospa.txt` and `vlm_mode_*.csv`, enabling exact arrival-frame-aligned Default (`b = 0.01, b_0 = 0`, `replay_mode = scheduled`) replay:

```bash
# SDD nexus (19 arrival-frame-aligned qwen3.8-flash calls, b=0.01, b_0=0, seed 0)
python3 experiments/run.py command cat3-all-class \
  --condition replay \
  --scene nexus \
  --profile paper \
  --replay-source-dir experiments/vlm_logs_sample/nexus_default_qwen38_flash \
  --out-dir runs/cat3-all-class/nexus_replay \
  --execute

# SDD deathCircle (24 arrival-frame-aligned qwen3.8-flash calls, b=0.01, b_0=0, seed 0)
python3 experiments/run.py command cat3-all-class \
  --condition replay \
  --scene deathCircle \
  --profile paper \
  --replay-source-dir experiments/vlm_logs_sample/deathcircle_default_qwen38_flash \
  --out-dir runs/cat3-all-class/deathcircle_replay \
  --execute
```

### Table & Figure Reproduction Index

| Artifact | Scope | Command |
| :--- | :--- | :--- |
| **Table II** | Component ablations & per-class OSPA (`nexus` & `deathCircle`, $b=0.01, b_0=0$) + $b_0$ diagnostics | `python3 tools/run_taes_revision_suite.py --suite w1_w2`<br>`python3 tools/run_b0_diagnostics.py` |
| **Table III** | 5-seed Monte Carlo variability (`rng_seed` 0–4, arrival-frame-aligned replay) | `python3 tools/run_taes_revision_suite.py --suite w3a_seeds` |
| **Table IV** | Unified 184-call `qwen3.8-flash` audit & 80-call repeated-query stability | `python3 tools/verify_paper_numbers.py` (offline audit)<br>`python3 tools/eval_vlm_stability.py --model qwen3.8-flash` (live) |
| **Table V** | 8-point matched parameter-perturbation check on `nexus` | `python3 tools/run_taes_revision_suite.py --suite w4a_table4` |
| **Table VI** | 4-level $p_d \in \{0.70, 0.81, 0.90, [0.95, 0.99]\}$ sweep on simulated SDD detections | `python3 tools/run_table6_det_aligned.py --det-prob 0.81` (omit `--det-prob` for uncalibrated) |
| **Table VII** | Unified 8-SDD-family benchmark: Fixed, Uniform `[0.5, 0.5]`, `qwen3.8-flash` frame-1 bootstrap | `python3 tools/run_table7_qwen38_flash.py --stage fixed`<br>`python3 tools/run_table7_qwen38_flash.py --stage uniform`<br>`python3 tools/run_table7_qwen38_flash.py --stage sams --vlm-priors-json experiments/vlm_logs_sample/table7_qwen38_flash_8families/all_vlm_priors.json`<br>`python3 tools/run_table7_qwen38_flash.py --stage summary` |
| **Table VIII** | End-to-end serial CPU/RAM/latency profiling (300f/run, 0% local GPU) | `python3 tools/profile_runtime.py` |
| **Figs. 3–4** | Cat. I (MOT17-04), Cat. II (`hyang`), & Cat. III (`nexus` car-only / car-VLM) trajectories | `python3 tools/plot_figs34_qwen38.py` |
| **Fig. 5** | Additive $\mathrm{OSPA} = \mathrm{Loc} + \mathrm{Card}$ component & per-class breakdown | `python3 tools/plot_ospa_decomposition.py` |
| **Fig. 6** | Per-class normalized mode entropy $\widehat{H}_t^c$ and $\Delta H_t^c$ trigger timeline | `python3 tools/plot_entropy_timeline.py` |
| **Fig. 8** | G1 6-fault guardrails, G2 bad-init recovery plateau, and S1 synthetic 3-phase regime switch | `python3 tools/run_real_nexus_fault_and_recovery.py`<br>`python3 tools/generate_synthetic_regime_switch_seq.py`<br>`python3 tools/run_synthetic_sensitivity.py`<br>`python3 tools/plot_synthetic_sensitivity.py` |
| **Fig. 9** | Simulated SDD detection trajectories (`nexus`, $p_d=0.81$, unclipped $[0,10]$ m) | `python3 tools/plot_fig9_det_threeway.py` |

> **Image-free Synthetic Benchmark (No External Dataset Required)**: `tools/generate_synthetic_regime_switch_seq.py` generates `SYNTH-regime-switch-900` locally, and `tools/run_synthetic_sensitivity.py` runs the S1 three-phase regime-switch sweep directly inside the Docker container.

---

## 6. Datasets & SDD Conversion Guide

Obtain MOT17 and Stanford Drone Dataset (SDD) directly from their official sources under their respective licenses:

- **MOT17**: https://motchallenge.net/data/MOT17/ — place `MOT17-04-FRCNN` under `data/MOT17/train/MOT17-04-FRCNN/`.
- **Stanford Drone Dataset (SDD)**: https://cvgl.stanford.edu/projects/uav_data/ — place videos and `annotations.txt` under `data/stanford_drone_dataset/`.

Convert SDD videos to MOT format and generate sequence-specific normalized 2-D maps (`40.0 m` nominal width) using scripts in `LLM_PHDmix/ros_ws/src/mot17_tools/scripts/`:

```bash
python3 LLM_PHDmix/ros_ws/src/mot17_tools/scripts/sdd_to_mot.py \
  --video data/stanford_drone_dataset/videos/nexus/video3/video.mov \
  --ann data/stanford_drone_dataset/annotations/nexus/video3/annotations.txt \
  --out-seq data/SDD_MOT/train/SDD-35s-nexus-ann11-video3-ped-biker-car-f4050 \
  --frame-start 4050 --frame-end 5099 \
  --classes Pedestrian,Biker,Car

python3 LLM_PHDmix/ros_ws/src/mot17_tools/scripts/prepare_seq_map.py \
  --seq-path data/SDD_MOT/train/SDD-35s-nexus-ann11-video3-ped-biker-car-f4050
```

### All Eight SDD Scene Families (Table VII)

| Scene Family | SDD Video | Frame Interval (0-indexed) | Frames | Classes | Target Directory (`data/SDD_MOT/train/...`) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `deathCircle` | `deathCircle/video1` | `12450–13499` | 1050 | `Pedestrian,Biker,Car` | `SDD-35s-deathCircle-video1-ped-biker-car-f12450` |
| `nexus` | `nexus/video3` | `4050–5099` | 1050 | `Pedestrian,Biker,Car` | `SDD-35s-nexus-ann11-video3-ped-biker-car-f4050` |
| `gates` | `gates/video3` | `0–1049` | 1050 | `Pedestrian,Biker` | `SDD-35s-gates-video3-ped-biker-f0-dense` |
| `little` | `little/video3` | `10600–11649` | 1050 | `Pedestrian,Biker` | `SDD-35s-little-video3-ped-biker-f10600-dense` |
| `hyang` | `hyang/video2` | `0–1056` | 1057 | `Pedestrian,Biker` | `SDD-35s-hyang-video2-ped-biker` |
| `quad` | `quad/video1` | `0–508` | 509 | `Pedestrian,Biker` | `SDD-35s-quad-video1-ped-biker-f0-dense` |
| `bookstore` | `bookstore/video0` | `8558–9607` | 1050 | `Pedestrian,Biker` | `SDD-35s-bookstore-video0-ped-biker-f8558-dense` |
| `coupa` | `coupa/video0` | `1500–2549` | 1050 | `Pedestrian,Biker` | `SDD-35s-coupa-video0-ped-biker-f1500` |

> **Optional Detector-Derived Reference Trackers (Table VI)**: `bytetrack_ospa_eval.py` and `ocsort_ospa_eval.py` expect compatible upstream implementations placed at `third_party/bytetrack_min/` and `third_party/ocsort_min/`, obtained separately under their respective upstream licenses.

---

## 7. Citation & License

Citation metadata is provided in [`CITATION.cff`](CITATION.cff):

```bibtex
@misc{zhao2026samsphd,
  author       = {Zhao, Xuewen and Dames, Philip and Chen, Jun},
  title        = {{SAMS-PHD}: Scene-Aware Multi-Mode Semantic {PHD} Filtering for Multi-Target Tracking},
  year         = {2026},
  howpublished = {\url{https://github.com/66Leslie/SAMS-PHD}},
  note         = {Manuscript under review}
}
```

Released under the [MIT License](LICENSE).
