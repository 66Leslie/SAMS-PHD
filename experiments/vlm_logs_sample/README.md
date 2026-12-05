# Desensitized Unified `qwen3.8-flash` Live Call Archive (184 Calls)

All live Vision-Language Model (VLM) evaluations in the SAMS-PHD manuscript (under review) were executed under a single unified model and inference protocol:

- **Model**: `qwen3.8-flash`
- **Inference settings**: `temperature = 0.0`, `enable_thinking = False`, strict zero-shot scene-only prompt (`experiments/prompts/scene_only_mode_descriptor_v1.txt`, or `scene_only_paramgen_v1.txt` for the Table II Full-Param ablation)
- **Desensitization**: Zero API keys, zero local absolute paths, zero personal identifiers.

## 184-Call Ledger Breakdown (Table IV)

| Directory | Experiment Scope | Live Calls | JSON Valid | Schema Accepted | $\kappa_{\min}$ Discards |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `cat1_mot17_qwen38_flash/` | Cat. I MOT17-04 controlled (1) + Faster R-CNN (1) | 2 | 2 | 2 | 0 |
| `cat2_hyang_qwen38_flash/` | Cat. II SDD `hyang` online two-class | 4 | 4 | 4 | 0 |
| `cat3_nexus_car_qwen38_flash/` | Cat. III `nexus` car-only (7) + 3-cls car-VLM (8) | 15 | 15 | 14 | 0 |
| `nexus_default_qwen38_flash/` | Cat. III `nexus` Default online (also replay source) | 19 | 19 | 19 | 0 |
| `deathcircle_default_qwen38_flash/` | Cross-Scene `deathCircle` Default online (also replay source) | 24 | 24 | 22 | 0 |
| `table2_fullparam_qwen38_flash/` | Table II Full-Param init `nexus` (3) + `deathCircle` (3) | 6 | 6 | 6 | 0 |
| `table7_qwen38_flash_8families/` | Table VII all 8 SDD scene families frame-1 bootstrap | 18 | 18 | 17 | 0 |
| `ultra_sparse_8clips_qwen38_flash/` | Sec. V-F 8 ultra-sparse SDD clips frame-1 bootstrap | 16 | 16 | 16 | 1 |
| `live_stability_qwen38_flash/` | Table IV(b) repeated-query stability (20 repeats $\times$ 4 cases) | 80 | 80 | 78 | 0 |
| **Total** | **All unified `qwen3.8-flash` live calls** | **184** | **184 (100.0%)** | **178 (96.74%)** | **1 (0.54%)** |

- **6/184 safe schema fallbacks** (reverted cleanly to neutral `[0.50, 0.50]`): `deathCircle/person` frames 735 & 1006, Cat. III `nexus/car` 3-cls car-VLM frame 601, Table VII `little/person`, and 1 each on `nexus/person` and `hyang/person` in Table IV(b).
- **1/184 confidence-gate discard** ($\kappa_{\min} = 0.30$): ultra-sparse `coupa/biker` ($\kappa = 0.00$, reverted cleanly to neutral).
- **Replay parity**: `nexus_default_qwen38_flash/` and `deathcircle_default_qwen38_flash/` contain full selector and arrival-frame mode logs so `vlm_decision_replay.py` reproduces seed-0 live runs on 1050/1050 frames with `0.000 m` max difference.
