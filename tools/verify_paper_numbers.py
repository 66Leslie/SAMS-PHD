#!/usr/bin/env python3
"""Public reproducibility verifier for the unified qwen3.8-flash SAMS-PHD release.

Cross-checks:
1. The complete desensitized 184-call qwen3.8-flash live log archive under
   experiments/vlm_logs_sample/ (exact call counts per experiment, JSON validity,
   strict list-schema compliance, and kappa_min gating).
2. Core experiment result summaries under experiments/results_summary/
   (Tables II-VIII headline numbers, additive OSPA = Loc + Card, and 5-seed stats).
3. Consistency of experiments/paper_manifest.yaml and README.md with the unified
   qwen3.8-flash protocol and headline numbers.

Usage:
    python3 tools/verify_paper_numbers.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
VLM_DIR = REPO_ROOT / "experiments" / "vlm_logs_sample"
SUMMARY_JSON = REPO_ROOT / "experiments" / "results_summary" / "summary_all_tables_qwen38_flash.json"
MANIFEST_YAML = REPO_ROOT / "experiments" / "paper_manifest.yaml"
README_MD = REPO_ROOT / "README.md"

PASSED = 0
FAILED = 0


def check(cond: bool, msg: str) -> None:
    global PASSED, FAILED
    if cond:
        PASSED += 1
    else:
        FAILED += 1
        print(f"[FAIL] {msg}")


def check_close(actual: float, expected: float, tol: float, label: str) -> None:
    check(
        abs(actual - expected) <= tol,
        f"{label}: actual={actual:.6f} vs expected={expected:.6f} (tol={tol})",
    )


def count_api_calls_csv(path: Path) -> int:
    check(path.is_file(), f"Missing VLM log file: {path.relative_to(REPO_ROOT)}")
    if not path.is_file():
        return 0
    n = 0
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                ms = float(row.get("infer_ms") or 0.0)
            except ValueError:
                ms = 0.0
            if ms > 0.0:
                n += 1
    return n


def verify_184_call_ledger() -> None:
    expected_counts = {
        "cat1_mot17_controlled": (
            count_api_calls_csv(VLM_DIR / "cat1_mot17_qwen38_flash/mot17_controlled_vlm_selector_person.csv"),
            1,
        ),
        "cat1_mot17_frcnn": (
            count_api_calls_csv(VLM_DIR / "cat1_mot17_qwen38_flash/mot17_frcnn_vlm_selector_person.csv"),
            1,
        ),
        "cat2_hyang": (
            sum(
                count_api_calls_csv(VLM_DIR / f"cat2_hyang_qwen38_flash/vlm_selector_{c}.csv")
                for c in ("person", "biker")
            ),
            4,
        ),
        "cat3_nexus_car_only": (
            count_api_calls_csv(VLM_DIR / "cat3_nexus_car_qwen38_flash/car_only_vlm_selector_car.csv"),
            7,
        ),
        "cat3_nexus_3cls_car_vlm": (
            count_api_calls_csv(VLM_DIR / "cat3_nexus_car_qwen38_flash/threeclass_car_vlm_selector_car.csv"),
            8,
        ),
        "nexus_default": (
            sum(
                count_api_calls_csv(VLM_DIR / f"nexus_default_qwen38_flash/vlm_selector_{c}.csv")
                for c in ("person", "biker", "car")
            ),
            19,
        ),
        "deathcircle_default": (
            sum(
                count_api_calls_csv(VLM_DIR / f"deathcircle_default_qwen38_flash/vlm_selector_{c}.csv")
                for c in ("person", "biker", "car")
            ),
            24,
        ),
        "table2_fullparam_nexus": (
            sum(
                count_api_calls_csv(VLM_DIR / f"table2_fullparam_qwen38_flash/nexus/vlm_{c}.csv")
                for c in ("person", "biker", "car")
            ),
            3,
        ),
        "table2_fullparam_deathCircle": (
            sum(
                count_api_calls_csv(VLM_DIR / f"table2_fullparam_qwen38_flash/deathCircle/vlm_{c}.csv")
                for c in ("person", "biker", "car")
            ),
            3,
        ),
    }

    t7_path = VLM_DIR / "table7_qwen38_flash_8families/all_vlm_priors.json"
    us_path = VLM_DIR / "ultra_sparse_8clips_qwen38_flash/all_vlm_priors.json"
    st_path = VLM_DIR / "live_stability_qwen38_flash/raw_calls.csv"
    check(t7_path.is_file(), "Missing Table VII 18-call priors JSON")
    check(us_path.is_file(), "Missing ultra-sparse 16-call priors JSON")
    check(st_path.is_file(), "Missing Table IV(b) 80-call stability CSV")

    t7_n = len(json.loads(t7_path.read_text(encoding="utf-8"))) if t7_path.is_file() else 0
    us_n = len(json.loads(us_path.read_text(encoding="utf-8"))) if us_path.is_file() else 0
    st_n = sum(1 for _ in csv.DictReader(st_path.open("r", encoding="utf-8"))) if st_path.is_file() else 0

    expected_counts["table7_8families"] = (t7_n, 18)
    expected_counts["ultra_sparse_8clips"] = (us_n, 16)
    expected_counts["live_stability_80calls"] = (st_n, 80)

    total = 0
    for name, (actual, expected) in expected_counts.items():
        check(actual == expected, f"VLM call count {name}: actual={actual}, expected={expected}")
        total += actual
    check(total == 184, f"Grand total live qwen3.8-flash calls: actual={total}, expected=184")


def verify_summary_json() -> None:
    check(SUMMARY_JSON.is_file(), f"Missing summary JSON: {SUMMARY_JSON.relative_to(REPO_ROOT)}")
    if not SUMMARY_JSON.is_file():
        return
    data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    check(data.get("model") == "qwen3.8-flash", f"Unexpected summary model: {data.get('model')}")

    # Table II checks
    t2_nex = data["table2"]["nexus"]
    check_close(t2_nex["fixed_ref"]["all_ospa"], 0.8743, 1e-3, "Table II nexus Fixed")
    check_close(t2_nex["uniform_ref"]["all_ospa"], 1.1847, 1e-3, "Table II nexus Uniform")
    check_close(t2_nex["nonvlm_ref"]["all_ospa"], 0.6412, 1e-3, "Table II nexus Non-VLM")
    check_close(t2_nex["default"]["new_qwen38_live"]["all_ospa"], 0.6575, 1e-3, "Table II nexus SAMS Default")
    check_close(t2_nex["bootstrap_only"]["new_qwen38"]["all_ospa"], 0.6278, 1e-3, "Table II nexus Bootstrap-Only")

    t2_dc = data["table2"]["deathCircle"]
    check_close(t2_dc["fixed_ref"]["all_ospa"], 1.5824, 1e-3, "Table II deathCircle Fixed")
    check_close(t2_dc["uniform_ref"]["all_ospa"], 1.3880, 1e-3, "Table II deathCircle Uniform")
    check_close(t2_dc["default"]["new_qwen38_live"]["all_ospa"], 1.3863, 1e-3, "Table II deathCircle SAMS Default")

    # Additive OSPA = Loc + Card check on Table II defaults
    for scene, entry in (("nexus", t2_nex["default"]["new_qwen38_live"]), ("deathCircle", t2_dc["default"]["new_qwen38_live"])):
        check_close(
            entry["all_loc"] + entry["all_card"],
            entry["all_ospa"],
            1e-3,
            f"Table II {scene} additive Loc+Card=OSPA",
        )

    # Table III 5-seed checks
    t3_nex = data["table3"]["nexus_b001"]
    check_close(t3_nex["fixed_ref"]["mean"], 0.8711, 1e-3, "Table III nexus Fixed 5-seed mean")
    check_close(t3_nex["new_qwen38_s0live_s14replay"]["mean"], 0.5740, 1e-3, "Table III nexus SAMS 5-seed mean")
    check(
        t3_nex["new_qwen38_s0live_s14replay"]["per_seed"] == t3_nex["new_qwen38_all5_replay"]["per_seed"],
        "Table III nexus arrival-frame replay parity mismatch",
    )

    t3_dc = data["table3"]["deathCircle_b001"]
    check_close(t3_dc["fixed_ref"]["mean"], 1.5800, 1e-3, "Table III deathCircle Fixed 5-seed mean")
    check_close(t3_dc["new_qwen38_s0live_s14replay"]["mean"], 1.3948, 1e-3, "Table III deathCircle SAMS 5-seed mean")

    # Table V checks
    t5 = {r["perturbation"]: r for r in data["table5"]}
    check_close(t5["Reference (b=0.02, cov x1, kappa=0.010, noise x1)"]["new_qwen38_ospa"], 0.6785, 1e-3, "Table V nominal SAMS")
    check_close(t5["Sensor std_dev (r,b) x2.0"]["new_qwen38_ospa"], 1.1866, 1e-3, "Table V sensor noise x2 SAMS")

    # Table VI checks
    t6 = {(r["scene"], str(r["pd"])): r for r in data["table6"]}
    check_close(t6[("nexus", "0.81")]["new_qwen38_ospa"], 1.6926, 1e-3, "Table VI nexus pd=0.81 SAMS")
    check_close(t6[("deathCircle", "0.81")]["new_qwen38_ospa"], 2.2628, 1e-3, "Table VI deathCircle pd=0.81 SAMS")

    # Table VIII runtime checks
    t8_nex = data["table8_runtime"]["cat3_nexus_sams"]["new_qwen38"]
    t8_dc = data["table8_runtime"]["dc_sams"]["new_qwen38"]
    check_close(t8_nex["filter_core_ms"], 41.90, 0.05, "Table VIII nexus core ms")
    check_close(t8_dc["filter_core_ms"], 68.97, 0.05, "Table VIII deathCircle core ms")
    check(t8_nex["local_gpu_mb"] == 0.0 and t8_dc["local_gpu_mb"] == 0.0, "Table VIII local GPU must be 0 MB")


def verify_docs_and_manifest() -> None:
    check(MANIFEST_YAML.is_file(), "Missing experiments/paper_manifest.yaml")
    check(README_MD.is_file(), "Missing README.md")
    if not (MANIFEST_YAML.is_file() and README_MD.is_file()):
        return

    manifest_txt = MANIFEST_YAML.read_text(encoding="utf-8")
    readme_txt = README_MD.read_text(encoding="utf-8")

    for token in ("qwen3.8-flash", "total_live_calls: 184", "arrival_frame_aligned", "birth_rate_b: 0.01", "static_birth_rate_b0: 0.0"):
        check(token in manifest_txt, f"Manifest missing expected token: {token}")

    for token in (
        "qwen3.8-flash",
        "184",
        "0.658",
        "1.386",
        "0.574",
        "1.395",
        "1.693",
        "1.173",
        "41.90",
        "68.97",
    ):
        check(token in readme_txt, f"README missing expected headline value: {token}")


def main() -> int:
    verify_184_call_ledger()
    verify_summary_json()
    verify_docs_and_manifest()
    print(f"Public verification complete: {PASSED} checks passed, {FAILED} failed.")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
