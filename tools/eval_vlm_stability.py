#!/usr/bin/env python3
"""Evaluate repeated-query VLM stability (Workstream 3c) and audit unified qwen3.8-flash logs.

Calls the configured DashScope OpenAI-compatible VLM (default: `qwen3.8-flash`,
with `enable_thinking=False` and `temperature=0.0`) repeatedly on representative real SDD
frames using the exact zero-shot prompt `experiments/prompts/scene_only_mode_descriptor_v1.txt`.
"""

from __future__ import annotations

import argparse
import ast
import base64
import concurrent.futures
import csv
import hashlib
import json
import math
import os
import re
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib import error as urlerror
from urllib import request as urlrequest


REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPT_PATH = REPO_ROOT / "experiments/prompts/scene_only_mode_descriptor_v1.txt"

EVAL_TARGETS = [
    {
        "case": "nexus_car",
        "scene": "SDD nexus (parking lot)",
        "target_type": "car",
        "allowed_model_ids": [0, 2],
        "frame": 1,
        "image": REPO_ROOT / "data/SDD_MOT/train/SDD-35s-nexus-ann11-video3-ped-biker-car-f4050/img1/000001.jpg",
    },
    {
        "case": "nexus_person",
        "scene": "SDD nexus (parking lot)",
        "target_type": "person",
        "allowed_model_ids": [1, 2],
        "frame": 1,
        "image": REPO_ROOT / "data/SDD_MOT/train/SDD-35s-nexus-ann11-video3-ped-biker-car-f4050/img1/000001.jpg",
    },
    {
        "case": "deathcircle_car",
        "scene": "SDD deathCircle (roundabout)",
        "target_type": "car",
        "allowed_model_ids": [0, 2],
        "frame": 1,
        "image": REPO_ROOT / "data/SDD_MOT/train/SDD-35s-deathCircle-video1-ped-biker-car-f12450/img1/000001.jpg",
    },
    {
        "case": "hyang_person",
        "scene": "SDD hyang (campus plaza)",
        "target_type": "person",
        "allowed_model_ids": [1, 2],
        "frame": 1,
        "image": REPO_ROOT / "data/SDD_MOT/train/SDD-35s-hyang-video2-ped-biker/img1/000001.jpg",
    },
]

MODEL_NAMES = {
    0: "Static (near-zero displacement)",
    1: "GRW (locally irregular or maneuvering motion)",
    2: "CV (approximately constant short-horizon velocity)",
}


def strip_code_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\n", "", s)
        s = re.sub(r"\n```$", "", s)
    return s.strip()


def extract_first_json_object(s: str) -> Optional[str]:
    s = s.strip()
    if not s:
        return None
    if s.startswith("{") and s.endswith("}"):
        return s
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(s)):
        ch = s[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]
    return None


def build_prompt_text(instruction: str, frame: int, target_type: str, allowed_ids: List[int]) -> str:
    candidates = [f"{mid}={MODEL_NAMES.get(mid, 'configured motion model')}" for mid in allowed_ids]
    return (
        f"{instruction}\n"
        f"frame={frame}\n"
        f"target_type={target_type}\n"
        f"candidate_motion_models={'; '.join(candidates)}"
    )


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def validate_descriptor_schema(
    obj: Dict[str, Any], allowed_ids: List[int]
) -> Tuple[bool, bool, float, float, Optional[int], Optional[float], str]:
    """Validate VLM descriptor strictly matching vlm_mode_transition_adapter.py.

    Returns:
        (schema_valid, schema_fallback, prior_0, prior_1, dominant_mode, confidence, err_msg)
    Non-list `prior` payloads (e.g., dicts such as {"1": 0.5, "2": 0.5}) or invalid lengths/values
    are rejected as `schema_fallback` and reverted to the neutral prior [0.5, 0.5].
    """
    neutral_p0 = 1.0 / float(len(allowed_ids))
    neutral_p1 = 1.0 / float(len(allowed_ids))
    raw_am = obj.get("active_modes")
    raw_ex = obj.get("excluded_modes", [])
    raw_pr = obj.get("prior")
    raw_conf = obj.get("confidence", -1.0)

    if not isinstance(raw_pr, list):
        return (
            False,
            True,
            neutral_p0,
            neutral_p1,
            None,
            None,
            f"schema_fallback:prior_not_list:type={type(raw_pr).__name__}",
        )
    if not isinstance(raw_am, list) or not isinstance(raw_ex, list):
        return (
            False,
            True,
            neutral_p0,
            neutral_p1,
            None,
            None,
            f"schema_fallback:modes_not_list:am={type(raw_am).__name__},ex={type(raw_ex).__name__}",
        )
    try:
        if any(isinstance(x, bool) for x in raw_am + raw_ex):
            raise ValueError("bool_mode_id")
        am = [int(x) for x in raw_am]
        ex = [int(x) for x in raw_ex]
        if not all(_is_real_number(x) for x in raw_pr):
            raise ValueError("non_numeric_prior")
        pr = [float(x) for x in raw_pr]
        if not _is_real_number(raw_conf):
            raise ValueError("non_numeric_confidence")
        conf = float(raw_conf)
    except Exception as exc:
        return (
            False,
            True,
            neutral_p0,
            neutral_p1,
            None,
            None,
            f"schema_fallback:schema_exc:{exc}",
        )

    allowed_set = set(allowed_ids)
    if (
        am
        and len(am) == len(pr)
        and len(set(am)) == len(am)
        and set(am).isdisjoint(set(ex))
        and all(m in allowed_set for m in am + ex)
        and all(p >= 0.0 for p in pr)
        and sum(pr) > 0.0
        and 0.0 <= conf <= 1.0
    ):
        s = sum(pr)
        pr_norm = [p / s for p in pr]
        mapped = {m: 0.0 for m in allowed_ids}
        for m, p in zip(am, pr_norm):
            mapped[m] = p
        p0 = mapped[allowed_ids[0]]
        p1 = mapped[allowed_ids[1]]
        dom = allowed_ids[0] if p0 >= p1 else allowed_ids[1]
        return True, False, p0, p1, dom, conf, ""

    return (
        False,
        True,
        neutral_p0,
        neutral_p1,
        None,
        None,
        f"schema_fallback:schema_violation:am={am},ex={ex},pr={pr},conf={conf}",
    )


def call_vlm_once(
    api_base: str,
    api_key: str,
    model: str,
    data_url: str,
    text_prompt: str,
    allowed_ids: List[int],
    timeout_sec: float,
    enable_thinking: bool,
) -> Dict[str, Any]:
    url = f"{api_base.rstrip('/')}/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": text_prompt},
                ],
            }
        ],
    }
    if "qwen3." in model.lower():
        payload["enable_thinking"] = enable_thinking

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    body = json.dumps(payload).encode("utf-8")
    t0 = time.perf_counter()
    raw_content = ""
    http_ok = False
    json_valid = False
    schema_valid = False
    schema_fallback = False
    err_msg = ""
    prior_first: Optional[float] = None
    prior_second: Optional[float] = None
    dominant_mode: Optional[int] = None
    confidence: Optional[float] = None

    for attempt in range(3):
        t0 = time.perf_counter()
        try:
            req = urlrequest.Request(url=url, data=body, headers=headers, method="POST")
            with urlrequest.urlopen(req, timeout=timeout_sec) as resp:
                resp_obj = json.loads(resp.read().decode("utf-8"))
            http_ok = True
            raw_content = str(resp_obj["choices"][0]["message"]["content"])
            break
        except Exception as exc:
            err_msg = str(exc)[:300]
            if attempt < 2 and any(tok in err_msg.lower() for tok in ("429", "timeout", "502", "503", "504", "reset")):
                time.sleep(1.5 * (attempt + 1))
                continue
            break

    infer_ms = (time.perf_counter() - t0) * 1000.0
    if http_ok:
        cleaned = strip_code_fences(raw_content)
        blob = extract_first_json_object(cleaned)
        if blob is not None:
            try:
                obj = json.loads(blob)
            except json.JSONDecodeError:
                try:
                    obj = ast.literal_eval(blob)
                except Exception as exc:
                    obj = None
                    err_msg = f"parse_err: {exc}"
            if isinstance(obj, dict):
                json_valid = True
                (
                    schema_valid,
                    schema_fallback,
                    prior_first,
                    prior_second,
                    dominant_mode,
                    confidence,
                    err_msg,
                ) = validate_descriptor_schema(obj, allowed_ids)
        else:
            err_msg = "no_json_object"

    return {
        "http_ok": int(http_ok),
        "json_valid": int(json_valid),
        "schema_valid": int(schema_valid),
        "schema_fallback": int(schema_fallback),
        "prior_0": prior_first,
        "prior_1": prior_second,
        "dominant_mode": dominant_mode,
        "confidence": confidence,
        "infer_ms": round(infer_ms, 2),
        "error": err_msg,
        "raw_content": raw_content.replace("\n", "\\n"),
    }


def audit_archived_qwen3_logs() -> Dict[str, Any]:
    """Audit VLM selector logs with file-level SHA-256 deduplication."""
    roots = [
        REPO_ROOT / "_archive/docs/paper_latex/overleaf/experiment_results_raw",
        REPO_ROOT / "runs/formal/20260603_revision_experiments/exp6_vlm_live_source",
        REPO_ROOT / "runs/formal/20260604_p3_scene_conditioned_multiseq/deathCircle_video1_f12450/vlm_live_source_v2",
        REPO_ROOT / "runs/formal/20260622_222354_sdd_scene_family_coverage_sams_paramgen_sparse",
        REPO_ROOT / "runs/formal/20260622_224205_sdd_hyang_dense_sams_ped_biker_paramgen/hyang_video2_f1_full_vlm",
    ]
    total_rows = 0
    api_calls = 0
    ok_calls = 0
    low_conf_discards = 0
    cooldown_skips = 0
    infer_errors = 0
    latencies: List[float] = []
    confidences: List[float] = []
    by_file: List[Dict[str, Any]] = []
    seen_sha256: Dict[str, str] = {}
    duplicates_skipped: List[Dict[str, str]] = []

    for root in roots:
        if not root.exists():
            continue
        csvs = sorted(root.rglob("vlm*.csv"))
        for p in csvs:
            if "apply" in p.name or "prior" in p.name or "mode" in p.name:
                continue
            try:
                raw_bytes = p.read_bytes()
                file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
                with p.open("r", encoding="utf-8", newline="") as f:
                    rows = list(csv.DictReader(f))
            except Exception:
                continue
            if not rows or "infer_ms" not in rows[0]:
                continue
            rel_file = str(p.relative_to(REPO_ROOT))
            if file_sha256 in seen_sha256:
                duplicates_skipped.append(
                    {
                        "file": rel_file,
                        "duplicate_of": seen_sha256[file_sha256],
                        "sha256": file_sha256,
                    }
                )
                continue
            seen_sha256[file_sha256] = rel_file
            f_calls = 0
            f_ok = 0
            f_low = 0
            f_cool = 0
            f_err = 0
            f_lats: List[float] = []
            f_confs: List[float] = []
            for r in rows:
                total_rows += 1
                msg = str(r.get("message", "")).lower()
                if "cooldown" in msg or "busy" in msg or "single_shot" in msg:
                    cooldown_skips += 1
                    f_cool += 1
                    continue
                api_calls += 1
                f_calls += 1
                if r.get("infer_ms", "").strip():
                    val = float(r["infer_ms"])
                    latencies.append(val)
                    f_lats.append(val)
                if "below confidence" in msg:
                    low_conf_discards += 1
                    f_low += 1
                elif "error" in msg or str(r.get("ok", "")).strip() not in {"1", "true", "True"}:
                    infer_errors += 1
                    f_err += 1
                else:
                    ok_calls += 1
                    f_ok += 1
                if r.get("confidence", "").strip():
                    c = float(r["confidence"])
                    confidences.append(c)
                    f_confs.append(c)
            by_file.append(
                {
                    "file": rel_file,
                    "sha256": file_sha256,
                    "api_calls": f_calls,
                    "ok_calls": f_ok,
                    "low_conf_discards": f_low,
                    "cooldown_skips": f_cool,
                    "errors": f_err,
                    "mean_infer_ms": round(statistics.mean(f_lats), 1) if f_lats else None,
                    "min_conf": min(f_confs) if f_confs else None,
                    "max_conf": max(f_confs) if f_confs else None,
                }
            )

    lat_sorted = sorted(latencies)
    p95 = lat_sorted[int(0.95 * (len(lat_sorted) - 1))] if lat_sorted else None
    return {
        "total_log_rows": total_rows,
        "total_api_calls": api_calls,
        "ok_calls": ok_calls,
        "low_conf_discards_kappa_0p3": low_conf_discards,
        "cooldown_skips": cooldown_skips,
        "infer_errors": infer_errors,
        "min_confidence": min(confidences) if confidences else None,
        "mean_confidence": round(statistics.mean(confidences), 4) if confidences else None,
        "mean_infer_ms": round(statistics.mean(latencies), 1) if latencies else None,
        "p95_infer_ms": round(p95, 1) if p95 is not None else None,
        "files_audited": len(by_file),
        "duplicate_files_skipped": len(duplicates_skipped),
        "duplicates_skipped": duplicates_skipped,
        "by_file": by_file,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("VLM_MODEL", "qwen3.8-flash"))
    parser.add_argument("--api-base", default=os.environ.get("VLM_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1"))
    parser.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout-sec", type=float, default=35.0)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "runs/taes_revision/w3c_vlm_stability_qwen38_flash"))
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    archived_audit = audit_archived_qwen3_logs()
    (out_dir / "archived_qwen3_audit.json").write_text(
        json.dumps(archived_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[ARCHIVE AUDIT] unique_files={archived_audit['files_audited']} "
        f"dup_skipped={archived_audit['duplicate_files_skipped']} "
        f"api_calls={archived_audit['total_api_calls']} "
        f"ok={archived_audit['ok_calls']} low_conf_discards={archived_audit['low_conf_discards_kappa_0p3']} "
        f"errors={archived_audit['infer_errors']} min_conf={archived_audit['min_confidence']} "
        f"mean_lat={archived_audit['mean_infer_ms']}ms p95={archived_audit['p95_infer_ms']}ms",
        flush=True,
    )
    if args.audit_only:
        return 0

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise SystemExit(f"missing {args.api_key_env}")

    instruction = PROMPT_PATH.read_text(encoding="utf-8").strip()
    jobs: List[Tuple[Dict[str, Any], int, str, str]] = []
    for target in EVAL_TARGETS:
        img_bytes = target["image"].read_bytes()
        data_url = f"data:image/jpeg;base64,{base64.b64encode(img_bytes).decode('ascii')}"
        prompt_text = build_prompt_text(instruction, target["frame"], target["target_type"], target["allowed_model_ids"])
        for rep in range(1, args.repeats + 1):
            jobs.append((target, rep, data_url, prompt_text))

    print(f"[LIVE STABILITY] model={args.model} cases={len(EVAL_TARGETS)} repeats={args.repeats} total_calls={len(jobs)}", flush=True)
    raw_rows: List[Dict[str, Any]] = []

    def run_job(job: Tuple[Dict[str, Any], int, str, str]) -> Dict[str, Any]:
        target, rep, data_url, prompt_text = job
        res = call_vlm_once(
            args.api_base,
            api_key,
            args.model,
            data_url,
            prompt_text,
            target["allowed_model_ids"],
            args.timeout_sec,
            args.enable_thinking,
        )
        return {
            "case": target["case"],
            "scene": target["scene"],
            "target_type": target["target_type"],
            "allowed_model_ids": str(target["allowed_model_ids"]),
            "repeat": rep,
            "model": args.model,
            **res,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(run_job, j) for j in jobs]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            row = fut.result()
            raw_rows.append(row)
            done += 1
            if done % 10 == 0 or done == len(jobs):
                print(f"  completed {done}/{len(jobs)} calls", flush=True)

    raw_rows.sort(key=lambda r: (r["case"], r["repeat"]))
    csv_path = out_dir / "raw_calls.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

    summary_rows: List[Dict[str, Any]] = []
    for target in EVAL_TARGETS:
        sub = [r for r in raw_rows if r["case"] == target["case"]]
        valid = [r for r in sub if r["schema_valid"] == 1]
        p0s = [float(r["prior_0"]) for r in valid]
        p1s = [float(r["prior_1"]) for r in valid]
        confs = [float(r["confidence"]) for r in valid]
        lats = sorted(float(r["infer_ms"]) for r in sub if r["http_ok"] == 1)
        doms = [r["dominant_mode"] for r in valid]
        dom_mode = max(set(doms), key=doms.count) if doms else None
        dom_agree = (doms.count(dom_mode) / len(doms)) if doms else 0.0
        low_conf = sum(1 for c in confs if c < 0.3)
        p95 = lats[int(0.95 * (len(lats) - 1))] if lats else None
        summary_rows.append(
            {
                "case": target["case"],
                "scene": target["scene"],
                "target_type": target["target_type"],
                "modes": target["allowed_model_ids"],
                "n_calls": len(sub),
                "json_valid_rate": round(sum(r["json_valid"] for r in sub) / len(sub), 4),
                "schema_valid_rate": round(len(valid) / len(sub), 4),
                "schema_fallbacks": sum(r.get("schema_fallback", 0) for r in sub),
                "dominant_mode": dom_mode,
                "dominant_agreement": round(dom_agree, 4),
                "prior_0_mean": round(statistics.mean(p0s), 4) if p0s else None,
                "prior_0_std": round(statistics.stdev(p0s), 4) if len(p0s) > 1 else 0.0,
                "prior_1_mean": round(statistics.mean(p1s), 4) if p1s else None,
                "prior_1_std": round(statistics.stdev(p1s), 4) if len(p1s) > 1 else 0.0,
                "conf_mean": round(statistics.mean(confs), 4) if confs else None,
                "conf_std": round(statistics.stdev(confs), 4) if len(confs) > 1 else 0.0,
                "low_conf_count_lt_0p3": low_conf,
                "lat_mean_ms": round(statistics.mean(lats), 1) if lats else None,
                "lat_p95_ms": round(p95, 1) if p95 is not None else None,
            }
        )

    summary = {
        "model": args.model,
        "enable_thinking": args.enable_thinking,
        "temperature": 0.0,
        "prompt": str(PROMPT_PATH.relative_to(REPO_ROOT)),
        "cases": summary_rows,
        "archived_qwen3_audit": archived_audit,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = [
        f"### Live Repeated-Query Stability (`{args.model}`, `enable_thinking={args.enable_thinking}`, `T=0`, {args.repeats} repeats/case)",
        "",
        "| Case | Scene | Class | Modes | JSON % | Schema % | Dom. Mode (Agree) | Prior (mean ± std) | Conf (mean ± std) | Low-Conf (<0.3) | Lat Mean / P95 (ms) |",
        "|---|---|---|---|---:|---:|---|---|---|---:|---:|",
    ]
    for s in summary_rows:
        md.append(
            f"| {s['case']} | {s['scene']} | {s['target_type']} | {s['modes']} | "
            f"{100*s['json_valid_rate']:.0f}% | {100*s['schema_valid_rate']:.0f}% | "
            f"m={s['dominant_mode']} ({100*s['dominant_agreement']:.0f}%) | "
            f"[{s['prior_0_mean']:.3f}±{s['prior_0_std']:.3f}, {s['prior_1_mean']:.3f}±{s['prior_1_std']:.3f}] | "
            f"{s['conf_mean']:.3f}±{s['conf_std']:.3f} | {s['low_conf_count_lt_0p3']} | "
            f"{s['lat_mean_ms']:.0f} / {s['lat_p95_ms']:.0f} |"
        )
    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
