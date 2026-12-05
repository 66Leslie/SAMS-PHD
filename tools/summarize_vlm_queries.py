#!/usr/bin/env python3
"""Summarize one or more SAMS-PHD VLM selector CSV logs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean


def numeric(rows: list[dict[str, str]], field: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        try:
            values.append(float(row.get(field, "")))
        except (TypeError, ValueError):
            pass
    return values


def summarize(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    queried = [row for row in rows if row.get("triggered", "1") == "1"]
    confidences = numeric(queried, "confidence")
    latencies = numeric(queried, "infer_ms")
    return {
        "log": str(path),
        "rows": len(rows),
        "queries": len(queried),
        "successful_queries": sum(row.get("ok", "") == "1" for row in queried),
        "unique_query_frames": len({row.get("frame", "") for row in queried}),
        "models": sorted({row.get("used_model", "") for row in queried if row.get("used_model")}),
        "prompt_sha256": sorted({row.get("instruction_sha256", "") for row in rows if row.get("instruction_sha256")}),
        "mean_confidence": fmean(confidences) if confidences else None,
        "mean_inference_ms": fmean(latencies) if latencies else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, help="optional JSON output path")
    args = parser.parse_args()

    summaries = [summarize(path.resolve()) for path in args.logs]
    text = json.dumps(summaries, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
