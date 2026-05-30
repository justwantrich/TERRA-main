#!/usr/bin/env python
"""
Audit temporal leakage in TRM retrieval.

For every successful with-TRM prediction, this re-checks each *retrieved* memory
row and asserts:

1. the memory comes from the train split (memory split == "train"), and
2. the memory is temporally valid: memory_anchor + horizon_days <= current_anchor,
   i.e. the analog window (and the H trading days it would need to realize its
   residual) closed strictly before the current forecast origin.

It also verifies that no evaluation-split (val/test) window leaked into the
memory store at all.

This is a guard you can run in CI / before reporting numbers. It exits non-zero
if any violation is found, so it doubles as a regression test for the leakage
claim in the paper.

Reads:
- --trm_pred      predictions_trm.jsonl   (has retrieved_memory_ids + anchor_date + prediction_length)
- --trm_memory    trm_memory.jsonl        (memory_id -> anchor_date, split)

Writes (optional):
- --report_json   machine-readable violation report

Example:
    python reasoner/eval/audit_leakage.py \
      --trm_pred   _local_runs/TRM_output/runs/h1_test/predictions_trm.jsonl \
      --trm_memory _local_runs/TRM_output/memory/H=1/trm_memory.jsonl \
      --horizon 1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, timedelta
from typing import Any, Dict, Iterable, List, Optional


def _iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if isinstance(obj, dict):
                yield obj


def _iso(d: Any) -> Optional[date]:
    try:
        return date.fromisoformat(str(d).strip()[:10])
    except Exception:
        return None


def load_memory_index(path: str) -> Dict[Any, Dict[str, Any]]:
    idx: Dict[Any, Dict[str, Any]] = {}
    for m in _iter_jsonl(path):
        mid = m.get("memory_id")
        if mid is None:
            continue
        idx[mid] = {
            "anchor_date": m.get("anchor_date"),
            "split": str(m.get("split") or "").strip().lower(),
        }
    return idx


def audit(trm_pred_path: str, trm_memory_path: str, horizon: int) -> Dict[str, Any]:
    mem_idx = load_memory_index(trm_memory_path)

    # (1) memory store must be train-only
    non_train_memory = sorted(
        str(mid) for mid, m in mem_idx.items() if m["split"] and m["split"] != "train"
    )

    violations: List[Dict[str, Any]] = []
    n_pred = 0
    n_retrievals = 0
    n_missing_memory = 0
    unknown_date_pairs = 0

    for rec in _iter_jsonl(trm_pred_path):
        if rec.get("success") is not True:
            continue
        n_pred += 1
        cur_anchor = _iso(rec.get("anchor_date"))
        try:
            h = int(rec.get("prediction_length") or horizon)
        except (TypeError, ValueError):
            h = horizon
        wid = rec.get("window_id")
        ids = rec.get("retrieved_memory_ids") or []
        for mid in ids:
            n_retrievals += 1
            m = mem_idx.get(mid)
            if m is None:
                n_missing_memory += 1
                violations.append(
                    {"window_id": wid, "memory_id": mid, "reason": "retrieved_memory_id_not_in_memory_store"}
                )
                continue
            if m["split"] and m["split"] != "train":
                violations.append(
                    {"window_id": wid, "memory_id": mid, "reason": f"memory_split_not_train:{m['split']}"}
                )
            mem_anchor = _iso(m["anchor_date"])
            if cur_anchor is None or mem_anchor is None:
                unknown_date_pairs += 1
                continue
            if not (mem_anchor + timedelta(days=h) <= cur_anchor):
                violations.append(
                    {
                        "window_id": wid,
                        "memory_id": mid,
                        "reason": "temporal_overlap",
                        "current_anchor": cur_anchor.isoformat(),
                        "memory_anchor": mem_anchor.isoformat(),
                        "horizon_days": h,
                    }
                )

    return {
        "trm_pred": os.path.abspath(trm_pred_path),
        "trm_memory": os.path.abspath(trm_memory_path),
        "horizon": int(horizon),
        "memory_rows": len(mem_idx),
        "non_train_memory_rows": non_train_memory,
        "n_predictions_checked": n_pred,
        "n_retrievals_checked": n_retrievals,
        "n_retrieved_id_missing_in_store": n_missing_memory,
        "n_unknown_date_pairs": unknown_date_pairs,
        "n_violations": len(violations) + len(non_train_memory),
        "violations": violations[:200],
        "violations_truncated": len(violations) > 200,
        "passed": len(violations) == 0 and len(non_train_memory) == 0,
    }


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    p = argparse.ArgumentParser(description="Audit TRM retrieval for temporal leakage.")
    p.add_argument("--trm_pred", required=True, help="predictions_trm.jsonl")
    p.add_argument("--trm_memory", required=True, help="trm_memory.jsonl")
    p.add_argument("--horizon", type=int, required=True)
    p.add_argument("--report_json", default=None)
    args = p.parse_args()

    report = audit(str(args.trm_pred), str(args.trm_memory), int(args.horizon))

    print(f"memory rows                : {report['memory_rows']}")
    print(f"non-train memory rows      : {len(report['non_train_memory_rows'])}")
    print(f"predictions checked        : {report['n_predictions_checked']}")
    print(f"retrievals checked         : {report['n_retrievals_checked']}")
    print(f"retrieved-id missing       : {report['n_retrieved_id_missing_in_store']}")
    print(f"unknown-date pairs (skipped): {report['n_unknown_date_pairs']}")
    print(f"violations                 : {report['n_violations']}")
    if report["violations"]:
        print("\nfirst violations:")
        for v in report["violations"][:10]:
            print(f"  {v}")
    print(f"\nRESULT: {'PASS (no leakage detected)' if report['passed'] else 'FAIL (leakage detected)'}")

    if args.report_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.report_json)) or ".", exist_ok=True)
        with open(args.report_json, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(f"wrote: {os.path.abspath(args.report_json)}")

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
