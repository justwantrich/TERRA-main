#!/usr/bin/env python
"""
Export TRM memory rows as numeric calibration features.

Existing memory files already contain error_profile/error_stats. This script
flattens them into CSV/JSONL so a small gate/calibration model can consume:
true_residual_mean, pred_residual_mean, residual_correction_mean,
direction_match, news_intensity, normalized residuals, and retrieval schema
placeholders for inference-time similarity joins.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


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


def _safe_float(x: Any, default: float = float("nan")) -> float:
    try:
        v = float(x)
    except Exception:
        return default
    return v if math.isfinite(v) else default


def _safe_float_list(x: Any) -> List[float]:
    if not isinstance(x, list):
        return []
    out: List[float] = []
    for v in x:
        fv = _safe_float(v)
        if math.isfinite(fv):
            out.append(fv)
    return out


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _std(xs: Sequence[float]) -> float:
    if not xs:
        return float("nan")
    mu = _mean(xs)
    return math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs))


def _word_count(text: Any) -> int:
    return len(str(text or "").strip().split())


def _news_features(row: Dict[str, Any]) -> Dict[str, Any]:
    existing = row.get("news_intensity")
    if isinstance(existing, dict):
        return {
            "news_count": int(existing.get("news_count") or 0),
            "summary_word_count": int(existing.get("summary_word_count") or 0),
            "bullish_event_count": int(existing.get("bullish_event_count") or 0),
            "bearish_event_count": int(existing.get("bearish_event_count") or 0),
            "mixed_event_count": int(existing.get("mixed_event_count") or 0),
            "unknown_event_count": int(existing.get("unknown_event_count") or 0),
        }
    sj = row.get("summary_json") if isinstance(row.get("summary_json"), dict) else {}
    ws = str(sj.get("window_summary") or "").strip()
    key_events = sj.get("key_events") if isinstance(sj.get("key_events"), list) else []
    key_events = [e for e in key_events if isinstance(e, dict)]
    impacts = [str(e.get("impact_direction") or e.get("impact") or "unknown").strip().lower() for e in key_events]
    return {
        "news_count": len(key_events),
        "summary_word_count": _word_count(ws),
        "bullish_event_count": sum(1 for x in impacts if x == "bullish"),
        "bearish_event_count": sum(1 for x in impacts if x == "bearish"),
        "mixed_event_count": sum(1 for x in impacts if x == "mixed"),
        "unknown_event_count": sum(1 for x in impacts if x in ("", "unknown")),
    }


def _h_from_path(path: str) -> Optional[int]:
    m = re.search(r"H=(\d+)", path.replace("\\", "/"))
    if m:
        return int(m.group(1))
    m = re.search(r"h(\d+)", path.replace("\\", "/"), flags=re.IGNORECASE)
    if m:
        return int(m.group(1))
    return None


def _number_from_retrieval_text(row: Dict[str, Any], key: str) -> float:
    text = str(row.get("retrieval_text") or "")
    m = re.search(rf"\b{re.escape(key)}=([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", text)
    if not m:
        return float("nan")
    return _safe_float(m.group(1))


def _volatility(row: Dict[str, Any]) -> Tuple[float, float]:
    nm = row.get("numeric_memory") if isinstance(row.get("numeric_memory"), dict) else {}
    vol = _safe_float(nm.get("rolling_volatility", row.get("rolling_volatility")))
    last = _safe_float(nm.get("last_price", row.get("last_price")))
    if not math.isfinite(vol) or vol <= 0:
        vol = _number_from_retrieval_text(row, "std")
    if not math.isfinite(last) or abs(last) <= 1e-12:
        last = _number_from_retrieval_text(row, "last")
    if not math.isfinite(last) or abs(last) <= 1e-12:
        hp = _safe_float_list(row.get("historical_prices"))
        if hp:
            last = hp[-1]
    if math.isfinite(vol) and vol > 0:
        return vol, last if math.isfinite(last) else 0.0
    hp = _safe_float_list(row.get("historical_prices"))
    if not hp:
        bp = _safe_float_list(row.get("baseline_prediction"))
        hp = bp
    last_abs = abs(last) if math.isfinite(last) else 0.0
    floor = max(last_abs * 1e-4, 1e-6)
    vol = _std(hp)
    if not math.isfinite(vol) or vol <= floor:
        diffs = [abs(hp[i] - hp[i - 1]) for i in range(1, len(hp))]
        vol = _mean(diffs)
    if not math.isfinite(vol) or vol <= floor:
        vol = floor
    return vol, last if math.isfinite(last) else 0.0


def _flatten(path: str, row: Dict[str, Any]) -> Dict[str, Any]:
    h = _h_from_path(path)
    H = h if h is not None else int(row.get("prediction_length") or len(row.get("true_residual") or []) or 0)
    ep = row.get("error_profile") if isinstance(row.get("error_profile"), dict) else {}
    es = row.get("error_stats") if isinstance(row.get("error_stats"), dict) else {}
    nm = row.get("numeric_memory") if isinstance(row.get("numeric_memory"), dict) else {}
    nf = _news_features(row)
    true_res = _safe_float_list(row.get("true_residual"))
    pred_res = _safe_float_list(row.get("pred_residual"))
    corr_res = _safe_float_list(row.get("residual_correction_true_minus_pred"))
    vol, last = _volatility(row)
    denom = last if abs(last) > 1e-12 else 1.0
    emb = row.get("embedding")
    return {
        "h": H,
        "source_path": os.path.abspath(path),
        "memory_id": row.get("memory_id"),
        "window_id": row.get("window_id"),
        "anchor_date": row.get("anchor_date"),
        "split": row.get("split"),
        "text_availability": row.get("text_availability"),
        "direction": row.get("direction"),
        "confidence": row.get("confidence"),
        "true_residual_mean": _safe_float(nm.get("true_residual_mean", ep.get("true_residual_mean", es.get("true_residual_mean")))),
        "pred_residual_mean": _safe_float(nm.get("pred_residual_mean", ep.get("pred_residual_mean", es.get("pred_residual_mean")))),
        "residual_correction_mean": _safe_float(
            nm.get("residual_correction_mean", ep.get("residual_correction_mean", es.get("residual_correction_mean")))
        ),
        "abs_true_residual_mean": _safe_float(nm.get("abs_true_residual_mean", ep.get("abs_true_residual_mean"))),
        "abs_pred_residual_mean": _safe_float(nm.get("abs_pred_residual_mean", ep.get("abs_pred_residual_mean"))),
        "direction_match": bool(nm.get("direction_match", ep.get("direction_match", es.get("direction_match", False)))),
        "magnitude_relation": str(nm.get("magnitude_relation", ep.get("magnitude_relation", es.get("magnitude_relation", ""))) or ""),
        "mae": _safe_float(es.get("mae")),
        "rmse": _safe_float(es.get("rmse")),
        "rolling_volatility": vol,
        "last_price": last,
        "true_residual_norm_mean": _safe_float(nm.get("true_residual_norm_mean"), _mean([x / vol for x in true_res])),
        "pred_residual_norm_mean": _safe_float(nm.get("pred_residual_norm_mean"), _mean([x / vol for x in pred_res])),
        "residual_correction_norm_mean": _safe_float(
            nm.get("residual_correction_norm_mean"), _mean([x / vol for x in corr_res])
        ),
        "true_residual_return_mean": _safe_float(nm.get("true_residual_return_mean"), _mean([x / denom for x in true_res])),
        "pred_residual_return_mean": _safe_float(nm.get("pred_residual_return_mean"), _mean([x / denom for x in pred_res])),
        "residual_correction_return_mean": _safe_float(
            nm.get("residual_correction_return_mean"), _mean([x / denom for x in corr_res])
        ),
        "news_count": nf["news_count"],
        "summary_word_count": nf["summary_word_count"],
        "bullish_event_count": nf["bullish_event_count"],
        "bearish_event_count": nf["bearish_event_count"],
        "mixed_event_count": nf["mixed_event_count"],
        "unknown_event_count": nf["unknown_event_count"],
        "retrieval_text_word_count": _word_count(row.get("retrieval_text")),
        "embedding_model": row.get("embedding_model"),
        "embedding_dim": len(emb) if isinstance(emb, list) else 0,
        "correction_mode": row.get("correction_mode"),
        "correction_source": row.get("correction_source"),
        "correction_word_count": _word_count(row.get("correction")),
        "retrieved_similarity": nm.get("retrieved_similarity"),
        "retrieved_rank": nm.get("retrieved_rank"),
    }


def _write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    keys: List[str] = []
    seen = set()
    for row in rows:
        for k in row:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)


def _write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _discover_memory_files(root: str) -> List[str]:
    out: List[str] = []
    for cur, _, files in os.walk(root):
        for name in files:
            if name == "trm_memory.jsonl":
                out.append(os.path.join(cur, name))
    return sorted(out)


def main() -> int:
    p = argparse.ArgumentParser(description="Export TRM memory as flat numeric calibration features.")
    p.add_argument("--memory_root", default="TRM_output/memory")
    p.add_argument("--memory_path", action="append", default=None, help="Optional explicit trm_memory.jsonl path.")
    p.add_argument("--output_dir", default="TRM_output/numeric_memory")
    args = p.parse_args()

    paths = [os.path.abspath(x) for x in args.memory_path] if args.memory_path else _discover_memory_files(str(args.memory_root))
    rows: List[Dict[str, Any]] = []
    for path in paths:
        if not os.path.exists(path):
            continue
        for row in _iter_jsonl(path):
            rows.append(_flatten(path, row))

    os.makedirs(str(args.output_dir), exist_ok=True)
    csv_path = os.path.join(str(args.output_dir), "trm_numeric_memory.csv")
    jsonl_path = os.path.join(str(args.output_dir), "trm_numeric_memory.jsonl")
    manifest_path = os.path.join(str(args.output_dir), "run_manifest.json")
    _write_csv(csv_path, rows)
    _write_jsonl(jsonl_path, rows)
    manifest = {
        "memory_paths": [os.path.abspath(x) for x in paths],
        "n_rows": len(rows),
        "csv_path": os.path.abspath(csv_path),
        "jsonl_path": os.path.abspath(jsonl_path),
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
