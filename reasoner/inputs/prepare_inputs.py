#!/usr/bin/env python
"""
Prepare cleaned, normalized inputs for the LLM reasoner from offline summary outputs.

Inputs:
- summary outputs: .json / .jsonl / .csv
- optional baseline predictions (for residual mode): .json / .jsonl / .csv
- optional future values (for training/eval): .json / .jsonl / .csv

Outputs (under --output_dir):
1) clean_samples.jsonl
2) reasoner_input.jsonl
3) bad_samples.jsonl
4) quality_report.csv
5) summary_stats.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd


DEFAULT_OVERALL_JUDGEMENT = {
    "bias_for_next_period": "unknown",
    "confidence": "low",
    "main_driver": "unknown",
    "risk_note": "missing overall judgement",
}


def _lower_keys(d: Dict[str, Any]) -> Dict[str, Any]:
    return {str(k).lower(): v for k, v in d.items()}


def _get_ci(d: Any, key: str, default: Any = None) -> Any:
    if not isinstance(d, dict):
        return default
    lk = key.lower()
    for k, v in d.items():
        if str(k).lower() == lk:
            return v
    return default


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _atomic_write_text(path: str, text: str, encoding: str = "utf-8") -> None:
    parent = os.path.dirname(path) or "."
    _ensure_dir(parent)
    fd, tmp_path = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    finally:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass


def write_jsonl(path: str, records: Iterable[Dict[str, Any]]) -> None:
    parent = os.path.dirname(path) or "."
    _ensure_dir(parent)
    fd, tmp_path = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    finally:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass


def _atomic_write_csv(path: str, df: pd.DataFrame) -> None:
    parent = os.path.dirname(path) or "."
    _ensure_dir(parent)
    fd, tmp_path = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            df.to_csv(f, index=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    finally:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass


def _strip_code_fence(s: str) -> str:
    # Remove leading/trailing markdown fences like ```json ... ```
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
    if s.endswith("```"):
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _balanced_json_substring(text: str) -> Optional[str]:
    """
    Extract the first balanced JSON object substring from free text.
    Conservative: only returns when braces are properly balanced.
    """
    if not text:
        return None
    start = text.find("{")
    if start < 0:
        return None

    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        else:
            if ch == '"':
                in_str = True
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
            # ignore other chars
    return None


def parse_summary_json(value: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str], Any]:
    """
    Returns (parsed_dict_or_none, error_or_none, raw_value)
    - If dict already: ok.
    - If string: strip code fence, then try json.loads; if fails, extract first balanced {...}.
    - Conservative: do NOT try to repair truncated JSON.
    """
    raw = value
    if value is None:
        return None, "summary_json is null", raw
    if isinstance(value, dict):
        return value, None, raw
    if isinstance(value, (list, int, float, bool)):
        return None, f"summary_json has invalid type: {type(value).__name__}", raw

    s = _strip_code_fence(str(value))
    if not s:
        return None, "summary_json is empty string", raw

    # Fast path: direct json.loads
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj, None, raw
        return None, f"summary_json parsed but not an object: {type(obj).__name__}", raw
    except Exception:
        pass

    # Extract first balanced JSON object
    sub = _balanced_json_substring(s)
    if not sub:
        return None, "summary_json unparseable (no balanced object found)", raw
    try:
        obj = json.loads(sub)
        if isinstance(obj, dict):
            return obj, None, raw
        return None, f"summary_json parsed but not an object: {type(obj).__name__}", raw
    except Exception as e:
        return None, f"summary_json unparseable: {e}", raw


def _parse_json_maybe(s: Any) -> Any:
    if s is None:
        return None
    if isinstance(s, (dict, list)):
        return s
    ss = str(s).strip()
    if not ss:
        return None
    try:
        return json.loads(ss)
    except Exception:
        return None


def _to_float_list(value: Any) -> Tuple[Optional[List[float]], Optional[str]]:
    if value is None:
        return None, "missing"
    if isinstance(value, list):
        arr = value
    else:
        # Try parse from stringified JSON like "[1,2,3]"
        parsed = _parse_json_maybe(value)
        if isinstance(parsed, list):
            arr = parsed
        else:
            return None, "not a list"

    out: List[float] = []
    for x in arr:
        try:
            fx = float(x)
        except Exception:
            return None, f"non-numeric element: {x!r}"
        if not math.isfinite(fx):
            return None, f"non-finite element: {x!r}"
        out.append(fx)
    if len(out) == 0:
        return None, "empty list"
    return out, None


def _normalize_key_events(sj: Dict[str, Any], warnings: List[str]) -> List[Dict[str, Any]]:
    kev = _get_ci(sj, "key_events", default=None)
    if kev is None:
        warnings.append("missing_key_events")
        return []
    if not isinstance(kev, list):
        warnings.append("key_events_not_list")
        return []
    if len(kev) == 0:
        warnings.append("empty_key_events")
        return []

    norm_events: List[Dict[str, Any]] = []
    for item in kev:
        if not isinstance(item, dict):
            warnings.append("key_events_contains_non_object")
            continue
        # Prefer new keys; fallback legacy keys
        event = _get_ci(item, "event")
        if not event:
            event = _get_ci(item, "title")

        category = _get_ci(item, "category", "unknown")

        impact_direction = _get_ci(item, "impact_direction")
        if not impact_direction:
            impact_direction = _get_ci(item, "impact")

        impact_strength = _get_ci(item, "impact_strength", None)
        if impact_strength is None:
            impact_strength = "medium"

        reason = _get_ci(item, "reason")
        if not reason:
            reason = _get_ci(item, "description")

        norm_events.append(
            {
                "event": str(event).strip() if event is not None else "unknown",
                "category": str(category).strip() if category is not None else "unknown",
                "impact_direction": str(impact_direction).strip()
                if impact_direction is not None
                else "unknown",
                "impact_strength": str(impact_strength).strip()
                if impact_strength is not None
                else "medium",
                "reason": str(reason).strip() if reason is not None else "",
            }
        )
    return norm_events


def _normalize_price_context(sj: Dict[str, Any], warnings: List[str]) -> Dict[str, Any]:
    pc = _get_ci(sj, "price_context", default={})
    if not isinstance(pc, dict):
        warnings.append("price_context_not_object")
        pc = {}

    window_trend = _get_ci(pc, "window_trend")
    if not window_trend:
        window_trend = _get_ci(pc, "trend")

    trend_comment = _get_ci(pc, "trend_comment")
    if not trend_comment:
        # legacy helpers
        r = _get_ci(pc, "range")
        vol = _get_ci(pc, "volatility")
        bits = []
        if r:
            bits.append(f"range={r}")
        if vol:
            bits.append(f"volatility={vol}")
        trend_comment = ", ".join(bits) if bits else ""

    volatility_status = _get_ci(pc, "volatility_status")
    if not volatility_status:
        volatility_status = _get_ci(pc, "volatility")

    out = {
        "window_trend": str(window_trend).strip() if window_trend is not None else "unknown",
        "trend_comment": str(trend_comment).strip() if trend_comment is not None else "",
        "volatility_status": str(volatility_status).strip()
        if volatility_status is not None
        else "",
    }
    return out


def _normalize_overall_judgement(sj: Dict[str, Any], warnings: List[str]) -> Dict[str, Any]:
    oj = _get_ci(sj, "overall_judgement", default=None)
    if oj is None or not isinstance(oj, dict):
        warnings.append("missing_overall_judgement")
        return dict(DEFAULT_OVERALL_JUDGEMENT)

    bias = _get_ci(oj, "bias_for_next_period")
    if not bias:
        bias = _get_ci(oj, "bias")

    conf = _get_ci(oj, "confidence", DEFAULT_OVERALL_JUDGEMENT["confidence"])

    driver = _get_ci(oj, "main_driver")
    if not driver:
        driver = _get_ci(oj, "driver")

    risk = _get_ci(oj, "risk_note", DEFAULT_OVERALL_JUDGEMENT["risk_note"])

    out = {
        "bias_for_next_period": str(bias).strip() if bias is not None else "unknown",
        "confidence": str(conf).strip() if conf is not None else "low",
        "main_driver": str(driver).strip() if driver is not None else "unknown",
        "risk_note": str(risk).strip() if risk is not None else DEFAULT_OVERALL_JUDGEMENT["risk_note"],
    }
    return out


def _normalize_summary_json(sj: Dict[str, Any], warnings: List[str]) -> Dict[str, Any]:
    # window_summary: keep as-is but ensure string
    ws = _get_ci(sj, "window_summary", default=None)
    if ws is None:
        ws = ""
    ws = str(ws)

    key_events = _normalize_key_events(sj, warnings)
    price_context = _normalize_price_context(sj, warnings)
    overall_judgement = _normalize_overall_judgement(sj, warnings)

    # legacy detection for warning
    legacy_keys = {"title", "impact", "description", "bias", "driver", "trend"}
    found_legacy = False
    for ev in _get_ci(sj, "key_events", default=[]) if isinstance(_get_ci(sj, "key_events", []), list) else []:
        if isinstance(ev, dict) and any(str(k).lower() in legacy_keys for k in ev.keys()):
            found_legacy = True
            break
    pc = _get_ci(sj, "price_context", default={})
    if isinstance(pc, dict) and any(str(k).lower() in legacy_keys for k in pc.keys()):
        found_legacy = True
    oj = _get_ci(sj, "overall_judgement", default={})
    if isinstance(oj, dict) and any(str(k).lower() in legacy_keys for k in oj.keys()):
        found_legacy = True
    if found_legacy:
        warnings.append("normalized_from_legacy_keys")

    return {
        "window_summary": ws,
        "key_events": key_events,
        "price_context": price_context,
        "overall_judgement": overall_judgement,
    }


def load_records(input_path: str) -> List[Dict[str, Any]]:
    ext = os.path.splitext(input_path)[1].lower()
    if ext == ".jsonl":
        out: List[Dict[str, Any]] = []
        with open(input_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    # Keep a placeholder; will go to bad_samples
                    obj = {"_raw_line": line, "_json_error": "invalid jsonl line"}
                if isinstance(obj, dict):
                    obj["_source_file"] = input_path
                    obj["_record_index"] = idx
                    out.append(obj)
        return out

    if ext == ".json":
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        out: List[Dict[str, Any]] = []
        if isinstance(data, list):
            for i, obj in enumerate(data):
                if isinstance(obj, dict):
                    obj["_source_file"] = input_path
                    obj["_record_index"] = i
                    out.append(obj)
            return out
        if isinstance(data, dict):
            # Could be a single record OR a dict-of-records; convert to list
            # If looks like a record: has window_id or summary_json, treat as single
            if any(k in _lower_keys(data) for k in ["window_id", "summary_json", "summary_json_str"]):
                rec = dict(data)
                rec["_source_file"] = input_path
                rec["_record_index"] = 0
                return [rec]
            for i, (k, v) in enumerate(data.items()):
                if isinstance(v, dict):
                    rec = dict(v)
                    if "window_id" not in rec:
                        rec["window_id"] = rec.get("window_id") or k
                    rec["_source_file"] = input_path
                    rec["_record_index"] = i
                    out.append(rec)
            return out
        raise ValueError(f"Unsupported JSON root type: {type(data).__name__}")

    if ext == ".csv":
        df = pd.read_csv(input_path)
        out = []
        for i, row in df.iterrows():
            rec = row.to_dict()
            rec["_source_file"] = input_path
            rec["_record_index"] = int(i)
            out.append(rec)
        return out

    raise ValueError(f"Unsupported input extension: {ext}")


def _load_series_map(
    path: str,
    *,
    value_field_candidates: List[str],
) -> Dict[str, List[float]]:
    if not path:
        return {}
    records = load_records(path)
    out: Dict[str, List[float]] = {}

    for rec in records:
        if not isinstance(rec, dict):
            continue
        wid = _get_ci(rec, "window_id", default=None)
        if wid is None:
            # In dict-of-records JSON, load_records already injected window_id when possible
            wid = rec.get("window_id")
        if wid is None:
            continue
        wid = str(wid)

        arr_val = None
        # case-insensitive field match
        for cand in value_field_candidates:
            v = _get_ci(rec, cand, default=None)
            if v is not None:
                arr_val = v
                break
        arr, err = _to_float_list(arr_val)
        if err is None and arr is not None:
            out[wid] = arr
    return out


def load_baseline_predictions(baseline_path: str) -> Dict[str, List[float]]:
    """
    Baseline compatibility:
    - [{"window_id": "...", "Prediction": [...]}]
    - {"0": {"Prediction": [...]}, "1": {"window_id": "...", "Prediction": [...]}}
    - {"window_id": "...", "Prediction": [...]} (single record)
    Also accepts field name variants (case-insensitive).
    """
    return _load_series_map(
        baseline_path,
        value_field_candidates=["Prediction", "prediction", "pred", "baseline_prediction", "baseline"],
    )


def load_future_values(future_path: str) -> Dict[str, List[float]]:
    return _load_series_map(
        future_path,
        value_field_candidates=["future_values", "Future_values", "future", "target", "targets"],
    )


@dataclass
class ValidationResult:
    is_valid: bool
    warnings: List[str]
    reasons: List[str]


def validate_record(
    norm: Dict[str, Any],
    *,
    mode: str,
    pred_len: int,
    lookback_len: Optional[int],
) -> ValidationResult:
    warnings: List[str] = list(norm.get("quality", {}).get("warnings", []) or [])
    reasons: List[str] = []

    window_id = norm.get("window_id")
    if not window_id:
        reasons.append("missing_window_id")

    prices = norm.get("price_window_values")
    if not isinstance(prices, list) or len(prices) == 0:
        reasons.append("missing_or_empty_price_window_values")
    else:
        # Ensure all are finite floats
        for x in prices:
            try:
                fx = float(x)
            except Exception:
                reasons.append("price_window_values_contains_non_numeric")
                break
            if not math.isfinite(fx):
                reasons.append("price_window_values_contains_non_finite")
                break

    if lookback_len is not None and isinstance(prices, list):
        if len(prices) != int(lookback_len):
            reasons.append("lookback_len_mismatch")

    sj = norm.get("summary_json")
    if not isinstance(sj, dict):
        reasons.append("missing_or_unparseable_summary_json")
    else:
        ws = sj.get("window_summary", "")
        ws_len = len(str(ws).strip())
        key_events = sj.get("key_events", [])
        ke_n = len(key_events) if isinstance(key_events, list) else 0

        if ws_len <= 20:
            if ke_n > 0:
                warnings.append("window_summary_too_short_but_key_events_present")
            else:
                reasons.append("window_summary_too_short_and_key_events_empty")

        if not isinstance(key_events, list) or len(key_events) == 0:
            warnings.append("missing_or_empty_key_events")

        oj = sj.get("overall_judgement")
        if not isinstance(oj, dict):
            warnings.append("missing_overall_judgement_filled_default")

    if mode == "residual":
        bp = norm.get("baseline_prediction")
        if not isinstance(bp, list) or len(bp) != int(pred_len):
            reasons.append("missing_or_bad_baseline_prediction")

    fv = norm.get("future_values")
    if fv is not None:
        if not isinstance(fv, list) or len(fv) != int(pred_len):
            reasons.append("bad_future_values_length")

    is_valid = len(reasons) == 0
    # Deduplicate warnings
    warnings = list(dict.fromkeys([str(w) for w in warnings if str(w).strip()]))
    reasons = list(dict.fromkeys([str(r) for r in reasons if str(r).strip()]))
    return ValidationResult(is_valid=is_valid, warnings=warnings, reasons=reasons)


def normalize_record(
    rec: Dict[str, Any],
    *,
    baseline_map: Dict[str, List[float]],
    future_map: Dict[str, List[float]],
    pred_len: int,
    lookback_len: Optional[int],
    mode: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    Returns (normalized_or_none, bad_sample_or_none)
    bad_sample includes reasons[] and raw_excerpt.
    """
    source_file = rec.get("_source_file")
    record_index = rec.get("_record_index")

    warnings: List[str] = []
    reasons: List[str] = []

    window_id = _get_ci(rec, "window_id", default=None)
    if window_id is None and "_raw_line" in rec:
        # JSONL line parse failed
        reasons.append(rec.get("_json_error", "invalid_record"))
    if window_id is not None:
        window_id = str(window_id)

    # price_window_values
    pwv_raw = _get_ci(rec, "price_window_values", default=None)
    pwv, pwv_err = _to_float_list(pwv_raw)
    if pwv_err is not None:
        reasons.append(f"bad_price_window_values:{pwv_err}")
        pwv = None

    # summary_json: prefer "summary_json" else "summary_json_str"
    sj_val = _get_ci(rec, "summary_json", default=None)
    if sj_val is None:
        sj_val = _get_ci(rec, "summary_json_str", default=None)

    parsed_sj, sj_err, raw_sj = parse_summary_json(sj_val)
    if sj_err is not None:
        reasons.append(sj_err)

    # summary_text (optional)
    summary_text = _get_ci(rec, "summary_text", default="")
    if summary_text is None:
        summary_text = ""
    summary_text = str(summary_text)

    # anchor_date (optional)
    anchor_date = _get_ci(rec, "anchor_date", default=None)
    anchor_date = str(anchor_date) if anchor_date is not None and str(anchor_date).strip() else None

    # baseline / future
    baseline_pred = baseline_map.get(window_id) if window_id else None
    future_values = future_map.get(window_id) if window_id else None

    if parsed_sj is not None:
        norm_sj = _normalize_summary_json(parsed_sj, warnings)
    else:
        norm_sj = None

    if pwv is not None and len(pwv) > 0:
        last_price = float(pwv[-1])
    else:
        last_price = None

    residual_target = None
    residual_return_target = None
    if mode == "residual" and future_values is not None and baseline_pred is not None and last_price is not None:
        if len(future_values) == pred_len and len(baseline_pred) == pred_len:
            residual_target = [float(fv) - float(bp) for fv, bp in zip(future_values, baseline_pred)]
            if last_price != 0:
                residual_return_target = [rt / last_price for rt in residual_target]
            else:
                warnings.append("last_price_zero_for_residual_return")
                residual_return_target = None

    normalized = {
        "window_id": window_id,
        "anchor_date": anchor_date,
        "lookback_length": int(len(pwv)) if isinstance(pwv, list) else None,
        "prediction_length": int(pred_len),
        "price_window_values": pwv,
        "last_price": last_price,
        "summary_json": norm_sj,
        "summary_text": summary_text,
        "baseline_prediction": baseline_pred,
        "future_values": future_values,
        "residual_target": residual_target,
        "residual_return_target": residual_return_target,
        "quality": {"is_valid": False, "warnings": warnings},
        # debug extras (kept only in clean_samples)
        "raw_summary_json": raw_sj,
        "source_file": source_file,
        "record_index": record_index,
    }

    # Early invalid checks that prevent downstream
    if not window_id:
        reasons.append("missing_window_id")
    if pwv is None:
        reasons.append("missing_or_invalid_price_window_values")
    if norm_sj is None:
        reasons.append("missing_or_unparseable_summary_json")

    # Defer full validation to validate_record
    if reasons:
        bad = {
            "window_id": window_id,
            "reasons": list(dict.fromkeys(reasons)),
            "source_file": source_file,
            "record_index": record_index,
            "raw_excerpt": str(rec)[:2000],
        }
        return None, bad
    return normalized, None


def _price_stats(prices: List[float]) -> Dict[str, Any]:
    if not prices:
        return {}
    n = len(prices)
    mean = sum(prices) / n
    var = sum((x - mean) ** 2 for x in prices) / n
    std = math.sqrt(var)
    return {
        "count": n,
        "start": float(prices[0]),
        "end": float(prices[-1]),
        "min": float(min(prices)),
        "max": float(max(prices)),
        "mean": float(mean),
        "std": float(std),
    }


def build_reasoner_input(norm: Dict[str, Any], *, mode: str) -> Dict[str, Any]:
    prices = [float(x) for x in norm["price_window_values"]]
    last_price = float(norm["last_price"])
    sj = norm["summary_json"]

    task = "predict_absolute_price" if mode == "absolute" else "predict_event_residual"

    prompt_payload = {
        "market_type": "commodity palm oil price forecasting",
        "historical_prices": prices,
        "last_price": last_price,
        "window_summary": sj.get("window_summary", ""),
        "key_events": sj.get("key_events", []),
        "price_context": sj.get("price_context", {}),
        "overall_judgement": sj.get("overall_judgement", {}),
        "prediction_length": int(norm["prediction_length"]),
    }
    out = {
        "window_id": norm["window_id"],
        "task": task,
        "prediction_length": int(norm["prediction_length"]),
        "historical_prices": prices,
        "last_price": last_price,
        "price_stats": _price_stats(prices),
        "summary_json": sj,
        "prompt_payload": prompt_payload,
    }
    if mode == "residual":
        out["baseline_prediction"] = norm.get("baseline_prediction")
        prompt_payload["baseline_prediction"] = norm.get("baseline_prediction")
    return out


def _make_quality_row(norm: Dict[str, Any], v: ValidationResult) -> Dict[str, Any]:
    sj = norm.get("summary_json") if isinstance(norm, dict) else None
    key_events = sj.get("key_events") if isinstance(sj, dict) else None
    return {
        "window_id": norm.get("window_id"),
        "is_valid": bool(v.is_valid),
        "num_prices": len(norm.get("price_window_values") or []) if isinstance(norm.get("price_window_values"), list) else 0,
        "num_key_events": len(key_events) if isinstance(key_events, list) else 0,
        "has_summary": bool(isinstance(sj, dict) and str(sj.get("window_summary", "")).strip()),
        "has_overall_judgement": bool(isinstance(sj, dict) and isinstance(sj.get("overall_judgement"), dict)),
        "has_baseline": bool(isinstance(norm.get("baseline_prediction"), list)),
        "has_future": bool(isinstance(norm.get("future_values"), list)),
        "warning_count": len(v.warnings),
        "warnings": ";".join(v.warnings),
    }


def _self_check() -> None:
    # 1) required functions exist
    required = [
        "load_records",
        "parse_summary_json",
        "validate_record",
        "normalize_record",
        "load_baseline_predictions",
        "load_future_values",
        "build_reasoner_input",
        "write_jsonl",
        "main",
    ]
    missing = [name for name in required if name not in globals()]
    if missing:
        raise RuntimeError(f"Self-check failed: missing functions: {missing}")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    p = argparse.ArgumentParser(description="Clean/normalize offline summaries into TERRA reasoner inputs.")
    p.add_argument("--input_path", required=True, help="Raw summary output path (.json/.jsonl/.csv).")
    p.add_argument("--output_dir", required=True, help="Output directory.")
    p.add_argument("--pred_len", type=int, default=12, help="Prediction horizon H.")
    p.add_argument("--lookback_len", type=int, default=None, help="Optional lookback length L to enforce.")
    p.add_argument("--mode", choices=["absolute", "residual"], default="absolute", help="absolute or residual.")
    p.add_argument("--baseline_path", default=None, help="Baseline predictions path (required for residual).")
    p.add_argument("--future_path", default=None, help="Future values path (optional).")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if args.mode == "residual" and not args.baseline_path:
        logging.error("mode=residual requires --baseline_path")
        return 2

    _ensure_dir(args.output_dir)

    # Load baseline / future maps
    baseline_map: Dict[str, List[float]] = {}
    if args.baseline_path:
        baseline_map = load_baseline_predictions(args.baseline_path)
    future_map: Dict[str, List[float]] = {}
    if args.future_path:
        future_map = load_future_values(args.future_path)

    # Load raw records
    raw_records = load_records(args.input_path)
    total_samples = len(raw_records)

    clean_samples: List[Dict[str, Any]] = []
    reasoner_inputs: List[Dict[str, Any]] = []
    bad_samples: List[Dict[str, Any]] = []
    quality_rows: List[Dict[str, Any]] = []

    warn_total = 0
    missing_summary_count = 0
    missing_key_events_count = 0
    missing_baseline_count = 0
    missing_future_count = 0

    for rec in raw_records:
        try:
            norm, bad = normalize_record(
                rec,
                baseline_map=baseline_map,
                future_map=future_map,
                pred_len=int(args.pred_len),
                lookback_len=args.lookback_len,
                mode=args.mode,
            )
            if bad is not None:
                bad_samples.append(bad)
                continue

            assert norm is not None
            v = validate_record(norm, mode=args.mode, pred_len=int(args.pred_len), lookback_len=args.lookback_len)
            norm["quality"]["is_valid"] = bool(v.is_valid)
            norm["quality"]["warnings"] = v.warnings
            warn_total += len(v.warnings)

            # Stats counters
            sj = norm.get("summary_json")
            if not isinstance(sj, dict):
                missing_summary_count += 1
            else:
                if not str(sj.get("window_summary", "")).strip():
                    missing_summary_count += 1
                ke = sj.get("key_events")
                if not isinstance(ke, list) or len(ke) == 0:
                    missing_key_events_count += 1
                if not isinstance(sj.get("overall_judgement"), dict):
                    # not requested in stats, but kept in quality report
                    pass

            if args.mode == "residual":
                if not isinstance(norm.get("baseline_prediction"), list):
                    missing_baseline_count += 1
            if norm.get("future_values") is None:
                missing_future_count += 1

            if not v.is_valid:
                bad_samples.append(
                    {
                        "window_id": norm.get("window_id"),
                        "reasons": v.reasons,
                        "warnings": v.warnings,
                        "source_file": norm.get("source_file"),
                        "record_index": norm.get("record_index"),
                        "raw_excerpt": json.dumps(
                            {
                                "window_id": norm.get("window_id"),
                                "price_window_values_head": (norm.get("price_window_values") or [])[:5],
                                "summary_json": norm.get("summary_json"),
                            },
                            ensure_ascii=False,
                        )[:2000],
                    }
                )
                # Still keep clean_samples for debugging
                clean_samples.append(norm)
                quality_rows.append(_make_quality_row(norm, v))
                continue

            # Valid sample
            clean_samples.append(norm)
            quality_rows.append(_make_quality_row(norm, v))
            reasoner_inputs.append(build_reasoner_input(norm, mode=args.mode))
        except Exception as e:
            bad_samples.append(
                {
                    "window_id": _get_ci(rec, "window_id", default=None),
                    "reasons": [f"exception:{e}"],
                    "source_file": rec.get("_source_file"),
                    "record_index": rec.get("_record_index"),
                    "raw_excerpt": str(rec)[:2000],
                }
            )

    valid_samples = len(reasoner_inputs)
    bad_n = len(bad_samples)
    valid_ratio = (valid_samples / total_samples) if total_samples else 0.0

    # Write outputs
    clean_path = os.path.join(args.output_dir, "clean_samples.jsonl")
    reasoner_input_path = os.path.join(args.output_dir, "reasoner_input.jsonl")
    bad_path = os.path.join(args.output_dir, "bad_samples.jsonl")
    quality_path = os.path.join(args.output_dir, "quality_report.csv")
    stats_path = os.path.join(args.output_dir, "summary_stats.json")

    write_jsonl(clean_path, clean_samples)
    write_jsonl(reasoner_input_path, reasoner_inputs)
    write_jsonl(bad_path, bad_samples)
    _atomic_write_csv(quality_path, pd.DataFrame(quality_rows))
    _atomic_write_text(
        stats_path,
        json.dumps(
            {
                "total_samples": total_samples,
                "valid_samples": valid_samples,
                "bad_samples": bad_n,
                "valid_ratio": valid_ratio,
                "missing_summary_count": missing_summary_count,
                "missing_key_events_count": missing_key_events_count,
                "missing_baseline_count": missing_baseline_count,
                "missing_future_count": missing_future_count,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    )

    # Logging summary
    logging.info("output_dir: %s", os.path.abspath(args.output_dir))
    logging.info("total_samples: %s", total_samples)
    logging.info("valid_samples: %s", valid_samples)
    logging.info("bad_samples: %s", bad_n)
    logging.info("warning_total: %s", warn_total)
    logging.info("wrote: %s", os.path.abspath(clean_path))
    logging.info("wrote: %s", os.path.abspath(reasoner_input_path))
    logging.info("wrote: %s", os.path.abspath(bad_path))
    logging.info("wrote: %s", os.path.abspath(quality_path))
    logging.info("wrote: %s", os.path.abspath(stats_path))

    # Static self-check (runtime)
    _self_check()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# Usage examples:
#
# python reasoner/prepare_reasoner_inputs.py \
#   --input_path _local_runs/summary_outputs/palm_windows_summaries.jsonl \
#   --output_dir reasoner_outputs/absolute_v1 \
#   --pred_len 12 \
#   --mode absolute
#
# python reasoner/prepare_reasoner_inputs.py \
#   --input_path _local_runs/summary_outputs/palm_windows_summaries.jsonl \
#   --output_dir reasoner_outputs/residual_v1 \
#   --pred_len 12 \
#   --mode residual \
#   --baseline_path path/to/baseline_predictions.json

