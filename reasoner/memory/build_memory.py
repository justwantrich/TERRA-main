#!/usr/bin/env python
"""
Build TRM (temporal residual memory) from no-TRM LLM residual predictions.

Inputs:
- residual_input: reasoner_outputs/merged_datasets/reasoner_with_baseline_h{H}.jsonl
- predictions_no_trm: train-split predictions from inference/run_residual.py

Outputs (under --output_dir):
- trm_memory.jsonl
- trm_build_report.csv
- trm_summary_stats.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from reasoner.core.llm_providers import (
    add_llm_arguments,
    call_chat_completion,
    resolve_llm_config,
    warn_if_missing_api_key,
)

DEFAULT_API_URL = "https://api.deepseek.com/v1/chat/completions"  # legacy default; prefer --provider


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _atomic_write_text(path: str, text: str) -> None:
    _ensure_dir(os.path.dirname(path) or ".")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    _ensure_dir(os.path.dirname(path) or ".")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _iter_jsonl(path: str) -> Iterable[Tuple[int, Dict[str, Any]]]:
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if isinstance(obj, dict):
                yield idx, obj


def _strip_code_fence(s: str) -> str:
    s = str(s or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
    if s.endswith("```"):
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _balanced_json_substring(text: str) -> Optional[str]:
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
        if ch == '"':
            in_str = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def _parse_first_json_obj(text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    s = _strip_code_fence(text)
    if not s:
        return None, "empty_response"
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj, None
        return None, "parsed_json_not_object"
    except Exception:
        pass
    sub = _balanced_json_substring(s)
    if not sub:
        return None, "no_balanced_json_object_found"
    try:
        obj = json.loads(sub)
        if isinstance(obj, dict):
            return obj, None
        return None, "parsed_json_not_object"
    except Exception as e:
        return None, f"json_parse_error:{e}"


def _http_post_json(url: str, payload: Dict[str, Any], api_key: Optional[str], timeout_s: int = 120) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "User-Agent": "terra-build-trm-memory/1.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = Request(url, data=body, headers=headers, method="POST")
    with urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def _validate_embedding_vector(emb: Any) -> Tuple[Optional[List[float]], Optional[str]]:
    if not isinstance(emb, list):
        return None, "embedding_not_list"
    if len(emb) == 0:
        return None, "embedding_empty"
    out: List[float] = []
    for x in emb:
        try:
            out.append(float(x))
        except Exception:
            return None, "embedding_non_float"
    return out, None


def _parse_embedding_from_response(raw: Dict[str, Any]) -> Tuple[Optional[List[float]], Optional[str]]:
    """Parse OpenAI-style ``data[0].embedding`` or Ollama native ``embedding``."""
    data = raw.get("data")
    if isinstance(data, list) and data:
        first = data[0] if isinstance(data[0], dict) else None
        if isinstance(first, dict) and "embedding" in first:
            return _validate_embedding_vector(first.get("embedding"))
    if "embedding" in raw:
        return _validate_embedding_vector(raw.get("embedding"))
    return None, "no_embedding_in_response"


def call_embedding(
    api_url: str,
    api_key: Optional[str],
    model: str,
    text: str,
    *,
    timeout_s: int = 120,
    max_retries: int = 2,
    sleep_seconds: float = 0.4,
) -> Tuple[Optional[List[float]], Optional[str], Dict[str, Any]]:
    """
    Call an OpenAI-compatible embeddings endpoint (``input`` + ``data[0].embedding``)
    or Ollama ``/api/embeddings`` (``prompt`` + top-level ``embedding``).
    """
    last_raw: Dict[str, Any] = {}
    last_err: Optional[str] = None
    use_ollama_native = "/api/embeddings" in api_url.replace("\\", "/") and "/v1/" not in api_url

    for attempt in range(int(max_retries) + 1):
        try:
            if use_ollama_native:
                payload: Dict[str, Any] = {"model": model, "prompt": text}
            else:
                payload = {"model": model, "input": text}
            last_raw = _http_post_json(api_url, payload, api_key=api_key, timeout_s=int(timeout_s))
            emb, verr = _parse_embedding_from_response(last_raw)
            if emb is not None and verr is None:
                return emb, None, last_raw
            last_err = verr or "parse_failed"
        except (HTTPError, URLError, TimeoutError) as e:
            last_err = f"http_error:{e}"
        except Exception as e:
            last_err = f"exception:{e}"
        if attempt < int(max_retries):
            time.sleep(max(0.0, float(sleep_seconds)))

    return None, last_err or "unknown_embedding_failure", last_raw


def _to_float_list(xs: Any, *, want_len: Optional[int] = None) -> Tuple[Optional[List[float]], Optional[str]]:
    if not isinstance(xs, list):
        return None, "not_list"
    out: List[float] = []
    for x in xs:
        try:
            fx = float(x)
        except Exception:
            return None, "non_numeric"
        if not math.isfinite(fx):
            return None, "non_finite"
        out.append(fx)
    if want_len is not None and len(out) != int(want_len):
        return None, f"bad_len:{len(out)}"
    return out, None


def _mae(xs: List[float]) -> float:
    return float(sum(abs(x) for x in xs) / max(1, len(xs)))


def _rmse(xs: List[float]) -> float:
    return float(math.sqrt(sum((x * x) for x in xs) / max(1, len(xs))))


def _mean(xs: List[float]) -> float:
    return float(sum(xs) / max(1, len(xs)))


def _std(xs: List[float]) -> float:
    if not xs:
        return 0.0
    mu = _mean(xs)
    return float(math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs)))


def _word_count(text: Any) -> int:
    return len(str(text or "").strip().split())


def _news_intensity(summary_json: Any) -> Dict[str, Any]:
    sj = summary_json if isinstance(summary_json, dict) else {}
    ws = str(sj.get("window_summary") or "").strip()
    key_events = sj.get("key_events") if isinstance(sj.get("key_events"), list) else []
    key_events = [e for e in key_events if isinstance(e, dict)]
    impacts = [str(e.get("impact_direction") or e.get("impact") or "unknown").strip().lower() for e in key_events]
    return {
        "news_count": int(len(key_events)),
        "summary_word_count": int(_word_count(ws)),
        "bullish_event_count": int(sum(1 for x in impacts if x == "bullish")),
        "bearish_event_count": int(sum(1 for x in impacts if x == "bearish")),
        "mixed_event_count": int(sum(1 for x in impacts if x == "mixed")),
        "unknown_event_count": int(sum(1 for x in impacts if x in ("", "unknown"))),
    }


def build_numeric_memory(
    *,
    src: Dict[str, Any],
    error_profile: Dict[str, Any],
    true_residual: List[float],
    pred_residual: List[float],
    residual_correction_true_minus_pred: List[float],
    retrieval_text: str,
) -> Dict[str, Any]:
    """Flat numeric features for export, gating analysis, and downstream calibration."""
    news_features = _news_intensity(src.get("summary_json"))
    hist_prices, _ = _to_float_list(src.get("historical_prices"))
    hist_prices = hist_prices or []
    try:
        last_price = float(src.get("last_price"))
    except Exception:
        last_price = float(hist_prices[-1]) if hist_prices else 0.0
    rolling_volatility = _std(hist_prices)
    vol_floor = max(abs(last_price) * 1e-4, 1e-6)
    if rolling_volatility <= vol_floor:
        diffs = [abs(hist_prices[i] - hist_prices[i - 1]) for i in range(1, len(hist_prices))]
        rolling_volatility = max(_mean(diffs) if diffs else 0.0, vol_floor)
    true_residual_norm_mean = _mean([x / rolling_volatility for x in true_residual])
    pred_residual_norm_mean = _mean([x / rolling_volatility for x in pred_residual])
    residual_correction_norm_mean = _mean([x / rolling_volatility for x in residual_correction_true_minus_pred])
    denom = last_price if abs(last_price) > 1e-12 else 1.0
    true_residual_return_mean = _mean([x / denom for x in true_residual])
    pred_residual_return_mean = _mean([x / denom for x in pred_residual])
    residual_correction_return_mean = _mean([x / denom for x in residual_correction_true_minus_pred])
    return {
        "true_residual_mean": error_profile.get("true_residual_mean"),
        "pred_residual_mean": error_profile.get("pred_residual_mean"),
        "residual_correction_mean": error_profile.get("residual_correction_mean"),
        "abs_true_residual_mean": error_profile.get("abs_true_residual_mean"),
        "abs_pred_residual_mean": error_profile.get("abs_pred_residual_mean"),
        "direction_match": bool(error_profile.get("direction_match")),
        "magnitude_relation": str(error_profile.get("magnitude_relation") or ""),
        "rolling_volatility": float(rolling_volatility),
        "last_price": float(last_price),
        "true_residual_norm_mean": float(true_residual_norm_mean),
        "pred_residual_norm_mean": float(pred_residual_norm_mean),
        "residual_correction_norm_mean": float(residual_correction_norm_mean),
        "true_residual_return_mean": float(true_residual_return_mean),
        "pred_residual_return_mean": float(pred_residual_return_mean),
        "residual_correction_return_mean": float(residual_correction_return_mean),
        "news_intensity": news_features,
        "retrieval_text_word_count": int(_word_count(retrieval_text)),
        # Filled at inference when retrieved_scores are joined from run_with_trm.py.
        "retrieved_similarity": None,
        "retrieved_rank": None,
    }


def _max_abs(xs: List[float]) -> float:
    return float(max((abs(x) for x in xs), default=0.0))


def _direction_match(pred: List[float], true: List[float]) -> bool:
    # For H=1 it's exact; for H>1 we require majority sign match ignoring near-zeros.
    def sgn(x: float, eps: float = 1e-12) -> int:
        if x > eps:
            return 1
        if x < -eps:
            return -1
        return 0

    pairs = list(zip(pred, true))
    usable = [(sgn(p), sgn(t)) for p, t in pairs if not (sgn(p) == 0 and sgn(t) == 0)]
    if not usable:
        return True
    agree = sum(1 for sp, st in usable if sp == st)
    return agree >= (len(usable) / 2)


def build_error_profile(true_residual: List[float], pred_residual: List[float]) -> Dict[str, Any]:
    """Structured error profile for rule corrections and prompts (means over horizons)."""
    true_mean = _mean(true_residual)
    pred_mean = _mean(pred_residual)
    correction_mean = _mean([true_residual[i] - pred_residual[i] for i in range(len(true_residual))])
    abs_true = abs(true_mean)
    abs_pred = abs(pred_mean)
    direction_match = _direction_match(pred_residual, true_residual)

    if not direction_match:
        magnitude_relation = "wrong_direction"
    elif abs_pred < abs_true - 1e-12:
        magnitude_relation = "underestimated_magnitude"
    elif abs_pred > abs_true + 1e-12:
        magnitude_relation = "overestimated_magnitude"
    else:
        magnitude_relation = "well_calibrated"

    return {
        "direction_match": bool(direction_match),
        "magnitude_relation": magnitude_relation,
        "true_residual_mean": float(true_mean),
        "pred_residual_mean": float(pred_mean),
        "residual_correction_mean": float(correction_mean),
        "abs_true_residual_mean": float(abs_true),
        "abs_pred_residual_mean": float(abs_pred),
    }


def build_error_summary(
    true_residual: List[float],
    pred_residual: List[float],
    error_profile: Dict[str, Any],
) -> str:
    """One-sentence English summary for analysis and prompts (not for embedding)."""
    trm = float(error_profile.get("true_residual_mean") or 0.0)
    prm = float(error_profile.get("pred_residual_mean") or 0.0)
    mag = str(error_profile.get("magnitude_relation") or "")

    if mag == "wrong_direction":
        return (
            f"The no-TRM prediction used the wrong residual direction: predicted {prm:.4f} "
            f"while the true residual was {trm:.4f}."
        )
    if mag == "underestimated_magnitude":
        if trm < 0:
            return (
                f"The no-TRM prediction correctly captured the bearish direction but severely underestimated "
                f"the negative residual magnitude: predicted {prm:.4f} while the true residual was {trm:.4f}."
            )
        if trm > 0:
            return (
                f"The no-TRM prediction correctly captured the bullish direction but severely underestimated "
                f"the positive residual magnitude: predicted {prm:.4f} while the true residual was {trm:.4f}."
            )
        return (
            f"The no-TRM prediction matched direction but underestimated residual magnitude near zero: "
            f"predicted {prm:.4f} while the true residual was {trm:.4f}."
        )
    if mag == "overestimated_magnitude":
        return (
            f"The no-TRM prediction captured the direction but overestimated residual magnitude: "
            f"predicted {prm:.4f} while the true residual was {trm:.4f}."
        )
    return (
        f"The no-TRM residual was well calibrated: predicted {prm:.4f} while the true residual was {trm:.4f}."
    )


def build_retrieval_text(
    *,
    window_id: str,
    anchor_date: str,
    text_availability: str,
    price_stats: Dict[str, Any],
    summary_json: Dict[str, Any],
    max_words: int = 220,
) -> str:
    sj = summary_json if isinstance(summary_json, dict) else {}
    ws = str(sj.get("window_summary") or "").strip()
    ke = sj.get("key_events") if isinstance(sj.get("key_events"), list) else []
    pc = sj.get("price_context") if isinstance(sj.get("price_context"), dict) else {}
    oj = sj.get("overall_judgement") if isinstance(sj.get("overall_judgement"), dict) else {}

    # Compact events (top 5)
    ev_lines: List[str] = []
    for e in ke[:5]:
        if not isinstance(e, dict):
            continue
        event = str(e.get("event") or e.get("title") or "unknown").strip()
        impact = str(e.get("impact_direction") or e.get("impact") or "unknown").strip()
        reason = str(e.get("reason") or e.get("description") or "").strip()
        if reason:
            ev_lines.append(f"{impact}: {event} ({reason})")
        else:
            ev_lines.append(f"{impact}: {event}")

    ps = price_stats if isinstance(price_stats, dict) else {}
    ps_line = f"price_stats: last={ps.get('end', ps.get('last', ''))} min={ps.get('min','')} max={ps.get('max','')} mean={ps.get('mean','')} std={ps.get('std','')}"
    pc_line = f"price_context: window_trend={pc.get('window_trend', pc.get('trend','unknown'))} volatility={pc.get('volatility_status', pc.get('volatility',''))}"
    oj_line = (
        f"overall_judgement: bias={oj.get('bias_for_next_period', oj.get('bias',''))} "
        f"confidence={oj.get('confidence','')} main_driver={oj.get('main_driver', oj.get('driver',''))}"
    )

    text = (
        f"window_id={window_id} anchor_date={anchor_date}\n"
        f"text_availability={text_availability}\n"
        f"{ps_line}\n"
        f"{pc_line}\n"
        f"{oj_line}\n"
        f"window_summary={ws}\n"
        f"key_events={'; '.join(ev_lines) if ev_lines else '(none)'}"
    ).strip()

    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]).strip()


def _rule_correction_from_profile(error_profile: Dict[str, Any]) -> Tuple[str, str]:
    """Rule-based correction text derived from error_profile (not pred-minus-true sign heuristics)."""
    mag = str(error_profile.get("magnitude_relation") or "")
    tr_mean = float(error_profile.get("true_residual_mean") or 0.0)
    pr_mean = float(error_profile.get("pred_residual_mean") or 0.0)
    rc_mean = float(error_profile.get("residual_correction_mean") or 0.0)
    hint = (
        f"magnitude_relation={mag} true_residual_mean={tr_mean:.6f} pred_residual_mean={pr_mean:.6f} "
        f"residual_correction_mean={rc_mean:.6f} direction_match={error_profile.get('direction_match')}"
    )

    if mag == "wrong_direction":
        return (
            "The no-TRM residual prediction used the wrong direction. In similar cases, avoid trusting weak "
            "textual bias and shrink the residual toward zero unless evidence is strong.",
            hint,
        )
    if mag == "underestimated_magnitude":
        if tr_mean > 0:
            return (
                "The no-TRM prediction captured the direction but underestimated the positive residual magnitude. "
                "In similar cases, strengthen the upward residual correction.",
                hint,
            )
        if tr_mean < 0:
            return (
                "The no-TRM prediction captured the direction but underestimated the negative residual magnitude. "
                "In similar cases, strengthen the downward residual correction.",
                hint,
            )
        return (
            "The no-TRM prediction captured the direction but underestimated residual magnitude near zero. "
            "In similar cases, strengthen the residual correction modestly when signals align.",
            hint,
        )
    if mag == "overestimated_magnitude":
        return (
            "The no-TRM prediction captured the direction but overestimated the residual magnitude. "
            "In similar cases, damp the residual toward zero.",
            hint,
        )
    return (
        "The no-TRM residual was well calibrated. In similar cases, keep the residual correction conservative.",
        hint,
    )


def _build_llm_correction_prompt(
    *,
    window_id: str,
    anchor_date: str,
    text_availability: str,
    summary_json: Dict[str, Any],
    price_stats: Dict[str, Any],
    baseline_prediction: List[float],
    future_values: List[float],
    true_residual: List[float],
    pred_residual: List[float],
    residual_error: List[float],
    residual_correction_true_minus_pred: List[float],
    error_stats: Dict[str, Any],
    error_profile: Dict[str, Any],
    error_summary: str,
    original_reasoning: str,
) -> str:
    # DeepSeek may see future_values/true_residual/pred_residual/residual_error (training-only).
    sj = summary_json if isinstance(summary_json, dict) else {}
    ws = str(sj.get("window_summary") or "").strip()
    ke = sj.get("key_events") if isinstance(sj.get("key_events"), list) else []
    pc = sj.get("price_context") if isinstance(sj.get("price_context"), dict) else {}
    oj = sj.get("overall_judgement") if isinstance(sj.get("overall_judgement"), dict) else {}

    schema = (
        "{\n"
        '  "bias_type": "wrong_direction|underestimated_magnitude|overestimated_magnitude|well_calibrated'
        "|overestimated_event_effect|underestimated_event_effect|balanced_event_effect\",\n"
        '  "correction": "short correction rule for future similar cases",\n'
        '  "numeric_hint": "optional compact numeric context"\n'
        "}"
    )

    prompt = f"""You are building training-time correction memory for a residual forecaster.
Return ONLY one valid JSON object. Do not use markdown. Do not add extra text.

You MUST NOT predict prices.
You MUST NOT output any new residual prediction.
Your job: explain briefly why the no-TRM residual judgment was wrong (or biased) and write a reusable correction rule.
The correction should describe how to adjust the predicted residual toward the true residual.
Do not confuse residual_error = pred_residual - true_residual with residual_correction = true_residual - pred_residual
(residual_correction is what should be added to pred_residual to recover true_residual).
Keep the correction <= 80 words.

Structured diagnosis (authoritative):
error_profile: {json.dumps(error_profile, ensure_ascii=False)}
error_summary: {error_summary}
residual_correction_true_minus_pred (per horizon): {residual_correction_true_minus_pred}

Context:
window_id: {window_id}
anchor_date: {anchor_date}
text_availability: {text_availability}
price_stats: {json.dumps(price_stats, ensure_ascii=False)}
summary_json.window_summary: {ws}
summary_json.key_events: {json.dumps(ke[:5], ensure_ascii=False)}
summary_json.price_context: {json.dumps(pc, ensure_ascii=False)}
summary_json.overall_judgement: {json.dumps(oj, ensure_ascii=False)}

Training signals (allowed here):
baseline_prediction: {baseline_prediction}
future_values: {future_values}
true_residual (= future_values - baseline_prediction): {true_residual}
pred_residual (no-TRM DeepSeek prediction): {pred_residual}
residual_error (= pred_residual - true_residual): {residual_error}
error_stats: {json.dumps(error_stats, ensure_ascii=False)}
original_reasoning: {original_reasoning}

Output JSON schema:
{schema}
"""
    return prompt.strip()


def _normalize_bias_type(bias_type: str) -> str:
    """Map legacy bias_type labels to magnitude-based vocabulary when needed."""
    legacy_map = {
        "overestimated_event_effect": "overestimated_magnitude",
        "underestimated_event_effect": "underestimated_magnitude",
        "balanced_event_effect": "well_calibrated",
    }
    return legacy_map.get(bias_type, bias_type)


def _validate_correction_obj(obj: Dict[str, Any]) -> Tuple[Optional[Dict[str, str]], Optional[str]]:
    if not isinstance(obj, dict):
        return None, "not_object"
    bias_type = str(obj.get("bias_type") or "").strip()
    allowed = {
        "wrong_direction",
        "underestimated_magnitude",
        "overestimated_magnitude",
        "well_calibrated",
        "overestimated_event_effect",
        "underestimated_event_effect",
        "balanced_event_effect",
    }
    if bias_type not in allowed:
        return None, "invalid_bias_type"
    corr = str(obj.get("correction") or "").strip()
    if not corr:
        return None, "missing_correction"
    if len(corr.split()) > 80:
        return None, "correction_too_long"
    hint = str(obj.get("numeric_hint") or "").strip()
    if not hint:
        hint = ""
    return {"bias_type": _normalize_bias_type(bias_type), "correction": corr, "numeric_hint": hint}, None


def build_memory(
    *,
    residual_input_path: str,
    predictions_no_trm_path: str,
    output_dir: str,
    correction_mode: str,
    include_unavailable: bool,
    api_key: Optional[str],
    api_url: str,
    model: str,
    max_tokens: int,
    temperature: float,
    max_retries: int,
    sleep_seconds: float,
    limit: Optional[int],
    embedding_mode: str = "none",
    embedding_api_url: str = "http://127.0.0.1:11434/v1/embeddings",
    embedding_api_key: Optional[str] = None,
    embedding_model: str = "qwen3-embedding:4b",
    embedding_max_retries: int = 2,
    embedding_sleep_seconds: float = 0.4,
    embedding_timeout_s: int = 120,
) -> Dict[str, Any]:
    _ensure_dir(output_dir)
    emb_mode = str(embedding_mode or "none").strip().lower()
    do_embed = emb_mode not in ("none", "")

    # residual_input: map window_id -> record (train only)
    residual_by_wid: Dict[str, Dict[str, Any]] = {}
    for _, rec in _iter_jsonl(residual_input_path):
        if rec.get("split") != "train":
            continue
        wid = rec.get("window_id")
        if isinstance(wid, str) and wid.strip():
            residual_by_wid[wid.strip()] = rec

    # predictions: iterate and align by window_id
    memory_rows: List[Dict[str, Any]] = []
    report_rows: List[Dict[str, Any]] = []
    failed_corr_rows: List[Dict[str, Any]] = []
    failed_emb_rows: List[Dict[str, Any]] = []

    counters: Dict[str, Any] = {
        "pred_total": 0,
        "pred_unique_window": 0,
        "pred_deduped_rows": 0,
        "pred_used": 0,
        "pred_skipped_split": 0,
        "pred_skipped_not_success": 0,
        "pred_skipped_bad_task": 0,
        "pred_skipped_missing_residual_input": 0,
        "pred_skipped_bad_arrays": 0,
        "pred_skipped_text_unavailable": 0,
        "correction_failed": 0,
        "correction_ok": 0,
        "embedding_ok": 0,
        "embedding_failed": 0,
    }

    # One memory row per window_id; last prediction row wins (handles resume/append duplicates).
    pred_by_wid: Dict[str, Dict[str, Any]] = {}
    n_eligible = 0
    for _, pred in _iter_jsonl(predictions_no_trm_path):
        counters["pred_total"] += 1
        if pred.get("split") != "train":
            counters["pred_skipped_split"] += 1
            continue
        if pred.get("success") is not True:
            counters["pred_skipped_not_success"] += 1
            continue
        if str(pred.get("task") or "").strip() != "predict_event_residual":
            counters["pred_skipped_bad_task"] += 1
            continue
        wid = pred.get("window_id")
        if not isinstance(wid, str) or not wid.strip():
            counters["pred_skipped_missing_residual_input"] += 1
            continue
        wid = wid.strip()
        if residual_by_wid.get(wid) is None:
            counters["pred_skipped_missing_residual_input"] += 1
            continue
        n_eligible += 1
        pred_by_wid[wid] = pred

    counters["pred_unique_window"] = len(pred_by_wid)
    counters["pred_deduped_rows"] = int(n_eligible) - int(counters["pred_unique_window"])

    t0 = time.time()
    mem_id = 0

    for wid, pred in pred_by_wid.items():
        if limit is not None and counters["pred_used"] >= int(limit):
            break

        src = residual_by_wid.get(wid)
        if src is None:
            counters["pred_skipped_missing_residual_input"] += 1
            continue

        ta0 = str(src.get("text_availability") or pred.get("text_availability") or "").strip().lower()
        if not ta0:
            ta0 = "unknown"
        if (ta0 == "unavailable") and (not include_unavailable):
            counters["pred_skipped_text_unavailable"] += 1
            continue

        # arrays and lengths
        try:
            H = int(src.get("prediction_length"))
        except Exception:
            counters["pred_skipped_bad_arrays"] += 1
            continue

        fv, fve = _to_float_list(src.get("future_values"), want_len=H)
        bp, bpe = _to_float_list(src.get("baseline_prediction"), want_len=H)
        pr, pre = _to_float_list(pred.get("prediction"), want_len=H)  # pred_residual
        if fve or bpe or pre or fv is None or bp is None or pr is None:
            counters["pred_skipped_bad_arrays"] += 1
            continue

        true_residual = [fv[i] - bp[i] for i in range(H)]
        pred_residual = pr
        residual_error = [pred_residual[i] - true_residual[i] for i in range(H)]
        residual_correction_true_minus_pred = [true_residual[i] - pred_residual[i] for i in range(H)]
        residual_error_pred_minus_true = list(residual_error)
        final_prediction_no_trm = [bp[i] + pred_residual[i] for i in range(H)]

        mean_error = _mean(residual_error)
        error_profile = build_error_profile(true_residual, pred_residual)
        error_summary = build_error_summary(true_residual, pred_residual, error_profile)
        bias_type = str(error_profile.get("magnitude_relation") or "well_calibrated")

        error_stats = {
            "mae": _mae(residual_error),
            "rmse": _rmse(residual_error),
            "mean_error": mean_error,
            "max_abs_error": _max_abs(residual_error),
            "true_residual_mean": float(error_profile["true_residual_mean"]),
            "pred_residual_mean": float(error_profile["pred_residual_mean"]),
            "residual_correction_mean": float(error_profile["residual_correction_mean"]),
            "bias": bias_type,
            "magnitude_relation": str(error_profile.get("magnitude_relation") or ""),
            "direction_match": bool(error_profile.get("direction_match")),
        }

        correction = ""
        numeric_hint = ""
        corr_source = "rule_correction_v1" if correction_mode == "rule" else "llm_correction_v1"

        if correction_mode == "rule":
            correction, numeric_hint = _rule_correction_from_profile(error_profile)
            counters["correction_ok"] += 1
        else:
            prompt = _build_llm_correction_prompt(
                window_id=wid,
                anchor_date=str(src.get("anchor_date") or ""),
                text_availability=str(src.get("text_availability") or pred.get("text_availability") or ""),
                summary_json=src.get("summary_json") if isinstance(src.get("summary_json"), dict) else {},
                price_stats=src.get("price_stats") if isinstance(src.get("price_stats"), dict) else {},
                baseline_prediction=bp,
                future_values=fv,
                true_residual=true_residual,
                pred_residual=pred_residual,
                residual_error=residual_error,
                residual_correction_true_minus_pred=residual_correction_true_minus_pred,
                error_stats=error_stats,
                error_profile=error_profile,
                error_summary=error_summary,
                original_reasoning=str(pred.get("reasoning") or ""),
            )

            raw_text = ""
            parsed_obj: Optional[Dict[str, Any]] = None
            parsed_err: Optional[str] = None
            retry_count = 0
            last_http: Dict[str, Any] = {}

            for attempt in range(int(max_retries) + 1):
                retry_count = attempt
                try:
                    raw_text, last_http = call_chat_completion(
                        api_url=str(api_url),
                        api_key=api_key,
                        model=str(model),
                        prompt=prompt,
                        max_tokens=int(max_tokens),
                        temperature=float(temperature),
                        user_agent="terra-build-trm-memory/1.0",
                    )
                except (HTTPError, URLError, TimeoutError) as e:
                    parsed_err = f"http_error:{e}"
                    time.sleep(max(0.0, float(sleep_seconds)))
                    continue
                except Exception as e:
                    parsed_err = f"exception:{e}"
                    time.sleep(max(0.0, float(sleep_seconds)))
                    continue

                obj, jerr = _parse_first_json_obj(raw_text)
                if jerr is not None:
                    parsed_err = jerr
                    time.sleep(max(0.0, float(sleep_seconds)))
                    continue
                parsed_obj = obj
                norm, verr = _validate_correction_obj(obj or {})
                if verr is not None or norm is None:
                    parsed_err = verr or "invalid_correction_obj"
                    time.sleep(max(0.0, float(sleep_seconds)))
                    continue

                correction = norm["correction"]
                numeric_hint = norm.get("numeric_hint") or ""
                # Prefer model bias_type (already normalized); else keep profile magnitude_relation
                bias_type = str(norm.get("bias_type") or bias_type)
                counters["correction_ok"] += 1
                parsed_err = None
                break

            if not correction:
                counters["correction_failed"] += 1
                failed_corr_rows.append(
                    {
                        "window_id": wid,
                        "anchor_date": src.get("anchor_date"),
                        "error": parsed_err or "unknown_failure",
                        "raw_response": raw_text,
                        "parsed_response": parsed_obj,
                        "retry_count": retry_count,
                        "success": False,
                    }
                )

        retrieval_text = build_retrieval_text(
            window_id=wid,
            anchor_date=str(src.get("anchor_date") or ""),
            text_availability=str(src.get("text_availability") or pred.get("text_availability") or ""),
            price_stats=src.get("price_stats") if isinstance(src.get("price_stats"), dict) else {},
            summary_json=src.get("summary_json") if isinstance(src.get("summary_json"), dict) else {},
            max_words=220,
        )

        embedding_vec: Optional[List[float]] = None
        embedding_success = False
        if do_embed:
            emb_out, emb_err, emb_raw = call_embedding(
                str(embedding_api_url),
                embedding_api_key,
                str(embedding_model),
                retrieval_text,
                timeout_s=int(embedding_timeout_s),
                max_retries=int(embedding_max_retries),
                sleep_seconds=float(embedding_sleep_seconds),
            )
            if emb_out is not None:
                embedding_vec = emb_out
                embedding_success = True
                counters["embedding_ok"] += 1
            else:
                counters["embedding_failed"] += 1
                failed_emb_rows.append(
                    {
                        "memory_id": int(mem_id),
                        "window_id": wid,
                        "anchor_date": str(src.get("anchor_date") or pred.get("anchor_date") or ""),
                        "error": emb_err or "embedding_failed",
                        "embedding_model": str(embedding_model),
                        "embedding_api_url": str(embedding_api_url),
                        "raw_keys": list(emb_raw.keys()) if isinstance(emb_raw, dict) else [],
                        "success": False,
                    }
                )

        numeric_memory = build_numeric_memory(
            src=src,
            error_profile=error_profile,
            true_residual=true_residual,
            pred_residual=pred_residual,
            residual_correction_true_minus_pred=residual_correction_true_minus_pred,
            retrieval_text=retrieval_text,
        )

        row = {
            "memory_id": int(mem_id),
            "window_id": wid,
            "anchor_date": str(src.get("anchor_date") or pred.get("anchor_date") or ""),
            "split": "train",
            "retrieval_text": retrieval_text,
            "embedding_model": str(embedding_model) if do_embed else "",
            "embedding": embedding_vec,
            "summary_json": src.get("summary_json") if isinstance(src.get("summary_json"), dict) else {},
            "text_availability": ta0,
            "baseline_prediction": bp,
            "future_values": fv,
            "true_residual": true_residual,
            "pred_residual": pred_residual,
            "residual_error": residual_error,
            "residual_error_pred_minus_true": residual_error_pred_minus_true,
            "residual_correction_true_minus_pred": residual_correction_true_minus_pred,
            "final_prediction_no_trm": final_prediction_no_trm,
            "error_stats": error_stats,
            "error_profile": error_profile,
            "numeric_memory": numeric_memory,
            "true_residual_mean": numeric_memory["true_residual_mean"],
            "pred_residual_mean": numeric_memory["pred_residual_mean"],
            "residual_correction_mean": numeric_memory["residual_correction_mean"],
            "direction_match": numeric_memory["direction_match"],
            "magnitude_relation": numeric_memory["magnitude_relation"],
            "news_intensity": numeric_memory["news_intensity"],
            "rolling_volatility": numeric_memory["rolling_volatility"],
            "true_residual_norm_mean": numeric_memory["true_residual_norm_mean"],
            "pred_residual_norm_mean": numeric_memory["pred_residual_norm_mean"],
            "residual_correction_norm_mean": numeric_memory["residual_correction_norm_mean"],
            "true_residual_return_mean": numeric_memory["true_residual_return_mean"],
            "pred_residual_return_mean": numeric_memory["pred_residual_return_mean"],
            "residual_correction_return_mean": numeric_memory["residual_correction_return_mean"],
            "error_summary": error_summary,
            "direction": str(pred.get("direction") or "").strip().lower() or "unknown",
            "confidence": str(pred.get("confidence") or "").strip().lower() or "unknown",
            "original_reasoning": str(pred.get("reasoning") or ""),
            "correction": str(correction or ""),
            "numeric_hint": str(numeric_hint or ""),
            "correction_mode": str(correction_mode),
            "correction_source": str(corr_source),
        }

        memory_rows.append(row)
        has_embedding = bool(embedding_vec is not None and len(embedding_vec) > 0)
        report_rows.append(
            {
                "memory_id": mem_id,
                "window_id": wid,
                "anchor_date": row["anchor_date"],
                "bias_type": bias_type,
                "mae": error_stats["mae"],
                "rmse": error_stats["rmse"],
                "mean_error": error_stats["mean_error"],
                "max_abs_error": error_stats["max_abs_error"],
                "direction_match": error_stats["direction_match"],
                "magnitude_relation": str(error_profile.get("magnitude_relation") or ""),
                "true_residual_mean": error_profile.get("true_residual_mean"),
                "pred_residual_mean": error_profile.get("pred_residual_mean"),
                "residual_correction_mean": error_profile.get("residual_correction_mean"),
                "rolling_volatility": numeric_memory["rolling_volatility"],
                "true_residual_norm_mean": numeric_memory["true_residual_norm_mean"],
                "pred_residual_norm_mean": numeric_memory["pred_residual_norm_mean"],
                "residual_correction_norm_mean": numeric_memory["residual_correction_norm_mean"],
                "true_residual_return_mean": numeric_memory["true_residual_return_mean"],
                "pred_residual_return_mean": numeric_memory["pred_residual_return_mean"],
                "residual_correction_return_mean": numeric_memory["residual_correction_return_mean"],
                "news_count": numeric_memory["news_intensity"]["news_count"],
                "error_summary": error_summary,
                "text_availability": row["text_availability"],
                "correction_mode": correction_mode,
                "embedding_success": bool(embedding_success) if do_embed else True,
                "has_embedding": has_embedding if do_embed else False,
                "has_correction": bool(row["correction"]),
            }
        )

        mem_id += 1
        counters["pred_used"] += 1

        if mem_id % 200 == 0:
            logging.info("progress used=%s corrections_ok=%s corrections_failed=%s", mem_id, counters["correction_ok"], counters["correction_failed"])

    elapsed = time.time() - t0
    summary_stats: Dict[str, Any] = {
        "elapsed_s": elapsed,
        "residual_input_path": os.path.abspath(residual_input_path),
        "predictions_no_trm_path": os.path.abspath(predictions_no_trm_path),
        "output_dir": os.path.abspath(output_dir),
        "correction_mode": correction_mode,
        "embedding_mode": emb_mode,
        "embedding_model": str(embedding_model) if do_embed else None,
        "embedding_ok": int(counters.get("embedding_ok", 0)),
        "embedding_failed": int(counters.get("embedding_failed", 0)),
        "counters": counters,
        "memory_rows": len(memory_rows),
    }

    out_memory = os.path.join(output_dir, "trm_memory.jsonl")
    out_report = os.path.join(output_dir, "trm_build_report.csv")
    out_stats = os.path.join(output_dir, "trm_summary_stats.json")
    out_failed = os.path.join(output_dir, "failed_trm_corrections.jsonl")
    out_failed_emb = os.path.join(output_dir, "failed_trm_embeddings.jsonl")

    _atomic_write_jsonl(out_memory, memory_rows)
    pd.DataFrame(report_rows).to_csv(out_report, index=False)
    _atomic_write_text(out_stats, json.dumps(summary_stats, ensure_ascii=False, indent=2) + "\n")
    _atomic_write_jsonl(out_failed, failed_corr_rows)
    if do_embed:
        _atomic_write_jsonl(out_failed_emb, failed_emb_rows)

    return summary_stats


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    p = argparse.ArgumentParser(description="Build TRM memory from no-TRM residual predictions.")
    p.add_argument("--residual_input_path", required=True)
    p.add_argument("--predictions_no_trm_path", required=True)
    p.add_argument("--output_dir", default="TRM_output")
    p.add_argument(
        "--correction_mode",
        default="llm",
        choices=["llm", "rule"],
        help="llm: LLM correction via --provider; rule: rule-based correction.",
    )
    p.add_argument(
        "--include_unavailable",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="If true, include text_availability=unavailable samples in memory (default: false).",
    )
    add_llm_arguments(p, default_provider="deepseek")
    p.add_argument("--max_tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max_retries", type=int, default=2)
    p.add_argument("--sleep_seconds", type=float, default=0.4)
    p.add_argument("--limit", type=int, default=None, help="Optional limit for smoke test.")
    p.add_argument(
        "--embedding_mode",
        default="none",
        choices=["none", "http"],
        help="none: skip embeddings. http: POST to embedding_api_url (retrieval_text only).",
    )
    p.add_argument(
        "--embedding_api_url",
        default="http://127.0.0.1:11434/v1/embeddings",
        help="OpenAI-compatible /v1/embeddings or Ollama /api/embeddings URL.",
    )
    p.add_argument("--embedding_api_key", default=None, help="Optional Bearer token for embedding endpoint.")
    p.add_argument("--embedding_model", default="qwen3-embedding:4b")
    p.add_argument("--embedding_max_retries", type=int, default=2)
    p.add_argument("--embedding_sleep_seconds", type=float, default=0.4)
    p.add_argument("--embedding_timeout_s", type=int, default=120)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    llm_cfg = resolve_llm_config(
        provider=str(args.provider),
        model=args.model,
        api_url=args.api_url,
        api_key=args.api_key,
    )
    if args.correction_mode == "llm":
        warn_if_missing_api_key(llm_cfg, context="TRM memory LLM correction")

    emb_key = args.embedding_api_key or os.environ.get("EMBEDDING_API_KEY")

    build_memory(
        residual_input_path=str(args.residual_input_path),
        predictions_no_trm_path=str(args.predictions_no_trm_path),
        output_dir=str(args.output_dir),
        correction_mode=str(args.correction_mode),
        include_unavailable=bool(args.include_unavailable),
        api_key=llm_cfg.api_key,
        api_url=str(llm_cfg.api_url),
        model=str(llm_cfg.model),
        max_tokens=int(args.max_tokens),
        temperature=float(args.temperature),
        max_retries=int(args.max_retries),
        sleep_seconds=float(args.sleep_seconds),
        limit=int(args.limit) if args.limit is not None else None,
        embedding_mode=str(args.embedding_mode),
        embedding_api_url=str(args.embedding_api_url),
        embedding_api_key=emb_key,
        embedding_model=str(args.embedding_model),
        embedding_max_retries=int(args.embedding_max_retries),
        embedding_sleep_seconds=float(args.embedding_sleep_seconds),
        embedding_timeout_s=int(args.embedding_timeout_s),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

