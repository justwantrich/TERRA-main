#!/usr/bin/env python
"""
Run LLM residual prediction without TRM memory (baseline + text only).

Reads: reasoner_with_baseline_h{H}.jsonl
Writes:
- predictions_no_trm.jsonl
- failed_no_trm_outputs.jsonl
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


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)


def _strip_code_fence(s: str) -> str:
    s = s.strip()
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


def _word_truncate(text: str, max_words: int) -> str:
    if not text:
        return ""
    words = str(text).strip().split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]).strip()


def _round_list(xs: List[float], nd: int) -> List[float]:
    return [round(float(x), nd) for x in xs]


def _compact_event_line(ev: Dict[str, Any]) -> str:
    impact_direction = str(ev.get("impact_direction", "unknown")).strip()
    event = str(ev.get("event", "unknown")).strip()
    category = str(ev.get("category", "unknown")).strip()
    reason = str(ev.get("reason", "")).strip()
    if reason:
        return f"{impact_direction}: {event}; category={category}; reason={reason}"
    return f"{impact_direction}: {event}; category={category}"


def _estimate_tokens(prompt: str) -> int:
    return max(1, int(len(prompt) / 4))


def _compute_text_availability_from_sj_pp(sj: Dict[str, Any], pp: Dict[str, Any]) -> str:
    """Infer text_availability from summary_json or prompt_payload."""
    if not isinstance(sj, dict):
        sj = {}
    if not isinstance(pp, dict):
        pp = {}

    ws = str(sj.get("window_summary") or "").strip()
    if not ws:
        ws = str(pp.get("window_summary") or "").strip()
    ws_len = len(ws)

    key_events = sj.get("key_events") if isinstance(sj.get("key_events"), list) else None
    if key_events is None:
        key_events = pp.get("key_events") if isinstance(pp.get("key_events"), list) else []
    if not isinstance(key_events, list):
        key_events = []
    key_events = [e for e in key_events if isinstance(e, dict)]
    ke_n = len(key_events)

    ws_lower = ws.lower()
    no_news_phrases = [
        "no news",
        "no relevant",
        "no reliable",
        "unavailable",
        "no information",
        "not available",
        "no exogenous",
        "no external",
        "no-text",
        "no text",
        "no summary",
        "missing",
    ]
    looks_no_news = (ws_len == 0) or any(p in ws_lower for p in no_news_phrases)

    all_reason_empty = ke_n > 0 and all(not str(e.get("reason") or "").strip() for e in key_events)
    all_impact_unknown = ke_n > 0 and all(
        str(e.get("impact_direction") or "unknown").strip().lower() == "unknown" for e in key_events
    )

    if ws_len > 20 and ke_n > 0:
        if all_reason_empty or all_impact_unknown:
            return "weak"
        return "available"

    if looks_no_news and ke_n == 0:
        return "unavailable"

    if ws_len > 0:
        if ke_n == 0:
            return "weak"
        if all_reason_empty or all_impact_unknown:
            return "weak"

    return "weak" if (ws_len > 0 or ke_n > 0) else "unavailable"


def _text_availability_from_record(rec: Dict[str, Any]) -> str:
    ta = rec.get("text_availability")
    if isinstance(ta, str) and ta.strip():
        return ta.strip().lower()
    pp = rec.get("prompt_payload") if isinstance(rec.get("prompt_payload"), dict) else {}
    ta2 = pp.get("text_availability") if isinstance(pp, dict) else None
    if isinstance(ta2, str) and ta2.strip():
        return ta2.strip().lower()
    sj = rec.get("summary_json") if isinstance(rec.get("summary_json"), dict) else {}
    return _compute_text_availability_from_sj_pp(sj, pp if isinstance(pp, dict) else {})


def _collect_text_fields(rec: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    sj = rec.get("summary_json") if isinstance(rec.get("summary_json"), dict) else {}
    pp = rec.get("prompt_payload") if isinstance(rec.get("prompt_payload"), dict) else {}
    if not isinstance(sj, dict):
        sj = {}
    if not isinstance(pp, dict):
        pp = {}

    ws = str(sj.get("window_summary") or "").strip()
    if not ws:
        ws = str(pp.get("window_summary") or "").strip()

    ke = sj.get("key_events") if isinstance(sj.get("key_events"), list) else None
    if ke is None:
        ke = pp.get("key_events") if isinstance(pp.get("key_events"), list) else []
    if not isinstance(ke, list):
        ke = []
    ke = [e for e in ke if isinstance(e, dict)]

    pc = sj.get("price_context") if isinstance(sj.get("price_context"), dict) else {}
    if not isinstance(pc, dict) or not pc:
        pc = pp.get("price_context") if isinstance(pp.get("price_context"), dict) else {}
    if not isinstance(pc, dict):
        pc = {}

    oj = sj.get("overall_judgement") if isinstance(sj.get("overall_judgement"), dict) else {}
    if not isinstance(oj, dict) or not oj:
        oj = pp.get("overall_judgement") if isinstance(pp.get("overall_judgement"), dict) else {}
    if not isinstance(oj, dict):
        oj = {}

    return ws, ke, pc, oj


def _text_signal_incomplete_or_weak(key_events: List[Dict[str, Any]]) -> bool:
    """
    Heuristic for 'available but weak/incomplete' text signals:
    - Most impacts are unknown, OR
    - Most reasons are empty.
    """
    evs = [e for e in (key_events or []) if isinstance(e, dict)]
    if not evs:
        return False
    n = len(evs)
    unknown = 0
    empty_reason = 0
    for e in evs:
        impact = str(e.get("impact_direction") or "unknown").strip().lower()
        if impact == "unknown":
            unknown += 1
        reason = str(e.get("reason") or "").strip()
        if not reason:
            empty_reason += 1
    return (unknown / n) >= 0.6 or (empty_reason / n) >= 0.6


def build_residual_prompt(
    rec: Dict[str, Any],
    *,
    round_prices: int,
    max_summary_words: int,
    max_events: int,
    conservative_no_text: bool = True,
) -> str:
    """
    Compact residual prompt. Never reads rec['future_values'] or prompt_payload['future_values'].

    conservative_no_text controls the prior applied when exogenous text is
    weak/unavailable. Default True reproduces the original behaviour (shrink the
    residual toward zero). Set False to ablate that prior with neutral guidance
    that still grounds the residual in the available evidence without a
    shrink-to-zero instruction. The choice is recorded in the output record so
    the prompt prior is a reported, reproducible hyperparameter rather than a
    silent constant.
    """
    window_id = rec.get("window_id")
    H = int(rec.get("prediction_length"))

    prices = rec.get("historical_prices") or []
    prices_rounded = _round_list([float(x) for x in prices], round_prices)
    last_price = round(float(rec.get("last_price")), round_prices)

    stats = rec.get("price_stats") or {}
    stat_last = last_price
    stat_min = round(float(stats.get("min", min(prices_rounded) if prices_rounded else last_price)), round_prices)
    stat_max = round(float(stats.get("max", max(prices_rounded) if prices_rounded else last_price)), round_prices)
    stat_mean = round(float(stats.get("mean", last_price)), round_prices)
    stat_std = round(float(stats.get("std", 0.0)), round_prices)

    bp = rec.get("baseline_prediction")
    bp_rounded = _round_list([float(x) for x in (bp if isinstance(bp, list) else [])], round_prices)

    ta = _text_availability_from_record(rec)
    ws, key_events, pc, oj = _collect_text_fields(rec)
    window_summary = _word_truncate(ws, max_summary_words)
    key_events = key_events[:max_events]
    event_lines = [_compact_event_line(e) for e in key_events]

    window_trend = str(pc.get("window_trend") or pc.get("trend") or "unknown").strip()
    vol = str(pc.get("volatility_status") or pc.get("volatility") or "").strip()

    bias = str(oj.get("bias_for_next_period") or oj.get("bias") or "unknown").strip()
    conf = str(oj.get("confidence") or "low").strip()
    driver = str(oj.get("main_driver") or oj.get("driver") or "unknown").strip()
    risk = str(oj.get("risk_note") or "").strip()

    ta_block = ""
    if ta == "unavailable":
        if conservative_no_text:
            ta_block = (
                "\nNo reliable exogenous news summary is available. "
                "Use historical prices, price statistics, and baseline_prediction as the primary basis. "
                "Keep residual close to zero and do not invent external events.\n"
            )
        else:
            ta_block = (
                "\nNo reliable exogenous news summary is available. "
                "Base the residual on historical prices, price statistics, and baseline_prediction, "
                "and do not invent external events.\n"
            )
    elif ta == "weak":
        if conservative_no_text:
            ta_block = "\nThe exogenous text is weak or low-signal. Use text cautiously and keep residual conservative.\n"
        else:
            ta_block = "\nThe exogenous text is weak or low-signal. Weigh it against the price evidence.\n"

    weak_text_note = ""
    if ta != "unavailable" and _text_signal_incomplete_or_weak(key_events):
        if conservative_no_text:
            weak_text_note = (
                "\nThe text signal is incomplete or weak. Use it cautiously and keep residual conservative.\n"
            )
        else:
            weak_text_note = (
                "\nThe text signal is incomplete or weak. Weigh it against the price evidence.\n"
            )

    events_block = "\n".join(f"- {ln}" for ln in event_lines) if event_lines else "- (none)"

    output_schema = (
        "{\n"
        f'  "event_residual_prediction": [exactly {H} numeric values, no ellipsis],\n'
        '  "direction": "bullish|bearish|mixed|neutral",\n'
        '  "confidence": "low|medium|high",\n'
        '  "reasoning": "..."\n'
        "}"
    )

    prompt = f"""You are a quantitative commodity forecaster for RESIDUAL adjustment only.
Return ONLY one valid JSON object. Do not use markdown. Do not add extra text.

You are NOT predicting the final price.
baseline_prediction is produced by a numerical forecasting model.
Your task is to estimate the event-driven residual adjustment caused by exogenous text.
Final prices will be computed outside this model as:
final_prediction[t] = baseline_prediction[t] + event_residual_prediction[t].
Positive residual means exogenous events push price above baseline.
Negative residual means exogenous events push price below baseline.
Do not output final prices.
Do not use future_values.
Do not use ellipsis or placeholders.
The array must contain exactly {H} real numeric values.
Reasoning must be <= 50 words.

window_id: {window_id}
prediction_length: {H}
text_availability: {ta}
{ta_block}{weak_text_note}

Historical_prices (rounded, oldest->latest): {prices_rounded}
Price_stats: last={stat_last}, min={stat_min}, max={stat_max}, mean={stat_mean}, std={stat_std}
Baseline_prediction (rounded): {bp_rounded}

Summary_json.window_summary (<= {max_summary_words} words): {window_summary}

Summary_json.key_events (top {max_events}):
{events_block}

Price_context: window_trend={window_trend}; volatility_status={vol}

Overall_judgement: bias_for_next_period={bias}; confidence={conf}; main_driver={driver}; risk_note={risk}

Output JSON schema:
{output_schema}
"""
    return prompt.strip()


def _http_post_json(url: str, payload: Dict[str, Any], api_key: Optional[str], timeout_s: int = 120) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "User-Agent": "terra-run-residual/1.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = Request(url, data=body, headers=headers, method="POST")
    with urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def _norm_enum(s: str, allowed: List[str]) -> Optional[str]:
    v = str(s or "").strip().lower()
    for a in allowed:
        if v == a.lower():
            return a.lower()
    return None


def _validate_residual_obj(
    obj: Dict[str, Any],
    *,
    prediction_length: int,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    arr = obj.get("event_residual_prediction")
    if not isinstance(arr, list):
        return None, "missing_event_residual_prediction"
    if len(arr) != int(prediction_length):
        return None, f"bad_event_residual_prediction_len:{len(arr)}"

    out: List[float] = []
    for x in arr:
        try:
            fx = float(x)
        except Exception:
            return None, "event_residual_prediction_non_numeric"
        if not math.isfinite(fx):
            return None, "event_residual_prediction_non_finite"
        out.append(fx)

    direction = _norm_enum(str(obj.get("direction", "")), ["bullish", "bearish", "mixed", "neutral"])
    if not direction:
        return None, "invalid_direction"

    confidence = _norm_enum(str(obj.get("confidence", "")), ["low", "medium", "high"])
    if not confidence:
        return None, "invalid_confidence"

    reasoning = str(obj.get("reasoning", "")).strip()
    if not reasoning:
        return None, "missing_reasoning"
    if len(reasoning.split()) > 50:
        return None, "reasoning_too_long"

    normalized = {
        "event_residual_prediction": out,
        "direction": direction,
        "confidence": confidence,
        "reasoning": reasoning,
    }
    return normalized, None


def _load_existing_success_window_ids(output_path: str, *, model_filter: Optional[str] = None) -> set:
    """
    Load window_id set for resume.
    If model_filter is provided, only count successes produced by that model.
    """
    done: set = set()
    if not output_path or not os.path.exists(output_path):
        return done
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if not isinstance(obj, dict) or obj.get("success") is not True:
                continue
            if model_filter is not None:
                m = obj.get("model")
                if not (isinstance(m, str) and m.strip() == str(model_filter).strip()):
                    continue
            if isinstance(obj, dict) and obj.get("success") is True:
                wid = obj.get("window_id")
                if isinstance(wid, str) and wid:
                    done.add(wid)
    return done


def _detect_mixed_models_in_output(output_path: str) -> List[str]:
    if not output_path or not os.path.exists(output_path):
        return []
    models: set = set()
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if not (isinstance(obj, dict) and obj.get("success") is True):
                continue
            m = obj.get("model")
            if isinstance(m, str) and m.strip():
                models.add(m.strip())
            if len(models) >= 3:
                break
    return sorted(models)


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


def _validate_input_record(rec: Dict[str, Any]) -> Optional[str]:
    wid = rec.get("window_id")
    if not isinstance(wid, str) or not wid.strip():
        return "missing_window_id"
    if str(rec.get("task", "")).strip() != "predict_event_residual":
        return "invalid_task_for_residual"
    try:
        H = int(rec.get("prediction_length"))
    except Exception:
        return "invalid_prediction_length"
    if H <= 0:
        return "invalid_prediction_length"

    bp = rec.get("baseline_prediction")
    if not isinstance(bp, list) or len(bp) != H:
        return "invalid_baseline_prediction"

    prices = rec.get("historical_prices")
    if not isinstance(prices, list) or len(prices) == 0:
        return "invalid_historical_prices"
    for x in prices:
        try:
            fx = float(x)
        except Exception:
            return "invalid_historical_prices"
        if not math.isfinite(fx):
            return "invalid_historical_prices"

    try:
        lp = float(rec.get("last_price"))
    except Exception:
        return "invalid_last_price"
    if not math.isfinite(lp):
        return "invalid_last_price"

    for x in bp:
        try:
            fx = float(x)
        except Exception:
            return "invalid_baseline_prediction"
        if not math.isfinite(fx):
            return "invalid_baseline_prediction"

    return None


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    p = argparse.ArgumentParser(description="Run LLM reasoner for residual (no-TRM) predictions.")
    p.add_argument("--input_path", required=True)
    p.add_argument("--output_path", required=True)
    add_llm_arguments(p, default_provider="deepseek")
    p.add_argument("--max_retries", type=int, default=3)
    p.add_argument("--sleep_seconds", type=float, default=0.5)
    p.add_argument("--round_prices", type=int, default=2)
    p.add_argument("--max_summary_words", type=int, default=80)
    p.add_argument("--max_events", type=int, default=5)
    p.add_argument("--max_tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--conservative_no_text",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply a shrink-toward-zero prior when text is weak/unavailable (default: on, original behaviour). "
        "Use --no-conservative_no_text to ablate the prior.",
    )
    p.add_argument("--split", default="all", choices=["train", "val", "test", "all"])
    p.add_argument("--limit", type=int, default=None, help="Optional limit for smoke test (after filtering).")
    p.add_argument("--dry_run_prompt", action="store_true", help="Only build prompts; do not call API.")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    llm_cfg = resolve_llm_config(
        provider=str(args.provider),
        model=args.model,
        api_url=args.api_url,
        api_key=args.api_key,
    )
    warn_if_missing_api_key(llm_cfg, context="no-TRM inference")
    api_key = llm_cfg.api_key
    api_url = llm_cfg.api_url
    model_id = llm_cfg.model

    _ensure_parent_dir(args.output_path)
    failed_path = os.path.join(os.path.dirname(args.output_path) or ".", "failed_no_trm_outputs.jsonl")
    _ensure_parent_dir(failed_path)

    if args.resume:
        existing_models = _detect_mixed_models_in_output(args.output_path)
        if existing_models and (len(existing_models) > 1 or (existing_models and existing_models[0] != str(model_id))):
            raise SystemExit(
                f"output_path contains mixed models {existing_models}. "
                f"Please use a fresh --output_path for model={model_id} (or set --no-resume)."
            )
        done = _load_existing_success_window_ids(args.output_path, model_filter=str(model_id))
    else:
        done = set()
    logging.info(
        "resume=%s provider=%s model=%s already_success=%s",
        bool(args.resume),
        llm_cfg.provider,
        str(model_id),
        len(done),
    )

    ok_n = 0
    fail_n = 0
    seen_n = 0
    last_log_t = time.time()

    with open(args.output_path, "a", encoding="utf-8", newline="\n") as fout, open(
        failed_path, "a", encoding="utf-8", newline="\n"
    ) as fbad:
        for _, rec in _iter_jsonl(args.input_path):
            wid = rec.get("window_id")
            anchor = rec.get("anchor_date")
            split = rec.get("split")

            if str(args.split).strip().lower() != "all":
                if not (isinstance(split, str) and split.strip().lower() == str(args.split).strip().lower()):
                    continue

            if isinstance(wid, str) and wid in done:
                continue

            in_err = _validate_input_record(rec)
            if in_err:
                fbad.write(
                    json.dumps(
                        {
                            "window_id": wid,
                            "anchor_date": anchor,
                            "error": in_err,
                            "raw_response": None,
                            "parsed_response": None,
                            "retry_count": 0,
                            "success": False,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                fbad.flush()
                fail_n += 1
                continue

            H = int(rec["prediction_length"])
            baseline = [float(x) for x in rec["baseline_prediction"]]
            ta = _text_availability_from_record(rec)

            prompt = build_residual_prompt(
                rec,
                round_prices=int(args.round_prices),
                max_summary_words=int(args.max_summary_words),
                max_events=int(args.max_events),
                conservative_no_text=bool(args.conservative_no_text),
            )
            est = _estimate_tokens(prompt)

            if args.dry_run_prompt:
                # Smoke test mode: build prompt but do not call API and do not write predictions.
                logging.info("dry_run_prompt window_id=%s anchor_date=%s split=%s H=%s ta=%s tokens~%s", wid, anchor, split, H, ta, est)
                print(prompt)
                print("\n" + ("-" * 80) + "\n")
                seen_n += 1
                if args.limit is not None and seen_n >= int(args.limit):
                    break
                continue

            raw_text = ""
            parsed: Optional[Dict[str, Any]] = None
            parsed_err: Optional[str] = None
            retry_count = 0
            last_http: Dict[str, Any] = {}
            sample_success = False

            for attempt in range(int(args.max_retries) + 1):
                retry_count = attempt
                try:
                    raw_text, last_http = call_chat_completion(
                        api_url=str(api_url),
                        api_key=api_key,
                        model=str(model_id),
                        prompt=prompt,
                        max_tokens=int(args.max_tokens),
                        temperature=float(args.temperature),
                    )
                except (HTTPError, URLError, TimeoutError) as e:
                    parsed_err = f"http_error:{e}"
                    time.sleep(max(0.0, float(args.sleep_seconds)))
                    continue
                except Exception as e:
                    parsed_err = f"exception:{e}"
                    time.sleep(max(0.0, float(args.sleep_seconds)))
                    continue

                obj, jerr = _parse_first_json_obj(raw_text)
                if jerr is not None:
                    parsed_err = jerr
                    time.sleep(max(0.0, float(args.sleep_seconds)))
                    continue

                norm, verr = _validate_residual_obj(obj, prediction_length=H)
                if verr is not None:
                    parsed_err = verr
                    parsed = obj
                    time.sleep(max(0.0, float(args.sleep_seconds)))
                    continue

                parsed = norm
                out = {
                    "window_id": wid,
                    "anchor_date": anchor if isinstance(anchor, str) else None,
                    "split": split if isinstance(split, str) else None,
                    "task": "predict_event_residual",
                    "prediction_length": H,
                    "provider": str(llm_cfg.provider),
                    "model": str(model_id),
                    "baseline_model": rec.get("baseline_model"),
                    "baseline_prediction": baseline,
                    "prediction": norm["event_residual_prediction"],
                    "direction": norm["direction"],
                    "confidence": norm["confidence"],
                    "reasoning": norm["reasoning"],
                    "raw_response": raw_text,
                    "parsed_response": norm,
                    "text_availability": ta,
                    "conservative_no_text": bool(args.conservative_no_text),
                    "prompt_tokens_estimate": est,
                    "retry_count": retry_count,
                    "filled_from_reasoner": bool(rec.get("filled_from_reasoner")) if "filled_from_reasoner" in rec else None,
                    "success": True,
                }
                fout.write(json.dumps(out, ensure_ascii=False) + "\n")
                fout.flush()
                ok_n += 1
                if isinstance(wid, str) and wid:
                    done.add(wid)
                sample_success = True
                break

            if not sample_success:
                fbad.write(
                    json.dumps(
                        {
                            "window_id": wid,
                            "anchor_date": anchor if isinstance(anchor, str) else None,
                            "split": split if isinstance(split, str) else None,
                            "error": parsed_err or "unknown_failure",
                            "raw_response": raw_text,
                            "parsed_response": parsed,
                            "retry_count": retry_count,
                            "success": False,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                fbad.flush()
                fail_n += 1

            seen_n += 1
            now = time.time()
            if (now - last_log_t) >= 10.0:
                logging.info("progress split=%s processed=%s success=%s failed=%s", str(args.split), seen_n, ok_n, fail_n)
                last_log_t = now
            if args.limit is not None and seen_n >= int(args.limit):
                break

            time.sleep(max(0.0, float(args.sleep_seconds)))

    logging.info("done success=%s failed=%s", ok_n, fail_n)
    logging.info("output_path=%s", os.path.abspath(args.output_path))
    logging.info("failed_path=%s", os.path.abspath(failed_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Usage examples:
#
# python reasoner/inference/run_residual.py \
#   --input_path reasoner_outputs/residual_inputs/reasoner_input_residual_h1.jsonl \
#   --output_path reasoner_outputs/residual_h1/predictions_no_trm.jsonl \
#   --model deepseek-reasoner
