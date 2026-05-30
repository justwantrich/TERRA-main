#!/usr/bin/env python
"""
Run LLM residual prediction with TRM (temporal residual memory) retrieval.

Reads:
- residual input: reasoner_with_baseline_h{H}.jsonl (val/test)
- TRM memory: TRM_output/memory/H={h}/trm_memory.jsonl

Writes (under --output_dir):
- predictions_trm.jsonl
- failed_trm_outputs.jsonl
- run_summary.json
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
from datetime import date, timedelta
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


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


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


def _round_list(xs: List[float], nd: int) -> List[float]:
    return [round(float(x), nd) for x in xs]


def _word_truncate(text: str, max_words: int) -> str:
    if not text:
        return ""
    words = str(text).strip().split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]).strip()


def _estimate_tokens(prompt: str) -> int:
    return max(1, int(len(prompt) / 4))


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


def _ensure_parent_dir(path: str) -> None:
    _ensure_dir(os.path.dirname(path) or ".")


def _atomic_write_text(path: str, text: str) -> None:
    _ensure_parent_dir(path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _http_post_json(url: str, payload: Dict[str, Any], api_key: Optional[str], timeout_s: int = 60) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "User-Agent": "terra-run-with-trm/1.0"}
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
    if len(reasoning.split()) > 60:
        return None, "reasoning_too_long"

    normalized = {
        "event_residual_prediction": out,
        "direction": direction,
        "confidence": confidence,
        "reasoning": reasoning,
    }
    return normalized, None


def _load_existing_success_window_ids(output_path: str, *, model_filter: Optional[str] = None) -> set:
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
            if not (isinstance(obj, dict) and obj.get("success") is True):
                continue
            if model_filter is not None:
                m = obj.get("model")
                if not (isinstance(m, str) and m.strip() == str(model_filter).strip()):
                    continue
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


def build_query_text_from_residual(rec: Dict[str, Any], *, max_words: int = 220) -> str:
    """Build retrieval query text from inference-time-visible fields only (no labels, no corrections)."""
    sj = rec.get("summary_json") if isinstance(rec.get("summary_json"), dict) else {}
    ps = rec.get("price_stats") if isinstance(rec.get("price_stats"), dict) else {}
    ta = str(rec.get("text_availability") or "").strip().lower() or "unknown"

    ws = str(sj.get("window_summary") or "").strip()
    ke = sj.get("key_events") if isinstance(sj.get("key_events"), list) else []
    pc = sj.get("price_context") if isinstance(sj.get("price_context"), dict) else {}
    oj = sj.get("overall_judgement") if isinstance(sj.get("overall_judgement"), dict) else {}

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

    hp = rec.get("historical_prices") if isinstance(rec.get("historical_prices"), list) else []
    hp_tail: List[Any] = []
    for x in hp[-48:]:
        try:
            hp_tail.append(round(float(x), 6))
        except Exception:
            continue

    text = (
        f"text_availability={ta}\n"
        f"price_stats: last={ps.get('end', ps.get('last',''))} min={ps.get('min','')} max={ps.get('max','')} mean={ps.get('mean','')} std={ps.get('std','')}\n"
        f"price_context: {json.dumps(pc, ensure_ascii=False)}\n"
        f"overall_judgement: {json.dumps(oj, ensure_ascii=False)}\n"
        f"window_summary: {ws}\n"
        f"key_events: {'; '.join(ev_lines) if ev_lines else '(none)'}\n"
        f"historical_prices_tail: {json.dumps(hp_tail, ensure_ascii=False)}"
    ).strip()

    return _word_truncate(text, max_words)


def _to_float_vector(x: Any) -> Optional[List[float]]:
    """Validate memory embedding: non-empty list of finite floats."""
    if not isinstance(x, list) or len(x) == 0:
        return None
    out: List[float] = []
    for v in x:
        try:
            fv = float(v)
        except Exception:
            return None
        if not math.isfinite(fv):
            return None
        out.append(fv)
    return out


def call_embedding(
    *,
    api_url: str,
    api_key: Optional[str],
    model: str,
    text: str,
    timeout_s: int = 120,
) -> Tuple[List[float], Dict[str, Any]]:
    """Call OpenAI-compatible embeddings API; returns vector or raises with a clear error."""
    payload: Dict[str, Any] = {"model": model, "input": text}
    raw = _http_post_json(api_url, payload, api_key=api_key, timeout_s=int(timeout_s))
    data = raw.get("data")
    if not isinstance(data, list) or not data:
        raise ValueError("embedding response missing data[]")
    first = data[0] if isinstance(data[0], dict) else None
    if not isinstance(first, dict):
        raise ValueError("embedding response data[0] is not an object")
    emb = first.get("embedding")
    vec = _to_float_vector(emb)
    if vec is None:
        raise ValueError("embedding invalid: must be non-empty list of floats")
    return vec, raw


def cosine_similarity_vec(a: List[float], b: List[float]) -> float:
    """Cosine similarity in [-1,1]; returns 0.0 if either vector has zero L2 norm."""
    if len(a) != len(b):
        return float("nan")
    dot = 0.0
    na = 0.0
    nb = 0.0
    for i in range(len(a)):
        ai = a[i]
        bi = b[i]
        dot += ai * bi
        na += ai * ai
        nb += bi * bi
    na = math.sqrt(na)
    nb = math.sqrt(nb)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(dot / (na * nb))


def retrieve_topk_by_embedding(
    *,
    query_embedding: List[float],
    memory_rows: List[Dict[str, Any]],
    top_k: int,
) -> List[Tuple[int, float]]:
    """Return (index into memory_rows, cosine similarity) sorted by score descending."""
    q = query_embedding
    qd = len(q)
    scored: List[Tuple[int, float]] = []
    for i, m in enumerate(memory_rows):
        vec = m.get("embedding")
        if not isinstance(vec, list) or len(vec) != qd:
            continue
        s = cosine_similarity_vec(q, vec)
        if math.isnan(s):
            continue
        scored.append((i, s))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[: int(top_k)]


def is_temporally_valid(memory_row: Dict[str, Any], current_rec: Dict[str, Any], horizon: int) -> bool:
    """
    Allow memory only if memory_anchor + horizon_days <= current_anchor (ISO dates).
    On parse failure: allow if current split is val/test and memory split is train; else reject.
    """
    ma = memory_row.get("anchor_date")
    ca = current_rec.get("anchor_date")
    try:
        m_str = str(ma).strip()[:10]
        c_str = str(ca).strip()[:10]
        m_d = date.fromisoformat(m_str)
        c_d = date.fromisoformat(c_str)
        return m_d + timedelta(days=int(horizon)) <= c_d
    except Exception:
        mem_split = str(memory_row.get("split") or "").strip().lower()
        rec_split = str(current_rec.get("split") or "").strip().lower()
        if rec_split in ("val", "test") and mem_split == "train":
            return True
        return False


def _memory_numeric_snapshot(m: Dict[str, Any]) -> Dict[str, float]:
    """
    Aggregate numeric calibration from a train memory row (past window only).
    Uses numeric_memory when present; falls back to top-level memory fields.
    """
    nm = m.get("numeric_memory") if isinstance(m.get("numeric_memory"), dict) else {}
    ep = m.get("error_profile") if isinstance(m.get("error_profile"), dict) else {}

    def _f(key: str, *alt_keys: str) -> float:
        for k in (key,) + alt_keys:
            for src in (nm, m, ep):
                if not isinstance(src, dict):
                    continue
                if k not in src:
                    continue
                try:
                    v = float(src[k])
                    if math.isfinite(v):
                        return v
                except (TypeError, ValueError):
                    continue
        return float("nan")

    return {
        "hist_actual_residual_mean": _f("true_residual_mean"),
        "hist_pred_residual_mean": _f("pred_residual_mean"),
        "hist_correction_mean": _f("residual_correction_mean"),
        "hist_norm_correction_mean": _f("residual_correction_norm_mean"),
        "hist_return_correction_mean": _f("residual_correction_return_mean"),
        "hist_rolling_volatility": _f("rolling_volatility"),
    }


def _format_memory_numeric_lines(m: Dict[str, Any]) -> List[str]:
    """Prompt-safe numeric hints from a retrieved train memory (no banned leakage tokens)."""
    snap = m.get("memory_numeric") if isinstance(m.get("memory_numeric"), dict) else _memory_numeric_snapshot(m)
    lines: List[str] = []
    for key, val in snap.items():
        try:
            fv = float(val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fv):
            continue
        lines.append(f"  {key}={fv:.6f}")
    return lines


def load_trm_memory_for_embedding(
    path: str,
    *,
    cli_embedding_model: str,
) -> Tuple[List[Dict[str, Any]], int, List[str]]:
    """
    Load memory rows that carry a valid embedding; enforce uniform embedding dimension.
    Returns (rows, embedding_dim, warnings).
    """
    warnings: List[str] = []
    raw_rows: List[Dict[str, Any]] = []
    dims: Dict[int, int] = {}
    mismatch_any = False

    for _, m in _iter_jsonl(path):
        if not isinstance(m, dict):
            continue
        vec = _to_float_vector(m.get("embedding"))
        if vec is None:
            continue
        d = len(vec)
        dims[d] = dims.get(d, 0) + 1
        mm = str(m.get("embedding_model") or "").strip()
        if mm and mm != str(cli_embedding_model).strip():
            mismatch_any = True
        row: Dict[str, Any] = {
            "memory_id": m.get("memory_id"),
            "anchor_date": m.get("anchor_date"),
            "retrieval_text": m.get("retrieval_text"),
            "embedding": vec,
            "embedding_model": m.get("embedding_model"),
            "correction": m.get("correction"),
            "error_profile": m.get("error_profile") if isinstance(m.get("error_profile"), dict) else {},
            "memory_numeric": _memory_numeric_snapshot(m),
            "text_availability": m.get("text_availability"),
            "split": m.get("split"),
        }
        raw_rows.append(row)

    if mismatch_any:
        warnings.append(
            "At least one memory row has embedding_model different from CLI --embedding_model; proceeding anyway."
        )

    if not raw_rows:
        return [], 0, warnings

    # choose dominant dimension (mode); drop rows of other lengths
    dominant_dim = max(dims.keys(), key=lambda k: dims[k])
    if len(dims) > 1:
        warnings.append(
            f"Multiple embedding dims in memory {list(dims.keys())}; keeping dim={dominant_dim} ({dims[dominant_dim]} rows)."
        )
    rows_out = [r for r in raw_rows if len(r["embedding"]) == dominant_dim]
    return rows_out, dominant_dim, warnings


def build_trm_prompt(
    rec: Dict[str, Any],
    *,
    retrieved: List[Dict[str, Any]],
    scores: List[float],
    round_prices: int,
    max_summary_words: int,
) -> str:
    H = int(rec.get("prediction_length"))
    window_id = rec.get("window_id")

    prices = rec.get("historical_prices") or []
    prices_rounded = _round_list([float(x) for x in prices], round_prices)

    stats = rec.get("price_stats") if isinstance(rec.get("price_stats"), dict) else {}
    stat_last = round(float(rec.get("last_price")), round_prices)
    stat_min = round(float(stats.get("min", min(prices_rounded) if prices_rounded else stat_last)), round_prices)
    stat_max = round(float(stats.get("max", max(prices_rounded) if prices_rounded else stat_last)), round_prices)
    stat_mean = round(float(stats.get("mean", stat_last)), round_prices)
    stat_std = round(float(stats.get("std", 0.0)), round_prices)

    bp = rec.get("baseline_prediction")
    bp_rounded = _round_list([float(x) for x in (bp if isinstance(bp, list) else [])], round_prices)

    ta = str(rec.get("text_availability") or "").strip().lower() or "unknown"
    sj = rec.get("summary_json") if isinstance(rec.get("summary_json"), dict) else {}
    ws = _word_truncate(str(sj.get("window_summary") or "").strip(), max_summary_words)
    key_events = sj.get("key_events") if isinstance(sj.get("key_events"), list) else []
    key_events = [e for e in key_events if isinstance(e, dict)][:5]

    corr_lines: List[str] = []
    for i, m in enumerate(retrieved):
        corr = str(m.get("correction") or "").strip()
        mid = m.get("memory_id")
        sc = scores[i] if i < len(scores) else None
        ep = m.get("error_profile") if isinstance(m.get("error_profile"), dict) else {}
        mag = str(ep.get("magnitude_relation") or "unknown")
        dm = ep.get("direction_match")
        sc0 = float(sc) if sc is not None else 0.0
        numeric_lines = _format_memory_numeric_lines(m)
        numeric_block = "\n".join(numeric_lines) if numeric_lines else "  (no numeric calibration)"
        corr_lines.append(
            f"- memory_id={mid}\n"
            f"  similarity={sc0:.6f}\n"
            f"  magnitude_relation={mag}\n"
            f"  direction_match={dm}\n"
            f"  historical_calibration (past train window, use as scale reference only):\n"
            f"{numeric_block}\n"
            f"  correction={corr}"
        )
    corr_block = "\n".join(corr_lines) if corr_lines else "- (none)"

    output_schema = (
        "{\n"
        f'  \"event_residual_prediction\": [exactly {H} numeric values],\n'
        '  \"direction\": \"bullish|bearish|mixed|neutral\",\n'
        '  \"confidence\": \"low|medium|high\",\n'
        '  \"reasoning\": \"...\"\n'
        "}"
    )

    prompt = f"""You are a quantitative commodity forecaster for RESIDUAL adjustment only.
Return ONLY one valid JSON object. Do not use markdown. Do not add extra text.

You are NOT predicting the final price.
baseline_prediction is produced by a numerical forecasting model.
Your task is to predict ONLY the event-driven residual adjustment from exogenous text:
final_prediction[t] = baseline_prediction[t] + event_residual_prediction[t] (computed outside).

Retrieved TRM rows include historical_calibration from past train windows (actual residual,
no-TRM prediction, and correction mean on that past case). Use them only to calibrate magnitude;
predict a fresh event_residual_prediction for the current window.
Ground-truth target information for the current window is not provided; do not infer it.
The array must contain exactly {H} real numeric values.
Reasoning must be <= 60 words.

window_id: {window_id}
prediction_length: {H}
text_availability: {ta}

Historical_prices (rounded, oldest->latest): {prices_rounded}
Price_stats: last={stat_last}, min={stat_min}, max={stat_max}, mean={stat_mean}, std={stat_std}
Baseline_prediction (rounded): {bp_rounded}

Summary_json.window_summary (<= {max_summary_words} words): {ws}
Summary_json.key_events (top 5): {json.dumps(key_events, ensure_ascii=False)}

Retrieved TRM corrections (top-k):
{corr_block}

Output JSON schema:
{output_schema}
"""
    return prompt.strip()


def select_eval_records(
    records: List[Dict[str, Any]],
    *,
    split: str,
    tail_ratio: float,
) -> List[Dict[str, Any]]:
    want = str(split).strip().lower()
    if want == "all":
        cand = [r for r in records if str(r.get("split") or "").strip().lower() in ("val", "test")]
    else:
        cand = [r for r in records if str(r.get("split") or "").strip().lower() == want]
    # sort by anchor_date
    def norm_date(x: Any) -> str:
        try:
            return str(x or "")
        except Exception:
            return ""

    cand = sorted(cand, key=lambda r: norm_date(r.get("anchor_date")))
    n = len(cand)
    if n == 0:
        return []
    k = max(1, int(math.ceil(n * float(tail_ratio))))
    return cand[-k:]


def _fail_record(
    *,
    window_id: Any,
    anchor_date: Any,
    split: Any,
    error: str,
    stage: str,
    raw_response: str = "",
    parsed_response: Any = None,
    retry_count: int = 0,
    model: str,
) -> Dict[str, Any]:
    return {
        "window_id": window_id,
        "anchor_date": anchor_date if isinstance(anchor_date, str) else None,
        "split": split if isinstance(split, str) else None,
        "error": error,
        "stage": stage,
        "raw_response": raw_response,
        "parsed_response": parsed_response,
        "retry_count": int(retry_count),
        "success": False,
        "model": str(model),
    }


def _magnitude_relation_from_mem(m: Dict[str, Any]) -> str:
    ep = m.get("error_profile") if isinstance(m.get("error_profile"), dict) else {}
    return str(ep.get("magnitude_relation") or "unknown")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    p = argparse.ArgumentParser(
        description="Run LLM residual predictions with TRM corrections (embedding retrieval)."
    )
    p.add_argument(
        "--input_path",
        default="reasoner_outputs/reasoner_baseline_merged_full_v2/reasoner_with_baseline_h1.jsonl",
        help="Residual input JSONL (val/test).",
    )
    p.add_argument("--trm_memory_path", default="TRM_output/memory/trm_memory.jsonl")
    p.add_argument("--output_dir", default="TRM_output/trm_infer_h1")
    add_llm_arguments(p, default_provider="deepseek")
    p.add_argument("--split", default="test", choices=["val", "test", "all"])
    p.add_argument("--tail_ratio", type=float, default=0.3)
    p.add_argument("--top_k", type=int, default=5)
    p.add_argument("--round_prices", type=int, default=2)
    p.add_argument("--max_summary_words", type=int, default=80)
    p.add_argument("--max_tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max_retries", type=int, default=3)
    p.add_argument("--sleep_seconds", type=float, default=0.5)
    p.add_argument("--timeout_s", type=int, default=60, help="HTTP request timeout seconds.")
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--dry_run_prompt", action="store_true")
    p.add_argument(
        "--embedding_api_url",
        default="http://127.0.0.1:11434/v1/embeddings",
        help="OpenAI-compatible embeddings endpoint URL.",
    )
    p.add_argument("--embedding_api_key", default=None)
    p.add_argument("--embedding_model", default="qwen3-embedding:4b")
    p.add_argument("--embedding_max_retries", type=int, default=2)
    p.add_argument("--embedding_sleep_seconds", type=float, default=0.4)
    p.add_argument("--embedding_timeout_s", type=int, default=120)
    p.add_argument("--temporal_safe", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save_query_embedding", action=argparse.BooleanOptionalAction, default=False)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    llm_cfg = resolve_llm_config(
        provider=str(args.provider),
        model=args.model,
        api_url=args.api_url,
        api_key=args.api_key,
    )
    warn_if_missing_api_key(llm_cfg, context="TRM inference")
    api_key = llm_cfg.api_key
    api_url = llm_cfg.api_url
    model_id = llm_cfg.model

    emb_key = args.embedding_api_key or os.environ.get("EMBEDDING_API_KEY") or os.environ.get("QWEN_API_KEY")

    _ensure_dir(str(args.output_dir))
    out_pred = os.path.join(str(args.output_dir), "predictions_trm.jsonl")
    out_fail = os.path.join(str(args.output_dir), "failed_trm_outputs.jsonl")
    out_sum = os.path.join(str(args.output_dir), "run_summary.json")
    _ensure_parent_dir(out_pred)
    _ensure_parent_dir(out_fail)

    mem_rows, mem_dim, mem_warns = load_trm_memory_for_embedding(
        str(args.trm_memory_path),
        cli_embedding_model=str(args.embedding_model),
    )
    for w in mem_warns:
        logging.warning("%s", w)
    if not mem_rows or mem_dim <= 0:
        raise SystemExit(f"no valid embedding rows in trm_memory_path: {args.trm_memory_path}")
    logging.info("loaded valid memory rows=%s embedding_dim=%s", len(mem_rows), mem_dim)

    residual_recs: List[Dict[str, Any]] = []
    for _, r in _iter_jsonl(str(args.input_path)):
        if str(r.get("task") or "").strip() != "predict_event_residual":
            continue
        residual_recs.append(r)
    eval_recs = select_eval_records(residual_recs, split=str(args.split), tail_ratio=float(args.tail_ratio))
    logging.info("selected eval records=%s split=%s tail_ratio=%s", len(eval_recs), str(args.split), float(args.tail_ratio))

    if args.resume and os.path.exists(out_pred):
        existing_models = _detect_mixed_models_in_output(out_pred)
        if existing_models and (len(existing_models) > 1 or (existing_models[0] != str(model_id))):
            raise SystemExit(
                f"predictions_trm.jsonl contains mixed models {existing_models}. "
                f"Please use a fresh --output_dir for model={model_id} (or set --no-resume)."
            )
        done = _load_existing_success_window_ids(out_pred, model_filter=str(model_id))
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
    embed_ok = 0
    embed_fail = 0
    retrieval_empty_n = 0
    last_log_t = time.time()

    summary_obj: Dict[str, Any] = {
        "input_path": os.path.abspath(str(args.input_path)),
        "trm_memory_path": os.path.abspath(str(args.trm_memory_path)),
        "output_dir": os.path.abspath(str(args.output_dir)),
        "split": str(args.split),
        "tail_ratio": float(args.tail_ratio),
        "top_k": int(args.top_k),
        "provider": str(llm_cfg.provider),
        "model": str(model_id),
        "dry_run_prompt": bool(args.dry_run_prompt),
        "selected_eval_records": len(eval_recs),
        "retrieval_mode": "embedding",
        "embedding_model": str(args.embedding_model),
        "embedding_api_url": str(args.embedding_api_url),
        "temporal_safe": bool(args.temporal_safe),
        "valid_memory_rows": len(mem_rows),
        "memory_embedding_dim": int(mem_dim),
        "started_at": time.time(),
    }

    # Block accidental leakage of current-sample labels (memory uses hist_* field names).
    banned = [
        '"future_values"',
        '"target_values"',
        "future_values:",
        "target_values:",
    ]

    with open(out_pred, "a", encoding="utf-8", newline="\n") as fout, open(out_fail, "a", encoding="utf-8", newline="\n") as fbad:
        for rec in eval_recs:
            if args.limit is not None and seen_n >= int(args.limit):
                break
            wid = rec.get("window_id")
            if not (isinstance(wid, str) and wid.strip()):
                continue
            if wid in done:
                continue

            try:
                H = int(rec.get("prediction_length"))
            except Exception:
                fbad.write(
                    json.dumps(
                        _fail_record(
                            window_id=wid,
                            anchor_date=rec.get("anchor_date"),
                            split=rec.get("split"),
                            error="bad_prediction_length",
                            stage="validate",
                            model=str(model_id),
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                fbad.flush()
                fail_n += 1
                seen_n += 1
                continue

            temporal_safe = bool(args.temporal_safe)
            if temporal_safe:
                valid_rows = [m for m in mem_rows if is_temporally_valid(m, rec, H)]
            else:
                valid_rows = list(mem_rows)

            query_text = build_query_text_from_residual(rec, max_words=220)
            qemb: Optional[List[float]] = None
            last_emb_raw: Dict[str, Any] = {}
            emb_err: Optional[str] = None
            emb_retry = 0
            for attempt in range(int(args.embedding_max_retries) + 1):
                emb_retry = attempt
                try:
                    qemb, last_emb_raw = call_embedding(
                        api_url=str(args.embedding_api_url),
                        api_key=emb_key,
                        model=str(args.embedding_model),
                        text=query_text,
                        timeout_s=int(args.embedding_timeout_s),
                    )
                    if len(qemb) != mem_dim:
                        raise ValueError(f"query embedding dim {len(qemb)} != memory dim {mem_dim}")
                    break
                except Exception as e:
                    emb_err = str(e)
                    if attempt < int(args.embedding_max_retries):
                        time.sleep(max(0.0, float(args.embedding_sleep_seconds)))
                    else:
                        qemb = None

            if qemb is None:
                embed_fail += 1
                fbad.write(
                    json.dumps(
                        _fail_record(
                            window_id=wid,
                            anchor_date=rec.get("anchor_date"),
                            split=rec.get("split"),
                            error=emb_err or "embedding_failed",
                            stage="embedding",
                            raw_response=json.dumps(last_emb_raw, ensure_ascii=False)[:8000] if last_emb_raw else "",
                            retry_count=emb_retry,
                            model=str(model_id),
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                fbad.flush()
                fail_n += 1
                seen_n += 1
                continue

            embed_ok += 1

            top = retrieve_topk_by_embedding(
                query_embedding=qemb,
                memory_rows=valid_rows,
                top_k=int(args.top_k),
            )
            if not top:
                retrieval_empty_n += 1
                summary_obj["retrieval_empty"] = int(summary_obj["retrieval_empty"]) + 1

            idxs = [i for i, _ in top]
            scores = [s for _, s in top]
            retrieved = [valid_rows[i] for i in idxs if 0 <= i < len(valid_rows)]

            prompt = build_trm_prompt(
                rec,
                retrieved=retrieved,
                scores=scores,
                round_prices=int(args.round_prices),
                max_summary_words=int(args.max_summary_words),
            )
            est = _estimate_tokens(prompt)

            if any(b in prompt for b in banned):
                fbad.write(
                    json.dumps(
                        _fail_record(
                            window_id=wid,
                            anchor_date=rec.get("anchor_date"),
                            split=rec.get("split"),
                            error="prompt_contains_banned_fields",
                            stage="prompt_safety",
                            raw_response=prompt[:8000],
                            model=str(model_id),
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                fbad.flush()
                fail_n += 1
                seen_n += 1
                continue

            if args.dry_run_prompt:
                logging.info(
                    "dry_run_prompt window_id=%s anchor_date=%s split=%s H=%s tokens~=%s retrieved_memory_ids=%s retrieved_scores=%s",
                    wid,
                    rec.get("anchor_date"),
                    rec.get("split"),
                    H,
                    est,
                    [m.get("memory_id") for m in retrieved],
                    scores,
                )
                print(prompt)
                print("\n" + ("-" * 80) + "\n")
                seen_n += 1
                continue

            raw_text = ""
            parsed: Optional[Dict[str, Any]] = None
            parsed_err: Optional[str] = None
            retry_count = 0
            sample_success = False
            fail_stage = "llm_call"

            baseline = [float(x) for x in (rec.get("baseline_prediction") if isinstance(rec.get("baseline_prediction"), list) else [])]

            for attempt in range(int(args.max_retries) + 1):
                retry_count = attempt
                logging.info("llm_call window_id=%s attempt=%s", wid, attempt)
                try:
                    raw_text, _ = call_chat_completion(
                        api_url=str(api_url),
                        api_key=api_key,
                        model=str(model_id),
                        prompt=prompt,
                        max_tokens=int(args.max_tokens),
                        temperature=float(args.temperature),
                        timeout_s=int(args.timeout_s),
                    )
                except (HTTPError, URLError, TimeoutError) as e:
                    parsed_err = f"http_error:{e}"
                    fail_stage = "llm_call"
                    time.sleep(max(0.0, float(args.sleep_seconds)))
                    continue
                except Exception as e:
                    parsed_err = f"exception:{e}"
                    fail_stage = "llm_call"
                    time.sleep(max(0.0, float(args.sleep_seconds)))
                    continue

                obj, jerr = _parse_first_json_obj(raw_text)
                if jerr is not None or obj is None:
                    parsed_err = jerr or "parse_error"
                    fail_stage = "parse"
                    time.sleep(max(0.0, float(args.sleep_seconds)))
                    continue

                norm, verr = _validate_residual_obj(obj, prediction_length=H)
                if verr is not None or norm is None:
                    parsed_err = verr or "invalid_output"
                    fail_stage = "validate"
                    parsed = obj
                    time.sleep(max(0.0, float(args.sleep_seconds)))
                    continue

                parsed = norm
                mags = [_magnitude_relation_from_mem(m) for m in retrieved]
                out: Dict[str, Any] = {
                    "window_id": wid,
                    "anchor_date": rec.get("anchor_date") if isinstance(rec.get("anchor_date"), str) else None,
                    "split": rec.get("split") if isinstance(rec.get("split"), str) else None,
                    "task": "predict_event_residual",
                    "prediction_length": H,
                    "baseline_model": rec.get("baseline_model"),
                    "baseline_prediction": baseline,
                    "prediction": norm["event_residual_prediction"],
                    "direction": norm["direction"],
                    "confidence": norm["confidence"],
                    "reasoning": norm["reasoning"],
                    "retrieval_mode": "embedding",
                    "embedding_model": str(args.embedding_model),
                    "query_text": query_text,
                    "retrieved_memory_ids": [m.get("memory_id") for m in retrieved],
                    "retrieved_scores": scores,
                    "retrieved_corrections": [m.get("correction") for m in retrieved],
                    "retrieved_magnitude_relations": mags,
                    "text_availability": str(rec.get("text_availability") or "").strip().lower() or "unknown",
                    "success": True,
                    "model": str(model_id),
                    "prompt_tokens_estimate": est,
                    "retry_count": retry_count,
                    "raw_response": raw_text,
                    "parsed_response": norm,
                }
                if bool(args.save_query_embedding):
                    out["query_embedding"] = qemb
                fout.write(json.dumps(out, ensure_ascii=False) + "\n")
                fout.flush()
                ok_n += 1
                done.add(wid)
                sample_success = True
                break

            if not sample_success:
                fbad.write(
                    json.dumps(
                        _fail_record(
                            window_id=wid,
                            anchor_date=rec.get("anchor_date"),
                            split=rec.get("split"),
                            error=parsed_err or "unknown_failure",
                            stage=fail_stage,
                            raw_response=raw_text,
                            parsed_response=parsed,
                            retry_count=retry_count,
                            model=str(model_id),
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                fbad.flush()
                fail_n += 1

            seen_n += 1
            now = time.time()
            if (now - last_log_t) >= 10.0:
                logging.info("progress processed=%s success=%s failed=%s", seen_n, ok_n, fail_n)
                last_log_t = now
            time.sleep(max(0.0, float(args.sleep_seconds)))

    summary_obj.update(
        {
            "success": ok_n,
            "failed": fail_n,
            "embedding_query_ok": embed_ok,
            "embedding_query_failed": embed_fail,
            "retrieval_empty": retrieval_empty_n,
            "ended_at": time.time(),
        }
    )
    _atomic_write_text(out_sum, json.dumps(summary_obj, ensure_ascii=False, indent=2) + "\n")
    logging.info("done success=%s failed=%s", ok_n, fail_n)
    logging.info("output_dir=%s", os.path.abspath(str(args.output_dir)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

