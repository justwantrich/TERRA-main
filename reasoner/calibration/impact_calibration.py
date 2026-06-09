#!/usr/bin/env python
"""Decouple-and-calibrate prototype for the text-driven residual.

Motivation
----------
The current TRM path asks the LLM to emit a length-H *raw price residual* directly
(``event_residual_prediction``). LLMs are good at judging **direction and relative
intensity** of news but are poor, high-variance estimators of **calibrated continuous
magnitudes** in price units. This module separates those two jobs:

  1. LLM emits a bounded, unit-free ``event_impact_score`` in [-1, 1] per horizon
     (the part news is good at: signed strength of the event pressure).
  2. A *learned* affine map turns that score into a price residual, scaled by the
     window's rolling volatility (the part statistics is good at: magnitude):

         residual_hat[t] = k * (impact[t] * rolling_volatility) + b

     ``k`` (and optional intercept ``b``) are fit once on the training split by
     ordinary least squares against the true residual = future - baseline.

This file holds the shared, side-effect-free pieces (prompt, parsing, volatility,
fit, apply, IO) so both the fit pass and the inference pass agree exactly.

A/B usage: run ``run_with_trm.py`` (raw residual) and ``run_with_trm_calibrated.py``
(this path) on the same eval windows and compare with ``evaluate_predictions.py``.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple


# --------------------------------------------------------------------------- #
# Volatility (kept identical to build_memory.build_numeric_memory so the
# rolling_volatility used to scale residuals matches what memory stored).
# --------------------------------------------------------------------------- #
def _mean(xs: List[float]) -> float:
    return float(sum(xs) / max(1, len(xs)))


def _std(xs: List[float]) -> float:
    if not xs:
        return 0.0
    mu = _mean(xs)
    return float(math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs)))


def _to_float_list(xs: Any) -> List[float]:
    out: List[float] = []
    if not isinstance(xs, list):
        return out
    for x in xs:
        try:
            fx = float(x)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fx):
            out.append(fx)
    return out


def rolling_volatility(historical_prices: Any, last_price: Any) -> float:
    """Volatility scale for the window. Mirrors build_numeric_memory exactly.

    Std of the lookback prices, with a floor; if the window is essentially flat,
    fall back to mean absolute first difference (never returns <= 0).
    """
    hist = _to_float_list(historical_prices)
    try:
        lp = float(last_price)
        if not math.isfinite(lp):
            raise ValueError
    except (TypeError, ValueError):
        lp = float(hist[-1]) if hist else 0.0
    vol = _std(hist)
    vol_floor = max(abs(lp) * 1e-4, 1e-6)
    if vol <= vol_floor:
        diffs = [abs(hist[i] - hist[i - 1]) for i in range(1, len(hist))]
        vol = max(_mean(diffs) if diffs else 0.0, vol_floor)
    return float(vol)


# --------------------------------------------------------------------------- #
# LLM output: bounded impact score
# --------------------------------------------------------------------------- #
IMPACT_OUTPUT_SCHEMA = (
    "{\n"
    '  "event_impact_score": [exactly H numbers, each in [-1, 1]],\n'
    '  "direction": "bullish|bearish|mixed|neutral",\n'
    '  "confidence": "low|medium|high",\n'
    '  "reasoning": "<= 60 words"\n'
    "}"
)


def _norm_enum(s: Any, allowed: List[str]) -> Optional[str]:
    v = str(s or "").strip().lower()
    for a in allowed:
        if v == a.lower():
            return a.lower()
    return None


def validate_impact_obj(
    obj: Dict[str, Any], *, prediction_length: int
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Parse and clip the impact object. Scores are clipped to [-1, 1] (the model
    occasionally drifts slightly out of range); everything else is strict."""
    arr = obj.get("event_impact_score")
    if not isinstance(arr, list):
        return None, "missing_event_impact_score"
    if len(arr) != int(prediction_length):
        return None, f"bad_event_impact_score_len:{len(arr)}"

    out: List[float] = []
    clipped = 0
    for x in arr:
        try:
            fx = float(x)
        except (TypeError, ValueError):
            return None, "event_impact_score_non_numeric"
        if not math.isfinite(fx):
            return None, "event_impact_score_non_finite"
        if fx > 1.0:
            fx = 1.0
            clipped += 1
        elif fx < -1.0:
            fx = -1.0
            clipped += 1
        out.append(fx)

    direction = _norm_enum(obj.get("direction"), ["bullish", "bearish", "mixed", "neutral"])
    if not direction:
        return None, "invalid_direction"
    confidence = _norm_enum(obj.get("confidence"), ["low", "medium", "high"])
    if not confidence:
        return None, "invalid_confidence"
    reasoning = str(obj.get("reasoning", "")).strip()
    if not reasoning:
        return None, "missing_reasoning"
    if len(reasoning.split()) > 60:
        return None, "reasoning_too_long"

    return {
        "event_impact_score": out,
        "direction": direction,
        "confidence": confidence,
        "reasoning": reasoning,
        "n_clipped": clipped,
    }, None


def build_impact_prompt(
    rec: Dict[str, Any],
    *,
    retrieved: List[Dict[str, Any]],
    scores: List[float],
    rolling_vol: float,
    format_memory_numeric_lines,
    round_list,
    word_truncate,
    round_prices: int,
    max_summary_words: int,
) -> str:
    """Prompt that asks for a bounded impact score instead of a raw price residual.

    ``format_memory_numeric_lines``, ``round_list`` and ``word_truncate`` are passed
    in from run_with_trm to avoid duplicating those helpers.
    """
    H = int(rec.get("prediction_length"))
    window_id = rec.get("window_id")

    prices = rec.get("historical_prices") or []
    prices_rounded = round_list([float(x) for x in prices], round_prices)

    stats = rec.get("price_stats") if isinstance(rec.get("price_stats"), dict) else {}
    stat_last = round(float(rec.get("last_price")), round_prices)
    stat_min = round(float(stats.get("min", min(prices_rounded) if prices_rounded else stat_last)), round_prices)
    stat_max = round(float(stats.get("max", max(prices_rounded) if prices_rounded else stat_last)), round_prices)
    stat_mean = round(float(stats.get("mean", stat_last)), round_prices)
    stat_std = round(float(stats.get("std", 0.0)), round_prices)

    bp = rec.get("baseline_prediction")
    bp_rounded = round_list([float(x) for x in (bp if isinstance(bp, list) else [])], round_prices)

    ta = str(rec.get("text_availability") or "").strip().lower() or "unknown"
    sj = rec.get("summary_json") if isinstance(rec.get("summary_json"), dict) else {}
    ws = word_truncate(str(sj.get("window_summary") or "").strip(), max_summary_words)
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
        numeric_lines = format_memory_numeric_lines(m)
        numeric_block = "\n".join(numeric_lines) if numeric_lines else "  (no numeric calibration)"
        corr_lines.append(
            f"- memory_id={mid}\n"
            f"  similarity={sc0:.6f}\n"
            f"  magnitude_relation={mag}\n"
            f"  direction_match={dm}\n"
            f"  historical_calibration (past train window, scale reference only):\n"
            f"{numeric_block}\n"
            f"  correction={corr}"
        )
    corr_block = "\n".join(corr_lines) if corr_lines else "- (none)"

    prompt = f"""You are a quantitative commodity analyst scoring EVENT PRESSURE only.
Return ONLY one valid JSON object. Do not use markdown. Do not add extra text.

You do NOT predict prices and you do NOT predict a price residual in currency units.
A separate numerical model already produced baseline_prediction. Your ONLY job is to
read the exogenous text and emit a bounded, unit-free event_impact_score in [-1, 1] for
each of the {H} future steps:
  +1.0 = strongest plausible BULLISH event pressure pushing price above baseline
   0.0 = news implies no event-driven deviation from baseline
  -1.0 = strongest plausible BEARISH event pressure pushing price below baseline
Use the full range; small/uncertain news should map to small magnitudes near 0.
The score is NORMALIZED: a downstream learned calibration multiplies it by this window's
rolling_volatility to obtain the price residual, so do NOT bake price magnitude into it.

Judge strength from the news only: number, agreement, and severity of bullish vs bearish
events, novelty/surprise, and your confidence. Conflicting signals -> push toward 0.
Ground-truth future prices are NOT provided; do not infer them.

window_id: {window_id}
prediction_length: {H}
text_availability: {ta}
rolling_volatility (price-unit scale reference, do NOT multiply yourself): {rolling_vol:.6f}

Price_stats: last={stat_last}, min={stat_min}, max={stat_max}, mean={stat_mean}, std={stat_std}
Historical_prices (rounded, oldest->latest): {prices_rounded}
Baseline_prediction (rounded): {bp_rounded}

Summary_json.window_summary (<= {max_summary_words} words): {ws}
Summary_json.key_events (top 5): {json.dumps(key_events, ensure_ascii=False)}

Retrieved TRM corrections (top-k, similar past windows; use the magnitude_relation and
direction cues to calibrate the SIGN and RELATIVE strength of your score):
{corr_block}

Output JSON schema:
{IMPACT_OUTPUT_SCHEMA}
"""
    return prompt.strip()


# --------------------------------------------------------------------------- #
# Calibration: fit on train, apply at inference
# --------------------------------------------------------------------------- #
def apply_calibration(impact: List[float], vol: float, k: float, b: float) -> List[float]:
    """residual_hat[t] = k * (impact[t] * vol) + b."""
    v = float(vol)
    return [float(k) * (float(s) * v) + float(b) for s in impact]


def _ols(xs: List[float], rs: List[float], *, fit_intercept: bool) -> Tuple[float, float]:
    """Closed-form OLS of r ~ k*x (+ b). Returns (k, b)."""
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    sx = sum(xs)
    sr = sum(rs)
    sxx = sum(x * x for x in xs)
    sxr = sum(xs[i] * rs[i] for i in range(n))
    if fit_intercept:
        denom = n * sxx - sx * sx
        if abs(denom) < 1e-18:
            return 0.0, (sr / n)
        k = (n * sxr - sx * sr) / denom
        b = (sr - k * sx) / n
        return float(k), float(b)
    if abs(sxx) < 1e-18:
        return 0.0, 0.0
    return float(sxr / sxx), 0.0


def _mae(xs: List[float]) -> float:
    return float(sum(abs(x) for x in xs) / max(1, len(xs)))


def _rmse(xs: List[float]) -> float:
    return float(math.sqrt(sum(x * x for x in xs) / max(1, len(xs))))


def fit_calibration(
    pairs: List[Tuple[float, float, int]],
    *,
    horizon: int,
    fit_intercept: bool = True,
    per_horizon: bool = False,
) -> Dict[str, Any]:
    """Fit the impact->residual map.

    pairs: list of (x = impact*vol, r = true_residual, h_index) over all train
    samples and horizons. Returns a calibration dict (also persisted to JSON).

    When per_horizon=True a separate (k, b) is fit for each horizon index; otherwise
    one global (k, b) is shared. Reports residual MAE/RMSE before (predict-zero) vs
    after calibration so the train-time benefit is visible.
    """
    xs_all = [p[0] for p in pairs]
    rs_all = [p[1] for p in pairs]

    result: Dict[str, Any] = {
        "horizon": int(horizon),
        "fit_intercept": bool(fit_intercept),
        "per_horizon": bool(per_horizon),
        "n_pairs": len(pairs),
    }

    if per_horizon:
        k_by_h: Dict[str, float] = {}
        b_by_h: Dict[str, float] = {}
        for h in range(int(horizon)):
            xs_h = [p[0] for p in pairs if p[2] == h]
            rs_h = [p[1] for p in pairs if p[2] == h]
            k_h, b_h = _ols(xs_h, rs_h, fit_intercept=fit_intercept)
            k_by_h[str(h)] = k_h
            b_by_h[str(h)] = b_h
        result["k_by_horizon"] = k_by_h
        result["b_by_horizon"] = b_by_h
        resid_after = [
            rs_all[i] - (k_by_h[str(pairs[i][2])] * xs_all[i] + b_by_h[str(pairs[i][2])])
            for i in range(len(pairs))
        ]
    else:
        k, b = _ols(xs_all, rs_all, fit_intercept=fit_intercept)
        result["k"] = k
        result["b"] = b
        resid_after = [rs_all[i] - (k * xs_all[i] + b) for i in range(len(pairs))]

    result["train_residual_mae_before"] = _mae(rs_all)  # predict-zero residual
    result["train_residual_rmse_before"] = _rmse(rs_all)
    result["train_residual_mae_after"] = _mae(resid_after)
    result["train_residual_rmse_after"] = _rmse(resid_after)
    return result


def calibration_kb(calib: Dict[str, Any], h_index: int) -> Tuple[float, float]:
    """Resolve (k, b) for a given horizon index from a calibration dict."""
    if calib.get("per_horizon"):
        k = float(calib.get("k_by_horizon", {}).get(str(int(h_index)), 0.0))
        b = float(calib.get("b_by_horizon", {}).get(str(int(h_index)), 0.0))
        return k, b
    return float(calib.get("k", 0.0)), float(calib.get("b", 0.0))


def save_calibration(path: str, calib: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(calib, ensure_ascii=False, indent=2) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_calibration(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
