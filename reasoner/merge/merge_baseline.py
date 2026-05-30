#!/usr/bin/env python
"""
Merge reasoner inputs (summary + price lookback) with numeric baseline predictions.

Emits one JSONL per horizon: reasoner_with_baseline_h{H}.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pandas as pd

from reasoner.inputs.prepare_inputs import _price_stats
from reasoner.baselines.train_neuralforecast import _read_price_csv

DEFAULT_NO_NEWS_SUMMARY_JSON: Dict[str, Any] = {
    "window_summary": "No reliable exogenous news summary is available for this window.",
    "key_events": [],
    "price_context": {
        "window_trend": "unknown",
        "trend_comment": "numeric-only fallback",
        "volatility_status": "unknown",
    },
    "overall_judgement": {
        "bias_for_next_period": "neutral",
        "confidence": "low",
        "main_driver": "historical price pattern only",
        "risk_note": "no exogenous text available",
    },
}


def _norm_model_name(s: str) -> str:
    return str(s or "").strip()


def resolve_baseline_model(baseline_model: str) -> str:
    """Fixed baseline model for all horizons (consistent residual story)."""
    name = _norm_model_name(baseline_model)
    return name or "PatchTST"


def _normalize_anchor_date_str(s: Any) -> Optional[str]:
    if s is None:
        return None
    ss = str(s).strip()
    if not ss:
        return None
    try:
        return pd.to_datetime(ss, errors="raise").date().isoformat()
    except Exception:
        return None


def _parse_date_from_window_id(window_id: str) -> Optional[str]:
    if not isinstance(window_id, str) or not window_id:
        return None
    m = re.findall(r"(\d{4}-\d{2}-\d{2})", window_id)
    if not m:
        return None
    return _normalize_anchor_date_str(m[-1])


def derive_anchor_date(rec: Dict[str, Any]) -> Optional[str]:
    ad = rec.get("anchor_date")
    if ad is not None:
        iso = _normalize_anchor_date_str(ad)
        if iso:
            return iso
    wid = rec.get("window_id")
    if isinstance(wid, str) and wid:
        iso = _parse_date_from_window_id(wid)
        if iso:
            return iso
    pp = rec.get("prompt_payload") if isinstance(rec.get("prompt_payload"), dict) else {}
    sj = rec.get("summary_json") if isinstance(rec.get("summary_json"), dict) else {}
    for d in (pp, sj):
        v = d.get("anchor_date") if isinstance(d, dict) else None
        if v is not None:
            iso = _normalize_anchor_date_str(v)
            if iso:
                return iso
    return None


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _atomic_write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    _ensure_dir(os.path.dirname(path) or ".")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _round_list(xs: List[float], nd: int) -> List[float]:
    return [round(float(x), nd) for x in xs]


def _load_reasoner_by_anchor(path: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            ad = derive_anchor_date(rec)
            if ad:
                out[ad] = rec
    return out


def _load_baseline_rows_ordered(path: str, *, model: str, h: int) -> List[Dict[str, Any]]:
    want = str(model).strip().lower()
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            if not isinstance(o, dict):
                continue
            m = str(o.get("model") or o.get("model_name") or "").strip().lower()
            if m != want:
                continue
            if int(o.get("h") or 0) != int(h):
                continue
            rows.append(o)
    return rows


def _lookback_from_prices(
    full_df: pd.DataFrame,
    anchor_iso: str,
    input_size: int,
) -> Tuple[List[float], float]:
    """Last input_size y values ending at the last trading day with ds <= anchor (inclusive)."""
    ad = pd.Timestamp(anchor_iso).normalize()
    le = full_df["ds"] <= ad
    n_le = int(le.sum())
    if n_le <= 0:
        pos_end = min(int(input_size) - 1, len(full_df) - 1)
    else:
        pos_end = n_le - 1
    pos_start = max(0, pos_end - int(input_size) + 1)
    seg = full_df["y"].iloc[pos_start : pos_end + 1].astype(float).tolist()
    if len(seg) < int(input_size):
        pad = int(input_size) - len(seg)
        fill = float(seg[0]) if seg else float(full_df["y"].iloc[0])
        seg = [fill] * pad + seg
    last = float(seg[-1])
    return seg, last


def _deep_copy_json(x: Any) -> Any:
    return json.loads(json.dumps(x, ensure_ascii=False))


def _norm_iso_date(s: Any) -> Optional[str]:
    if s is None:
        return None
    ss = str(s).strip()
    if not ss:
        return None
    try:
        return pd.to_datetime(ss, errors="raise").date().isoformat()
    except Exception:
        return None


def _ensure_window_id(anchor_iso: str, window_id: Optional[str]) -> str:
    wid = str(window_id).strip() if isinstance(window_id, str) else ""
    if wid:
        return wid
    return f"win_auto_{anchor_iso}"


def _strip_prompt_eval_fields(pp: Dict[str, Any]) -> None:
    # target_values / future_values are for eval only; must not enter LLM prompt payload.
    pp.pop("target_values", None)
    pp.pop("future_values", None)


def _needs_numeric_fallback(rec: Dict[str, Any]) -> bool:
    if rec.get("filled_from_reasoner") is False:
        return True
    sj = rec.get("summary_json")
    if not isinstance(sj, dict) or len(sj) == 0:
        return True
    ta = rec.get("text_availability")
    if isinstance(ta, str) and ta.strip().lower() == "unavailable":
        return True
    return False


def _force_task_fields(rec: Dict[str, Any], *, h: int) -> None:
    rec["task"] = "predict_event_residual"
    rec["prediction_length"] = int(h)
    pp = rec.get("prompt_payload")
    if not isinstance(pp, dict):
        pp = {}
        rec["prompt_payload"] = pp
    pp["task"] = "predict_event_residual"
    pp["prediction_length"] = int(h)


def _apply_numeric_only_fallback(rec: Dict[str, Any]) -> None:
    rec["summary_json"] = _deep_copy_json(DEFAULT_NO_NEWS_SUMMARY_JSON)
    rec["text_availability"] = "unavailable"
    pp = rec.get("prompt_payload")
    if not isinstance(pp, dict):
        pp = {}
        rec["prompt_payload"] = pp
    pp["window_summary"] = str(rec["summary_json"].get("window_summary") or "")
    pp["key_events"] = rec["summary_json"].get("key_events") or []
    pp["price_context"] = rec["summary_json"].get("price_context") or {}
    pp["overall_judgement"] = rec["summary_json"].get("overall_judgement") or {}
    pp["text_availability"] = "unavailable"


def _assign_splits_by_anchor(anchors: List[str]) -> Dict[str, str]:
    # Apply split to the FULL merged set (per-h) after sorting by anchor_date.
    # 70% train / 10% val / 20% test
    ad_sorted = sorted({_norm_iso_date(a) for a in anchors if _norm_iso_date(a)})
    n = len(ad_sorted)
    if n == 0:
        return {}
    n_train = int(math.floor(n * 0.7))
    n_val = int(math.floor(n * 0.1))
    n_train = max(1, n_train)
    # ensure at least 1 test sample
    if n_train + n_val >= n:
        n_val = max(0, n - n_train - 1)
    n_test_start = n_train + n_val
    m: Dict[str, str] = {}
    for i, ad in enumerate(ad_sorted):
        if i < n_train:
            m[ad] = "train"
        elif i < n_test_start:
            m[ad] = "val"
        else:
            m[ad] = "test"
    return m


def _build_synthetic_reasoner_shell(
    *,
    anchor_iso: str,
    window_id: Optional[str],
    h: int,
    input_size: int,
    prices: List[float],
    last_price: float,
    baseline_prediction: List[float],
    target_values: Optional[List[float]],
    split: Optional[str],
    baseline_model: str,
    round_digits: int,
) -> Dict[str, Any]:
    sj = _deep_copy_json(DEFAULT_NO_NEWS_SUMMARY_JSON)
    pred_len = int(h)
    prompt_payload: Dict[str, Any] = {
        "market_type": "commodity palm oil price forecasting",
        "historical_prices": _round_list([float(x) for x in prices], round_digits),
        "last_price": round(float(last_price), round_digits),
        "window_summary": str(sj.get("window_summary") or ""),
        "key_events": sj.get("key_events") or [],
        "price_context": sj.get("price_context") or {},
        "overall_judgement": sj.get("overall_judgement") or {},
        "task": "predict_event_residual",
        "prediction_length": pred_len,
        "baseline_model": baseline_model,
        "baseline_prediction": _round_list([float(x) for x in baseline_prediction], round_digits),
        "text_availability": "unavailable",
    }
    _strip_prompt_eval_fields(prompt_payload)

    out: Dict[str, Any] = {
        "window_id": window_id,
        "anchor_date": anchor_iso,
        "split": str(split).strip().lower() if isinstance(split, str) and split.strip() else None,
        "task": "predict_event_residual",
        "prediction_length": pred_len,
        "historical_prices": prompt_payload["historical_prices"],
        "last_price": prompt_payload["last_price"],
        "price_stats": _price_stats(prompt_payload["historical_prices"]),
        "summary_json": sj,
        "prompt_payload": prompt_payload,
        "text_availability": "unavailable",
        "baseline_model": baseline_model,
        "baseline_prediction": prompt_payload["baseline_prediction"],
        "filled_from_reasoner": False,
    }
    if target_values is not None:
        tv_out = _round_list([float(x) for x in target_values], round_digits)
        out["target_values"] = tv_out
        out["future_values"] = tv_out
    return out


def _merge_into_reasoner(
    base: Dict[str, Any],
    *,
    anchor_iso: str,
    h: int,
    baseline_prediction: List[float],
    target_values: Optional[List[float]],
    split: Optional[str],
    baseline_model: str,
    round_digits: int,
) -> Dict[str, Any]:
    merged = _deep_copy_json(base)
    merged["anchor_date"] = anchor_iso
    if isinstance(split, str) and split.strip():
        merged["split"] = split.strip().lower()
    _force_task_fields(merged, h=h)
    merged["prediction_length"] = int(h)
    merged["baseline_model"] = baseline_model
    merged["baseline_prediction"] = _round_list([float(x) for x in baseline_prediction], round_digits)
    if target_values is not None:
        tv_out = _round_list([float(x) for x in target_values], round_digits)
        merged["target_values"] = tv_out
        merged["future_values"] = tv_out
    merged["filled_from_reasoner"] = True

    pp = merged.get("prompt_payload")
    if not isinstance(pp, dict):
        pp = {}
        merged["prompt_payload"] = pp
    pp["task"] = "predict_event_residual"
    pp["prediction_length"] = int(h)
    pp["baseline_model"] = baseline_model
    pp["baseline_prediction"] = merged["baseline_prediction"]
    _strip_prompt_eval_fields(pp)
    return merged


def run_merge(
    *,
    baseline_dir: str,
    metrics_dir: str,
    reasoner_path: str,
    price_csv: str,
    date_col: str,
    value_col: str,
    unique_id: str,
    output_dir: str,
    horizons: List[int],
    baseline_model: str,
    input_size: int,
    round_digits: int,
) -> Dict[str, Any]:
    _ensure_dir(output_dir)
    reasoner_by_ad = _load_reasoner_by_anchor(reasoner_path)
    full_df = _read_price_csv(
        price_csv,
        date_col=date_col,
        value_col=value_col,
        unique_id=unique_id,
    )

    summary: Dict[str, Any] = {"horizons": {}, "price_csv": os.path.abspath(price_csv), "n_price_rows": int(len(full_df))}

    for h in horizons:
        metrics_file = os.path.join(metrics_dir, f"baseline_metrics_h{h}.csv")
        baseline_file = os.path.join(baseline_dir, f"baseline_predictions_h{h}.jsonl")
        entry: Dict[str, Any] = {"h": h, "baseline_file": baseline_file, "metrics_file": metrics_file}
        if not os.path.exists(baseline_file):
            entry["status"] = "missing_baseline"
            summary["horizons"][f"h{h}"] = entry
            continue
        model = resolve_baseline_model(baseline_model)
        entry["selected_model"] = model
        entry["model_selection"] = "fixed_baseline_model"

        b_rows = _load_baseline_rows_ordered(baseline_file, model=model, h=h)
        out_rows: List[Dict[str, Any]] = []
        n_from_reasoner = 0
        n_synth = 0
        n_bad_pred = 0

        for br in b_rows:
            ad = _norm_iso_date(br.get("anchor_date"))
            if not ad:
                # Do not drop the baseline row; synthesize an anchor from window_id if possible,
                # otherwise keep a placeholder date which will be handled by split assignment (unlikely).
                n_bad_pred += 1
                continue
            bp_raw = br.get("baseline_prediction")
            if not isinstance(bp_raw, list) or len(bp_raw) != int(h):
                n_bad_pred += 1
                continue
            try:
                bp = [float(x) for x in bp_raw]
            except (TypeError, ValueError):
                n_bad_pred += 1
                continue
            if not all(math.isfinite(x) for x in bp):
                n_bad_pred += 1
                continue

            tv_raw = br.get("target_values")
            tv: Optional[List[float]] = None
            if isinstance(tv_raw, list) and len(tv_raw) == int(h):
                try:
                    tv = [float(x) for x in tv_raw]
                except (TypeError, ValueError):
                    tv = None

            split = br.get("split")
            wid = br.get("window_id")
            wid_s = str(wid).strip() if wid is not None and str(wid).strip().lower() != "none" else None

            src = reasoner_by_ad.get(ad)
            if src is not None:
                out_rows.append(
                    _merge_into_reasoner(
                        src,
                        anchor_iso=ad,
                        h=h,
                        baseline_prediction=bp,
                        target_values=tv,
                        split=str(split) if split is not None else None,
                        baseline_model=model,
                        round_digits=round_digits,
                    )
                )
                n_from_reasoner += 1
            else:
                prices, last_p = _lookback_from_prices(full_df, ad, int(input_size))
                out_rows.append(
                    _build_synthetic_reasoner_shell(
                        anchor_iso=ad,
                        window_id=wid_s,
                        h=h,
                        input_size=int(input_size),
                        prices=prices,
                        last_price=last_p,
                        baseline_prediction=bp,
                        target_values=tv,
                        split=str(split) if split is not None else None,
                        baseline_model=model,
                        round_digits=round_digits,
                    )
                )
                n_synth += 1

        # Post-normalize: window_id, split, task, fallback summary, prompt_payload hygiene.
        split_map = _assign_splits_by_anchor([r.get("anchor_date") for r in out_rows if isinstance(r, dict)])

        for r in out_rows:
            ad = _norm_iso_date(r.get("anchor_date"))
            if not ad:
                # Shouldn't happen; keep as-is.
                continue
            r["anchor_date"] = ad
            r["window_id"] = _ensure_window_id(ad, r.get("window_id"))
            # split: use existing if non-empty else assign by global rule
            sp = r.get("split")
            sp_s = str(sp).strip().lower() if isinstance(sp, str) and str(sp).strip() else None
            if not sp_s:
                sp_s = split_map.get(ad)
            r["split"] = sp_s
            _force_task_fields(r, h=h)

            # Ensure historical_prices length is exactly input_size (20)
            hp = r.get("historical_prices")
            if not isinstance(hp, list) or len(hp) != int(input_size):
                prices, last_p = _lookback_from_prices(full_df, ad, int(input_size))
                r["historical_prices"] = _round_list([float(x) for x in prices], round_digits)
                r["last_price"] = round(float(last_p), round_digits)
                r["price_stats"] = _price_stats(r["historical_prices"])
            else:
                # keep, but ensure last_price consistent
                try:
                    r["last_price"] = round(float(r.get("last_price", hp[-1])), round_digits)
                except Exception:
                    r["last_price"] = round(float(hp[-1]), round_digits)
                if not isinstance(r.get("price_stats"), dict) or not r.get("price_stats"):
                    r["price_stats"] = _price_stats([float(x) for x in hp])

            # Ensure baseline fields exist
            r["baseline_model"] = model
            bp = r.get("baseline_prediction")
            if isinstance(bp, list):
                r["baseline_prediction"] = _round_list([float(x) for x in bp], round_digits)

            # Fallback logic for no-news samples
            if _needs_numeric_fallback(r):
                _apply_numeric_only_fallback(r)
                r["filled_from_reasoner"] = bool(r.get("filled_from_reasoner", False))
            else:
                # Keep original summary_json; ensure text_availability exists
                ta = r.get("text_availability")
                if not (isinstance(ta, str) and ta.strip()):
                    r["text_availability"] = "available"

            # future_values rule: if target_values exists, must create future_values (top-level only)
            tv = r.get("target_values")
            if isinstance(tv, list) and len(tv) == int(h):
                fv = r.get("future_values")
                if not (isinstance(fv, list) and len(fv) == int(h)):
                    r["future_values"] = tv

            # prompt_payload must exist & must not include eval-only fields
            pp = r.get("prompt_payload")
            if not isinstance(pp, dict):
                pp = {}
                r["prompt_payload"] = pp
            pp["task"] = "predict_event_residual"
            pp["prediction_length"] = int(h)
            pp["historical_prices"] = r["historical_prices"]
            pp["last_price"] = r["last_price"]
            pp["baseline_model"] = r["baseline_model"]
            pp["baseline_prediction"] = r["baseline_prediction"]
            pp["text_availability"] = r["text_availability"]
            # Keep existing news fields if present; fallback already wrote them if needed.
            _strip_prompt_eval_fields(pp)

        # Auto spot-check: A) one filled_from_reasoner=true; B) one filled_from_reasoner=false
        a = next((x for x in out_rows if x.get("filled_from_reasoner") is True), None)
        b = next((x for x in out_rows if x.get("filled_from_reasoner") is False), None)

        def _check_one(x: Dict[str, Any], *, expect_unavailable: bool) -> None:
            assert isinstance(x.get("window_id"), str) and x["window_id"].strip()
            assert isinstance(x.get("split"), str) and x["split"].strip()
            assert x.get("task") == "predict_event_residual"
            assert int(x.get("prediction_length")) == int(h)
            bp = x.get("baseline_prediction")
            assert isinstance(bp, list) and len(bp) == int(h)
            hp = x.get("historical_prices")
            assert isinstance(hp, list) and len(hp) == int(input_size)
            if isinstance(x.get("target_values"), list):
                assert isinstance(x.get("future_values"), list)
            if expect_unavailable:
                assert x.get("text_availability") == "unavailable"

        if a is not None:
            _check_one(a, expect_unavailable=False)
        if b is not None:
            _check_one(b, expect_unavailable=True)

        out_path = os.path.join(output_dir, f"reasoner_with_baseline_h{h}.jsonl")
        _atomic_write_jsonl(out_path, out_rows)
        entry.update(
            {
                "status": "ok",
                "output_path": os.path.abspath(out_path),
                "n_baseline_rows_used": len(out_rows),
                "n_matched_reasoner": n_from_reasoner,
                "n_synthetic_text": n_synth,
                "n_skipped_bad_prediction": n_bad_pred,
            }
        )
        summary["horizons"][f"h{h}"] = entry

    summary_path = os.path.join(output_dir, "merge_full_baseline_summary.json")
    with open(summary_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    p = argparse.ArgumentParser(
        description="Merge reasoner summaries with a fixed numeric baseline model (default PatchTST) for all horizons."
    )
    p.add_argument("--baseline_dir", required=True)
    p.add_argument("--metrics_dir", required=True)
    p.add_argument("--reasoner_input_path", required=True)
    p.add_argument("--price_csv", required=True)
    p.add_argument("--date_col", default="date")
    p.add_argument("--value_col", default="Price_num")
    p.add_argument("--unique_id", default="palm_oil")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--horizons", default="1,2,3,4,5")
    p.add_argument(
        "--baseline_model",
        default="PatchTST",
        help="Baseline model name in baseline_predictions_h{H}.jsonl (same for every horizon).",
    )
    p.add_argument("--input_size", type=int, default=20)
    p.add_argument("--round_digits", type=int, default=6)
    args = p.parse_args()

    hs: List[int] = []
    for part in str(args.horizons).split(","):
        part = part.strip()
        if part:
            hs.append(int(part))
    hs = sorted(set(hs))

    run_merge(
        baseline_dir=args.baseline_dir,
        metrics_dir=args.metrics_dir,
        reasoner_path=args.reasoner_input_path,
        price_csv=args.price_csv,
        date_col=args.date_col,
        value_col=args.value_col,
        unique_id=args.unique_id,
        output_dir=args.output_dir,
        horizons=hs,
        baseline_model=args.baseline_model,
        input_size=int(args.input_size),
        round_digits=int(args.round_digits),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
