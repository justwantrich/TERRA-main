#!/usr/bin/env python
"""Decouple-and-calibrate TRM inference (prototype, A/B against run_with_trm.py).

Two modes:

  --mode fit    Run over the TRAIN split with the bounded-impact prompt, collect
                (impact * rolling_volatility, true_residual) pairs, fit the affine
                calibration  residual = k*(impact*vol) + b  by OLS, and write
                calibration.json (+ fit_report.json, + per-window impact rows).

  --mode infer  Run over val/test with the SAME bounded-impact prompt, load
                calibration.json, and emit predictions_trm_calibrated.jsonl whose
                ``prediction`` field is the calibrated residual — drop-in for
                evaluate_predictions.py (compare head-to-head with the raw-residual
                predictions_trm.jsonl).

Retrieval, embedding, memory loading, and the temporal-safety gate are reused from
run_with_trm.py so the only difference under test is raw-residual vs impact+calibration.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from reasoner.core.llm_providers import (
    add_llm_arguments,
    call_chat_completion,
    resolve_llm_config,
    warn_if_missing_api_key,
)
from reasoner.calibration.impact_calibration import (
    apply_calibration,
    build_impact_prompt,
    calibration_kb,
    fit_calibration,
    load_calibration,
    rolling_volatility,
    save_calibration,
    validate_impact_obj,
)
from reasoner.inference.run_with_trm import (
    _atomic_write_text,
    _ensure_dir,
    _ensure_parent_dir,
    _fail_record,
    _format_memory_numeric_lines,
    _iter_jsonl,
    _load_existing_success_window_ids,
    _parse_first_json_obj,
    _round_list,
    _word_truncate,
    build_query_text_from_residual,
    call_embedding,
    is_temporally_valid,
    load_trm_memory_for_embedding,
    retrieve_topk_by_embedding,
    select_eval_records,
)


def _to_float_list(xs: Any, want_len: Optional[int] = None) -> Optional[List[float]]:
    if not isinstance(xs, list):
        return None
    out: List[float] = []
    for x in xs:
        try:
            fx = float(x)
        except (TypeError, ValueError):
            return None
        out.append(fx)
    if want_len is not None and len(out) != int(want_len):
        return None
    return out


def select_train_records(records: List[Dict[str, Any]], *, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    cand = [r for r in records if str(r.get("split") or "").strip().lower() == "train"]
    cand = sorted(cand, key=lambda r: str(r.get("anchor_date") or ""))
    if limit is not None:
        cand = cand[: int(limit)]
    return cand


def _embed_query(rec: Dict[str, Any], *, args, emb_key: Optional[str], mem_dim: int) -> Tuple[Optional[List[float]], Optional[str], int]:
    query_text = build_query_text_from_residual(rec, max_words=220)
    qemb: Optional[List[float]] = None
    emb_err: Optional[str] = None
    emb_retry = 0
    for attempt in range(int(args.embedding_max_retries) + 1):
        emb_retry = attempt
        try:
            qemb, _ = call_embedding(
                api_url=str(args.embedding_api_url),
                api_key=emb_key,
                model=str(args.embedding_model),
                text=query_text,
                timeout_s=int(args.embedding_timeout_s),
            )
            if len(qemb) != mem_dim:
                raise ValueError(f"query embedding dim {len(qemb)} != memory dim {mem_dim}")
            return qemb, None, emb_retry
        except Exception as e:
            emb_err = str(e)
            qemb = None
            if attempt < int(args.embedding_max_retries):
                time.sleep(max(0.0, float(args.embedding_sleep_seconds)))
    return None, emb_err or "embedding_failed", emb_retry


def _retrieve(rec: Dict[str, Any], *, qemb: List[float], mem_rows: List[Dict[str, Any]], H: int, args) -> Tuple[List[Dict[str, Any]], List[float]]:
    if bool(args.temporal_safe):
        valid_rows = [m for m in mem_rows if is_temporally_valid(m, rec, H)]
    else:
        valid_rows = list(mem_rows)
    top = retrieve_topk_by_embedding(query_embedding=qemb, memory_rows=valid_rows, top_k=int(args.top_k))
    idxs = [i for i, _ in top]
    scores = [s for _, s in top]
    retrieved = [valid_rows[i] for i in idxs if 0 <= i < len(valid_rows)]
    return retrieved, scores


def _call_impact_llm(
    prompt: str, *, api_url: str, api_key: Optional[str], model_id: str, H: int, args
) -> Tuple[Optional[Dict[str, Any]], str, Optional[str], str, int]:
    """Returns (normalized_impact_obj | None, raw_text, err | None, stage, retry_count)."""
    raw_text = ""
    parsed_err: Optional[str] = None
    fail_stage = "llm_call"
    for attempt in range(int(args.max_retries) + 1):
        try:
            raw_text, _ = call_chat_completion(
                api_url=api_url,
                api_key=api_key,
                model=model_id,
                prompt=prompt,
                max_tokens=int(args.max_tokens),
                temperature=float(args.temperature),
                timeout_s=int(args.timeout_s),
            )
        except (HTTPError, URLError, TimeoutError) as e:
            parsed_err, fail_stage = f"http_error:{e}", "llm_call"
            time.sleep(max(0.0, float(args.sleep_seconds)))
            continue
        except Exception as e:
            parsed_err, fail_stage = f"exception:{e}", "llm_call"
            time.sleep(max(0.0, float(args.sleep_seconds)))
            continue

        obj, jerr = _parse_first_json_obj(raw_text)
        if jerr is not None or obj is None:
            parsed_err, fail_stage = jerr or "parse_error", "parse"
            time.sleep(max(0.0, float(args.sleep_seconds)))
            continue
        norm, verr = validate_impact_obj(obj, prediction_length=H)
        if verr is not None or norm is None:
            parsed_err, fail_stage = verr or "invalid_output", "validate"
            time.sleep(max(0.0, float(args.sleep_seconds)))
            continue
        return norm, raw_text, None, "ok", attempt
    return None, raw_text, parsed_err or "unknown_failure", fail_stage, int(args.max_retries)


def _build_prompt_for(rec: Dict[str, Any], *, retrieved, scores, vol: float, args) -> str:
    return build_impact_prompt(
        rec,
        retrieved=retrieved,
        scores=scores,
        rolling_vol=vol,
        format_memory_numeric_lines=_format_memory_numeric_lines,
        round_list=_round_list,
        word_truncate=_word_truncate,
        round_prices=int(args.round_prices),
        max_summary_words=int(args.max_summary_words),
    )


def run_fit(args, *, llm_cfg, emb_key, mem_rows, mem_dim, residual_recs) -> int:
    out_dir = str(args.output_dir)
    _ensure_dir(out_dir)
    out_impact = os.path.join(out_dir, "impact_predictions_train.jsonl")
    out_calib = str(args.calibration_path) or os.path.join(out_dir, "calibration.json")
    out_report = os.path.join(out_dir, "fit_report.json")
    _ensure_parent_dir(out_impact)
    _ensure_parent_dir(out_calib)

    train_recs = select_train_records(residual_recs, limit=int(args.limit) if args.limit is not None else None)
    logging.info("fit: selected train records=%s", len(train_recs))

    pairs: List[Tuple[float, float, int]] = []
    impact_rows: List[Dict[str, Any]] = []
    ok_n = fail_n = 0

    for rec in train_recs:
        wid = rec.get("window_id")
        if not (isinstance(wid, str) and wid.strip()):
            continue
        try:
            H = int(rec.get("prediction_length"))
        except Exception:
            fail_n += 1
            continue

        fv = _to_float_list(rec.get("future_values"), want_len=H)
        bp = _to_float_list(rec.get("baseline_prediction"), want_len=H)
        if fv is None or bp is None:
            fail_n += 1
            continue
        true_residual = [fv[i] - bp[i] for i in range(H)]
        vol = rolling_volatility(rec.get("historical_prices"), rec.get("last_price"))

        qemb, emb_err, _ = _embed_query(rec, args=args, emb_key=emb_key, mem_dim=mem_dim)
        if qemb is None:
            logging.warning("fit: embedding failed window_id=%s err=%s", wid, emb_err)
            fail_n += 1
            continue
        retrieved, scores = _retrieve(rec, qemb=qemb, mem_rows=mem_rows, H=H, args=args)
        prompt = _build_prompt_for(rec, retrieved=retrieved, scores=scores, vol=vol, args=args)

        norm, raw_text, err, stage, retries = _call_impact_llm(
            prompt, api_url=llm_cfg.api_url, api_key=llm_cfg.api_key, model_id=str(llm_cfg.model), H=H, args=args
        )
        if norm is None:
            logging.warning("fit: llm failed window_id=%s stage=%s err=%s", wid, stage, err)
            fail_n += 1
            continue

        impact = norm["event_impact_score"]
        for h in range(H):
            pairs.append((impact[h] * vol, true_residual[h], h))

        impact_rows.append(
            {
                "window_id": wid,
                "anchor_date": rec.get("anchor_date"),
                "split": "train",
                "prediction_length": H,
                "event_impact_score": impact,
                "rolling_volatility": vol,
                "true_residual": true_residual,
                "direction": norm["direction"],
                "confidence": norm["confidence"],
                "reasoning": norm["reasoning"],
                "retrieved_memory_ids": [m.get("memory_id") for m in retrieved],
                "retrieved_scores": scores,
                "model": str(llm_cfg.model),
                "success": True,
            }
        )
        ok_n += 1
        if ok_n % 50 == 0:
            logging.info("fit: progress ok=%s fail=%s pairs=%s", ok_n, fail_n, len(pairs))
        time.sleep(max(0.0, float(args.sleep_seconds)))

    if not pairs:
        raise SystemExit("fit: no (impact, residual) pairs collected; cannot fit calibration.")

    H0 = int(train_recs[0].get("prediction_length")) if train_recs else 1
    calib = fit_calibration(
        pairs,
        horizon=H0,
        fit_intercept=bool(args.fit_intercept),
        per_horizon=bool(args.per_horizon),
    )
    calib.update(
        {
            "provider": str(llm_cfg.provider),
            "model": str(llm_cfg.model),
            "embedding_model": str(args.embedding_model),
            "top_k": int(args.top_k),
            "temporal_safe": bool(args.temporal_safe),
            "n_train_windows_ok": ok_n,
            "n_train_windows_failed": fail_n,
            "built_at": time.time(),
        }
    )

    with open(out_impact, "w", encoding="utf-8", newline="\n") as f:
        for r in impact_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    save_calibration(out_calib, calib)
    _atomic_write_text(out_report, json.dumps(calib, ensure_ascii=False, indent=2) + "\n")

    logging.info(
        "fit done: ok=%s fail=%s pairs=%s | residual MAE before=%.6f after=%.6f | calibration=%s",
        ok_n, fail_n, len(pairs),
        calib.get("train_residual_mae_before", float("nan")),
        calib.get("train_residual_mae_after", float("nan")),
        out_calib,
    )
    return 0


def run_infer(args, *, llm_cfg, emb_key, mem_rows, mem_dim, residual_recs) -> int:
    out_dir = str(args.output_dir)
    _ensure_dir(out_dir)
    out_pred = os.path.join(out_dir, "predictions_trm_calibrated.jsonl")
    out_fail = os.path.join(out_dir, "failed_trm_calibrated.jsonl")
    out_sum = os.path.join(out_dir, "run_summary.json")
    _ensure_parent_dir(out_pred)
    _ensure_parent_dir(out_fail)

    calib = load_calibration(str(args.calibration_path))
    logging.info("infer: loaded calibration per_horizon=%s fit_intercept=%s", calib.get("per_horizon"), calib.get("fit_intercept"))

    eval_recs = select_eval_records(residual_recs, split=str(args.split), tail_ratio=float(args.tail_ratio))
    logging.info("infer: selected eval records=%s split=%s tail_ratio=%s", len(eval_recs), str(args.split), float(args.tail_ratio))

    done = _load_existing_success_window_ids(out_pred, model_filter=str(llm_cfg.model)) if (args.resume and os.path.exists(out_pred)) else set()
    ok_n = fail_n = seen_n = 0

    with open(out_pred, "a", encoding="utf-8", newline="\n") as fout, open(out_fail, "a", encoding="utf-8", newline="\n") as fbad:
        for rec in eval_recs:
            if args.limit is not None and seen_n >= int(args.limit):
                break
            wid = rec.get("window_id")
            if not (isinstance(wid, str) and wid.strip()) or wid in done:
                continue
            try:
                H = int(rec.get("prediction_length"))
            except Exception:
                continue

            vol = rolling_volatility(rec.get("historical_prices"), rec.get("last_price"))
            baseline = _to_float_list(rec.get("baseline_prediction")) or []

            qemb, emb_err, emb_retry = _embed_query(rec, args=args, emb_key=emb_key, mem_dim=mem_dim)
            if qemb is None:
                fbad.write(json.dumps(_fail_record(window_id=wid, anchor_date=rec.get("anchor_date"), split=rec.get("split"), error=emb_err or "embedding_failed", stage="embedding", retry_count=emb_retry, model=str(llm_cfg.model)), ensure_ascii=False) + "\n")
                fbad.flush()
                fail_n += 1
                seen_n += 1
                continue

            retrieved, scores = _retrieve(rec, qemb=qemb, mem_rows=mem_rows, H=H, args=args)
            prompt = _build_prompt_for(rec, retrieved=retrieved, scores=scores, vol=vol, args=args)

            if args.dry_run_prompt:
                print(prompt)
                print("\n" + ("-" * 80) + "\n")
                seen_n += 1
                continue

            norm, raw_text, err, stage, retries = _call_impact_llm(
                prompt, api_url=llm_cfg.api_url, api_key=llm_cfg.api_key, model_id=str(llm_cfg.model), H=H, args=args
            )
            if norm is None:
                fbad.write(json.dumps(_fail_record(window_id=wid, anchor_date=rec.get("anchor_date"), split=rec.get("split"), error=err or "unknown_failure", stage=stage, raw_response=raw_text, retry_count=retries, model=str(llm_cfg.model)), ensure_ascii=False) + "\n")
                fbad.flush()
                fail_n += 1
                seen_n += 1
                continue

            impact = norm["event_impact_score"]
            # Per-horizon (k, b) so per_horizon calibrations apply correctly.
            residual = [
                apply_calibration([impact[h]], vol, *calibration_kb(calib, h))[0]
                for h in range(H)
            ]

            out: Dict[str, Any] = {
                "window_id": wid,
                "anchor_date": rec.get("anchor_date") if isinstance(rec.get("anchor_date"), str) else None,
                "split": rec.get("split") if isinstance(rec.get("split"), str) else None,
                "task": "predict_event_residual",
                "prediction_length": H,
                "baseline_model": rec.get("baseline_model"),
                "baseline_prediction": baseline,
                "prediction": residual,  # calibrated residual -> drop-in for evaluate_predictions.py
                "event_impact_score": impact,
                "rolling_volatility": vol,
                "calibration": {"per_horizon": calib.get("per_horizon"), "fit_intercept": calib.get("fit_intercept")},
                "direction": norm["direction"],
                "confidence": norm["confidence"],
                "reasoning": norm["reasoning"],
                "retrieval_mode": "embedding",
                "prediction_mode": "impact_calibrated",
                "embedding_model": str(args.embedding_model),
                "retrieved_memory_ids": [m.get("memory_id") for m in retrieved],
                "retrieved_scores": scores,
                "retrieved_corrections": [m.get("correction") for m in retrieved],
                "text_availability": str(rec.get("text_availability") or "").strip().lower() or "unknown",
                "success": True,
                "model": str(llm_cfg.model),
                "retry_count": retries,
                "raw_response": raw_text,
            }
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            fout.flush()
            ok_n += 1
            done.add(wid)
            seen_n += 1
            time.sleep(max(0.0, float(args.sleep_seconds)))

    summary = {
        "mode": "infer",
        "input_path": os.path.abspath(str(args.input_path)),
        "trm_memory_path": os.path.abspath(str(args.trm_memory_path)),
        "calibration_path": os.path.abspath(str(args.calibration_path)),
        "output_dir": os.path.abspath(out_dir),
        "split": str(args.split),
        "tail_ratio": float(args.tail_ratio),
        "top_k": int(args.top_k),
        "provider": str(llm_cfg.provider),
        "model": str(llm_cfg.model),
        "prediction_mode": "impact_calibrated",
        "success": ok_n,
        "failed": fail_n,
        "ended_at": time.time(),
    }
    _atomic_write_text(out_sum, json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    logging.info("infer done success=%s failed=%s output_dir=%s", ok_n, fail_n, os.path.abspath(out_dir))
    return 0


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    p = argparse.ArgumentParser(description="Decouple-and-calibrate TRM inference (impact score + learned volatility scaling).")
    p.add_argument("--mode", required=True, choices=["fit", "infer"])
    p.add_argument("--input_path", required=True, help="reasoner_with_baseline_h{H}.jsonl (fit reads train; infer reads val/test).")
    p.add_argument("--trm_memory_path", default="TRM_output/memory/trm_memory.jsonl")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--calibration_path", default="", help="fit: where to write calibration.json (default output_dir/calibration.json). infer: required path to read.")
    add_llm_arguments(p, default_provider="deepseek")
    p.add_argument("--split", default="test", choices=["val", "test", "all"], help="infer only.")
    p.add_argument("--tail_ratio", type=float, default=0.3, help="infer only.")
    p.add_argument("--top_k", type=int, default=5)
    p.add_argument("--round_prices", type=int, default=2)
    p.add_argument("--max_summary_words", type=int, default=80)
    p.add_argument("--max_tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max_retries", type=int, default=3)
    p.add_argument("--sleep_seconds", type=float, default=0.5)
    p.add_argument("--timeout_s", type=int, default=60)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--dry_run_prompt", action="store_true")
    # calibration shape
    p.add_argument("--fit_intercept", action=argparse.BooleanOptionalAction, default=True, help="fit only.")
    p.add_argument("--per_horizon", action=argparse.BooleanOptionalAction, default=False, help="fit only: separate k,b per horizon index.")
    # embeddings
    p.add_argument("--embedding_api_url", default="http://127.0.0.1:11434/v1/embeddings")
    p.add_argument("--embedding_api_key", default=None)
    p.add_argument("--embedding_model", default="qwen3-embedding:4b")
    p.add_argument("--embedding_max_retries", type=int, default=2)
    p.add_argument("--embedding_sleep_seconds", type=float, default=0.4)
    p.add_argument("--embedding_timeout_s", type=int, default=120)
    p.add_argument("--temporal_safe", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    if args.mode == "infer" and not str(args.calibration_path).strip():
        raise SystemExit("--calibration_path is required for --mode infer")
    if args.mode == "fit" and not str(args.calibration_path).strip():
        args.calibration_path = os.path.join(str(args.output_dir), "calibration.json")

    llm_cfg = resolve_llm_config(provider=str(args.provider), model=args.model, api_url=args.api_url, api_key=args.api_key)
    warn_if_missing_api_key(llm_cfg, context=f"TRM calibrated {args.mode}")
    emb_key = args.embedding_api_key or os.environ.get("EMBEDDING_API_KEY") or os.environ.get("QWEN_API_KEY")

    mem_rows, mem_dim, mem_warns = load_trm_memory_for_embedding(str(args.trm_memory_path), cli_embedding_model=str(args.embedding_model))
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

    if args.mode == "fit":
        return run_fit(args, llm_cfg=llm_cfg, emb_key=emb_key, mem_rows=mem_rows, mem_dim=mem_dim, residual_recs=residual_recs)
    return run_infer(args, llm_cfg=llm_cfg, emb_key=emb_key, mem_rows=mem_rows, mem_dim=mem_dim, residual_recs=residual_recs)


if __name__ == "__main__":
    raise SystemExit(main())
