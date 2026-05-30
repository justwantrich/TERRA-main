#!/usr/bin/env python
"""
Train numerical time-series baselines with NeuralForecast (journal experiment).

Default models: NHITS, PatchTST, iTransformer, TimesNet, DLinear
Default horizons: H = 1,2,3,4,5
Metrics (per split val/test/all): MAE, RMSE, MAPE, RMSLE, UI, IA

Outputs under --output_dir (default: result-baseline/):
  baseline_predictions_h{H}.jsonl
  baseline_metrics_h{H}.csv
  baseline_metrics_all.csv
  baseline_summary_h{H}.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

JOURNAL_MODELS = ["NHITS", "PatchTST", "iTransformer", "TimesNet", "DLinear"]
METRIC_NAMES = ["mae", "rmse", "mape_pct", "rmsle", "ui", "ia"]


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)


def _atomic_write_text(path: str, text: str) -> None:
    _ensure_parent_dir(path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_write_csv(path: str, df: pd.DataFrame) -> None:
    _ensure_parent_dir(path)
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    _ensure_parent_dir(path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _nan() -> float:
    return float("nan")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """MAE, RMSE, MAPE (%), RMSLE, UI, IA on aligned finite points."""
    pairs = [
        (float(t), float(p))
        for t, p in zip(y_true.reshape(-1), y_pred.reshape(-1))
        if math.isfinite(float(t)) and math.isfinite(float(p))
    ]
    n = len(pairs)
    if n == 0:
        return {"n_points": 0}

    yt = [t for t, _ in pairs]
    yp = [p for _, p in pairs]
    errs = [p - t for t, p in pairs]
    abs_errs = [abs(e) for e in errs]
    sq_errs = [e * e for e in errs]

    mae = sum(abs_errs) / n
    rmse = math.sqrt(sum(sq_errs) / n)

    ape: List[float] = []
    for t, e in zip(yt, abs_errs):
        if abs(t) > 1e-12:
            ape.append(e / abs(t) * 100.0)
    mape = sum(ape) / len(ape) if ape else _nan()

    log_sq: List[float] = []
    for t, p in pairs:
        if t + 1.0 > 0.0 and p + 1.0 > 0.0:
            d = math.log(t + 1.0) - math.log(p + 1.0)
            log_sq.append(d * d)
    rmsle = math.sqrt(sum(log_sq) / len(log_sq)) if log_sq else _nan()

    sum_y2 = sum(t * t for t in yt)
    sum_p2 = sum(p * p for p in yp)
    denom_ui = math.sqrt(sum_y2) + math.sqrt(sum_p2)
    ui = math.sqrt(sum(sq_errs)) / denom_ui if denom_ui > 1e-12 else _nan()

    y_bar = sum(yt) / n
    ia_num = sum(abs_errs)
    ia_den = sum(abs(t - y_bar) + abs(p - y_bar) for t, p in pairs)
    ia = 1.0 - ia_num / ia_den if ia_den > 1e-12 else _nan()

    return {
        "n_points": n,
        "mae": mae,
        "rmse": rmse,
        "mape_pct": mape,
        "rmsle": rmsle,
        "ui": ui,
        "ia": ia,
    }


def _metrics_from_pairs(pairs: List[Tuple[np.ndarray, np.ndarray]]) -> Dict[str, Any]:
    if not pairs:
        return {"n_points": 0}
    y_true = np.concatenate([p[0] for p in pairs])
    y_pred = np.concatenate([p[1] for p in pairs])
    return compute_metrics(y_true, y_pred)


def _read_price_csv(
    price_csv: str,
    *,
    date_col: str,
    value_col: str,
    unique_id: str,
) -> pd.DataFrame:
    df = pd.read_csv(price_csv)
    cols_lower = {c.lower(): c for c in df.columns}
    if date_col.lower() not in cols_lower:
        raise ValueError(f"price_csv missing date_col={date_col}. Found: {list(df.columns)[:20]}")
    if value_col.lower() not in cols_lower:
        raise ValueError(f"price_csv missing value_col={value_col}. Found: {list(df.columns)[:20]}")

    dc = cols_lower[date_col.lower()]
    vc = cols_lower[value_col.lower()]

    out = df[[dc, vc]].copy()
    out = out.rename(columns={dc: "ds", vc: "y"})
    out["ds"] = pd.to_datetime(out["ds"], errors="coerce")
    out["y"] = pd.to_numeric(out["y"], errors="coerce")
    out = out.dropna(subset=["ds", "y"]).sort_values("ds").reset_index(drop=True)
    out["unique_id"] = unique_id
    return out[["unique_id", "ds", "y"]]


def _time_split(
    df: pd.DataFrame, *, train_ratio: float, val_ratio: float
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not (0 < train_ratio < 1) or not (0 <= val_ratio < 1):
        raise ValueError("train_ratio/val_ratio must be within (0,1)")
    n = len(df)
    n_train = max(1, int(math.floor(n * train_ratio)))
    n_val = max(0, int(math.floor(n * val_ratio)))
    n_test = n - n_train - n_val
    if n_test <= 0:
        n_test = 1
        if n_val > 0:
            n_val -= 1
        else:
            n_train -= 1

    train = df.iloc[:n_train].copy()
    val = df.iloc[n_train : n_train + n_val].copy()
    test = df.iloc[n_train + n_val :].copy()
    return train, val, test


def _load_window_id_map(window_id_path: str) -> Dict[str, str]:
    if not window_id_path or not os.path.exists(window_id_path):
        return {}
    m: Dict[str, str] = {}
    with open(window_id_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            wid = obj.get("window_id")
            ad = obj.get("anchor_date")
            if isinstance(wid, str) and wid and isinstance(ad, str) and ad and ad not in m:
                m[ad] = wid
    return m


def _resolve_model_name(name: str) -> str:
    canonical = {
        "nhits": "NHITS",
        "patchtst": "PatchTST",
        "itransformer": "iTransformer",
        "timesnet": "TimesNet",
        "dlinear": "DLinear",
        # legacy aliases (optional)
        "nlinear": "NLinear",
        "tft": "TFT",
        "tsmixer": "TSMixer",
    }
    key = name.strip().lower()
    if key not in canonical:
        allowed = ", ".join(sorted(set(canonical.keys())))
        raise ValueError(f"Unsupported model: {name}. Allowed: {allowed}")
    return canonical[key]


def _trainer_kwargs(device: str, output_dir: str) -> Dict[str, Any]:
    """Lightning trainer options: GPU when available; no checkpoint/logger clutter."""
    kw: Dict[str, Any] = {
        "enable_checkpointing": False,
        "logger": False,
        "enable_progress_bar": False,
        "enable_model_summary": False,
    }
    dev = str(device or "auto").strip().lower()
    if dev == "auto":
        try:
            import torch

            dev = "gpu" if torch.cuda.is_available() else "cpu"
        except Exception:
            dev = "cpu"
    if dev in ("gpu", "cuda"):
        kw["accelerator"] = "gpu"
        kw["devices"] = 1
    else:
        kw["accelerator"] = "cpu"
        kw["devices"] = 1
    # keep any lightning artifacts under output_dir if created
    kw["default_root_dir"] = os.path.join(output_dir, "_lightning")
    return kw


def _build_nf_models(
    model_names: List[str],
    *,
    h: int,
    input_size: int,
    max_steps: int,
    random_seed: int,
    trainer_kwargs: Dict[str, Any],
):
    from neuralforecast.models import DLinear, NHITS, PatchTST, TimesNet, iTransformer

    tk = dict(trainer_kwargs)
    common = dict(h=h, input_size=input_size, max_steps=max_steps, random_seed=random_seed, **tk)

    factories = {
        "DLinear": lambda: DLinear(**common),
        "NHITS": lambda: NHITS(**common),
        "PatchTST": lambda: PatchTST(**common),
        "iTransformer": lambda: iTransformer(**common, n_series=1),
        "TimesNet": lambda: TimesNet(**common),
    }

    built = []
    for name in model_names:
        if name not in factories:
            raise ValueError(
                f"Model {name} is recognized but not wired in this script. "
                f"Journal set: {JOURNAL_MODELS}"
            )
        built.append(factories[name]())
    return built


@dataclass
class ModelResult:
    model_name: str
    rows: List[Dict[str, Any]]
    metrics_by_split: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    error: Optional[str] = None


def run_one_model(
    *,
    model_name: str,
    train_df: pd.DataFrame,
    full_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    h: int,
    input_size: int,
    max_steps: int,
    random_seed: int,
    freq: str,
    window_id_map: Dict[str, str],
    predict_splits: str,
    device: str,
    output_dir: str,
) -> ModelResult:
    from neuralforecast import NeuralForecast

    try:
        tk = _trainer_kwargs(device, output_dir)
        models = _build_nf_models(
            [model_name],
            h=h,
            input_size=input_size,
            max_steps=max_steps,
            random_seed=random_seed,
            trainer_kwargs=tk,
        )
        nf = NeuralForecast(models=models, freq=freq)

        predict_splits_norm = str(predict_splits or "val_test").strip().lower()
        fit_df = train_df if predict_splits_norm == "val_test" else full_df
        nf.fit(df=fit_df)

        split_by_anchor_date: Dict[str, str] = {}
        for d in train_df["ds"].tolist():
            split_by_anchor_date[pd.Timestamp(d).date().isoformat()] = "train"
        for d in val_df["ds"].tolist():
            split_by_anchor_date[pd.Timestamp(d).date().isoformat()] = "val"
        for d in test_df["ds"].tolist():
            split_by_anchor_date[pd.Timestamp(d).date().isoformat()] = "test"

        rows: List[Dict[str, Any]] = []
        pairs_by_split: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {
            "val": [],
            "test": [],
            "all": [],
        }
        if predict_splits_norm == "all":
            pairs_by_split["train"] = []

        if predict_splits_norm == "val_test":
            test_size = int(len(val_df) + len(test_df))
            cv = nf.cross_validation(
                df=full_df,
                n_windows=None,
                step_size=1,
                val_size=0,
                test_size=test_size,
                refit=False,
            )
        elif predict_splits_norm == "all":
            cv = nf.predict_insample(step_size=1)
        else:
            raise ValueError(f"Unsupported predict_splits={predict_splits}. Use val_test or all.")

        model_col = model_name
        if model_col not in cv.columns:
            for c in cv.columns:
                if str(c).lower() == model_name.lower():
                    model_col = c
                    break

        cv = cv.copy()
        cv["cutoff"] = pd.to_datetime(cv["cutoff"], errors="coerce")
        cv["ds"] = pd.to_datetime(cv["ds"], errors="coerce")
        cv = cv.dropna(subset=["cutoff", "ds"])

        for cutoff, g in cv.groupby("cutoff", sort=True):
            g = g.sort_values("ds")
            if model_col not in g.columns:
                continue
            pred_vals = g[model_col].to_numpy(dtype=float)
            y_vals = g["y"].to_numpy(dtype=float) if "y" in g.columns else None
            if len(pred_vals) != int(h):
                continue
            if y_vals is None or len(y_vals) != int(h):
                continue

            ad_iso = pd.Timestamp(cutoff).date().isoformat()
            split = split_by_anchor_date.get(ad_iso)
            allowed_splits = ("train", "val", "test") if predict_splits_norm == "all" else ("val", "test")
            if split not in allowed_splits:
                continue

            rows.append(
                {
                    "window_id": window_id_map.get(ad_iso),
                    "anchor_date": ad_iso,
                    "split": split,
                    "model": model_name,
                    "h": int(h),
                    "input_size": int(input_size),
                    "baseline_prediction": pred_vals.tolist(),
                    "target_values": y_vals.tolist(),
                }
            )
            pair = (y_vals.astype(float), pred_vals.astype(float))
            pairs_by_split[split].append(pair)
            pairs_by_split["all"].append(pair)

        metrics_by_split: Dict[str, Dict[str, Any]] = {}
        metric_splits = ("train", "val", "test", "all") if predict_splits_norm == "all" else ("val", "test", "all")
        for sp in metric_splits:
            metrics_by_split[sp] = _metrics_from_pairs(pairs_by_split.get(sp, []))

        return ModelResult(model_name=model_name, rows=rows, metrics_by_split=metrics_by_split, error=None)
    except Exception as e:
        return ModelResult(model_name=model_name, rows=[], metrics_by_split={}, error=str(e))


def _cleanup_artifacts(output_dir: str) -> None:
    """Remove transient Lightning logs under output_dir."""
    import shutil

    for name in ("_lightning", "lightning_logs"):
        p = os.path.join(output_dir, name)
        if os.path.isdir(p):
            try:
                shutil.rmtree(p)
            except Exception:
                pass


def _derive_paths(output_dir: str, h: int) -> Tuple[str, str, str, str]:
    pred_path = os.path.join(output_dir, f"baseline_predictions_h{h}.jsonl")
    metrics_path = os.path.join(output_dir, f"baseline_metrics_h{h}.csv")
    summary_path = os.path.join(output_dir, f"baseline_summary_h{h}.json")
    skipped_path = os.path.join(output_dir, f"skipped_baseline_h{h}.csv")
    return pred_path, metrics_path, summary_path, skipped_path


def _metrics_rows_from_result(model_name: str, h: int, res: ModelResult) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for split, m in res.metrics_by_split.items():
        if split not in ("val", "test", "all"):
            continue
        row: Dict[str, Any] = {"model": model_name, "h": int(h), "split": split}
        row.update(m)
        out.append(row)
    return out


def _best_model_by_split(metrics_rows: List[Dict[str, Any]], *, split: str, metric: str = "rmse") -> Optional[str]:
    best_name = None
    best_val = None
    for r in metrics_rows:
        if r.get("split") != split:
            continue
        v = r.get(metric)
        if v is None or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            continue
        if best_val is None or float(v) < float(best_val):
            best_val = float(v)
            best_name = r.get("model")
    return best_name


def main() -> int:
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    os.environ.setdefault("RICH_DISABLE", "1")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    default_price = os.path.join(
        repo_root,
        "data",
        "aligned_futures_articles_upto_2026-01-16_preprocessed_with_myr_cols_next_to_price.csv",
    )
    default_out = os.path.join(repo_root, "result-baseline")

    p = argparse.ArgumentParser(
        description="Journal baselines: NHITS, PatchTST, iTransformer, TimesNet, DLinear; H=1..5; 6 metrics."
    )
    p.add_argument("--price_csv", default=default_price, help="Raw price CSV path.")
    p.add_argument(
        "--output_dir",
        default=default_out,
        help="Output directory (default: result-baseline/).",
    )
    p.add_argument(
        "--output_path",
        default=None,
        help="Legacy: base path for predictions; ignored if --output_dir is used.",
    )
    p.add_argument("--date_col", default="date")
    p.add_argument("--value_col", default="Price_num")
    p.add_argument("--unique_id", default="palm_oil")
    p.add_argument("--h", type=int, default=1)
    p.add_argument("--h_list", default="1,2,3,4,5", help="Horizons, e.g. 1,2,3,4,5")
    p.add_argument("--input_size", type=int, default=20)
    p.add_argument(
        "--model",
        default="nhits,patchtst,itransformer,timesnet,dlinear",
        help="Comma-separated: nhits,patchtst,itransformer,timesnet,dlinear",
    )
    p.add_argument("--train_ratio", type=float, default=0.7)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--predict_splits", default="val_test", choices=["val_test", "all"])
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--random_seed", type=int, default=42)
    p.add_argument("--freq", default="D")
    p.add_argument("--window_id_path", default=None)
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "gpu", "cuda", "cpu"],
        help="Training device (auto: use GPU if available).",
    )
    args = p.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    output_dir = os.path.abspath(str(args.output_dir))
    os.makedirs(output_dir, exist_ok=True)
    _cleanup_artifacts(output_dir)

    try:
        import torch

        use_gpu = str(args.device).lower() in ("auto", "gpu", "cuda") and torch.cuda.is_available()
        if use_gpu:
            logging.info("GPU: %s (%s)", torch.cuda.get_device_name(0), torch.__version__)
        else:
            logging.info("Device: CPU (%s)", torch.__version__)
    except Exception:
        logging.info("Device: %s", args.device)

    if not os.path.isfile(str(args.price_csv)):
        raise SystemExit(f"price_csv not found: {args.price_csv}")

    df = _read_price_csv(
        str(args.price_csv),
        date_col=args.date_col,
        value_col=args.value_col,
        unique_id=args.unique_id,
    )
    train_df, val_df, test_df = _time_split(
        df, train_ratio=float(args.train_ratio), val_ratio=float(args.val_ratio)
    )
    logging.info(
        "sizes: total=%s train=%s val=%s test=%s", len(df), len(train_df), len(val_df), len(test_df)
    )

    window_id_map = _load_window_id_map(args.window_id_path) if args.window_id_path else {}

    model_names_norm = [_resolve_model_name(m) for m in str(args.model).split(",") if m.strip()]

    hs: List[int] = []
    if args.h_list:
        for part in str(args.h_list).split(","):
            part = part.strip()
            if part:
                hs.append(int(part))
    else:
        hs = [int(args.h)]
    hs = sorted(set(hs))
    if not hs:
        raise ValueError("No horizons to run (empty --h_list)")

    all_metrics_rows: List[Dict[str, Any]] = []
    run_errors: List[Dict[str, Any]] = []

    for h_i in hs:
        logging.info("==== horizon h=%s ====", h_i)
        all_rows_i: List[Dict[str, Any]] = []
        metrics_rows_i: List[Dict[str, Any]] = []
        errors_i: List[Dict[str, Any]] = []

        for mn in model_names_norm:
            logging.info("train model=%s h=%s", mn, h_i)
            res = run_one_model(
                model_name=mn,
                train_df=train_df,
                full_df=df,
                val_df=val_df,
                test_df=test_df,
                h=int(h_i),
                input_size=int(args.input_size),
                max_steps=int(args.max_steps),
                random_seed=int(args.random_seed),
                freq=str(args.freq),
                window_id_map=window_id_map,
                predict_splits=str(args.predict_splits),
                device=str(args.device),
                output_dir=output_dir,
            )
            if res.error:
                logging.error("failed model=%s h=%s: %s", mn, h_i, res.error)
                errors_i.append({"model": mn, "h": int(h_i), "error": res.error})
                run_errors.append(errors_i[-1])
                continue

            all_rows_i.extend(res.rows)
            mrows = _metrics_rows_from_result(mn, h_i, res)
            metrics_rows_i.extend(mrows)
            all_metrics_rows.extend(mrows)

            for sp in ("val", "test"):
                m = res.metrics_by_split.get(sp, {})
                logging.info(
                    "%s h=%s split=%s: MAE=%.4f RMSE=%.4f MAPE=%.4f RMSLE=%.4f UI=%.4f IA=%.4f (n=%s)",
                    mn,
                    h_i,
                    sp,
                    float(m.get("mae", float("nan"))),
                    float(m.get("rmse", float("nan"))),
                    float(m.get("mape_pct", float("nan"))),
                    float(m.get("rmsle", float("nan"))),
                    float(m.get("ui", float("nan"))),
                    float(m.get("ia", float("nan"))),
                    m.get("n_points"),
                )

        pred_path, metrics_path, summary_path, skipped_path = _derive_paths(output_dir, h_i)
        _write_jsonl(pred_path, all_rows_i)
        _atomic_write_csv(metrics_path, pd.DataFrame(metrics_rows_i))

        summary = {
            "h": int(h_i),
            "input_size": int(args.input_size),
            "train_size": int(len(train_df)),
            "val_size": int(len(val_df)),
            "test_size": int(len(test_df)),
            "total_size": int(len(df)),
            "models_ran": model_names_norm,
            "metrics": METRIC_NAMES,
            "best_model_val_rmse": _best_model_by_split(metrics_rows_i, split="val", metric="rmse"),
            "best_model_test_rmse": _best_model_by_split(metrics_rows_i, split="test", metric="rmse"),
            "errors": errors_i,
            "price_csv": os.path.abspath(str(args.price_csv)),
            "output_dir": output_dir,
        }
        _atomic_write_text(summary_path, json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

        if args.window_id_path:
            skipped = [
                {"anchor_date": r.get("anchor_date"), "model": r.get("model")}
                for r in all_rows_i
                if r.get("window_id") is None
            ]
            _atomic_write_csv(
                skipped_path,
                pd.DataFrame(skipped).drop_duplicates()
                if skipped
                else pd.DataFrame(columns=["anchor_date", "model"]),
            )

        logging.info("wrote %s", pred_path)
        logging.info("wrote %s", metrics_path)

    metrics_all_path = os.path.join(output_dir, "baseline_metrics_all.csv")
    _atomic_write_csv(metrics_all_path, pd.DataFrame(all_metrics_rows))

    config = {
        "models": model_names_norm,
        "horizons": hs,
        "metrics": METRIC_NAMES,
        "train_ratio": float(args.train_ratio),
        "val_ratio": float(args.val_ratio),
        "input_size": int(args.input_size),
        "max_steps": int(args.max_steps),
        "random_seed": int(args.random_seed),
        "price_csv": os.path.abspath(str(args.price_csv)),
        "output_dir": output_dir,
        "errors": run_errors,
    }
    _atomic_write_text(os.path.join(output_dir, "run_config.json"), json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    _cleanup_artifacts(output_dir)
    # remove repo-root lightning_logs if training cwd leaked artifacts
    repo_lightning = os.path.join(repo_root, "lightning_logs")
    if os.path.isdir(repo_lightning):
        import shutil

        try:
            shutil.rmtree(repo_lightning)
        except Exception:
            pass
    logging.info("wrote consolidated metrics: %s", metrics_all_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
