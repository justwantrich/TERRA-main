#!/usr/bin/env python
"""
Evaluate residual-corrected forecasts and test whether the correction is
statistically significant.

This is a *post-hoc analysis* script: it does not call any model or LLM. It
reconstructs final price forecasts at the price level

    baseline_only[t] = baseline_prediction[t]
    no_trm[t]        = baseline_prediction[t] + no_trm_residual[t]
    trm[t]           = baseline_prediction[t] + trm_residual[t]

joins them to the held-out ground truth (future_values) from the merged input,
and reports, per horizon:

- MAE / RMSE / MAPE / sMAPE at the price level
- price-direction accuracy vs last observed price
- residual-direction hit rate (does the LLM residual share the sign of the
  *true* residual = target - baseline) -- the cleanest "did the text help?" metric
- Diebold-Mariano tests (TRM vs no-TRM, TRM vs baseline, no-TRM vs baseline)
  with the Harvey-Leybourne-Newbold small-sample correction and a Newey-West
  long-run variance using lag = H-1 to account for overlapping multi-step windows
- a text_availability breakdown (available / weak / unavailable) so the
  multimodal claim can be supported with a text-on vs text-off ablation.

All three systems are compared on the *common* set of window_ids for which the
required predictions exist, so the comparison is apples-to-apples.

Reads:
- --merged_input  reasoner_with_baseline_h{H}.jsonl  (ground-truth future_values + last_price + text_availability)
- --trm_pred      predictions_trm.jsonl               (TRM residuals)            [optional]
- --no_trm_pred   predictions_no_trm.jsonl            (no-TRM residuals)         [optional]

Writes (under --output_dir):
- metrics_h{H}.csv        one row per system, columns = metrics
- significance_h{H}.json  DM tests + per-step metrics + text ablation + provenance

Example:
    python reasoner/eval/evaluate_predictions.py \
      --merged_input _local_runs/reasoner_outputs/merged_datasets/reasoner_with_baseline_h1.jsonl \
      --trm_pred     _local_runs/TRM_output/runs/h1_test/predictions_trm.jsonl \
      --no_trm_pred  _local_runs/.../predictions_no_trm_h1_test.jsonl \
      --horizon 1 \
      --output_dir   _local_runs/TRM_output/eval/h1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


# --------------------------------------------------------------------------- #
# IO helpers
# --------------------------------------------------------------------------- #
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


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _to_vec(x: Any, want_len: int) -> Optional[np.ndarray]:
    if not isinstance(x, list) or len(x) != int(want_len):
        return None
    try:
        v = np.asarray([float(e) for e in x], dtype=float)
    except (TypeError, ValueError):
        return None
    if not np.all(np.isfinite(v)):
        return None
    return v


# --------------------------------------------------------------------------- #
# Student-t two-sided p-value (no scipy dependency)
# --------------------------------------------------------------------------- #
def _betacf(a: float, b: float, x: float) -> float:
    MAXIT, EPS, FPMIN = 300, 3.0e-14, 1.0e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < EPS:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t_stat: float, df: float) -> float:
    """Two-sided p-value P(|T_df| > |t|). Falls back to normal approx for huge df."""
    if not math.isfinite(t_stat):
        return float("nan")
    if df <= 0:
        return float("nan")
    x = df / (df + t_stat * t_stat)
    return float(_betai(df / 2.0, 0.5, x))


# --------------------------------------------------------------------------- #
# Diebold-Mariano test (Harvey-Leybourne-Newbold corrected)
# --------------------------------------------------------------------------- #
def diebold_mariano(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    *,
    horizon: int,
) -> Dict[str, Any]:
    """
    DM test on per-observation loss differential d = loss_a - loss_b.
    H0: equal predictive accuracy (E[d] = 0).
    Negative DM/mean_d => A has lower loss (A better).

    Long-run variance uses a Newey-West estimator with truncation lag h-1
    (overlapping multi-step forecasts). HLN small-sample correction applied,
    p-value from Student-t with n-1 dof.
    """
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    n = int(d.size)
    out: Dict[str, Any] = {
        "n": n,
        "mean_loss_diff": float(np.mean(d)) if n else float("nan"),
        "dm_stat": float("nan"),
        "p_value": float("nan"),
        "better": None,
        "horizon": int(horizon),
    }
    if n < 4 or np.allclose(d, d[0]):
        return out

    d_bar = float(np.mean(d))
    h = max(1, int(horizon))
    # autocovariances gamma_0..gamma_{h-1}
    dc = d - d_bar
    gamma0 = float(np.dot(dc, dc) / n)
    lrv = gamma0
    for lag in range(1, h):
        if lag >= n:
            break
        gamma = float(np.dot(dc[lag:], dc[:-lag]) / n)
        lrv += 2.0 * gamma  # Newey-West weights -> for DM the classic form uses unit weights up to h-1
    if lrv <= 0:
        return out

    dm = d_bar / math.sqrt(lrv / n)
    # Harvey, Leybourne & Newbold (1997) small-sample correction
    hln = math.sqrt(max(1e-12, (n + 1 - 2 * h + h * (h - 1) / n) / n))
    dm_corr = dm * hln
    p = t_two_sided_p(dm_corr, df=n - 1)

    out.update(
        {
            "dm_stat": float(dm_corr),
            "dm_stat_uncorrected": float(dm),
            "p_value": float(p),
            "better": "A" if d_bar < 0 else ("B" if d_bar > 0 else "tie"),
        }
    )
    return out


# --------------------------------------------------------------------------- #
# Metric helpers
# --------------------------------------------------------------------------- #
def _sign(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    s = np.zeros_like(x)
    s[x > eps] = 1.0
    s[x < -eps] = -1.0
    return s


def price_metrics(final: np.ndarray, target: np.ndarray, last_price: np.ndarray) -> Dict[str, float]:
    """final/target: (n, H); last_price: (n,)."""
    err = final - target
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(math.sqrt(np.mean(err ** 2)))
    denom = np.abs(target)
    mape = float(np.mean(np.where(denom > 1e-12, abs_err / denom, 0.0)) * 100.0)
    smape = float(
        np.mean(np.where((np.abs(final) + denom) > 1e-12, 2.0 * abs_err / (np.abs(final) + denom), 0.0)) * 100.0
    )
    lp = last_price.reshape(-1, 1)
    dir_hit = float(np.mean(_sign(final - lp) == _sign(target - lp)))
    return {
        "mae": mae,
        "rmse": rmse,
        "mape_pct": mape,
        "smape_pct": smape,
        "price_direction_acc": dir_hit,
    }


def residual_direction_acc(residual: np.ndarray, true_residual: np.ndarray) -> float:
    """Hit rate of residual sign vs true-residual sign, ignoring near-zero true residuals."""
    tr = true_residual.reshape(-1)
    pr = residual.reshape(-1)
    mask = np.abs(tr) > 1e-12
    if not np.any(mask):
        return float("nan")
    return float(np.mean(_sign(pr[mask]) == _sign(tr[mask])))


def per_step_mae(final: np.ndarray, target: np.ndarray) -> List[float]:
    return [float(np.mean(np.abs(final[:, s] - target[:, s]))) for s in range(final.shape[1])]


# --------------------------------------------------------------------------- #
# Loading / alignment
# --------------------------------------------------------------------------- #
def load_targets(merged_path: str, horizon: int) -> Dict[str, Dict[str, Any]]:
    """window_id -> {baseline, target, last_price, text_availability, split}."""
    out: Dict[str, Dict[str, Any]] = {}
    for rec in _iter_jsonl(merged_path):
        if str(rec.get("task") or "").strip() != "predict_event_residual":
            continue
        wid = rec.get("window_id")
        if not (isinstance(wid, str) and wid.strip()):
            continue
        tv = rec.get("future_values")
        if tv is None:
            tv = rec.get("target_values")
        target = _to_vec(tv, horizon)
        baseline = _to_vec(rec.get("baseline_prediction"), horizon)
        if target is None or baseline is None:
            continue
        try:
            lp = float(rec.get("last_price"))
        except (TypeError, ValueError):
            lp = float(baseline[0])
        out[wid.strip()] = {
            "baseline": baseline,
            "target": target,
            "last_price": lp,
            "text_availability": str(rec.get("text_availability") or "unknown").strip().lower() or "unknown",
            "split": str(rec.get("split") or "").strip().lower(),
        }
    return out


def load_residuals(pred_path: str, horizon: int) -> Dict[str, np.ndarray]:
    """window_id -> residual vector (last successful row wins)."""
    out: Dict[str, np.ndarray] = {}
    if not pred_path or not os.path.exists(pred_path):
        return out
    for rec in _iter_jsonl(pred_path):
        if rec.get("success") is not True:
            continue
        wid = rec.get("window_id")
        if not (isinstance(wid, str) and wid.strip()):
            continue
        res = _to_vec(rec.get("prediction"), horizon)
        if res is None:
            continue
        out[wid.strip()] = res
    return out


# --------------------------------------------------------------------------- #
# Core evaluation
# --------------------------------------------------------------------------- #
def evaluate(
    *,
    merged_path: str,
    trm_path: Optional[str],
    no_trm_path: Optional[str],
    horizon: int,
    dm_loss: str,
) -> Dict[str, Any]:
    targets = load_targets(merged_path, horizon)
    trm_res = load_residuals(trm_path or "", horizon)
    no_trm_res = load_residuals(no_trm_path or "", horizon)

    # Common window set: must have a target; for residual systems, must have that residual.
    systems_present = {"baseline_only": set(targets.keys())}
    if trm_res:
        systems_present["trm"] = set(trm_res.keys()) & set(targets.keys())
    if no_trm_res:
        systems_present["no_trm"] = set(no_trm_res.keys()) & set(targets.keys())

    # Evaluate every system on the intersection of all *available* systems so the
    # comparison is on identical windows.
    common = set(targets.keys())
    for s, wids in systems_present.items():
        common &= wids
    common_sorted = sorted(common, key=lambda w: (targets[w]["split"], w))
    n = len(common_sorted)

    if n == 0:
        return {
            "horizon": int(horizon),
            "n_common_windows": 0,
            "error": "no common windows across the requested systems",
            "systems_available": sorted(systems_present.keys()),
        }

    baseline = np.stack([targets[w]["baseline"] for w in common_sorted])
    target = np.stack([targets[w]["target"] for w in common_sorted])
    last_price = np.asarray([targets[w]["last_price"] for w in common_sorted])
    true_residual = target - baseline
    text_avail = [targets[w]["text_availability"] for w in common_sorted]

    finals: Dict[str, np.ndarray] = {"baseline_only": baseline.copy()}
    resids: Dict[str, np.ndarray] = {}
    if "trm" in systems_present:
        r = np.stack([trm_res[w] for w in common_sorted])
        finals["trm"] = baseline + r
        resids["trm"] = r
    if "no_trm" in systems_present:
        r = np.stack([no_trm_res[w] for w in common_sorted])
        finals["no_trm"] = baseline + r
        resids["no_trm"] = r

    # ---- per-system metrics ----
    metrics: Dict[str, Dict[str, Any]] = {}
    for name, F in finals.items():
        m = price_metrics(F, target, last_price)
        m["per_step_mae"] = per_step_mae(F, target)
        if name in resids:
            m["residual_direction_acc"] = residual_direction_acc(resids[name], true_residual)
        metrics[name] = m

    # ---- loss arrays for DM (per-window mean over the H steps) ----
    def window_loss(F: np.ndarray) -> np.ndarray:
        e = F - target
        if dm_loss == "sq":
            return np.mean(e ** 2, axis=1)
        return np.mean(np.abs(e), axis=1)

    losses = {name: window_loss(F) for name, F in finals.items()}

    dm_tests: Dict[str, Any] = {}
    pairs = []
    if "trm" in finals and "no_trm" in finals:
        pairs.append(("trm", "no_trm"))
    if "trm" in finals:
        pairs.append(("trm", "baseline_only"))
    if "no_trm" in finals:
        pairs.append(("no_trm", "baseline_only"))
    for a, b in pairs:
        res = diebold_mariano(losses[a], losses[b], horizon=horizon)
        res["A"] = a
        res["B"] = b
        res["loss"] = dm_loss
        res["better_system"] = a if res["better"] == "A" else (b if res["better"] == "B" else "tie")
        dm_tests[f"{a}_vs_{b}"] = res

    # ---- text_availability ablation ----
    text_groups = ["available", "weak", "unavailable"]
    ablation: Dict[str, Any] = {}
    ta_arr = np.asarray(text_avail)
    for g in text_groups:
        idx = np.where(ta_arr == g)[0]
        if idx.size == 0:
            continue
        grp: Dict[str, Any] = {"n": int(idx.size)}
        for name, F in finals.items():
            grp[name] = {"mae": float(np.mean(np.abs(F[idx] - target[idx])))}
            if name in resids:
                grp[name]["residual_direction_acc"] = residual_direction_acc(
                    resids[name][idx], true_residual[idx]
                )
        # DM within group where both residual systems exist and the group is large enough
        if "trm" in finals and "no_trm" in finals and idx.size >= 4:
            grp["dm_trm_vs_no_trm"] = diebold_mariano(
                window_loss(finals["trm"])[idx], window_loss(finals["no_trm"])[idx], horizon=horizon
            )
        ablation[g] = grp

    return {
        "horizon": int(horizon),
        "dm_loss": dm_loss,
        "n_common_windows": n,
        "systems_evaluated": sorted(finals.keys()),
        "split_counts": _count([targets[w]["split"] for w in common_sorted]),
        "metrics": metrics,
        "diebold_mariano": dm_tests,
        "text_availability_ablation": ablation,
        "provenance": {
            "merged_input": os.path.abspath(merged_path),
            "trm_pred": os.path.abspath(trm_path) if trm_path else None,
            "no_trm_pred": os.path.abspath(no_trm_path) if no_trm_path else None,
        },
    }


def _count(items: List[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return out


# --------------------------------------------------------------------------- #
# Output writers
# --------------------------------------------------------------------------- #
def write_metrics_csv(result: Dict[str, Any], path: str) -> None:
    import csv

    metrics = result.get("metrics", {})
    cols = ["system", "n", "mae", "rmse", "mape_pct", "smape_pct", "price_direction_acc", "residual_direction_acc"]
    _ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for name in result.get("systems_evaluated", sorted(metrics.keys())):
            m = metrics.get(name, {})
            w.writerow(
                {
                    "system": name,
                    "n": result.get("n_common_windows"),
                    "mae": round(m.get("mae", float("nan")), 6),
                    "rmse": round(m.get("rmse", float("nan")), 6),
                    "mape_pct": round(m.get("mape_pct", float("nan")), 4),
                    "smape_pct": round(m.get("smape_pct", float("nan")), 4),
                    "price_direction_acc": round(m.get("price_direction_acc", float("nan")), 4),
                    "residual_direction_acc": (
                        round(m["residual_direction_acc"], 4) if "residual_direction_acc" in m else ""
                    ),
                }
            )


def _fmt_p(p: float) -> str:
    if not (isinstance(p, float) and math.isfinite(p)):
        return "n/a"
    star = "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.10 else ""))
    return f"{p:.4f}{star}"


def print_console_report(result: Dict[str, Any]) -> None:
    H = result.get("horizon")
    n = result.get("n_common_windows", 0)
    if n == 0:
        print(f"[H={H}] {result.get('error', 'no data')}")
        return
    print(f"\n========== Horizon H={H}  (n={n} common windows, DM loss={result.get('dm_loss')}) ==========")
    print(f"split counts: {result.get('split_counts')}")
    metrics = result["metrics"]
    header = f"{'system':<14}{'MAE':>12}{'RMSE':>12}{'MAPE%':>10}{'dir_acc':>10}{'res_dir':>10}"
    print(header)
    print("-" * len(header))
    for name in result["systems_evaluated"]:
        m = metrics[name]
        rd = m.get("residual_direction_acc")
        rd_s = f"{rd:>10.3f}" if isinstance(rd, float) and math.isfinite(rd) else f"{'-':>10}"
        print(
            f"{name:<14}{m['mae']:>12.5f}{m['rmse']:>12.5f}{m['mape_pct']:>10.3f}"
            f"{m['price_direction_acc']:>10.3f}{rd_s}"
        )
    print("\nDiebold-Mariano (negative stat => first system better; * .10 ** .05 *** .01):")
    for key, dm in result["diebold_mariano"].items():
        print(
            f"  {key:<28} DM={dm['dm_stat']:>8.3f}  p={_fmt_p(dm['p_value']):<10} "
            f"better={dm['better_system']}  (mean_loss_diff={dm['mean_loss_diff']:.6f})"
        )
    abl = result.get("text_availability_ablation", {})
    if abl:
        print("\nText-availability ablation (MAE by group):")
        for g, grp in abl.items():
            parts = [f"{s}={grp[s]['mae']:.5f}" for s in result["systems_evaluated"] if s in grp]
            extra = ""
            if "dm_trm_vs_no_trm" in grp:
                extra = f"  [DM trm vs no_trm p={_fmt_p(grp['dm_trm_vs_no_trm']['p_value'])}]"
            print(f"  {g:<12} (n={grp['n']:>4}) " + "  ".join(parts) + extra)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    p = argparse.ArgumentParser(description="Evaluate residual forecasts + Diebold-Mariano significance.")
    p.add_argument("--merged_input", required=True, help="reasoner_with_baseline_h{H}.jsonl (ground truth).")
    p.add_argument("--trm_pred", default=None, help="predictions_trm.jsonl")
    p.add_argument("--no_trm_pred", default=None, help="predictions_no_trm.jsonl")
    p.add_argument("--horizon", type=int, required=True)
    p.add_argument("--dm_loss", default="sq", choices=["sq", "abs"], help="Loss for DM test (squared or absolute).")
    p.add_argument("--output_dir", default=None, help="If set, write metrics_h{H}.csv + significance_h{H}.json here.")
    args = p.parse_args()

    if not (args.trm_pred or args.no_trm_pred):
        raise SystemExit("Provide at least one of --trm_pred / --no_trm_pred.")

    result = evaluate(
        merged_path=str(args.merged_input),
        trm_path=str(args.trm_pred) if args.trm_pred else None,
        no_trm_path=str(args.no_trm_pred) if args.no_trm_pred else None,
        horizon=int(args.horizon),
        dm_loss=str(args.dm_loss),
    )

    print_console_report(result)

    if args.output_dir:
        _ensure_dir(str(args.output_dir))
        csv_path = os.path.join(str(args.output_dir), f"metrics_h{args.horizon}.csv")
        json_path = os.path.join(str(args.output_dir), f"significance_h{args.horizon}.json")
        if result.get("n_common_windows", 0) > 0:
            write_metrics_csv(result, csv_path)
        with open(json_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(result, ensure_ascii=False, indent=2, default=float) + "\n")
        print(f"\nwrote: {os.path.abspath(json_path)}")
        if result.get("n_common_windows", 0) > 0:
            print(f"wrote: {os.path.abspath(csv_path)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
