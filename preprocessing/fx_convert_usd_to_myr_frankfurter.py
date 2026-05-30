import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import date
from typing import Dict, Iterable, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd


FRANKFURTER_BASE_URL = "https://api.frankfurter.app"


@dataclass(frozen=True)
class FxFetchResult:
    fx_df: pd.DataFrame  # columns: date, fx_rate_usd_myr, fx_source
    fetched_any: bool


def _read_csv_maybe(path: str) -> Optional[pd.DataFrame]:
    if not path:
        return None
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def _normalize_date_series(s: pd.Series) -> pd.Series:
    dt = pd.to_datetime(s, errors="coerce", utc=False)
    return dt.dt.date


def _http_get_json(url: str, timeout_s: int = 30) -> dict:
    req = Request(url, headers={"User-Agent": "fx_convert_usd_to_myr/1.0"})
    with urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw)


def _frankfurter_timeseries_usd_to_myr(start: date, end: date) -> pd.DataFrame:
    params = {"from": "USD", "to": "MYR"}
    url = f"{FRANKFURTER_BASE_URL}/{start.isoformat()}..{end.isoformat()}?{urlencode(params)}"
    payload = _http_get_json(url)
    rates = payload.get("rates", {}) or {}
    rows = []
    for d, obj in rates.items():
        v = None
        if isinstance(obj, dict):
            v = obj.get("MYR")
        rows.append({"date": pd.to_datetime(d).date(), "fx_rate_usd_myr": v})
    fx = pd.DataFrame(rows)
    if fx.empty:
        return fx.assign(fx_rate_usd_myr=pd.Series(dtype="float64"))
    fx["fx_rate_usd_myr"] = pd.to_numeric(fx["fx_rate_usd_myr"], errors="coerce")
    return fx.dropna(subset=["date"]).drop_duplicates(subset=["date"]).sort_values("date")


def _ensure_fx_for_dates(
    needed_dates: Iterable[date],
    min_date: date,
    max_date: date,
    cache_fx_csv: str,
) -> FxFetchResult:
    needed_dates = sorted(set(needed_dates))
    cache_df = _read_csv_maybe(cache_fx_csv)

    if cache_df is None or cache_df.empty:
        cache_fx = pd.DataFrame(columns=["date", "fx_rate_usd_myr"])
        cache_fx["date"] = pd.Series(dtype="object")
        cache_fx["fx_rate_usd_myr"] = pd.Series(dtype="float64")
    else:
        cache_fx = cache_df.copy()
        if "date" not in cache_fx.columns or "fx_rate_usd_myr" not in cache_fx.columns:
            raise ValueError(
                f"cache_fx_csv missing columns: expected date and fx_rate_usd_myr, got {list(cache_fx.columns)}"
            )
        cache_fx["date"] = _normalize_date_series(cache_fx["date"])
        cache_fx["fx_rate_usd_myr"] = pd.to_numeric(cache_fx["fx_rate_usd_myr"], errors="coerce")
        cache_fx = cache_fx.dropna(subset=["date"]).drop_duplicates(subset=["date"]).sort_values("date")

    cache_dates = set(cache_fx["date"].tolist()) if not cache_fx.empty else set()
    missing_needed = [d for d in needed_dates if d not in cache_dates]

    fetched_any = False
    fetched_fx = pd.DataFrame(columns=["date", "fx_rate_usd_myr"])
    if missing_needed:
        try:
            fetched_fx = _frankfurter_timeseries_usd_to_myr(min_date, max_date)
            fetched_any = True
        except (HTTPError, URLError, TimeoutError) as e:
            raise RuntimeError(f"Frankfurter API request failed: {e}") from e

        if not fetched_fx.empty:
            # append new dates only; keep existing cache values stable
            fetched_fx = fetched_fx[~fetched_fx["date"].isin(cache_dates)]
            if not fetched_fx.empty:
                cache_fx = pd.concat([cache_fx, fetched_fx], ignore_index=True)
                cache_fx = (
                    cache_fx.dropna(subset=["date"])
                    .drop_duplicates(subset=["date"])
                    .sort_values("date")
                    .reset_index(drop=True)
                )

    os.makedirs(os.path.dirname(cache_fx_csv) or ".", exist_ok=True)
    cache_fx.to_csv(cache_fx_csv, index=False)

    # Build per-date source
    fetched_dates = set(fetched_fx["date"].tolist()) if not fetched_fx.empty else set()
    fx_df = cache_fx[cache_fx["date"].isin(needed_dates)].copy()
    fx_df["fx_source"] = fx_df["date"].apply(lambda d: "frankfurter_api" if d in fetched_dates else "cache_csv")
    fx_df = fx_df.sort_values("date").reset_index(drop=True)
    return FxFetchResult(fx_df=fx_df, fetched_any=fetched_any)


def _compute_fill_method_and_source(merged: pd.DataFrame) -> pd.DataFrame:
    raw_rate = merged["fx_rate_usd_myr"]
    raw_source = merged["fx_source"]

    rate_ffill = raw_rate.ffill()
    rate_final = rate_ffill.bfill()

    method = pd.Series(index=merged.index, dtype="object")
    method.loc[raw_rate.notna()] = "exact"
    method.loc[raw_rate.isna() & rate_ffill.notna()] = "ffill"
    method.loc[raw_rate.isna() & rate_ffill.isna() & rate_final.notna()] = "bfill"
    method.loc[rate_final.isna()] = None

    source_final = raw_source.ffill().bfill()

    merged["fx_rate_usd_myr"] = rate_final
    merged["fx_source"] = source_final
    merged["fx_fill_method"] = method
    return merged


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    p = argparse.ArgumentParser(
        description="Fetch USD/MYR historical rates from Frankfurter API and convert prices to MYR."
    )
    p.add_argument("--input_csv", required=True, help="Input CSV (must include date, Price_num)")
    p.add_argument("--output_csv", required=True, help="Output CSV with MYR prices (keeps all original columns)")
    p.add_argument("--cache_fx_csv", default="fx_usd_myr_cache.csv", help="FX rate cache CSV path")
    args = p.parse_args()

    df = pd.read_csv(args.input_csv)
    if "date" not in df.columns:
        raise ValueError("Input CSV missing date column")
    if "Price_num" not in df.columns:
        raise ValueError("Input CSV missing Price_num column")

    df["date"] = _normalize_date_series(df["date"])
    if df["date"].isna().any():
        bad = int(df["date"].isna().sum())
        raise ValueError(f"date column has {bad} rows that cannot be parsed as dates")

    min_date = df["date"].min()
    max_date = df["date"].max()
    needed_dates = df["date"].tolist()

    fx_result = _ensure_fx_for_dates(
        needed_dates=needed_dates,
        min_date=min_date,
        max_date=max_date,
        cache_fx_csv=args.cache_fx_csv,
    )
    fx_df = fx_result.fx_df

    merged = df.merge(fx_df, on="date", how="left")
    merged = merged.sort_values("date").reset_index(drop=True)
    merged = _compute_fill_method_and_source(merged)

    merged["Price_num"] = pd.to_numeric(merged["Price_num"], errors="coerce")
    merged["Price_myr"] = merged["Price_num"] * merged["fx_rate_usd_myr"]

    merged.to_csv(args.output_csv, index=False)

    total_rows = len(merged)
    exact_n = int((merged["fx_fill_method"] == "exact").sum())
    ffill_n = int((merged["fx_fill_method"] == "ffill").sum())
    bfill_n = int((merged["fx_fill_method"] == "bfill").sum())
    missing_n = int(merged["fx_rate_usd_myr"].isna().sum())

    print(f"Total rows: {total_rows}")
    print(f"Exact matches: {exact_n}")
    print(f"Forward-filled: {ffill_n}")
    print(f"Backward-filled: {bfill_n}")
    print(f"Still missing: {missing_n}")
    print("First 5 rows (Price_num / fx_rate_usd_myr / Price_myr):")
    preview = merged[["Price_num", "fx_rate_usd_myr", "Price_myr"]].head(5)
    print(preview.to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
