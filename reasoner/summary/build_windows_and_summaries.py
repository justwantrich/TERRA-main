#!/usr/bin/env python
"""
Build sliding windows from a cleaned palm oil futures CSV, then call Ollama to
generate window-level structured summaries (JSON), and write outputs as JSONL
plus a small audit CSV for manual inspection.

Key defaults:
- price_lookback = 20 trading days
- text_lookback = 5 trading days
- model_name = "qwen3.5 9b"
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import logging
import os
import random
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None  # type: ignore

import urllib.error
import urllib.request

CORE_USER_PROMPT = r"""You are an expert analyst for palm oil price forecasting.

Task:
Generate a structured, forecast-oriented summary for ONE anchor window using:
1. the MYR-denominated palm oil price window, and
2. the aligned text window for the same anchor date.

This step is for summary generation only.
Do NOT output future numerical predictions.

Target-series constraint:
- The target series is the MYR-denominated palm oil price series in the provided price window.
- Use the provided price window as the primary target-series context.
- Articles may mention futures prices, spot prices, contract levels, or general market commentary.
- Treat quoted prices in articles as related market evidence, not automatically as the target series itself.
- Do not assume that every MYR price mentioned in the news is the same as the forecasting target series.

Window constraint:
- Use only the information contained in the provided price window and text window ending at the anchor date.
- Do not mention events, dates, or developments outside the current text window.
- If the text window is compressed or title-only, infer conservatively and do not fabricate unsupported details.

Focus on these dimensions when relevant:
1. Production and inventory
2. Malaysia / Indonesia policy
3. Biodiesel and biofuel policy
4. Export, import, and demand
5. Linkages with soybean oil, rapeseed oil, and crude oil
6. Weather disruptions such as rainfall, flooding, El Niño, and drought
7. Macro factors such as exchange rate, freight, tariffs, and trade restrictions

Analyze the current window from a forecasting perspective:
- What are the most important events in this window?
- Are these events likely bullish, bearish, neutral, or mixed for the next period?
- How do these events relate to the observed price movement inside this window?
- Which signals appear strong, weak, conflicting, or uncertain?

Return exactly ONE valid JSON object with this schema:

{
  "window_summary": "A concise paragraph summarizing the most forecast-relevant developments in this window.",
  "key_events": [
    {
      "event": "short event description",
      "category": "supply | demand | policy | related_markets | weather | macro",
      "impact_direction": "bullish | bearish | neutral | mixed",
      "impact_strength": "weak | medium | strong",
      "reason": "brief reason why this event may affect palm oil prices"
    }
  ],
  "price_context": {
    "window_trend": "upward | downward | sideways | volatile",
    "trend_comment": "brief explanation of the observed price pattern in this window"
  },
  "overall_judgement": {
    "bias_for_next_period": "bullish | bearish | neutral | mixed",
    "confidence": "low | medium | high",
    "main_driver": "the dominant driver in this window",
    "risk_note": "the main uncertainty or conflicting signal"
  }
}

Strict output contract:
- Return exactly one valid JSON object.
- Do not add any keys outside the required schema.
- Do not rename keys.
- Do not change field types.
- "price_context" must be an object, not a string.
- "overall_judgement" must be an object, not a string.
- "key_events" must be a list.
- If evidence is limited, keep the output conservative and concise rather than inventing details.
- Do not output markdown, explanations, comments, or code fences.
"""


@dataclass(frozen=True)
class WindowSample:
    window_id: str
    anchor_date: str
    price_window_start: str
    price_window_end: str
    text_window_start: str
    text_window_end: str
    price_window_values: List[float]
    text_window_concat: str
    text_window_compressed: str
    raw_text_chars: int
    compressed_text_chars: int
    article_count_sum: int
    article_count_in_window: int
    # Extra for prompting / audit
    price_window_table: str


def setup_logging(verbosity: int) -> None:
    level = logging.INFO
    if verbosity >= 2:
        level = logging.DEBUG
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def read_csv_clean(input_csv: str) -> pd.DataFrame:
    df = pd.read_csv(input_csv)
    # Expected columns in your CSV:
    # trade_idx, date, Price_num, article_count, titles_agg, text_agg
    required = {"date", "Price_num", "text_agg", "titles_agg", "article_count"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found: {sorted(df.columns)}")

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="raise")

    # Ensure ascending order by date (user says it is already, but enforce deterministically)
    df = df.sort_values("date", ascending=True, kind="mergesort").reset_index(drop=True)

    # Standardize text_agg missing values
    text = df["text_agg"].astype("object")
    text = text.where(~text.isna(), "No information available")
    text = text.apply(lambda x: x if str(x).strip() else "No information available")
    df["text_agg"] = text

    # Standardize titles_agg missing values
    titles = df["titles_agg"].astype("object")
    titles = titles.where(~titles.isna(), "")
    titles = titles.apply(lambda x: x if str(x).strip() else "")
    df["titles_agg"] = titles

    # article_count as int (be robust to floats/strings)
    df["article_count"] = pd.to_numeric(df["article_count"], errors="coerce").fillna(0).astype(int)

    # Price_num as float
    df["Price_num"] = pd.to_numeric(df["Price_num"], errors="coerce")
    if df["Price_num"].isna().any():
        bad_n = int(df["Price_num"].isna().sum())
        raise ValueError(f"Found {bad_n} rows with non-numeric Price_num.")

    return df


def split_titles_agg(titles_agg: str) -> List[str]:
    parts = [p.strip() for p in str(titles_agg).split(" ||| ")]
    return [p for p in parts if p]


def split_text_agg_articles(text_agg: str) -> List[str]:
    # Requirement: split by "\n\n-----\n\n"
    parts = [p.strip() for p in str(text_agg).split("\n\n-----\n\n")]
    return [p for p in parts if p]


def compress_text_window(
    titles_aggs: List[str],
    text_aggs: List[str],
    *,
    article_count_in_window: int,
    max_chars: int = 1800,
) -> str:
    """
    Lightweight compression for Ollama prompt.
    Title-only mode (to keep prompts short for training):
    - titles_agg: keep ALL titles (split by " ||| ")
    - text_agg: ignored (do NOT include article bodies/leads)
    """
    all_titles: List[str] = []
    for t in titles_aggs:
        all_titles.extend(split_titles_agg(t))

    lines: List[str] = []
    lines.append("TITLES (all; title-only mode):")
    if all_titles:
        for idx, title in enumerate(all_titles, 1):
            lines.append(f"{idx}. {title}")
    else:
        lines.append("No titles available")

    out = "\n".join(lines).strip()
    if len(out) > max_chars:
        out = out[:max_chars].rstrip()
    return out


def _fmt_date(ts: pd.Timestamp) -> str:
    # Keep ISO date only (no time)
    if isinstance(ts, pd.Timestamp):
        return ts.date().isoformat()
    if isinstance(ts, (dt.date, dt.datetime)):
        return ts.date().isoformat() if isinstance(ts, dt.datetime) else ts.isoformat()
    return str(ts)


def build_window_samples(
    df: pd.DataFrame,
    price_lookback: int,
    text_lookback: int,
) -> Iterable[WindowSample]:
    if price_lookback <= 0 or text_lookback <= 0:
        raise ValueError("lookback lengths must be positive integers")

    n = len(df)
    for i in range(n):
        if i - price_lookback + 1 < 0:
            continue
        if i - text_lookback + 1 < 0:
            continue

        price_slice = df.iloc[i - price_lookback + 1 : i + 1]
        text_slice = df.iloc[i - text_lookback + 1 : i + 1]
        if len(price_slice) != price_lookback or len(text_slice) != text_lookback:
            continue

        anchor_date = _fmt_date(df.iloc[i]["date"])
        window_id = f"win_{i:06d}_{anchor_date}"

        price_window_start = _fmt_date(price_slice.iloc[0]["date"])
        price_window_end = _fmt_date(price_slice.iloc[-1]["date"])
        text_window_start = _fmt_date(text_slice.iloc[0]["date"])
        text_window_end = _fmt_date(text_slice.iloc[-1]["date"])

        price_values = [float(x) for x in price_slice["Price_num"].tolist()]
        # Title-only: do not carry article bodies into downstream artifacts
        text_concat = "\n".join([t for t in text_slice["titles_agg"].tolist() if str(t).strip()])
        article_count_sum = int(text_slice["article_count"].sum())
        article_count_in_window = int(text_slice["article_count"].sum())

        text_window_compressed = compress_text_window(
            titles_aggs=text_slice["titles_agg"].tolist(),
            text_aggs=text_slice["text_agg"].tolist(),
            article_count_in_window=article_count_in_window,
            max_chars=1800,
        )
        raw_text_chars = len(text_concat)
        compressed_text_chars = len(text_window_compressed)

        # A small, deterministic table for prompting (date, price)
        price_lines = ["date,Price_num"]
        for d, p in zip(price_slice["date"].tolist(), price_slice["Price_num"].tolist()):
            price_lines.append(f"{_fmt_date(d)},{float(p)}")
        price_window_table = "\n".join(price_lines)

        yield WindowSample(
            window_id=window_id,
            anchor_date=anchor_date,
            price_window_start=price_window_start,
            price_window_end=price_window_end,
            text_window_start=text_window_start,
            text_window_end=text_window_end,
            price_window_values=price_values,
            text_window_concat=text_concat,
            text_window_compressed=text_window_compressed,
            raw_text_chars=raw_text_chars,
            compressed_text_chars=compressed_text_chars,
            article_count_sum=article_count_sum,
            article_count_in_window=article_count_in_window,
            price_window_table=price_window_table,
        )


def build_prompt(sample: WindowSample) -> str:
    return (
        CORE_USER_PROMPT.strip()
        + "\n\n"
        + "This step is only for structured summary generation.\n"
        + "Do not output future numerical predictions.\n"
        + "Return JSON only. Do not wrap in markdown fences.\n\n"
        + "=== WINDOW INPUT (use only this information) ===\n"
        + f"Anchor date: {sample.anchor_date}\n\n"
        + "Price window (date, Price_num):\n"
        + sample.price_window_table
        + "\n\n"
        + "Text window (compressed; titles only):\n"
        + sample.text_window_compressed
        + "\n"
    )


def load_completed_window_ids(output_jsonl: str) -> Set[str]:
    done: Set[str] = set()
    if not os.path.exists(output_jsonl):
        return done

    with open(output_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            wid = obj.get("window_id")
            summary_json = obj.get("summary_json")
            if isinstance(wid, str) and wid:
                if summary_json is not None:
                    done.add(wid)
    return done


def _balanced_json_substring(text: str) -> Optional[str]:
    """
    Extract the first balanced {...} JSON object substring from a text blob.
    This is a best-effort recovery when the model returns extra tokens.
    """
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


def parse_summary_json(raw_text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Returns (parsed_json, error_message). error_message is None on success.
    """
    raw_text = raw_text.strip()
    if not raw_text:
        return None, "empty model response"

    # 1) direct JSON
    try:
        obj = json.loads(raw_text)
        if isinstance(obj, dict):
            return obj, None
        return None, "model JSON is not an object"
    except Exception:
        pass

    # 2) attempt to recover a balanced object substring
    sub = _balanced_json_substring(raw_text)
    if sub is None:
        return None, "no JSON object found in response"
    try:
        obj = json.loads(sub)
        if isinstance(obj, dict):
            return obj, None
        return None, "recovered JSON is not an object"
    except Exception as e:
        return None, f"failed to parse recovered JSON: {e}"


def ollama_generate(
    model_name: str,
    prompt: str,
    *,
    timeout_s: float,
    max_retries: int,
    base_url: str = "http://localhost:11434",
    api_key: Optional[str] = None,
    seed: Optional[int] = None,
) -> Tuple[Optional[Dict[str, Any]], str, int, Optional[str]]:
    """
    Call Ollama /api/generate (non-stream) and parse JSON output.
    Returns (summary_json, raw_response_text, attempt_count, error_message).
    """
    url = base_url.rstrip("/") + "/api/generate"
    last_err: Optional[str] = None
    attempts = 0

    for attempt in range(1, max_retries + 1):
        attempts = attempt
        payload: Dict[str, Any] = {
            "model": model_name,
            "prompt": prompt,
            "stream": False,
        }
        if seed is not None:
            payload["options"] = {"seed": int(seed)}

        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        # Some deployments place Ollama behind a gateway that requires an API key.
        # Ollama itself typically doesn't require this, but adding headers is harmless.
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
            headers["X-API-Key"] = api_key
        req = urllib.request.Request(
            url=url,
            data=data,
            headers=headers,
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            last_err = f"HTTPError {e.code}: {body[:4000]}"
        except Exception as e:
            last_err = f"request error: {e}"
        else:
            # Ollama returns JSON like {"response": "...", ...}
            try:
                outer = json.loads(body)
                raw_text = outer.get("response", "")
            except Exception as e:
                raw_text = ""
                last_err = f"failed to parse ollama outer JSON: {e} | body_head={body[:2000]}"
            else:
                summary_json, parse_err = parse_summary_json(raw_text)
                if summary_json is not None:
                    return summary_json, raw_text, attempts, None
                last_err = parse_err or "unknown parse error"

        # backoff before retry
        sleep_s = min(60.0, (2 ** (attempt - 1)) + random.random())
        logging.warning(
            "Ollama call failed (attempt %s/%s): %s; sleeping %.1fs",
            attempt,
            max_retries,
            last_err,
            sleep_s,
        )
        time.sleep(sleep_s)

    return None, "", attempts, last_err


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def append_jsonl(path: str, record: Dict[str, Any]) -> None:
    ensure_parent_dir(path)
    line = json.dumps(record, ensure_ascii=False)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_audit_csv_from_jsonl(output_jsonl: str, audit_csv: str, audit_n: int) -> None:
    if not os.path.exists(output_jsonl):
        logging.warning("JSONL not found, skip audit CSV: %s", output_jsonl)
        return

    rows: List[Dict[str, Any]] = []
    with open(output_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if len(rows) >= audit_n:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            rows.append(
                {
                    "window_id": obj.get("window_id"),
                    "anchor_date": obj.get("anchor_date"),
                    "price_window_start": obj.get("price_window_start"),
                    "price_window_end": obj.get("price_window_end"),
                    "text_window_start": obj.get("text_window_start"),
                    "text_window_end": obj.get("text_window_end"),
                    "article_count_sum": obj.get("article_count_sum"),
                    "summary_text": obj.get("summary_text"),
                }
            )

    ensure_parent_dir(audit_csv)
    with open(audit_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "window_id",
                "anchor_date",
                "price_window_start",
                "price_window_end",
                "text_window_start",
                "text_window_end",
                "article_count_sum",
                "summary_text",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def _get_nested(d: Any, path: List[str]) -> Any:
    cur = d
    for k in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


def write_summary_csv_from_jsonl(output_jsonl: str, summary_csv: str) -> None:
    """
    Write a full, window-level summary table (one row per window) from JSONL.
    This is convenient for downstream reasoning in spreadsheet/ETL tools.
    """
    if not summary_csv:
        return
    if not os.path.exists(output_jsonl):
        logging.warning("JSONL not found, skip summary CSV: %s", output_jsonl)
        return

    fieldnames = [
        "window_id",
        "anchor_date",
        "price_window_start",
        "price_window_end",
        "text_window_start",
        "text_window_end",
        "article_count_sum",
        "summary_text",
        # Useful structured columns extracted from summary_json (best-effort)
        "price_window_trend",
        "bias_for_next_period",
        "confidence",
        "main_driver",
        "risk_note",
        # Keep full JSON for traceability (stringified)
        "summary_json_str",
        "error",
    ]

    ensure_parent_dir(summary_csv)
    with open(summary_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        with open(output_jsonl, "r", encoding="utf-8") as fin:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue

                sj = obj.get("summary_json")
                price_trend = _get_nested(sj, ["price_context", "window_trend"]) if sj else None
                bias = _get_nested(sj, ["overall_judgement", "bias_for_next_period"]) if sj else None
                conf = _get_nested(sj, ["overall_judgement", "confidence"]) if sj else None
                driver = _get_nested(sj, ["overall_judgement", "main_driver"]) if sj else None
                risk = _get_nested(sj, ["overall_judgement", "risk_note"]) if sj else None

                writer.writerow(
                    {
                        "window_id": obj.get("window_id"),
                        "anchor_date": obj.get("anchor_date"),
                        "price_window_start": obj.get("price_window_start"),
                        "price_window_end": obj.get("price_window_end"),
                        "text_window_start": obj.get("text_window_start"),
                        "text_window_end": obj.get("text_window_end"),
                        "article_count_sum": obj.get("article_count_sum"),
                        "summary_text": obj.get("summary_text"),
                        "price_window_trend": price_trend,
                        "bias_for_next_period": bias,
                        "confidence": conf,
                        "main_driver": driver,
                        "risk_note": risk,
                        "summary_json_str": (
                            json.dumps(sj, ensure_ascii=False) if sj is not None else None
                        ),
                        "error": obj.get("error"),
                    }
                )


def explain_choices() -> str:
    return (
        "1) Why price_window=20 and text_window=5:\n"
        "- 20 trading days roughly corresponds to one month of trading activity, "
        "enough to capture trend, drawdown, and volatility structure; common in technical features.\n"
        "- News impact on prices is usually more recent; 5 trading days covers about one week "
        "of narrative change, reducing stale-information dilution and controlling prompt length.\n\n"
        "2) Why summaries can be generated offline before reasoning:\n"
        "- Summaries compress long text into structured signals (events, categories, direction, "
        "strength, uncertainty), yielding a stable, reproducible, indexable intermediate product.\n"
        "- Downstream reasoning consumes JSONL instead of raw long text, enabling faster runs, "
        "easier version comparison, manual audit, and feature extraction/retrieval.\n\n"
        "3) How window metadata helps manual inspection:\n"
        "- `*_start/end` + `anchor_date` let you verify slice boundaries align as expected.\n"
        "- `price_window_values` allows quick visual check that in-window price movement "
        "matches the `price_context` description.\n"
        "- `article_count_sum` identifies news-sparse windows (model may be less confident).\n"
        "- `text_window_concat` supports spot-checking concatenation order and missing-value "
        "replacement (\"No information available\").\n"
    )


def main(argv: Optional[List[str]] = None) -> int:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_input = os.path.abspath(
        os.path.join(script_dir, "..", "data", "aligned_futures_articles_upto_2026-01-16_preprocessed_with_myr_cols_next_to_price.csv")
    )
    default_output_jsonl = os.path.abspath(
        os.path.join(script_dir, "..", "_local_runs", "summary_outputs", "palm_windows_summaries.jsonl")
    )
    default_audit_csv = os.path.abspath(
        os.path.join(script_dir, "..", "_local_runs", "summary_outputs", "audit_first30_windows.csv")
    )
    default_summary_csv = os.path.abspath(
        os.path.join(script_dir, "..", "_local_runs", "summary_outputs", "palm_windows_summary_table.csv")
    )

    p = argparse.ArgumentParser(description="Build windows and generate Ollama summaries (JSONL).")
    p.add_argument("--input_csv", default=default_input, help="Input cleaned CSV path.")
    p.add_argument("--output_jsonl", default=default_output_jsonl, help="Output JSONL path.")
    p.add_argument("--audit_csv", default=default_audit_csv, help="Audit CSV path.")
    p.add_argument(
        "--summary_csv",
        default=default_summary_csv,
        help='Full summary CSV table path (one row per window). Use "" to disable.',
    )
    p.add_argument("--model_name", default="qwen3.5 9b", help="Ollama model name.")
    p.add_argument("--price_lookback", type=int, default=20, help="Price lookback trading days.")
    p.add_argument("--text_lookback", type=int, default=5, help="Text lookback trading days.")
    p.add_argument("--audit_n", type=int, default=30, help="How many windows to write into audit CSV.")
    p.add_argument("--max_retries", type=int, default=5, help="Max retries per window on failure.")
    p.add_argument("--timeout_s", type=float, default=120.0, help="HTTP timeout seconds for Ollama.")
    p.add_argument("--base_url", default="http://localhost:11434", help="Ollama base URL.")
    p.add_argument(
        "--api_key",
        default="ollama",
        help='API key for gateways/proxies (sent as Authorization Bearer and X-API-Key). Use "" to disable.',
    )
    p.add_argument(
        "--debug_print_prompt_n",
        type=int,
        default=0,
        help="Print the first N prompts (DEBUG log) to inspect window content. Default 0.",
    )
    p.add_argument(
        "--inspect_n",
        type=int,
        default=0,
        help="Inspect the first N built windows (print raw/compressed char counts) then exit. Default 0.",
    )
    p.add_argument("--seed", type=int, default=None, help="Optional generation seed (Ollama options.seed).")
    p.add_argument("-v", "--verbose", action="count", default=0, help="Increase logging verbosity.")
    p.add_argument("--print_explain", action="store_true", help="Print design rationale and exit.")

    args = p.parse_args(argv)
    setup_logging(args.verbose)

    if args.print_explain:
        print(explain_choices())
        return 0

    logging.info("Input CSV: %s", os.path.abspath(args.input_csv))
    logging.info("Output JSONL: %s", os.path.abspath(args.output_jsonl))
    logging.info("Audit CSV: %s", os.path.abspath(args.audit_csv))
    logging.info("Summary CSV: %s", os.path.abspath(args.summary_csv) if args.summary_csv else "(disabled)")
    logging.info(
        "Params: model=%s price_lookback=%s text_lookback=%s",
        args.model_name,
        args.price_lookback,
        args.text_lookback,
    )

    df = read_csv_clean(args.input_csv)
    done_ids = load_completed_window_ids(args.output_jsonl)
    if done_ids:
        logging.info("Resume mode: found %d completed window_ids in output.", len(done_ids))

    samples = list(build_window_samples(df, args.price_lookback, args.text_lookback))
    logging.info("Total eligible windows: %d", len(samples))

    if args.inspect_n and args.inspect_n > 0:
        n_show = min(int(args.inspect_n), len(samples))
        print("window_id,raw_text_chars,compressed_text_chars,article_count_in_window")
        for s in samples[:n_show]:
            print(f"{s.window_id},{s.raw_text_chars},{s.compressed_text_chars},{s.article_count_in_window}")
        return 0

    iterator: Iterable[WindowSample] = samples
    if tqdm is not None:
        iterator = tqdm(iterator, total=len(samples), desc="windows")

    written = 0
    skipped = 0
    failed = 0
    for sample in iterator:
        if sample.window_id in done_ids:
            skipped += 1
            continue

        prompt = build_prompt(sample)
        if args.debug_print_prompt_n and (written + failed) < args.debug_print_prompt_n:
            logging.debug("PROMPT window_id=%s\n%s", sample.window_id, prompt)
        summary_json, raw_text, attempts, err = ollama_generate(
            args.model_name,
            prompt,
            timeout_s=args.timeout_s,
            max_retries=args.max_retries,
            base_url=args.base_url,
            api_key=(args.api_key if str(args.api_key).strip() else None),
            seed=args.seed,
        )

        summary_text = None
        if summary_json is not None:
            summary_text = summary_json.get("window_summary")

        record: Dict[str, Any] = {
            "window_id": sample.window_id,
            "anchor_date": sample.anchor_date,
            "price_window_start": sample.price_window_start,
            "price_window_end": sample.price_window_end,
            "text_window_start": sample.text_window_start,
            "text_window_end": sample.text_window_end,
            "price_window_values": sample.price_window_values,
            "text_window_concat": sample.text_window_concat,
            "text_window_compressed": sample.text_window_compressed,
            "raw_text_chars": sample.raw_text_chars,
            "compressed_text_chars": sample.compressed_text_chars,
            "article_count_sum": sample.article_count_sum,
            "article_count_in_window": sample.article_count_in_window,
            "summary_json": summary_json,
            "summary_text": summary_text,
            "ollama_model": args.model_name,
            "attempt_count": attempts,
            "prompt_chars": len(prompt),
            "response_chars": len(raw_text or ""),
            "error": err,
        }

        append_jsonl(args.output_jsonl, record)
        done_ids.add(sample.window_id)

        if summary_json is None:
            failed += 1
            logging.error("Window failed: %s | err=%s", sample.window_id, err)
        else:
            written += 1

        # Keep audit CSV always reflecting the first N records currently in JSONL.
        if (written + failed + skipped) % 10 == 0:
            write_audit_csv_from_jsonl(args.output_jsonl, args.audit_csv, args.audit_n)

    write_audit_csv_from_jsonl(args.output_jsonl, args.audit_csv, args.audit_n)
    if args.summary_csv and str(args.summary_csv).strip():
        write_summary_csv_from_jsonl(args.output_jsonl, args.summary_csv)

    logging.info(
        "Done. written=%d failed=%d skipped=%d output=%s",
        written,
        failed,
        skipped,
        os.path.abspath(args.output_jsonl),
    )
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

