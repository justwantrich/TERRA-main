"""Canonical retrieval-text builder shared by TRM memory build and inference.

The memory side (``reasoner/memory/build_memory.py``) embeds one ``retrieval_text``
per train window; the query side (``reasoner/inference/run_with_trm.py``) embeds a
``query_text`` per val/test window and compares them by cosine similarity.

For dense retrieval to be meaningful, the two strings MUST share the same schema:
same fields, same order, same rendering. Previously they diverged — the query text
appended a 48-point ``historical_prices_tail`` that the memory text never contained,
and the two sides rendered ``price_context`` / ``overall_judgement`` differently
(field extraction vs ``json.dumps``). That asymmetry meant part of every query
embedding was matching against tokens absent from every document.

This module is the single source of truth for that schema. Both sides call
``build_retrieval_text`` with the fields available at *both* build and inference time
(price_stats, summary_json, historical_prices, text_availability). Per-window unique
identifiers (window_id, anchor_date) are intentionally excluded from the embedded
text: they carry no transferable signal and only inject noise into the embedding.

NOTE: changing this schema invalidates previously built embeddings. Rebuild
``trm_memory.jsonl`` (re-run ``build_memory.py``) after modifying this file so the
stored memory embeddings and fresh query embeddings come from the same schema.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional


def word_truncate(text: str, max_words: int) -> str:
    words = str(text or "").strip().split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[: int(max_words)]).strip()


def news_intensity(summary_json: Optional[Dict[str, Any]]) -> Dict[str, int]:
    """Signed news profile derived from key_events impact directions.

    Surfaced directly in the retrieval text so the (potentially strong) directional
    signal participates in similarity matching instead of staying buried in
    numeric_memory. ``net_sentiment = bullish - bearish``.
    """
    sj = summary_json if isinstance(summary_json, dict) else {}
    ke = sj.get("key_events") if isinstance(sj.get("key_events"), list) else []
    ke = [e for e in ke if isinstance(e, dict)]
    impacts = [
        str(e.get("impact_direction") or e.get("impact") or "unknown").strip().lower()
        for e in ke
    ]
    bull = sum(1 for x in impacts if x == "bullish")
    bear = sum(1 for x in impacts if x == "bearish")
    mixed = sum(1 for x in impacts if x == "mixed")
    return {
        "news_count": int(len(ke)),
        "bullish": int(bull),
        "bearish": int(bear),
        "mixed": int(mixed),
        "net_sentiment": int(bull - bear),
    }


def build_retrieval_text(
    *,
    text_availability: Any,
    price_stats: Optional[Dict[str, Any]],
    summary_json: Optional[Dict[str, Any]],
    historical_prices: Optional[List[Any]],
    max_words: int = 220,
    price_tail: int = 48,
    price_round: int = 6,
) -> str:
    """Build the canonical retrieval/query text. Identical schema on both sides."""
    sj = summary_json if isinstance(summary_json, dict) else {}
    ps = price_stats if isinstance(price_stats, dict) else {}
    ta = str(text_availability or "").strip().lower() or "unknown"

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
        ev_lines.append(f"{impact}: {event} ({reason})" if reason else f"{impact}: {event}")

    ni = news_intensity(sj)

    hp = historical_prices if isinstance(historical_prices, list) else []
    hp_tail: List[Any] = []
    for x in hp[-int(price_tail):]:
        try:
            hp_tail.append(round(float(x), int(price_round)))
        except Exception:
            continue

    ps_line = (
        f"price_stats: last={ps.get('end', ps.get('last', ''))} min={ps.get('min', '')} "
        f"max={ps.get('max', '')} mean={ps.get('mean', '')} std={ps.get('std', '')}"
    )
    pc_line = (
        f"price_context: window_trend={pc.get('window_trend', pc.get('trend', 'unknown'))} "
        f"volatility={pc.get('volatility_status', pc.get('volatility', ''))}"
    )
    oj_line = (
        f"overall_judgement: bias={oj.get('bias_for_next_period', oj.get('bias', ''))} "
        f"confidence={oj.get('confidence', '')} main_driver={oj.get('main_driver', oj.get('driver', ''))}"
    )
    ni_line = (
        f"news_intensity: news_count={ni['news_count']} bullish={ni['bullish']} "
        f"bearish={ni['bearish']} mixed={ni['mixed']} net_sentiment={ni['net_sentiment']}"
    )

    text = (
        f"text_availability={ta}\n"
        f"{ps_line}\n"
        f"{pc_line}\n"
        f"{oj_line}\n"
        f"{ni_line}\n"
        f"window_summary={ws}\n"
        f"key_events={'; '.join(ev_lines) if ev_lines else '(none)'}\n"
        f"historical_prices_tail={json.dumps(hp_tail, ensure_ascii=False)}"
    ).strip()

    return word_truncate(text, max_words)
