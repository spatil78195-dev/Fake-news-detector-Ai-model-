"""
scheduler/news_fetcher.py
-------------------------
Daily background job that fetches fresh news articles from NewsData.io
(English, Hindi, Marathi) with GDELT DOC 2.0 as fallback.

Replaces the old NewsAPI.org integration (Phase 3).
Articles are stored UNLABELLED — never auto-labelled by our own model.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import List

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from core.db import insert_article
from core.evidence import search_gdelt, search_newsdata

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(LOGS_DIR, exist_ok=True)

FETCH_LANGUAGES: List[str] = ["en", "hi", "mr"]
FETCH_TOPICS: List[str] = ["india", "world", "health", "technology", "science"]


def _write_log(lines: List[str]) -> None:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    log_path = os.path.join(LOGS_DIR, f"fetch_{today}.log")
    with open(log_path, "a", encoding="utf-8") as fh:
        for line in lines:
            fh.write(line + "\n")


def fetch_and_store() -> int:
    """
    Fetch latest headlines from NewsData.io (with GDELT fallback) in
    English, Hindi, and Marathi, and store them unlabelled in MongoDB.
    """
    ts = datetime.now(timezone.utc).isoformat()
    lines = ["", "=" * 60, f"  News Fetch Run (NewsData/GDELT) — {ts}", "=" * 60]

    stored_count = 0
    total_fetched = 0

    for lang in FETCH_LANGUAGES:
        for topic in FETCH_TOPICS:
            articles, status = search_newsdata(topic, language=lang)
            provider = "newsdata"

            if status in ("missing_key", "rate_limited", "timeout", "error", "no_results"):
                articles, gdelt_status = search_gdelt(topic, language=lang)
                provider = "gdelt"
                status = gdelt_status

            lines.append(f"\n[{lang.upper()} / {topic}] provider={provider} status={status} count={len(articles)}")

            for art in articles:
                total_fetched += 1
                url = art.get("url") or ""
                title = art.get("title") or ""
                if not url or not title:
                    continue

                doc = {
                    "url": url,
                    "title": title,
                    "description": "",
                    "content": "",
                    "source": art.get("publisher") or "Unknown",
                    "language": lang,
                    "topic": topic,
                    "published_at": art.get("date") or "",
                    "label": None,
                    "label_source": "unlabelled",
                    "confidence": None,
                    "fetched_at": datetime.now(timezone.utc),
                    "origin": provider,
                }

                if insert_article(doc):
                    stored_count += 1
                    lines.append(f"  [+] {title[:70]}  (unlabelled, {provider})")

    summary = (
        f"\nSummary: fetched={total_fetched}  "
        f"stored={stored_count}  "
        f"duplicates_skipped={total_fetched - stored_count}"
    )
    lines.append(summary)
    lines.append(f"Run finished at {datetime.now(timezone.utc).isoformat()}")
    _write_log(lines)
    logger.info("[Fetcher] %s", summary.strip())
    return stored_count
