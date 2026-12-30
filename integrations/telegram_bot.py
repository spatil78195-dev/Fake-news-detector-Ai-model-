"""
integrations/telegram_bot.py
----------------------------
Lightweight Telegram bot client for FakeGuard AI.
Calls the public REST API (POST /api/v1/verify) using long polling.

Setup:
  1. Create a bot with @BotFather on Telegram to get TELEGRAM_BOT_TOKEN.
  2. Set environment variables (never hardcode secrets):
       TELEGRAM_BOT_TOKEN=<your-token>
       FAKEGUARD_API_URL=https://your-app.onrender.com   # or http://localhost:5000
  3. Run:
       python integrations/telegram_bot.py
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List

import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

TELEGRAM_API_BASE = "https://api.telegram.org/bot{token}/{method}"
DEFAULT_API_URL = "http://localhost:5000"
VERDICT_ICONS = {
    "True": "✅",
    "False": "❌",
    "Misleading": "⚠️",
    "Unverified": "❔",
}


def format_reply(result: Dict[str, Any]) -> str:
    """Format a /api/v1/verify JSON payload as a concise Telegram message."""
    verdict = result.get("verdict", "Unverified")
    icon = VERDICT_ICONS.get(verdict, "❔")
    reason = result.get("reason") or "Not enough evidence found."

    lines: List[str] = [
        f"{icon} Verdict: {verdict}",
        reason,
    ]

    sources = result.get("sources") or []
    if sources:
        lines.append("\nSources:")
        for src in sources[:3]:
            publisher = src.get("publisher") or "Source"
            date = f" ({src['date']})" if src.get("date") else ""
            title = src.get("title") or "Untitled"
            url = src.get("url") or ""
            lines.append(f"• {publisher}{date}: {title}\n  {url}".rstrip())

    wsr = result.get("writing_style_risk")
    if isinstance(wsr, dict) and wsr.get("level"):
        lines.append(
            f"\nWriting style risk: {wsr['level']} ({wsr.get('score', 0)}%) — not proof of truth."
        )

    lines.append("\nDisclaimer: Missing match = Unverified, not False.")
    return "\n".join(lines)


def handle_text_message(text: str, api_url: str, timeout: float = 15.0) -> str:
    """Handle an incoming Telegram message and return the reply string."""
    cleaned = (text or "").strip()
    if cleaned in ("/start", "/help"):
        return (
            "Send me a news headline or claim (at least 20 characters) in "
            "English, Hindi, or Marathi and I will check fact-checks and news coverage."
        )
    if len(cleaned) < 20:
        return "Please send at least 20 characters so I can extract and check a claim."

    verify_url = f"{api_url.rstrip('/')}/api/v1/verify"
    try:
        resp = requests.post(verify_url, json={"text": cleaned}, timeout=timeout)
        data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
        if resp.status_code >= 400:
            return f"Could not verify right now: {data.get('error', 'Server error.')}"
        return format_reply(data)
    except requests.Timeout:
        return "Verification timed out. Please try again in a moment."
    except requests.RequestException as exc:
        logger.warning("[Telegram] API error: %s", exc)
        return "FakeGuard AI server is unreachable right now. Please try again later."


def _tg_call(token: str, method: str, payload: Dict[str, Any], timeout: float = 35.0) -> Dict[str, Any]:
    url = TELEGRAM_API_BASE.format(token=token, method=method)
    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def run_polling() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    api_url = os.getenv("FAKEGUARD_API_URL", DEFAULT_API_URL).strip()
    if not token:
        raise RuntimeError("Missing required environment variable: TELEGRAM_BOT_TOKEN")

    logger.info("[Telegram] Starting polling against API: %s", api_url)
    offset = 0

    while True:
        try:
            data = _tg_call(token, "getUpdates", {"offset": offset, "timeout": 25})
            for update in data.get("result", []):
                offset = update["update_id"] + 1
                msg = update.get("message") or {}
                chat_id = (msg.get("chat") or {}).get("id")
                text = msg.get("text")
                if not chat_id or not text:
                    continue
                reply = handle_text_message(text, api_url=api_url)
                _tg_call(token, "sendMessage", {
                    "chat_id": chat_id,
                    "text": reply,
                    "disable_web_page_preview": True,
                }, timeout=15.0)
        except Exception as exc:
            logger.warning("[Telegram] Polling loop error: %s", exc)
            time.sleep(3)


if __name__ == "__main__":
    run_polling()
