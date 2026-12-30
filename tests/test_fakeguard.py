"""
tests/test_fakeguard.py
-----------------------
Automated test suite for FakeGuard AI with mocked external APIs.

Run:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

import requests

# Ensure repo root is importable
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Set required env vars for testing (never real secrets)
os.environ.setdefault("SECRET_KEY", "unit-test-secret-key")
os.environ.setdefault("ADMIN_PASSWORD", "unit-test-admin-password")
os.environ.setdefault("FLASK_ENV", "development")

import nltk  # noqa: E402
nltk.download = lambda *args, **kwargs: True
try:
    nltk.corpus.stopwords.words("english")
except Exception:
    nltk.corpus.stopwords.words = lambda _lang: [
        "the", "is", "in", "a", "an", "of", "to", "and", "on", "for", "with"
    ]

import app as flask_app  # noqa: E402
from core.evidence import clear_cache, verify_claim  # noqa: E402
from features.url_checker import _safe_fetch_html, _validate_url  # noqa: E402
from integrations.telegram_bot import format_reply, handle_text_message  # noqa: E402


def _mock_response(status_code: int, payload: dict) -> mock.MagicMock:
    resp = mock.MagicMock()
    resp.status_code = status_code
    resp.headers = {"content-type": "application/json"}
    resp.json.return_value = payload
    return resp


class FakeGuardVerificationTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_cache()
        self.client = flask_app.app.test_client()

    def test_formal_style_fake_claim_returns_false_from_factcheck(self) -> None:
        """A polished, formal-sounding claim must still be marked False if fact-checkers debunk it."""
        formal_claim = (
            "According to a preliminary institutional memorandum released on Monday, "
            "the central bank has discontinued all 500-rupee banknotes effective immediately."
        )
        fc_resp = _mock_response(200, {
            "claims": [{
                "text": "Central bank discontinued all 500-rupee banknotes",
                "claimReview": [{
                    "publisher": {"name": "PIB Fact Check"},
                    "title": "Central bank has NOT discontinued 500-rupee banknotes",
                    "textualRating": "False",
                    "reviewDate": "2026-01-10T00:00:00Z",
                    "url": "https://factcheck.example.org/500-note",
                }],
            }]
        })
        nd_resp = _mock_response(200, {"results": []})
        gdelt_resp = _mock_response(200, {"articles": []})
        low_risk_pred = {
            "result": "Real",
            "confidence": 88.0,
            "fake_prob": 12.0,
            "real_prob": 88.0,
            "signals": {"fake_signals": [], "real_signals": []},
            "uncertain": False,
        }

        with mock.patch.dict(os.environ, {"FACTCHECK_API_KEY": "k1", "NEWSDATA_API_KEY": "k2"}), \
             mock.patch("core.evidence.requests.get", side_effect=[fc_resp, nd_resp, gdelt_resp]), \
             mock.patch("app.predict_text", return_value=low_risk_pred):
            r = self.client.post("/api/v1/verify", json={"text": formal_claim})

        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertEqual(body["verdict"], "False")
        self.assertEqual(body["sources"][0]["publisher"], "PIB Fact Check")
        # ML writing style risk stays separate from the truth verdict
        self.assertEqual(body["writing_style_risk"]["level"], "Low")
        self.assertIn("not proof", body["writing_style_risk"]["note"].lower())

    def test_true_news_with_no_search_match_returns_unverified(self) -> None:
        """When no fact-check or news source matches, verdict MUST be Unverified (never False)."""
        text = "A community library in Pune opened a new Braille reading section on Tuesday morning."
        empty_fc = _mock_response(200, {"claims": []})
        empty_nd = _mock_response(200, {"results": []})
        empty_gdelt = _mock_response(200, {"articles": []})

        with mock.patch.dict(os.environ, {"FACTCHECK_API_KEY": "k1", "NEWSDATA_API_KEY": "k2"}), \
             mock.patch("core.evidence.requests.get", side_effect=[empty_fc, empty_nd, empty_gdelt]):
            res = verify_claim(text)

        self.assertEqual(res["verdict"], "Unverified")
        self.assertIn("does not mean the claim is false", res["reason"].lower())

    def test_hindi_input_queries_with_hindi_language(self) -> None:
        """Hindi text should be detected as 'hi' and search NewsData/FactCheck in Hindi."""
        hindi_text = "महाराष्ट्र और देश में नई डिजिटल शिक्षा योजना की शुरुआत की गई है"
        fc_resp = _mock_response(200, {"claims": []})
        nd_resp = _mock_response(200, {
            "results": [{
                "title": "देश में नई डिजिटल शिक्षा योजना की शुरुआत",
                "description": "सरकार ने डिजिटल शिक्षा योजना शुरू की है",
                "link": "https://hindi.example.org/education",
                "source_name": "Hindi News",
                "pubDate": "2026-02-01 10:00:00",
            }]
        })

        with mock.patch.dict(os.environ, {"FACTCHECK_API_KEY": "k1", "NEWSDATA_API_KEY": "k2"}), \
             mock.patch("core.evidence.requests.get", side_effect=[fc_resp, nd_resp]) as mocked_get:
            res = verify_claim(hindi_text)

        self.assertEqual(res["language"], "hi")
        self.assertEqual(res["verdict"], "Unverified")
        self.assertEqual(len(res["sources"]), 1)
        # Confirm NewsData was queried with language=hi
        nd_call_params = mocked_get.call_args_list[1].kwargs.get("params", {})
        self.assertEqual(nd_call_params.get("language"), "hi")

    def test_api_failure_gracefully_returns_unverified(self) -> None:
        """If every upstream API fails (429, timeout, network error), return Unverified cleanly."""
        rl_resp = _mock_response(429, {})
        with mock.patch.dict(os.environ, {"FACTCHECK_API_KEY": "k1", "NEWSDATA_API_KEY": "k2"}), \
             mock.patch("core.evidence.requests.get", side_effect=[rl_resp, requests.Timeout(), requests.ConnectionError("offline")]):
            r = self.client.post("/api/v1/verify", json={
                "text": "Ministry of Finance announced updated tax filing deadlines for small businesses."
            })

        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertEqual(body["verdict"], "Unverified")
        self.assertEqual(body["evidence_status"]["providers"]["google_factcheck"], "rate_limited")
        self.assertEqual(body["evidence_status"]["providers"]["newsdata"], "timeout")
        self.assertEqual(body["evidence_status"]["providers"]["gdelt"], "error")

    def test_public_docs_and_health_endpoints(self) -> None:
        r_health = self.client.get("/api/v1/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.get_json()["api_version"], "1.0")

        r_docs = self.client.get("/api/v1/docs")
        self.assertEqual(r_docs.status_code, 200)
        self.assertIn("Unverified", r_docs.get_json()["verdicts"])

    def test_ssrf_blocks_private_ips_and_redirects(self) -> None:
        for url in ("http://127.0.0.1/", "http://localhost/", "http://169.254.169.254/", "http://10.0.0.1/"):
            self.assertIsNotNone(_validate_url(url), f"Expected blocked URL: {url}")

        redir = mock.MagicMock()
        redir.status_code = 302
        redir.headers = {"Location": "http://127.0.0.1/secret"}
        with mock.patch("features.url_checker._validate_url", side_effect=[None, "Private or internal IP addresses are not allowed."]), \
             mock.patch("features.url_checker.requests.get", return_value=redir):
            out = _safe_fetch_html("https://example.com/news")
            self.assertIn("error", out)

    def test_admin_endpoints_require_auth(self) -> None:
        for path, method in (
            ("/api/admin/status", "GET"),
            ("/api/admin/versions", "GET"),
            ("/api/admin/logs", "GET"),
            ("/api/admin/fetch-now", "POST"),
            ("/api/admin/retrain", "POST"),
        ):
            r = self.client.open(path, method=method)
            self.assertEqual(r.status_code, 401, f"{method} {path} should require auth")

    def test_admin_login_fails_closed_when_password_unset(self) -> None:
        with mock.patch.object(flask_app, "ADMIN_PASSWORD", ""):
            r_login = self.client.post("/api/admin/login", json={"password": "anything"})
            self.assertEqual(r_login.status_code, 503)
            r_status = self.client.get("/api/admin/status")
            self.assertEqual(r_status.status_code, 401)

    def test_telegram_bot_formatting_and_mocked_call(self) -> None:
        sample_result = {
            "verdict": "Unverified",
            "reason": "No matching fact-checks found.",
            "sources": [{"publisher": "Example News", "date": "2026-02-10", "title": "Headline", "url": "https://example.com"}],
            "writing_style_risk": {"level": "Low", "score": 18.0},
        }
        msg = format_reply(sample_result)
        self.assertIn("Verdict: Unverified", msg)
        self.assertIn("Example News", msg)

        fake_api_resp = _mock_response(200, sample_result)
        with mock.patch("integrations.telegram_bot.requests.post", return_value=fake_api_resp):
            reply = handle_text_message("This is a sample headline with enough characters.", "http://localhost:5000")
        self.assertIn("Verdict: Unverified", reply)


if __name__ == "__main__":
    unittest.main()
