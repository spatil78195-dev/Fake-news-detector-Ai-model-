"""
app.py
------
Fake News Detector — Production Flask Application
with Automated Self-Learning System

Routes (Prediction):
  GET  /                     → main dashboard (index.html)
  POST /predict              → { text } → prediction JSON
  POST /api/url-check        → URL article prediction
  POST /api/image-check      → image manipulation analysis
  POST /api/voice-check      → audio transcription + prediction
  POST /api/lang-check       → multilingual prediction
  GET  /api/sample           → sample articles for UI demo
  GET  /health               → health check

Routes (Admin):
  GET  /admin                → admin dashboard (admin.html)
  GET  /api/admin/status     → live system status JSON
  GET  /api/admin/versions   → model version history JSON
  GET  /api/admin/logs       → last N lines of latest log
  POST /api/admin/retrain    → trigger manual retrain (password-protected)
  POST /api/admin/fetch-now  → trigger immediate news fetch

Self-Learning:
  APScheduler runs two background jobs:
    • Daily  at FETCH_HOUR    → scheduler.news_fetcher.fetch_and_store()
    • Weekly at RETRAIN_HOUR  → scheduler.retrainer.retrain_model()

  Predictions are NEVER blocked during retraining.
  The model is hot-swapped atomically via ModelManager after each retrain.

Usage:
  python app.py                        # dev
  gunicorn app:app --workers 2 --bind 0.0.0.0:5000   # prod
"""

import hmac
import logging
import os
import re
from datetime import datetime, timedelta, timezone
from functools import wraps

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from flask import Flask, jsonify, render_template, request, session

try:
    from flask_limiter import Limiter
    from flask_limiter.util import get_remote_address
    LIMITER_OK = True
except ImportError:
    LIMITER_OK = False

# ── Configure logging ─────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Feature modules (graceful — missing deps won't crash the app) ─────────────
try:
    from features.url_checker import extract_article, source_credibility
    URL_CHECKER_OK = True
    logger.info("[App] URL checker loaded successfully.")
except Exception as _e:
    URL_CHECKER_OK = False
    logger.warning("[App] URL checker unavailable: %s", _e)

try:
    from features.image_checker import analyse_image
    IMAGE_CHECKER_OK = True
    logger.info("[App] Image checker loaded successfully.")
except Exception as _e:
    IMAGE_CHECKER_OK = False
    logger.warning("[App] Image checker unavailable: %s", _e)

try:
    from features.voice_checker import transcribe_audio
    VOICE_CHECKER_OK = True
    logger.info("[App] Voice checker loaded successfully.")
except Exception as _e:
    VOICE_CHECKER_OK = False
    logger.warning("[App] Voice checker unavailable: %s", _e)

try:
    from features.lang_support import prepare_for_prediction
    LANG_SUPPORT_OK = True
    logger.info("[App] Language support loaded successfully.")
except Exception as _e:
    LANG_SUPPORT_OK = False
    logger.warning("[App] Language support unavailable: %s", _e)

# ── Core ML + evidence modules ────────────────────────────────────────────────
from core.evidence      import format_writing_style_risk, verify_claim
from core.model_manager import manager           # thread-safe singleton
from core.prediction    import predict_text      # unified ML + heuristic prediction
from core.preprocessor  import preprocess        # shared NLP pipeline

try:
    from core.db import (
        count_articles,
        get_articles_today_count,
        get_model_versions,
        get_training_runs,
    )
    DB_OK = True
except Exception as _e:
    DB_OK = False
    logger.warning("[App] DB module unavailable: %s", _e)
    def count_articles(label=None): return 0
    def get_articles_today_count(): return 0
    def get_model_versions(limit=20): return []
    def get_training_runs(limit=10): return []

# ── Scheduler jobs ────────────────────────────────────────────────────────────
try:
    from scheduler.news_fetcher import fetch_and_store
    NEWS_FETCHER_OK = True
except Exception as _e:
    NEWS_FETCHER_OK = False
    logger.warning("[App] News fetcher unavailable: %s", _e)
    def fetch_and_store(): return 0

try:
    from scheduler.retrainer import retrain_model
    RETRAINER_OK = True
except Exception as _e:
    RETRAINER_OK = False
    logger.warning("[App] Retrainer unavailable: %s", _e)
    def retrain_model(): return {"success": False, "message": "Retrainer not available."}

# ── Config (no hardcoded secrets or default passwords) ────────────────────────
def _require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(
            f"Missing required environment variable: {name}. "
            "Set it in your .env file or hosting environment before starting the app."
        )
    return value

SECRET_KEY            = _require_env("SECRET_KEY")
ADMIN_PASSWORD        = os.getenv("ADMIN_PASSWORD", "").strip()
if not ADMIN_PASSWORD:
    logger.warning(
        "[Admin] ADMIN_PASSWORD is not set — admin login is DISABLED (fail-closed) "
        "until ADMIN_PASSWORD is configured in environment variables."
    )
IS_PRODUCTION         = os.getenv("FLASK_ENV", "production").lower() == "production"
FETCH_HOUR            = int(os.getenv("FETCH_HOUR", "7"))
RETRAIN_DAY_OF_WEEK   = os.getenv("RETRAIN_DAY_OF_WEEK", "mon")
RETRAIN_HOUR          = int(os.getenv("RETRAIN_HOUR", "2"))

# Input size limits
MAX_TEXT_LENGTH = 20_000
MAX_URL_LENGTH  = 2_048
MAX_IMAGE_BYTES = 10 * 1024 * 1024   # 10 MB
MAX_AUDIO_BYTES = 25 * 1024 * 1024   # 25 MB
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}
ALLOWED_AUDIO_EXTS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aiff"}

# ---------------------------------------------------------------------------
# Flask application
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config.update(
    SECRET_KEY=SECRET_KEY,
    MAX_CONTENT_LENGTH=MAX_AUDIO_BYTES,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=IS_PRODUCTION,
    PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
)

# ── Rate limiting (in-memory — compatible with Render free plan) ──────────────
if LIMITER_OK:
    limiter = Limiter(
        key_func=get_remote_address,
        app=app,
        default_limits=["120 per minute"],
        storage_uri="memory://",
    )
    def rate_limit(rule: str):
        return limiter.limit(rule)
else:
    logger.warning(
        "[App] Flask-Limiter not installed — rate limiting disabled. "
        "Run: pip install Flask-Limiter"
    )
    def rate_limit(rule: str):
        def _decorator(fn):
            return fn
        return _decorator


# ── Security headers ──────────────────────────────────────────────────────────
@app.after_request
def _add_security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


# ── Safe error handlers ───────────────────────────────────────────────────────
@app.errorhandler(413)
def _handle_payload_too_large(_exc):
    return jsonify({"error": "Uploaded file or request is too large (max 25 MB)."}), 413


@app.errorhandler(429)
def _handle_rate_limit(_exc):
    return jsonify({"error": "Too many requests. Please wait a moment and try again."}), 429


@app.errorhandler(500)
def _handle_internal_error(exc):
    logger.exception("[App] Unhandled server error: %s", exc)
    return jsonify({"error": "An internal server error occurred. Please try again later."}), 500


# ── Admin authentication helpers ──────────────────────────────────────────────
def _is_admin_authenticated() -> bool:
    return session.get("admin_authenticated") is True


def _verify_admin_password(candidate: str) -> bool:
    if not ADMIN_PASSWORD:
        return False
    if not isinstance(candidate, str) or not candidate:
        return False
    return hmac.compare_digest(
        candidate.encode("utf-8"),
        ADMIN_PASSWORD.encode("utf-8"),
    )


def require_admin(fn):
    @wraps(fn)
    def _wrapper(*args, **kwargs):
        if not _is_admin_authenticated():
            return jsonify({"error": "Authentication required."}), 401
        return fn(*args, **kwargs)
    return _wrapper

# ---------------------------------------------------------------------------
# APScheduler — Background task scheduler
# ---------------------------------------------------------------------------
_scheduler = None

def _start_scheduler() -> None:
    """
    Initialise and start the APScheduler BackgroundScheduler with two jobs:
      1. Daily news fetch   (every day at FETCH_HOUR UTC)
      2. Weekly model retrain (every RETRAIN_DAY_OF_WEEK at RETRAIN_HOUR UTC)
    """
    global _scheduler
    if not NEWS_FETCHER_OK or not RETRAINER_OK:
        logger.warning("[Scheduler] Scheduler jobs skipped — fetcher/retrainer unavailable.")
        return

    try:
        from apscheduler.schedulers.background import BackgroundScheduler
        from apscheduler.triggers.cron         import CronTrigger

        _scheduler = BackgroundScheduler(timezone="UTC", daemon=True)

        # ── Job 1: Daily news fetch ──────────────────────────────────────────
        _scheduler.add_job(
            func     = fetch_and_store,
            trigger  = CronTrigger(hour=FETCH_HOUR, minute=0),
            id       = "daily_news_fetch",
            name     = "Daily NewsAPI Fetch",
            replace_existing = True,
            misfire_grace_time = 600,       # allow up to 10-min late start
        )

        # ── Job 2: Weekly retrain (disabled in Phase 2 — no auto-label retraining) ──
        if os.getenv("AUTO_RETRAIN_ENABLED", "false").lower() == "true":
            _scheduler.add_job(
                func     = retrain_model,
                trigger  = CronTrigger(
                    day_of_week = RETRAIN_DAY_OF_WEEK,
                    hour        = RETRAIN_HOUR,
                    minute      = 0,
                ),
                id       = "weekly_retrain",
                name     = "Weekly Model Retrain (disabled for auto-labels)",
                replace_existing = True,
                misfire_grace_time = 3600,
            )

        _scheduler.start()
        logger.info(
            "[Scheduler] Started — fetch daily at %02d:00 UTC | "
            "auto-label retrain DISABLED",
            FETCH_HOUR,
        )

    except ImportError:
        logger.warning(
            "[Scheduler] APScheduler not installed — background jobs disabled. "
            "Run:  pip install apscheduler"
        )
    except Exception as exc:
        logger.error("[Scheduler] Failed to start: %s", exc)


def _get_next_run_time(job_id: str) -> str | None:
    """Return ISO string of the next scheduled run for a given job ID."""
    if _scheduler is None:
        return None
    try:
        job = _scheduler.get_job(job_id)
        if job and job.next_run_time:
            return job.next_run_time.isoformat()
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Sample articles for the frontend demo
# ---------------------------------------------------------------------------
SAMPLES = [
    {
        "label": "fake",
        "title": "Government Admits to Secret Mind-Control Programme",
        "text": (
            "Whistleblowers inside the Pentagon have confirmed that a decades-long "
            "mind-control programme using 5G towers has been operating in secret. "
            "Officials deny any knowledge of the project, but leaked documents show "
            "otherwise. The mainstream media refuses to report this bombshell revelation. "
            "Share before this gets censored! The deep state is running out of time."
        ),
    },
    {
        "label": "real",
        "title": "Federal Reserve Raises Interest Rates Amid Inflation Concerns",
        "text": (
            "The Federal Reserve raised its benchmark interest rate by 25 basis points "
            "on Wednesday, continuing its campaign to bring inflation back to the 2% target. "
            "Chair Jerome Powell said the decision reflects the committee's commitment to "
            "restoring price stability while sustaining a strong labour market. "
            "Markets had widely anticipated the move, with futures pricing in a 90% probability "
            "of the hike ahead of the announcement."
        ),
    },
    {
        "label": "fake",
        "title": "Scientists Discover COVID Vaccine Contains Microchip",
        "text": (
            "Independent researchers have published findings showing that COVID-19 vaccines "
            "contain nano-sized microchips designed to track and control the population. "
            "Big Pharma and government agencies are suppressing this information. "
            "Thousands of doctors who speak out are being silenced and deplatformed. "
            "The globalist agenda is becoming clear — wake up and refuse the jab!"
        ),
    },
    {
        "label": "real",
        "title": "NASA Artemis Mission Successfully Enters Lunar Orbit",
        "text": (
            "NASA's Artemis spacecraft successfully entered lunar orbit on Friday after a "
            "six-day journey from Earth, marking a major milestone in the agency's plan to "
            "return astronauts to the Moon. Flight controllers at Johnson Space Center "
            "confirmed the orbital insertion burn completed nominally. The mission will "
            "conduct a series of critical tests before a crewed landing attempt planned "
            "for later in the decade."
        ),
    },
]


# ===========================================================================
# PREDICTION ROUTES  (unchanged public API)
# ===========================================================================

@app.route("/")
def index():
    """Serve the main dashboard page."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
@rate_limit("20 per minute")
def predict():
    """
    POST { "text": "<news article>" }
    Returns prediction JSON compatible with the existing frontend.
    Uses ModelManager for thread-safe inference.
    """
    if not manager.is_ready:
        return jsonify({
            "error": "Model not loaded. Please train the model first and restart the server."
        }), 503

    data = request.get_json(silent=True)
    if not data or "text" not in data:
        return jsonify({"error": "Request body must contain a 'text' field."}), 400

    raw_text = str(data["text"]).strip()
    if len(raw_text) < 20:
        return jsonify({"error": "Please enter at least 20 characters of news text."}), 400
    if len(raw_text) > MAX_TEXT_LENGTH:
        return jsonify({"error": f"Text is too long (max {MAX_TEXT_LENGTH:,} characters)."}), 413

    try:
        pred = predict_text(raw_text)
        evidence = verify_claim(raw_text)
        style_risk = format_writing_style_risk(pred)

        return jsonify({
            # Phase 3 evidence-first fields
            "verdict":            evidence["verdict"],
            "reason":             evidence["reason"],
            "claim":              evidence["claim"],
            "language":           evidence["language"],
            "sources":            evidence["sources"],
            "writing_style_risk": style_risk,
            "evidence_status": {
                "cached":    evidence["cached"],
                "providers": evidence["providers"],
            },
            # Legacy compatibility fields
            "result":     pred["result"],
            "confidence": pred["confidence"],
            "fake_prob":  pred["fake_prob"],
            "real_prob":  pred["real_prob"],
            "word_count": len(raw_text.split()),
            "signals":    pred.get("signals", {}),
            "uncertain":  pred.get("uncertain", False),
        })
    except ValueError:
        return jsonify({"error": "Could not analyze the provided text. Please include readable words."}), 400
    except Exception:
        logger.exception("[Predict] Unexpected error")
        return jsonify({"error": "Prediction failed. Please try again."}), 500


# ===========================================================================
# PUBLIC REST API v1  (documented at GET /api/v1/docs)
# ===========================================================================

@app.route("/api/v1/health", methods=["GET"])
def v1_health():
    """Public v1 health check."""
    return jsonify({
        "status": "ok",
        "api_version": "1.0",
        "model_loaded": manager.is_ready,
    })


@app.route("/api/v1/verify", methods=["POST"])
@rate_limit("20 per minute")
def v1_verify():
    """
    Public verification endpoint.
    Body: { "text": "<claim or article>", "language": "en|hi|mr" (optional) }
    """
    data = request.get_json(silent=True) or {}
    raw_text = str(data.get("text", "")).strip()
    lang_hint = str(data.get("language", "")).strip().lower() or None

    if len(raw_text) < 20:
        return jsonify({"error": "Field 'text' must be at least 20 characters."}), 400
    if len(raw_text) > MAX_TEXT_LENGTH:
        return jsonify({"error": f"Field 'text' exceeds max length ({MAX_TEXT_LENGTH:,} chars)."}), 413
    if lang_hint and lang_hint not in ("en", "hi", "mr"):
        return jsonify({"error": "Field 'language' must be one of: en, hi, mr."}), 400

    try:
        evidence = verify_claim(raw_text, language=lang_hint)
        writing_style_risk = None
        if manager.is_ready:
            try:
                ml_text = raw_text
                if evidence["language"] in ("hi", "mr") and LANG_SUPPORT_OK:
                    ml_text = prepare_for_prediction(raw_text).get("translated_text", raw_text)
                pred = predict_text(ml_text)
                writing_style_risk = format_writing_style_risk(pred)
            except Exception:
                logger.warning("[API v1] Writing-style scoring skipped.")

        return jsonify({
            "api_version": "1.0",
            "verdict": evidence["verdict"],
            "reason": evidence["reason"],
            "claim": evidence["claim"],
            "language": evidence["language"],
            "sources": evidence["sources"],
            "writing_style_risk": writing_style_risk,
            "evidence_status": {
                "cached": evidence["cached"],
                "providers": evidence["providers"],
            },
        })
    except Exception:
        logger.exception("[API v1] Verification error")
        return jsonify({"error": "Verification failed. Please try again."}), 500


@app.route("/api/v1/docs", methods=["GET"])
def v1_docs():
    """Return concise JSON documentation for the public v1 REST API."""
    return jsonify({
        "name": "FakeGuard AI Public Verification API",
        "version": "1.0",
        "verdicts": ["True", "False", "Misleading", "Unverified"],
        "notes": [
            "News matches are supporting coverage, not proof.",
            "No matching evidence returns Unverified, never False.",
            "writing_style_risk measures language patterns only, not factual truth.",
        ],
        "endpoints": [
            {
                "method": "GET",
                "path": "/api/v1/health",
                "description": "Service and model readiness check.",
            },
            {
                "method": "POST",
                "path": "/api/v1/verify",
                "rate_limit": "20 per minute",
                "request_body": {
                    "text": "string (required, 20 to 20000 chars)",
                    "language": "string (optional: en, hi, mr)",
                },
                "response_fields": [
                    "verdict", "reason", "claim", "language",
                    "sources", "writing_style_risk", "evidence_status",
                ],
            },
        ],
    })


@app.route("/api/report", methods=["POST"])
@rate_limit("10 per minute")
def report_wrong_result():
    """Accept user feedback when a verification result looks wrong."""
    data = request.get_json(silent=True) or {}
    claim = str(data.get("claim", "")).strip()[:500]
    verdict = str(data.get("verdict", "")).strip()[:40]
    note = str(data.get("note", "")).strip()[:1000]

    if not claim and not note:
        return jsonify({"error": "Please include a brief note or claim to report."}), 400

    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        logs_dir = os.path.join(base_dir, "logs")
        os.makedirs(logs_dir, exist_ok=True)
        report_path = os.path.join(logs_dir, "reports.log")
        ts = datetime.now(timezone.utc).isoformat()
        safe_claim = claim.replace("\n", " ").replace("\r", " ")
        safe_verdict = verdict.replace("\n", " ").replace("\r", " ")
        safe_note = note.replace("\n", " ").replace("\r", " ")
        with open(report_path, "a", encoding="utf-8") as fh:
            fh.write(f"[{ts}] verdict={safe_verdict} | claim={safe_claim} | note={safe_note}\n")
        return jsonify({"success": True, "message": "Thank you. Your feedback has been recorded."})
    except Exception:
        logger.exception("[Report] Failed to save user report")
        return jsonify({"error": "Could not save your report right now. Please try again."}), 500


@app.route("/api/sample", methods=["GET"])
def sample_articles():
    """Return sample news articles for the frontend demo carousel."""
    return jsonify(SAMPLES)


@app.route("/health", methods=["GET"])
def health():
    """Health check — for uptime monitors and deployment platforms."""
    info = manager.get_info()
    return jsonify({
        "status":       "ok",
        "model_loaded": manager.is_ready,
        "is_training":  info.get("is_training", False),
        "version_id":   info.get("version_id"),
        "accuracy":     info.get("accuracy"),
        "features": {
            "url_checker":   URL_CHECKER_OK,
            "image_checker": IMAGE_CHECKER_OK,
            "voice_checker": VOICE_CHECKER_OK,
            "lang_support":  LANG_SUPPORT_OK,
            "db":            DB_OK,
        }
    })


# ===========================================================================
# ADVANCED FEATURE ROUTES  (graceful degradation if deps missing)
# ===========================================================================

@app.route("/api/url-check", methods=["POST"])
@rate_limit("10 per minute")
def url_check():
    """Extract article from URL (SSRF-protected), run ML prediction, score source credibility."""
    if not URL_CHECKER_OK:
        return jsonify({"error": "URL checker is currently unavailable."}), 503

    if not manager.is_ready:
        return jsonify({"error": "Model not loaded."}), 503

    data = request.get_json(silent=True)
    if not data or "url" not in data:
        return jsonify({"error": "Request body must contain a 'url' field."}), 400

    url = str(data["url"]).strip()
    if not url:
        return jsonify({"error": "Please enter a URL."}), 400
    if len(url) > MAX_URL_LENGTH:
        return jsonify({"error": f"URL is too long (max {MAX_URL_LENGTH} characters)."}), 400

    try:
        extracted = extract_article(url)
        if "error" in extracted:
            return jsonify({"error": extracted["error"]}), 422

        title = extracted.get("title", "")
        text  = extracted.get("text", "")

        if len(text.split()) < 20:
            return jsonify({"error": "Extracted text too short for reliable prediction."}), 422

        target_url = extracted.get("final_url", url)
        pred = predict_text(text[:MAX_TEXT_LENGTH])
        evidence = verify_claim(f"{title}. {text[:600]}" if title else text[:600])
        style_risk = format_writing_style_risk(pred)
        cred = source_credibility(target_url, title, text)

        return jsonify({
            "verdict":            evidence["verdict"],
            "reason":             evidence["reason"],
            "claim":              evidence["claim"],
            "language":           evidence["language"],
            "sources":            evidence["sources"],
            "writing_style_risk": style_risk,
            "evidence_status": {
                "cached":    evidence["cached"],
                "providers": evidence["providers"],
            },
            "result":      pred["result"],
            "confidence":  pred["confidence"],
            "fake_prob":   pred["fake_prob"],
            "real_prob":   pred["real_prob"],
            "word_count":  len(text.split()),
            "title":       title,
            "excerpt":     text[:400] + ("..." if len(text) > 400 else ""),
            "credibility": cred,
            "method":      extracted.get("method", "unknown"),
        })
    except Exception:
        logger.exception("[URL-Check] Error")
        return jsonify({"error": "URL analysis failed. Please try again."}), 500


@app.route("/api/image-check", methods=["POST"])
@rate_limit("10 per minute")
def image_check():
    """Analyse image for manipulation using ELA + EXIF + OpenCV."""
    if not IMAGE_CHECKER_OK:
        return jsonify({"error": "Image checker is currently unavailable."}), 503

    if "image" not in request.files:
        return jsonify({"error": "No image file provided. Use field name 'image'."}), 400

    f = request.files["image"]
    if not f.filename:
        return jsonify({"error": "Empty filename."}), 400

    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in ALLOWED_IMAGE_EXTS:
        return jsonify({"error": "Unsupported image type. Allowed: JPG, PNG, GIF, WEBP, BMP."}), 400

    file_bytes = f.read(MAX_IMAGE_BYTES + 1)
    if len(file_bytes) > MAX_IMAGE_BYTES:
        return jsonify({"error": "Image too large (max 10 MB)."}), 413

    try:
        result = analyse_image(file_bytes, f.filename)
        if "error" in result:
            logger.warning("[Image-Check] Rejected image: %s", result["error"])
            return jsonify({"error": "Could not analyze the uploaded image. Please try another file."}), 422
        return jsonify(result)
    except Exception:
        logger.exception("[Image-Check] Error")
        return jsonify({"error": "Image analysis failed. Please try again."}), 500


@app.route("/api/voice-check", methods=["POST"])
@rate_limit("6 per minute")
def voice_check():
    """Transcribe audio then run ML prediction on transcript."""
    if not VOICE_CHECKER_OK:
        return jsonify({"error": "Voice checker is currently unavailable."}), 503

    if not manager.is_ready:
        return jsonify({"error": "Model not loaded."}), 503

    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided. Use field name 'audio'."}), 400

    f = request.files["audio"]
    if not f.filename:
        return jsonify({"error": "Empty filename."}), 400

    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in ALLOWED_AUDIO_EXTS:
        return jsonify({"error": "Unsupported audio type. Allowed: WAV, MP3, OGG, FLAC, M4A, AIFF."}), 400

    file_bytes = f.read(MAX_AUDIO_BYTES + 1)
    if len(file_bytes) > MAX_AUDIO_BYTES:
        return jsonify({"error": "Audio file too large (max 25 MB)."}), 413

    try:
        trans_result = transcribe_audio(file_bytes, f.filename)
        if "error" in trans_result:
            logger.warning("[Voice-Check] Transcription error: %s", trans_result["error"])
            return jsonify({"error": trans_result["error"]}), 422

        transcript = trans_result["transcript"]
        word_count = trans_result["word_count"]

        if word_count < 10:
            return jsonify({
                "transcript": transcript,
                "word_count": word_count,
                "error": "Transcript too short for reliable prediction (min 10 words).",
            }), 422

        pred = predict_text(transcript[:MAX_TEXT_LENGTH])
        evidence = verify_claim(transcript[:600])
        style_risk = format_writing_style_risk(pred)

        return jsonify({
            "verdict":            evidence["verdict"],
            "reason":             evidence["reason"],
            "claim":              evidence["claim"],
            "language":           evidence["language"],
            "sources":            evidence["sources"],
            "writing_style_risk": style_risk,
            "evidence_status": {
                "cached":    evidence["cached"],
                "providers": evidence["providers"],
            },
            "transcript": transcript,
            "word_count": word_count,
            "result":     pred["result"],
            "confidence": pred["confidence"],
            "fake_prob":  pred["fake_prob"],
            "real_prob":  pred["real_prob"],
            "signals":    pred.get("signals", {}),
        })
    except Exception:
        logger.exception("[Voice-Check] Error")
        return jsonify({"error": "Voice analysis failed. Please try again."}), 500


@app.route("/api/lang-check", methods=["POST"])
@rate_limit("15 per minute")
def lang_check():
    """Detect language, translate to English if needed, then predict."""
    if not LANG_SUPPORT_OK:
        return jsonify({"error": "Language support is currently unavailable."}), 503

    if not manager.is_ready:
        return jsonify({"error": "Model not loaded."}), 503

    data = request.get_json(silent=True)
    if not data or "text" not in data:
        return jsonify({"error": "Request body must contain a 'text' field."}), 400

    raw_text = str(data["text"]).strip()
    if len(raw_text) < 20:
        return jsonify({"error": "Please enter at least 20 characters."}), 400
    if len(raw_text) > MAX_TEXT_LENGTH:
        return jsonify({"error": f"Text is too long (max {MAX_TEXT_LENGTH:,} characters)."}), 413

    try:
        lang_result  = prepare_for_prediction(raw_text)
        english_text = lang_result.get("translated_text", raw_text)
        detected_code = lang_result.get("detected_lang_code", "en")

        pred = predict_text(english_text)
        # Search evidence in the original language for HI/MR, else English
        evidence_lang = detected_code if detected_code in ("en", "hi", "mr") else "en"
        evidence_text = raw_text if evidence_lang in ("hi", "mr") else english_text
        evidence = verify_claim(evidence_text, language=evidence_lang)
        style_risk = format_writing_style_risk(pred)

        return jsonify({
            "verdict":            evidence["verdict"],
            "reason":             evidence["reason"],
            "claim":              evidence["claim"],
            "language":           evidence["language"],
            "sources":            evidence["sources"],
            "writing_style_risk": style_risk,
            "evidence_status": {
                "cached":    evidence["cached"],
                "providers": evidence["providers"],
            },
            "result":              pred["result"],
            "confidence":          pred["confidence"],
            "fake_prob":           pred["fake_prob"],
            "real_prob":           pred["real_prob"],
            "word_count":          len(raw_text.split()),
            "detected_lang_code":  detected_code,
            "detected_lang_name":  lang_result.get("detected_lang_name", "English"),
            "original_text":       raw_text,
            "translated_text":     english_text,
            "translation_note":    lang_result.get("translation_note", ""),
            "translation_warning": lang_result.get("translation_warning", ""),
        })
    except ValueError:
        return jsonify({"error": "Could not analyze the provided text."}), 400
    except Exception:
        logger.exception("[Lang-Check] Error")
        return jsonify({"error": "Language check failed. Please try again."}), 500


# ===========================================================================
# ADMIN ROUTES (ALL protected by session authentication)
# ===========================================================================

@app.route("/admin")
def admin_dashboard():
    """Serve the admin control panel (shows login gate if unauthenticated)."""
    return render_template("admin.html", authenticated=_is_admin_authenticated())


@app.route("/api/admin/login", methods=["POST"])
@rate_limit("5 per minute")
def admin_login():
    """Authenticate admin session using ADMIN_PASSWORD."""
    if not ADMIN_PASSWORD:
        return jsonify({
            "error": "Admin login is disabled because ADMIN_PASSWORD is not configured on the server."
        }), 503

    data = request.get_json(silent=True) or {}
    password = data.get("password", "")
    if not _verify_admin_password(password):
        logger.warning("[Admin] Failed login attempt from %s", request.remote_addr)
        return jsonify({"error": "Invalid admin password."}), 401

    session.clear()
    session["admin_authenticated"] = True
    session.permanent = True
    logger.info("[Admin] Admin session started.")
    return jsonify({"authenticated": True})


@app.route("/api/admin/logout", methods=["POST"])
def admin_logout():
    """End the current admin session."""
    session.clear()
    return jsonify({"authenticated": False})


@app.route("/api/admin/status", methods=["GET"])
@require_admin
def admin_status():
    """
    Return live system status JSON consumed by the admin dashboard.
    """
    model_info   = manager.get_info()
    total        = count_articles()
    fake_count   = count_articles(label=0)
    real_count   = count_articles(label=1)
    today_count  = get_articles_today_count()

    # Serialise datetime objects in model_info
    if isinstance(model_info.get("trained_at"), datetime):
        model_info["trained_at"] = model_info["trained_at"].isoformat()

    return jsonify({
        "model_info": model_info,
        "article_stats": {
            "total": total,
            "fake":  fake_count,
            "real":  real_count,
            "today": today_count,
        },
        "next_jobs": {
            "fetch":   _get_next_run_time("daily_news_fetch"),
            "retrain": _get_next_run_time("weekly_retrain"),
        },
        "recent_runs": _serialise_docs(get_training_runs(limit=5)),
    })


@app.route("/api/admin/versions", methods=["GET"])
@require_admin
def admin_versions():
    """Return model version history."""
    versions = get_model_versions(limit=20)
    return jsonify({"versions": _serialise_docs(versions)})


@app.route("/api/admin/logs", methods=["GET"])
@require_admin
def admin_logs():
    """Return the last N lines of today's training or fetch log."""
    try:
        lines = int(request.args.get("lines", 100))
    except ValueError:
        lines = 100
    lines = max(1, min(lines, 500))

    log_output = _read_latest_log(lines)
    return jsonify({"log": log_output})


@app.route("/api/admin/retrain", methods=["POST"])
@require_admin
@rate_limit("2 per minute")
def admin_retrain():
    """
    Trigger an immediate retrain cycle (requires authenticated admin session).
    """
    if not RETRAINER_OK:
        return jsonify({"error": "Retrainer not available."}), 503

    if manager.is_training:
        return jsonify({
            "success": False,
            "message": "A retrain is already in progress. Please wait for it to finish.",
        }), 409

    logger.info("[Admin] Manual retrain triggered by admin dashboard.")

    try:
        result = retrain_model()
    except Exception:
        logger.exception("[Admin] Manual retrain failed")
        return jsonify({"success": False, "message": "Retrain failed. Check server logs."}), 500

    return jsonify({
        "success":  result.get("success", False),
        "accuracy": result.get("accuracy"),
        "replaced": result.get("replaced", False),
        "message":  result.get("message", ""),
    })


@app.route("/api/admin/fetch-now", methods=["POST"])
@require_admin
@rate_limit("3 per minute")
def admin_fetch_now():
    """
    Trigger an immediate news fetch cycle (requires authenticated admin session).
    """
    if not NEWS_FETCHER_OK:
        return jsonify({"error": "News fetcher not available."}), 503

    logger.info("[Admin] Manual news fetch triggered.")
    try:
        stored = fetch_and_store()
    except Exception:
        logger.exception("[Admin] Manual news fetch failed")
        return jsonify({"success": False, "message": "News fetch failed. Check server logs."}), 500

    return jsonify({
        "success": True,
        "stored":  stored,
        "message": f"News fetch complete. {stored} new articles stored.",
    })


# ===========================================================================
# HELPERS
# ===========================================================================

def _read_latest_log(n: int = 100) -> str:
    """
    Read the last `n` lines from the most recent log file
    (training or fetch log, whichever is newest).
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    logs_dir = os.path.join(base_dir, "logs")

    if not os.path.isdir(logs_dir):
        return "(no logs directory found)"

    # Find the newest log file
    try:
        log_files = sorted(
            [f for f in os.listdir(logs_dir) if f.endswith(".log")],
            reverse=True,
        )
        if not log_files:
            return "(no log files yet — run a retrain or news fetch first)"

        log_path = os.path.join(logs_dir, log_files[0])
        with open(log_path, "r", encoding="utf-8") as fh:
            all_lines = fh.readlines()

        tail = all_lines[-n:] if len(all_lines) > n else all_lines
        return "".join(tail)

    except Exception as exc:
        return f"(error reading log: {exc})"


def _serialise_docs(docs: list) -> list:
    """
    Convert a list of MongoDB documents (which may contain datetime objects)
    to plain JSON-serialisable dicts.
    """
    result = []
    for doc in docs:
        clean = {}
        for k, v in doc.items():
            if isinstance(v, datetime):
                clean[k] = v.isoformat()
            else:
                clean[k] = v
        result.append(clean)
    return result


# ===========================================================================
# ENTRY POINT
# ===========================================================================

if __name__ == "__main__":
    # Start the background scheduler (news fetch + auto-retrain)
    _start_scheduler()

    logger.info("[App] Starting Fake News Detector server…")
    logger.info("[App] Admin dashboard: http://localhost:5000/admin")
    logger.info("[App] Main app:        http://localhost:5000/")

    # Debug mode for local development only
    # In production use:  gunicorn app:app --workers 2 --bind 0.0.0.0:5000
    app.run(debug=False, host="0.0.0.0", port=5000, use_reloader=False)
