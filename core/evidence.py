"""
core/evidence.py
----------------
Evidence-based claim verification engine for FakeGuard AI (Phase 3).

Pipeline:
  1. Extract the main claim and search keywords from input text (EN / HI / MR).
  2. Check Google Fact Check Tools API (FACTCHECK_API_KEY).
  3. Check NewsData.io API (NEWSDATA_API_KEY) in English, Hindi, or Marathi.
  4. Fall back to GDELT DOC 2.0 API (free, no key) if NewsData.io is unavailable
     or returns no relevant matches.
  5. Check claim-to-source alignment (not just keyword match).
  6. Produce verdict: True | False | Misleading | Unverified.

Rules enforced:
  - A news match is supporting coverage, NOT proof.
  - No match means Unverified, NEVER False.
  - Writing style ML score is kept separate from truth verdicts.
  - In-memory TTL cache (Render free-plan friendly).
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests

logger = logging.getLogger(__name__)

# ── API endpoints & config ────────────────────────────────────────────────────
FACTCHECK_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
NEWSDATA_URL = "https://newsdata.io/api/1/latest"
GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"

REQUEST_TIMEOUT = float(os.getenv("EVIDENCE_TIMEOUT", "6"))
CACHE_TTL_SECONDS = int(os.getenv("EVIDENCE_CACHE_TTL", "1800"))  # 30 min
CACHE_MAX_SIZE = 256
SUPPORTED_LANGS = {"en", "hi", "mr"}

# ── Thread-safe in-memory TTL cache ───────────────────────────────────────────
_cache_lock = threading.RLock()
_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}

# ── Text & claim extraction helpers ───────────────────────────────────────────
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
_PREFIX_RE = re.compile(
    r"^\s*(?:breaking|urgent|exclusive|alert|shocking|watch|viral|share before[^:]*)\s*[:!\-–—]\s*",
    re.I,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9\u0900-\u097f]+")
_MULTI_SPACE_RE = re.compile(r"\s+")

_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "has", "had",
    "were", "was", "are", "is", "be", "been", "being", "will", "would", "could",
    "should", "about", "into", "over", "after", "before", "between", "under",
    "again", "further", "then", "once", "here", "there", "when", "where", "why",
    "how", "all", "any", "both", "each", "few", "more", "most", "other", "some",
    "such", "only", "own", "same", "than", "too", "very", "just", "also", "said",
    "says", "told", "new", "one", "two", "its", "their", "they", "them", "who",
    "what", "which", "your", "our", "out", "now", "news", "report", "reports",
    "according", "video", "photo", "image", "post", "claim", "claims",
    # Common Hindi/Marathi stopwords
    "है", "हैं", "था", "थे", "थी", "और", "या", "के", "की", "का", "को", "में",
    "से", "पर", "ने", "यह", "वह", "इस", "उस", "भी", "एक", "जो", "तो", "कि",
    "आहे", "आहेत", "होते", "होती", "आणि", "किंवा", "मध्ये", "साठी", "त्या", "या",
}

_NEGATION_OR_DEBUNK_RE = re.compile(
    r"\b(?:false|fake|hoax|debunked|misleading|untrue|not\s+true|no\s+evidence|"
    r"denies|denied|refutes|refuted|baseless|fabricated|myth|rumou?r|fact[- ]?check|"
    r"doctored|manipulated|scam|wrong|incorrect)\b"
    r"|फर्जी|झूठ|अफवाह|खोटा|खोटी|गलत|निराधार",
    re.I,
)

# Fact-check textualRating mapping
_FC_FALSE_TERMS = (
    "false", "fake", "hoax", "pants on fire", "fabricated", "baseless",
    "incorrect", "untrue", "scam", "satire", "altered", "doctored", "four pinocchios",
    "फर्जी", "झूठ", "खोटा", "खोटी", "गलत",
)
_FC_MISLEADING_TERMS = (
    "misleading", "half true", "half-true", "partially", "mostly false",
    "missing context", "out of context", "unproven", "exaggerated", "mixed",
    "needs context", "disputed", "inaccurate", "partly", "भ्रामक",
)
_FC_TRUE_TERMS = (
    "true", "correct", "accurate", "verified", "mostly true", "legitimate",
    "सही", "सच", "सत्य", "खरं", "खरे",
)


def clear_cache() -> None:
    """Clear the in-memory evidence cache (useful in tests)."""
    with _cache_lock:
        _cache.clear()


def detect_script_language(text: str, hint: Optional[str] = None) -> str:
    """Return 'en', 'hi', or 'mr' based on hint or Unicode script."""
    if hint and hint.lower() in SUPPORTED_LANGS:
        return hint.lower()
    devanagari = sum(1 for ch in text if "\u0900" <= ch <= "\u097f")
    if devanagari >= 4:
        # Marathi-specific function words / verbs (avoid shared place names like महाराष्ट्र)
        mr_markers = ("आहे", "आहेत", "नाही", "म्हणाले", "झाले", "त्यांनी", "आणि", "साठी", "केली", "केले")
        hi_markers = ("है", "हैं", "नहीं", "और", "गई", "गया", "गए", "कहा", "किया", "में")
        mr_hits = sum(1 for w in mr_markers if w in text.split())
        hi_hits = sum(1 for w in hi_markers if w in text.split())
        if mr_hits > hi_hits:
            return "mr"
        return "hi"
    return "en"


def extract_claim(text: str, max_chars: int = 220) -> str:
    """
    Extract the primary verifiable claim sentence from raw input text.
    """
    cleaned = _URL_RE.sub(" ", str(text or ""))
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    if not cleaned:
        return ""

    # Remove viral lead-in prefixes
    cleaned = _PREFIX_RE.sub("", cleaned).strip()
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if len(s.strip()) >= 12]
    if not sentences:
        return cleaned[:max_chars]

    # Prefer the first substantive sentence (often the headline/lead claim)
    best = sentences[0]
    for s in sentences[:4]:
        if 25 <= len(s) <= 200 and not s.lower().startswith(("share ", "forward ", "subscribe ")):
            best = s
            break

    if len(best) > max_chars:
        best = best[:max_chars].rsplit(" ", 1)[0].strip()
    return best


def _extract_keywords(text: str, max_words: int = 8) -> List[str]:
    """Extract compact, informative search keywords (supports EN & Devanagari)."""
    tokens = _TOKEN_RE.findall(text.lower())
    seen = set()
    keywords: List[str] = []
    for tok in tokens:
        if len(tok) < 3 and not ("\u0900" <= tok[0] <= "\u097f"):
            continue
        if tok in _STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        keywords.append(tok)
        if len(keywords) >= max_words:
            break
    return keywords


def _build_query(claim: str) -> str:
    keywords = _extract_keywords(claim, max_words=8)
    return " ".join(keywords) if keywords else claim[:100].strip()


def _assess_alignment(claim: str, source_title: str, source_snippet: str = "") -> Tuple[str, float]:
    """
    Check whether a source actually talks about the same claim and whether it
    appears to support, contradict, or only loosely relate to it.
    """
    claim_kw = set(_extract_keywords(claim, max_words=12))
    if not claim_kw:
        return "unrelated", 0.0

    src_text = f"{source_title} {source_snippet}".strip()
    src_kw = set(_extract_keywords(src_text, max_words=40))
    overlap = claim_kw & src_kw
    score = len(overlap) / len(claim_kw)

    if len(overlap) < 2 and score < 0.35:
        return "unrelated", round(score, 2)

    claim_has_neg = bool(_NEGATION_OR_DEBUNK_RE.search(claim))
    src_has_neg = bool(_NEGATION_OR_DEBUNK_RE.search(src_text))

    if src_has_neg and not claim_has_neg:
        return "contradicts", round(score, 2)
    if score >= 0.40 or len(overlap) >= 3:
        return "supports", round(score, 2)
    return "related", round(score, 2)


def _map_factcheck_rating(rating_text: str) -> str:
    """Normalize a fact-checker's textual rating into our 4 verdict labels."""
    r = str(rating_text or "").strip().lower()
    if not r:
        return "Unverified"
    # Check misleading / partial BEFORE pure true/false
    if any(term in r for term in _FC_MISLEADING_TERMS):
        return "Misleading"
    if any(term in r for term in _FC_FALSE_TERMS):
        return "False"
    if any(term in r for term in _FC_TRUE_TERMS):
        return "True"
    return "Unverified"


def _cache_key(claim: str, language: str) -> str:
    raw = f"{language}:{claim.strip().lower()}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _cache_get(key: str) -> Optional[Dict[str, Any]]:
    with _cache_lock:
        entry = _cache.get(key)
        if not entry:
            return None
        expires_at, value = entry
        if time.time() > expires_at:
            _cache.pop(key, None)
            return None
        return dict(value)


def _cache_set(key: str, value: Dict[str, Any]) -> None:
    with _cache_lock:
        if len(_cache) >= CACHE_MAX_SIZE:
            # Drop oldest expiring entry
            oldest_key = min(_cache.keys(), key=lambda k: _cache[k][0])
            _cache.pop(oldest_key, None)
        _cache[key] = (time.time() + CACHE_TTL_SECONDS, dict(value))


# ── Provider 1: Google Fact Check Tools API ───────────────────────────────────

def search_google_factcheck(query: str, language: str = "en") -> Tuple[List[Dict[str, Any]], str]:
    """Return (sources, status). Status: ok | no_results | missing_key | rate_limited | timeout | error."""
    api_key = os.getenv("FACTCHECK_API_KEY", "").strip()
    if not api_key:
        return [], "missing_key"

    params = {
        "query": query,
        "key": api_key,
        "pageSize": 5,
    }
    if language in SUPPORTED_LANGS:
        params["languageCode"] = language

    try:
        resp = requests.get(FACTCHECK_URL, params=params, timeout=REQUEST_TIMEOUT)
    except requests.Timeout:
        logger.warning("[Evidence] Google Fact Check timed out.")
        return [], "timeout"
    except requests.RequestException as exc:
        logger.warning("[Evidence] Google Fact Check request error: %s", exc)
        return [], "error"

    if resp.status_code == 429:
        logger.warning("[Evidence] Google Fact Check rate limited (429).")
        return [], "rate_limited"
    if resp.status_code >= 400:
        logger.warning("[Evidence] Google Fact Check returned HTTP %s.", resp.status_code)
        return [], "error"

    try:
        data = resp.json()
    except ValueError:
        return [], "error"

    claims = data.get("claims") or []
    sources: List[Dict[str, Any]] = []
    for item in claims:
        claim_text = item.get("text", "")
        reviews = item.get("claimReview") or []
        for rev in reviews:
            title = rev.get("title") or claim_text or "Fact Check"
            alignment, overlap = _assess_alignment(query, f"{claim_text} {title}")
            if alignment == "unrelated":
                continue
            rating = rev.get("textualRating") or ""
            publisher = (rev.get("publisher") or {}).get("name") or "Fact Checker"
            sources.append({
                "type": "fact_check",
                "publisher": publisher,
                "title": title,
                "claim_reviewed": claim_text,
                "rating": rating,
                "verdict": _map_factcheck_rating(rating),
                "date": (rev.get("reviewDate") or "")[:10],
                "url": rev.get("url") or "",
                "alignment": alignment,
                "overlap_score": overlap,
            })

    return sources, ("ok" if sources else "no_results")


# ── Provider 2: NewsData.io API ───────────────────────────────────────────────

def search_newsdata(query: str, language: str = "en") -> Tuple[List[Dict[str, Any]], str]:
    """Search NewsData.io in English, Hindi, or Marathi."""
    api_key = os.getenv("NEWSDATA_API_KEY", "").strip()
    if not api_key:
        return [], "missing_key"

    lang = language if language in SUPPORTED_LANGS else "en"
    params = {
        "apikey": api_key,
        "q": query[:100],
        "language": lang,
        "size": 5,
    }

    try:
        resp = requests.get(NEWSDATA_URL, params=params, timeout=REQUEST_TIMEOUT)
    except requests.Timeout:
        logger.warning("[Evidence] NewsData.io timed out.")
        return [], "timeout"
    except requests.RequestException as exc:
        logger.warning("[Evidence] NewsData.io request error: %s", exc)
        return [], "error"

    if resp.status_code == 429:
        logger.warning("[Evidence] NewsData.io rate limited (429).")
        return [], "rate_limited"
    if resp.status_code >= 400:
        logger.warning("[Evidence] NewsData.io returned HTTP %s.", resp.status_code)
        return [], "error"

    try:
        data = resp.json()
    except ValueError:
        return [], "error"

    results = data.get("results") or []
    sources: List[Dict[str, Any]] = []
    for art in results:
        title = art.get("title") or ""
        desc = art.get("description") or ""
        url = art.get("link") or ""
        if not title or not url:
            continue
        alignment, overlap = _assess_alignment(query, title, desc)
        if alignment == "unrelated":
            continue
        publisher = art.get("source_name") or art.get("source_id") or _domain_from_url(url)
        sources.append({
            "type": "news",
            "provider": "NewsData.io",
            "publisher": publisher,
            "title": title,
            "date": (art.get("pubDate") or "")[:10],
            "url": url,
            "rating": "",
            "verdict": "",
            "alignment": alignment,
            "overlap_score": overlap,
        })

    return sources, ("ok" if sources else "no_results")


# ── Provider 3: GDELT DOC 2.0 fallback ────────────────────────────────────────

def search_gdelt(query: str, language: str = "en") -> Tuple[List[Dict[str, Any]], str]:
    """Free GDELT DOC 2.0 fallback (no API key required)."""
    lang_map = {"en": "english", "hi": "hindi", "mr": "marathi"}
    gdelt_lang = lang_map.get(language, "english")
    # GDELT query string works best with simple terms
    params = {
        "query": f"{query} sourcelang:{gdelt_lang}",
        "mode": "ArtList",
        "maxrecords": 5,
        "format": "json",
        "sort": "DateDesc",
    }

    try:
        resp = requests.get(GDELT_URL, params=params, timeout=REQUEST_TIMEOUT)
    except requests.Timeout:
        logger.warning("[Evidence] GDELT timed out.")
        return [], "timeout"
    except requests.RequestException as exc:
        logger.warning("[Evidence] GDELT request error: %s", exc)
        return [], "error"

    if resp.status_code == 429:
        logger.warning("[Evidence] GDELT rate limited (429).")
        return [], "rate_limited"
    if resp.status_code >= 400:
        logger.warning("[Evidence] GDELT returned HTTP %s.", resp.status_code)
        return [], "error"

    try:
        data = resp.json()
    except ValueError:
        return [], "error"

    articles = data.get("articles") or []
    sources: List[Dict[str, Any]] = []
    for art in articles:
        title = art.get("title") or ""
        url = art.get("url") or ""
        if not title or not url:
            continue
        alignment, overlap = _assess_alignment(query, title)
        if alignment == "unrelated":
            continue
        publisher = art.get("domain") or _domain_from_url(url)
        raw_date = str(art.get("seendate") or "")
        date = f"{raw_date[0:4]}-{raw_date[4:6]}-{raw_date[6:8]}" if len(raw_date) >= 8 and raw_date[:8].isdigit() else raw_date[:10]
        sources.append({
            "type": "news",
            "provider": "GDELT",
            "publisher": publisher,
            "title": title,
            "date": date,
            "url": url,
            "rating": "",
            "verdict": "",
            "alignment": alignment,
            "overlap_score": overlap,
        })

    return sources, ("ok" if sources else "no_results")


def _domain_from_url(url: str) -> str:
    try:
        return urlparse(url).netloc.lower().removeprefix("www.") or "Unknown"
    except Exception:
        return "Unknown"


# ── Verdict synthesis ─────────────────────────────────────────────────────────

def decide_verdict(
    fact_checks: List[Dict[str, Any]],
    news_articles: List[Dict[str, Any]],
) -> Tuple[str, str]:
    """
    Combine fact-check reviews and news coverage conservatively.
    Verdicts: True | False | Misleading | Unverified
    """
    fc_verdicts = [s["verdict"] for s in fact_checks if s.get("verdict") in ("True", "False", "Misleading")]
    if fc_verdicts:
        has_false = "False" in fc_verdicts
        has_true = "True" in fc_verdicts
        has_misleading = "Misleading" in fc_verdicts

        if has_false and not has_true:
            n = fc_verdicts.count("False")
            return "False", f"Fact-check review{'s' if n > 1 else ''} ({n}) rate a matching claim as False."
        if has_misleading or (has_true and has_false):
            return "Misleading", "Fact-check reviews indicate this claim is misleading, partially true, or disputed."
        if has_true and not has_false:
            n = fc_verdicts.count("True")
            return "True", f"Fact-check review{'s' if n > 1 else ''} ({n}) rate a matching claim as True."

    # News coverage alone is NOT proof — always keep verdict Unverified.
    supporting = [n for n in news_articles if n.get("alignment") == "supports"]
    contradicting = [n for n in news_articles if n.get("alignment") == "contradicts"]

    if contradicting and not supporting:
        return (
            "Unverified",
            f"No fact-check verdict found, but {len(contradicting)} news report(s) appear to contradict or question this claim.",
        )
    if supporting:
        return (
            "Unverified",
            f"No fact-check verdict found. {len(supporting)} news source(s) contain matching coverage (coverage supports context, not proof).",
        )
    if news_articles:
        return (
            "Unverified",
            "Only loosely related news coverage was found. Not enough evidence to verify this claim.",
        )

    return (
        "Unverified",
        "No matching fact-checks or news reports were found. Lack of a match does not mean the claim is false.",
    )


def format_writing_style_risk(pred: Dict[str, Any]) -> Dict[str, Any]:
    """
    Separate the ML classifier output from the evidence verdict and present it
    explicitly as writing-style risk, NOT factual truth.
    """
    fake_prob = float(pred.get("fake_prob", 50.0))
    real_prob = float(pred.get("real_prob", 50.0))
    if fake_prob >= 70:
        level = "High"
    elif fake_prob >= 45:
        level = "Moderate"
    else:
        level = "Low"

    return {
        "score": round(fake_prob, 1),
        "level": level,
        "fake_prob": round(fake_prob, 2),
        "real_prob": round(real_prob, 2),
        "ml_label": pred.get("result", ""),
        "signals": pred.get("signals", {}),
        "note": "Writing style risk measures language patterns only — it is not proof of truth or falsehood.",
    }


def verify_claim(text: str, language: Optional[str] = None, use_cache: bool = True) -> Dict[str, Any]:
    """
    End-to-end evidence verification for a piece of news text.
    """
    claim = extract_claim(text)
    lang = detect_script_language(claim or text, hint=language)
    query = _build_query(claim)

    if not claim or not query:
        return {
            "claim": "",
            "language": lang,
            "query": "",
            "verdict": "Unverified",
            "reason": "No clear claim could be extracted from the input.",
            "sources": [],
            "cached": False,
            "providers": {
                "google_factcheck": "skipped",
                "newsdata": "skipped",
                "gdelt": "skipped",
            },
        }

    key = _cache_key(query, lang)
    if use_cache:
        cached = _cache_get(key)
        if cached is not None:
            cached["cached"] = True
            return cached

    providers: Dict[str, str] = {}

    # 1. Google Fact Check Tools API
    fc_sources, fc_status = search_google_factcheck(query, language=lang)
    providers["google_factcheck"] = fc_status

    # 2. NewsData.io (EN / HI / MR)
    news_sources, nd_status = search_newsdata(query, language=lang)
    providers["newsdata"] = nd_status

    # 3. GDELT DOC 2.0 fallback if NewsData unavailable or no relevant matches
    if nd_status in ("missing_key", "rate_limited", "timeout", "error", "no_results"):
        gdelt_sources, gdelt_status = search_gdelt(query, language=lang)
        providers["gdelt"] = gdelt_status
        news_sources = news_sources + gdelt_sources
    else:
        providers["gdelt"] = "skipped"

    # Deduplicate sources by URL
    seen_urls = set()
    all_sources: List[Dict[str, Any]] = []
    for src in fc_sources + news_sources:
        u = src.get("url", "")
        if u and u in seen_urls:
            continue
        if u:
            seen_urls.add(u)
        all_sources.append(src)

    verdict, reason = decide_verdict(fc_sources, news_sources)

    result = {
        "claim": claim,
        "language": lang,
        "query": query,
        "verdict": verdict,
        "reason": reason,
        "sources": all_sources[:10],
        "cached": False,
        "providers": providers,
    }
    if use_cache:
        _cache_set(key, result)
    return result
