"""
features/url_checker.py
-----------------------
Extracts news article content from a URL and scores source credibility.

Primary extraction: newspaper3k
Fallback extraction: requests + BeautifulSoup
Credibility scoring: heuristic-based (domain lists, HTTPS, title patterns, length)
"""

import ipaddress
import logging
import re
import socket
import requests
from urllib.parse import urljoin, urlparse

logger = logging.getLogger(__name__)

# ── Optional imports with graceful fallback ──────────────────────────────────
try:
    from newspaper import Article
    NEWSPAPER_OK = True
except ImportError:
    NEWSPAPER_OK = False

try:
    from bs4 import BeautifulSoup
    BS4_OK = True
except ImportError:
    BS4_OK = False

MAX_URL_LENGTH = 2048
MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MB
MAX_REDIRECTS = 5
REQUEST_TIMEOUT = 10
REDIRECT_STATUSES = {301, 302, 303, 307, 308}
ALLOWED_CONTENT_TYPES = ("text/html", "application/xhtml+xml", "text/plain")

# ── Domain credibility lists ─────────────────────────────────────────────────
CREDIBLE = {
    'reuters.com', 'apnews.com', 'bbc.com', 'bbc.co.uk', 'nytimes.com',
    'theguardian.com', 'washingtonpost.com', 'npr.org', 'pbs.org',
    'thehindu.com', 'hindustantimes.com', 'ndtv.com', 'timesofindia.com',
    'aljazeera.com', 'bloomberg.com', 'ft.com', 'economist.com',
    'who.int', 'cdc.gov', 'nih.gov', 'nature.com', 'science.org',
}

UNRELIABLE = {
    'infowars.com', 'naturalnews.com', 'beforeitsnews.com',
    'yournewswire.com', 'worldnewsdailyreport.com', 'empirenews.net',
    'nationalreport.net',
}

SCRAPER_HEADERS = {
    'User-Agent': (
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
        'AppleWebKit/537.36 (KHTML, like Gecko) '
        'Chrome/120.0.0.0 Safari/537.36'
    ),
    'Accept-Language': 'en-US,en;q=0.9',
}

CLICKBAIT_RE = re.compile(
    r'\b(shocking|bombshell|secret|exposed|banned|censored|they hide|wake up)\b'
    r'|share before|mainstream media won',
    re.I
)


# ── Public API ───────────────────────────────────────────────────────────────

def extract_article(url: str) -> dict:
    """
    Extract title + body text from a news URL safely (with SSRF protection).
    Returns dict with keys: title, text, method  OR  error.
    """
    url = str(url).strip()
    if len(url) > MAX_URL_LENGTH:
        return {'error': f'URL is too long (max {MAX_URL_LENGTH} characters).'}

    fetch_result = _safe_fetch_html(url)
    if 'error' in fetch_result:
        return {'error': fetch_result['error']}

    html = fetch_result['html']
    final_url = fetch_result['url']

    # Primary: newspaper3k parsing pre-fetched HTML (never lets it fetch directly)
    if NEWSPAPER_OK:
        result = _try_newspaper_html(html, final_url)
        if result:
            result['final_url'] = final_url
            return result

    # Fallback: BeautifulSoup
    if BS4_OK:
        result = _try_bs4_html(html)
        if result:
            result['final_url'] = final_url
            return result

    if not NEWSPAPER_OK and not BS4_OK:
        return {'error': 'No article extraction library is available.'}

    return {'error': 'Could not extract article text. The site may block automated reading.'}


def source_credibility(url: str, title: str, text: str) -> dict:
    """
    Score the credibility of a news source (0–100).
    Returns: { score, label, signals }
    """
    score = 50
    signals = []

    parsed = urlparse(url)
    domain = parsed.netloc.lower().removeprefix('www.')

    # Known domain
    if domain in CREDIBLE:
        score += 30
        signals.append({'text': 'Recognised credible domain', 'positive': True})
    elif domain in UNRELIABLE:
        score -= 40
        signals.append({'text': 'Known unreliable domain', 'positive': False})

    # HTTPS
    if parsed.scheme == 'https':
        score += 5
        signals.append({'text': 'Secure HTTPS connection', 'positive': True})
    else:
        score -= 5
        signals.append({'text': 'Insecure HTTP connection', 'positive': False})

    # Suspicious TLD
    bad_tlds = ('.xyz', '.click', '.win', '.bid', '.loan')
    if any(domain.endswith(t) for t in bad_tlds):
        score -= 20
        signals.append({'text': 'Suspicious domain extension', 'positive': False})

    # Hyphen spam in domain
    if domain.count('-') >= 3:
        score -= 10
        signals.append({'text': 'Excessive hyphens in domain', 'positive': False})

    # Article length
    wc = len(text.split())
    if wc > 400:
        score += 8
        signals.append({'text': f'Substantial article ({wc} words)', 'positive': True})
    elif wc < 100:
        score -= 10
        signals.append({'text': f'Very short article ({wc} words)', 'positive': False})

    # Clickbait title
    if CLICKBAIT_RE.search(title):
        score -= 15
        signals.append({'text': 'Sensationalist/clickbait title', 'positive': False})

    score = max(0, min(100, score))
    return {'score': score, 'label': _cred_label(score), 'signals': signals}


# ── Private helpers (SSRF protection + extraction) ───────────────────────────

def _is_public_ip(ip_str: str) -> bool:
    """Return True only if ip_str is a globally routable public IP address."""
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _validate_url(url: str) -> str | None:
    """
    Validate URL syntax and ensure the resolved host is not private/internal.
    Returns an error message string if unsafe, or None if valid.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ('http', 'https') or not parsed.netloc:
        return 'Invalid URL. Please include http:// or https://'

    if parsed.username is not None or parsed.password is not None:
        return 'URLs with embedded credentials are not allowed.'

    hostname = (parsed.hostname or '').strip().lower()
    if not hostname:
        return 'Invalid URL hostname.'

    if hostname == 'localhost' or hostname.endswith(('.local', '.localhost', '.internal')):
        return 'Private or internal URLs are not allowed.'

    # If hostname is a literal IP, check it directly before DNS lookup
    try:
        ipaddress.ip_address(hostname)
        if not _is_public_ip(hostname):
            return 'Private or internal IP addresses are not allowed.'
        return None
    except ValueError:
        pass

    port = parsed.port or (443 if parsed.scheme == 'https' else 80)
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return 'Could not resolve the website hostname.'

    if not infos:
        return 'Could not resolve the website hostname.'

    for info in infos:
        resolved_ip = info[4][0]
        if not _is_public_ip(resolved_ip):
            logger.warning("[URL-Checker] Blocked non-public IP %s for host %s", resolved_ip, hostname)
            return 'Private or internal IP addresses are not allowed.'

    return None


def _safe_fetch_html(url: str) -> dict:
    """
    Fetch HTML while validating the initial URL and every redirect hop
    against private/internal IP ranges.
    """
    current_url = url

    for _ in range(MAX_REDIRECTS + 1):
        err = _validate_url(current_url)
        if err:
            return {'error': err}

        try:
            resp = requests.get(
                current_url,
                headers=SCRAPER_HEADERS,
                timeout=REQUEST_TIMEOUT,
                allow_redirects=False,
                stream=True,
            )
        except requests.Timeout:
            return {'error': 'Request timed out while loading the URL.'}
        except requests.RequestException as exc:
            logger.warning("[URL-Checker] Fetch failed for %s: %s", current_url, exc)
            return {'error': 'Could not fetch the requested URL.'}

        try:
            if resp.status_code in REDIRECT_STATUSES:
                location = resp.headers.get('Location')
                if not location:
                    return {'error': 'Redirect response missing Location header.'}
                current_url = urljoin(current_url, location.strip())
                continue

            if resp.status_code >= 400:
                return {'error': f'The website returned HTTP {resp.status_code}.'}

            content_type = (resp.headers.get('Content-Type') or '').lower()
            if content_type and not any(ct in content_type for ct in ALLOWED_CONTENT_TYPES):
                return {'error': 'The URL does not point to a readable web page.'}

            chunks = []
            total = 0
            for chunk in resp.iter_content(chunk_size=16384):
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_RESPONSE_BYTES:
                    return {'error': 'The webpage is too large to analyze.'}
                chunks.append(chunk)

            raw = b''.join(chunks)
            encoding = resp.encoding or 'utf-8'
            try:
                html = raw.decode(encoding, errors='replace')
            except LookupError:
                html = raw.decode('utf-8', errors='replace')

            return {'html': html, 'url': current_url}
        finally:
            resp.close()

    return {'error': 'Too many redirects while loading the URL.'}


def _try_newspaper_html(html: str, url: str) -> dict | None:
    try:
        art = Article(url, language='en')
        art.set_html(html)
        art.parse()
        if art.text and len(art.text) > 100:
            return {'title': art.title or '', 'text': art.text, 'method': 'newspaper3k'}
    except Exception:
        pass
    return None


def _try_bs4_html(html: str) -> dict | None:
    try:
        soup = BeautifulSoup(html, 'html.parser')

        # Title
        h1 = soup.find('h1')
        title = h1.get_text(strip=True) if h1 else (
            soup.title.get_text(strip=True) if soup.title else ''
        )

        # Body — prefer <article>, then <main>, then all <p>
        container = (
            soup.find('article') or
            soup.find('div', class_=re.compile(r'article|content|story|post', re.I)) or
            soup.find('main')
        )
        paras = (container or soup).find_all('p')
        text = ' '.join(p.get_text(strip=True) for p in paras if len(p.get_text(strip=True)) > 40)

        if len(text) > 100:
            return {'title': title, 'text': text, 'method': 'beautifulsoup'}
    except Exception:
        pass
    return None


def _cred_label(score: int) -> str:
    if score >= 75:  return 'High Credibility'
    if score >= 50:  return 'Moderate Credibility'
    if score >= 25:  return 'Low Credibility'
    return 'Very Low Credibility'
