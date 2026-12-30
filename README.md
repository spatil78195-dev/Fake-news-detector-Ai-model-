# FakeGuard AI

Evidence-first news verification web app built with **Flask**, **HTML/CSS/vanilla JS**, and **scikit-learn**. Designed to run smoothly on Render's free plan.

## What It Does
- **Evidence-first verdicts:** `True`, `False`, `Misleading`, or `Unverified`
- **4 input modes:** Text (English, Hindi, Marathi), Link (SSRF-protected), Image (ELA + EXIF + noise heuristics), and Voice (transcription + claim check)
- **Source search order:** Google Fact Check Tools API → NewsData.io (`en`, `hi`, `mr`) → GDELT DOC 2.0 fallback (free, no key)
- **Honest separation of ML:** The classifier score is shown separately as **writing style risk**, never as factual truth. Missing search matches always return **Unverified**, never **False**.
- **Public REST API (`v1`) & Telegram bot** included

## Architecture

```mermaid
flowchart LR
  UI["Web UI / Telegram Bot / API v1"] --> Flask["Flask App (app.py)"]
  Flask --> Claim["Claim Extraction (core/evidence.py)"]
  Claim --> FC["Google Fact Check Tools API"]
  Claim --> ND["NewsData.io (EN / HI / MR)"]
  ND -->|fallback| GDELT["GDELT DOC 2.0"]
  Flask --> ML["Writing Style Risk (model.pkl)"]
  Flask --> Feat["URL / Image / Voice / Lang"]
  FC --> Verdict["Verdict: True / False / Misleading / Unverified"]
  ND --> Verdict
  GDELT --> Verdict
```

## Quick Start (Local)

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux
pip install -r requirements.txt
python scripts/download_nltk.py
```

Copy `.env.example` to `.env` and set the required values:

```bash
SECRET_KEY=<long-random-hex-secret>
ADMIN_PASSWORD=<strong-admin-password>
# Optional (GDELT fallback works without keys)
FACTCHECK_API_KEY=<your-google-factcheck-api-key>
NEWSDATA_API_KEY=<your-newsdata-api-key>
```

> Generate a secret key with:
> `python -c "import secrets; print(secrets.token_hex(32))"`

Start the app:

```bash
python app.py
```

Open **http://localhost:5000** (admin panel at `/admin`, protected by login).

## Training on Real Datasets (WELFake & IFND)

Synthetic dataset generation (`generate_dataset.py`) and auto-label retraining are **disabled**.

1. Download **WELFake** (`WELFake_Dataset.csv`) and **IFND** (`IFND.csv`) into `dataset/`.
2. Train **locally or in Google Colab** (not on Render's free 512 MB tier):
   ```bash
   python train_model.py --welfake dataset/WELFake_Dataset.csv --ifnd dataset/IFND.csv
   ```
   Optional flags if your CSV column names differ: `--welfake-title`, `--welfake-text`, `--welfake-label`, `--welfake-invert`, `--ifnd-title`, `--ifnd-label`, `--ifnd-source`.
3. This strips publisher/wire leakage, deduplicates rows, holds out a test set (grouped by source when available), and outputs `model.pkl`, `vectorizer.pkl`, `model_meta.pkl`, and `model_eval.json` with real Accuracy, Precision, Recall, F1, and Confusion Matrix metrics.

## Public REST API (v1)

- `GET /api/v1/health` — service and model readiness check
- `GET /api/v1/docs` — JSON API specification
- `POST /api/v1/verify` — verify a claim (rate limit: `20 per minute`)

```bash
curl -X POST http://localhost:5000/api/v1/verify \
  -H "Content-Type: application/json" \
  -d '{"text": "Your claim or news headline here (at least 20 characters)."}'
```

Response fields: `verdict`, `reason`, `claim`, `language`, `sources`, `writing_style_risk`, `evidence_status`.

## Telegram Bot

1. Create a bot with `@BotFather` on Telegram and copy its token.
2. Set environment variables:
   ```bash
   TELEGRAM_BOT_TOKEN=<your-token>
   FAKEGUARD_API_URL=https://your-app.onrender.com
   ```
3. Run:
   ```bash
   python integrations/telegram_bot.py
   ```

## Running Automated Tests

Tests mock all external APIs (including formal-style fake claims, true news with no match, Hindi input, API failures, SSRF blocking, admin auth, and Telegram bot formatting):

```bash
python -m unittest discover -s tests -v
```

## Deploy on Render (Free Plan)

1. Connect this GitHub repository on [Render](https://render.com) (reads `render.yaml`).
2. Set required env vars: `SECRET_KEY`, `ADMIN_PASSWORD`.
3. Set optional env vars: `FACTCHECK_API_KEY`, `NEWSDATA_API_KEY`.
4. Note: Keep model training local (Render free tier is for serving, not training). In-memory caching and rate limiting are built in to stay within free-plan limits.

## Screenshots

Add screenshots of your running app under `docs/screenshots/` (for example `home-light.png`, `home-dark.png`, `result-mobile.png`) and link them here:

- Light mode desktop: `docs/screenshots/home-light.png` *(add after deploying)*
- Dark mode / result card: `docs/screenshots/home-dark.png` *(add after deploying)*
- Mobile (360px): `docs/screenshots/result-mobile.png` *(add after deploying)*

## Limitations & Disclaimer

- News coverage is supporting context, **not** independent proof.
- No search match returns **Unverified**, never **False**.
- Writing style risk only measures language patterns and can be fooled by formal-sounding misinformation.
- Image forensics (ELA/EXIF/noise) highlights potential edits but cannot verify real-world truth.
- Always confirm important claims with multiple trusted sources.
