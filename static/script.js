/**
 * FakeGuard AI — Phase 4 Frontend (Vanilla JS)
 * Safe escaping for all external text, accessible tabs, light/dark toggle,
 * evidence-first result ordering, recent checks, share, and report feedback.
 */

'use strict';

const RECENT_KEY = 'fakeguard_recent_checks_v1';
const THEME_KEY = 'fakeguard_theme';
const MAX_RECENT = 8;

const VERDICT_META = {
  True:       { cls: 'verdict-true',       icon: '✓', label: 'True' },
  False:      { cls: 'verdict-false',      icon: '✕', label: 'False' },
  Misleading: { cls: 'verdict-misleading', icon: '!', label: 'Misleading' },
  Unverified: { cls: 'verdict-unverified', icon: '?', label: 'Unverified' },
};

let lastPayload = null;

// ── Safe escaping helpers ────────────────────────────────────────────────────

function escHtml(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

function safeUrl(raw) {
  if (!raw) return '';
  try {
    const parsed = new URL(String(raw));
    if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
      return parsed.href;
    }
  } catch {
    return '';
  }
  return '';
}

function hasDevanagari(text) {
  return /[\u0900-\u097f]/.test(text);
}

// ── Theme toggle ─────────────────────────────────────────────────────────────

(function initTheme() {
  const toggleBtn = document.getElementById('theme-toggle');
  const iconEl = document.getElementById('theme-icon');
  const labelEl = document.getElementById('theme-label');

  const stored = localStorage.getItem(THEME_KEY);
  const prefersDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
  const initial = stored || (prefersDark ? 'dark' : 'light');

  function applyTheme(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    const isDark = theme === 'dark';
    iconEl.textContent = isDark ? '☀️' : '🌙';
    labelEl.textContent = isDark ? 'Light' : 'Dark';
    toggleBtn.setAttribute('aria-pressed', String(isDark));
    toggleBtn.setAttribute('aria-label', isDark ? 'Switch to light mode' : 'Switch to dark mode');
  }

  applyTheme(initial);

  toggleBtn.addEventListener('click', () => {
    const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    localStorage.setItem(THEME_KEY, next);
    applyTheme(next);
  });
})();

// ── Accessible tabs (click + ArrowLeft/ArrowRight) ───────────────────────────

const tabButtons = Array.from(document.querySelectorAll('.tab-btn'));
const tabPanels = Array.from(document.querySelectorAll('.tab-panel'));

function activateTab(tabName) {
  tabButtons.forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-selected', String(active));
    btn.setAttribute('tabindex', active ? '0' : '-1');
  });
  tabPanels.forEach((panel) => {
    const active = panel.id === `panel-${tabName}`;
    panel.hidden = !active;
    panel.classList.toggle('active', active);
  });
}

tabButtons.forEach((btn, idx) => {
  btn.addEventListener('click', () => activateTab(btn.dataset.tab));
  btn.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      e.preventDefault();
      const dir = e.key === 'ArrowRight' ? 1 : -1;
      const next = tabButtons[(idx + dir + tabButtons.length) % tabButtons.length];
      activateTab(next.dataset.tab);
      next.focus();
    }
  });
});

// ── Shared UI state ──────────────────────────────────────────────────────────

const errorBanner = document.getElementById('error-banner');
const skeleton = document.getElementById('loading-skeleton');
const emptyState = document.getElementById('empty-state');
const resultCard = document.getElementById('result-card');
const verdictBanner = document.getElementById('verdict-banner');
const verdictIcon = document.getElementById('verdict-icon');
const verdictText = document.getElementById('verdict-text');
const resultReason = document.getElementById('result-reason');
const sourcesSection = document.getElementById('sources-section');
const sourcesList = document.getElementById('sources-list');
const detailsPanel = document.getElementById('details-panel');
const detailsBody = document.getElementById('details-body');
const shareFeedback = document.getElementById('share-feedback');
const reportForm = document.getElementById('report-form');
const reportStatus = document.getElementById('report-status');

function setLoading(isLoading) {
  skeleton.hidden = !isLoading;
  if (isLoading) {
    emptyState.hidden = true;
    resultCard.hidden = true;
    errorBanner.hidden = true;
    shareFeedback.textContent = '';
    reportForm.hidden = true;
    reportStatus.textContent = '';
  }
}

function showError(message) {
  errorBanner.textContent = message;
  errorBanner.hidden = false;
  skeleton.hidden = true;
}

function clearError() {
  errorBanner.hidden = true;
  errorBanner.textContent = '';
}

function normalizeVerdict(raw) {
  const v = String(raw || '').trim();
  if (Object.prototype.hasOwnProperty.call(VERDICT_META, v)) return v;
  return 'Unverified';
}

// ── Render verification result (strict order) ────────────────────────────────

function renderResult(data, meta = {}) {
  lastPayload = { data, meta };
  clearError();
  skeleton.hidden = true;
  emptyState.hidden = true;
  detailsPanel.open = false;
  shareFeedback.textContent = '';
  reportForm.hidden = true;
  reportStatus.textContent = '';

  const verdict = normalizeVerdict(data.verdict);
  const vm = VERDICT_META[verdict];

  // 1. Verdict (icon + text)
  verdictBanner.className = `verdict-banner ${vm.cls}`;
  verdictIcon.textContent = vm.icon;
  verdictText.textContent = vm.label;

  // 2. Short reason
  resultReason.textContent = data.reason || 'Not enough verified evidence to determine truth.';

  // 3. Sources
  const sources = Array.isArray(data.sources) ? data.sources : [];
  if (meta.mode === 'image') {
    sourcesSection.hidden = true;
  } else {
    sourcesSection.hidden = false;
    if (sources.length === 0) {
      sourcesList.innerHTML = '<p class="hint-text">No matching fact-checks or news reports were found.</p>';
    } else {
      sourcesList.innerHTML = sources.map((src) => {
        const href = safeUrl(src.url);
        const title = escHtml(src.title || 'Untitled source');
        const linkHtml = href
          ? `<a href="${escHtml(href)}" target="_blank" rel="noopener noreferrer">${title}</a>`
          : title;
        const publisher = escHtml(src.publisher || 'Unknown publisher');
        const date = src.date ? escHtml(src.date) : 'Date unavailable';
        const kind = src.type === 'fact_check' ? 'Fact-check' : 'News';
        const alignLabel = src.alignment === 'contradicts'
          ? 'Contradicts'
          : src.alignment === 'supports'
            ? 'Supports'
            : 'Related';
        const ratingHtml = src.rating
          ? `<span class="tag-chip">${escHtml(src.rating)}</span>`
          : '';

        return `
          <article class="source-item">
            <h3 class="source-title">${linkHtml}</h3>
            <div class="source-meta">
              <span>${publisher}</span>
              <span>${date}</span>
              <span class="tag-chip">${kind}</span>
              <span class="tag-chip">${alignLabel}</span>
              ${ratingHtml}
            </div>
          </article>
        `;
      }).join('');
    }
  }

  // 4. Collapsible details
  const detailParts = [];

  if (data.claim) {
    detailParts.push(`
      <div class="detail-box">
        <h3>Extracted claim</h3>
        <p>${escHtml(data.claim)}</p>
      </div>
    `);
  }

  if (data.writing_style_risk) {
    const wsr = data.writing_style_risk;
    const score = Math.max(0, Math.min(100, Number(wsr.score) || 0));
    detailParts.push(`
      <div class="detail-box">
        <h3>Writing style risk (not truth)</h3>
        <p><strong>${escHtml(wsr.level || 'Moderate')}</strong> (${score.toFixed(1)}%)</p>
        <div class="style-meter" role="progressbar" aria-valuenow="${score}" aria-valuemin="0" aria-valuemax="100" aria-label="Writing style risk">
          <div class="style-meter-fill" style="width:${score}%"></div>
        </div>
        <p class="hint-text">${escHtml(wsr.note || 'Measures language style only, not factual accuracy.')}</p>
      </div>
    `);
  }

  if (data.title || data.excerpt || data.credibility) {
    const cred = data.credibility || {};
    detailParts.push(`
      <div class="detail-box">
        <h3>Link &amp; source details</h3>
        ${data.title ? `<p><strong>${escHtml(data.title)}</strong></p>` : ''}
        ${cred.label ? `<p class="hint-text">Domain heuristic: ${escHtml(cred.label)} (${escHtml(cred.score)}/100)</p>` : ''}
        ${data.excerpt ? `<p style="margin-top:6px">${escHtml(data.excerpt)}</p>` : ''}
      </div>
    `);
  }

  if (data.transcript) {
    detailParts.push(`
      <div class="detail-box">
        <h3>Audio transcript</h3>
        <p>${escHtml(data.transcript)}</p>
      </div>
    `);
  }

  if (data.detected_lang_name && data.translated_text && data.original_text !== data.translated_text) {
    detailParts.push(`
      <div class="detail-box">
        <h3>Translation (${escHtml(data.detected_lang_name)} → English)</h3>
        <p>${escHtml(data.translated_text.slice(0, 500))}</p>
      </div>
    `);
  }

  if (meta.mode === 'image') {
    const issues = Array.isArray(data.issues) ? data.issues : [];
    const elaSrc = data.ela_preview && String(data.ela_preview).startsWith('data:image/')
      ? data.ela_preview
      : '';
    detailParts.push(`
      <div class="detail-box">
        <h3>Image forensics</h3>
        <p>Manipulation score: <strong>${escHtml(data.manipulation_score)}/100</strong> · ELA: ${escHtml(data.ela_score)} · EXIF: ${escHtml(data.metadata_score)} · Noise: ${escHtml(data.opencv_score)}</p>
        ${issues.length ? `<ul style="margin:8px 0 0;padding-left:18px">${issues.map((i) => `<li>${escHtml(i)}</li>`).join('')}</ul>` : ''}
        ${elaSrc ? `<img class="ela-img" src="${escHtml(elaSrc)}" alt="Error level analysis heatmap" />` : ''}
      </div>
    `);
  }

  if (data.evidence_status && data.evidence_status.providers) {
    const p = data.evidence_status.providers;
    detailParts.push(`
      <div class="detail-box">
        <h3>Search providers</h3>
        <p class="hint-text">
          Google Fact Check: ${escHtml(p.google_factcheck || 'n/a')} ·
          NewsData.io: ${escHtml(p.newsdata || 'n/a')} ·
          GDELT: ${escHtml(p.gdelt || 'n/a')}
          ${data.evidence_status.cached ? ' · (cached)' : ''}
        </p>
      </div>
    `);
  }

  detailsBody.innerHTML = detailParts.join('') || '<p class="hint-text">No extra details available.</p>';
  resultCard.hidden = false;

  if (!meta.fromRecent) {
    saveRecent(meta.snippet || data.claim || 'Checked item', verdict, data, meta);
  }
}

// ── Text check (auto-routes Hindi/Marathi to /api/lang-check) ────────────────

const textInput = document.getElementById('text-input');
const textHint = document.getElementById('text-hint');
const textSubmitBtn = document.getElementById('text-submit-btn');
const textClearBtn = document.getElementById('text-clear-btn');

textInput.addEventListener('input', () => {
  textHint.textContent = `${textInput.value.length} characters · Min 20`;
});

textClearBtn.addEventListener('click', () => {
  textInput.value = '';
  textHint.textContent = '0 characters · Min 20';
  clearError();
  resultCard.hidden = true;
  emptyState.hidden = false;
});

textInput.addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') runTextCheck();
});

textSubmitBtn.addEventListener('click', runTextCheck);

async function runTextCheck() {
  const text = textInput.value.trim();
  if (text.length < 20) {
    showError('Please enter at least 20 characters to verify.');
    textInput.focus();
    return;
  }

  const endpoint = hasDevanagari(text) ? '/api/lang-check' : '/predict';
  textSubmitBtn.disabled = true;
  setLoading(true);

  try {
    const res = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || 'Verification failed. Please try again.');
    renderResult(data, { mode: 'text', snippet: text.slice(0, 90) });
  } catch (err) {
    showError(err.message);
  } finally {
    textSubmitBtn.disabled = false;
  }
}

// ── Link check ───────────────────────────────────────────────────────────────

const linkInput = document.getElementById('link-input');
const linkSubmitBtn = document.getElementById('link-submit-btn');

linkInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') runLinkCheck();
});
linkSubmitBtn.addEventListener('click', runLinkCheck);

async function runLinkCheck() {
  const url = linkInput.value.trim();
  if (!safeUrl(url)) {
    showError('Please enter a valid http:// or https:// URL.');
    linkInput.focus();
    return;
  }

  linkSubmitBtn.disabled = true;
  setLoading(true);

  try {
    const res = await fetch('/api/url-check', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ url }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || 'Could not analyze that link.');
    renderResult(data, { mode: 'link', snippet: data.title || url });
  } catch (err) {
    showError(err.message);
  } finally {
    linkSubmitBtn.disabled = false;
  }
}

// ── Image check ──────────────────────────────────────────────────────────────

const imgDropzone = document.getElementById('image-dropzone');
const imgInput = document.getElementById('image-input');
const imgFilename = document.getElementById('image-filename');
const imgPreview = document.getElementById('image-preview');
const imgSubmitBtn = document.getElementById('image-submit-btn');

function setupDropzone(zone, input, onFile) {
  zone.addEventListener('click', () => input.click());
  zone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      input.click();
    }
  });
  zone.addEventListener('dragover', (e) => {
    e.preventDefault();
    zone.classList.add('drag-over');
  });
  zone.addEventListener('dragleave', () => zone.classList.remove('drag-over'));
  zone.addEventListener('drop', (e) => {
    e.preventDefault();
    zone.classList.remove('drag-over');
    const file = e.dataTransfer?.files?.[0];
    if (file) {
      input.files = e.dataTransfer.files;
      onFile(file);
    }
  });
  input.addEventListener('change', () => {
    const file = input.files?.[0];
    if (file) onFile(file);
  });
}

setupDropzone(imgDropzone, imgInput, (file) => {
  imgFilename.textContent = file.name;
  const reader = new FileReader();
  reader.onload = (e) => {
    imgPreview.src = e.target.result;
    imgPreview.hidden = false;
  };
  reader.readAsDataURL(file);
});

imgSubmitBtn.addEventListener('click', async () => {
  const file = imgInput.files?.[0];
  if (!file) {
    showError('Please select an image file first.');
    return;
  }

  imgSubmitBtn.disabled = true;
  setLoading(true);
  const form = new FormData();
  form.append('image', file);

  try {
    const res = await fetch('/api/image-check', { method: 'POST', body: form });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || 'Image analysis failed.');
    // Image forensics does NOT prove a news claim true/false -> Unverified
    const adapted = {
      ...data,
      verdict: 'Unverified',
      reason: `Image forensics result: ${data.verdict || 'Analyzed'} (score ${data.manipulation_score ?? '—'}/100). Forensics alone cannot prove whether a claim is true or false.`,
      sources: [],
    };
    renderResult(adapted, { mode: 'image', snippet: `Image: ${file.name}` });
  } catch (err) {
    showError(err.message);
  } finally {
    imgSubmitBtn.disabled = false;
  }
});

// ── Voice check ──────────────────────────────────────────────────────────────

const voiceDropzone = document.getElementById('voice-dropzone');
const voiceInput = document.getElementById('voice-input');
const voiceFilename = document.getElementById('voice-filename');
const voiceSubmitBtn = document.getElementById('voice-submit-btn');

setupDropzone(voiceDropzone, voiceInput, (file) => {
  voiceFilename.textContent = file.name;
});

voiceSubmitBtn.addEventListener('click', async () => {
  const file = voiceInput.files?.[0];
  if (!file) {
    showError('Please select an audio file first.');
    return;
  }

  voiceSubmitBtn.disabled = true;
  setLoading(true);
  const form = new FormData();
  form.append('audio', file);

  try {
    const res = await fetch('/api/voice-check', { method: 'POST', body: form });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || 'Audio verification failed.');
    renderResult(data, { mode: 'voice', snippet: data.transcript || `Audio: ${file.name}` });
  } catch (err) {
    showError(err.message);
  } finally {
    voiceSubmitBtn.disabled = false;
  }
});

// ── Share button ─────────────────────────────────────────────────────────────

document.getElementById('share-btn').addEventListener('click', async () => {
  if (!lastPayload) return;
  const { data } = lastPayload;
  const text = `FakeGuard AI Check — Verdict: ${normalizeVerdict(data.verdict)}\n${data.reason || ''}`;
  try {
    if (navigator.share) {
      await navigator.share({ title: 'FakeGuard AI Result', text });
      shareFeedback.textContent = 'Shared.';
    } else if (navigator.clipboard) {
      await navigator.clipboard.writeText(text);
      shareFeedback.textContent = 'Copied to clipboard.';
    } else {
      shareFeedback.textContent = 'Sharing is not supported in this browser.';
    }
  } catch {
    shareFeedback.textContent = '';
  }
});

// ── Report wrong result ──────────────────────────────────────────────────────

document.getElementById('report-toggle-btn').addEventListener('click', () => {
  reportForm.hidden = !reportForm.hidden;
  if (!reportForm.hidden) {
    document.getElementById('report-note').focus();
  }
});

document.getElementById('report-cancel-btn').addEventListener('click', () => {
  reportForm.hidden = true;
  reportStatus.textContent = '';
});

reportForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  if (!lastPayload) return;

  const note = document.getElementById('report-note').value.trim();
  const submitBtn = document.getElementById('report-submit-btn');
  submitBtn.disabled = true;
  reportStatus.textContent = 'Sending…';

  try {
    const res = await fetch('/api/report', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        claim: lastPayload.data.claim || lastPayload.meta.snippet || '',
        verdict: normalizeVerdict(lastPayload.data.verdict),
        note,
      }),
    });
    const out = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(out.error || 'Could not send report.');
    reportStatus.textContent = out.message || 'Thank you for your feedback.';
    document.getElementById('report-note').value = '';
  } catch (err) {
    reportStatus.textContent = err.message;
  } finally {
    submitBtn.disabled = false;
  }
});

// ── Recent checks (localStorage) ─────────────────────────────────────────────

const recentList = document.getElementById('recent-list');
const recentClearBtn = document.getElementById('recent-clear-btn');

function loadRecent() {
  try {
    const items = JSON.parse(localStorage.getItem(RECENT_KEY) || '[]');
    return Array.isArray(items) ? items : [];
  } catch {
    return [];
  }
}

function saveRecent(snippet, verdict, data, meta) {
  const items = loadRecent();
  items.unshift({
    snippet: String(snippet || '').slice(0, 90),
    verdict,
    data,
    meta: { ...meta, fromRecent: true },
  });
  localStorage.setItem(RECENT_KEY, JSON.stringify(items.slice(0, MAX_RECENT)));
  renderRecent();
}

function renderRecent() {
  const items = loadRecent();
  if (items.length === 0) {
    recentList.innerHTML = '<p class="hint-text">Your recent checks will appear here (stored only in this browser).</p>';
    return;
  }

  recentList.innerHTML = items.map((item, idx) => {
    const v = normalizeVerdict(item.verdict);
    return `
      <button type="button" class="recent-item" data-idx="${idx}">
        <span class="recent-snippet">${escHtml(item.snippet)}</span>
        <span class="tag-chip">${escHtml(VERDICT_META[v].icon)} ${escHtml(VERDICT_META[v].label)}</span>
      </button>
    `;
  }).join('');

  recentList.querySelectorAll('.recent-item').forEach((btn) => {
    btn.addEventListener('click', () => {
      const idx = Number(btn.dataset.idx);
      const item = items[idx];
      if (item && item.data) {
        renderResult(item.data, { ...(item.meta || {}), fromRecent: true });
        resultCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
    });
  });
}

recentClearBtn.addEventListener('click', () => {
  localStorage.removeItem(RECENT_KEY);
  renderRecent();
});

renderRecent();
