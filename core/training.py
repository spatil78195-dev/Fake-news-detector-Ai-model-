"""
core/training.py
----------------
Real-data training pipeline for FakeGuard AI (Phase 2).

Supports human-labelled datasets:
  - WELFake (default columns: title, text, label)
  - IFND    (default columns: Statement, Label; optional: Web/Category/Date)

Data quality guarantees:
  - No synthetic data from generate_dataset.py
  - Removes exact and normalized duplicate articles (and conflicting labels)
  - Strips common publisher/wire datelines to reduce source leakage
  - Optional source-grouped split (GroupShuffleSplit) when source column exists
  - Strict held-out test set: vectorizer is fit ONLY on X_train
  - Reports accuracy, precision, recall, F1 (macro & per-class), and confusion matrix
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.svm import LinearSVC

from core.preprocessor import preprocess

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

DEFAULT_WELFAKE_CSV = os.path.join(DATASET_DIR, "WELFake_Dataset.csv")
DEFAULT_IFND_CSV = os.path.join(DATASET_DIR, "IFND.csv")

LABEL_FAKE = 0
LABEL_REAL = 1
DEFAULT_FAKE_THRESHOLD = 0.45

# Common wire/source prefixes that cause source leakage (e.g. "WASHINGTON (Reuters) -")
_SOURCE_LEAK_RE = [
    re.compile(r"^\s*[A-Z][A-Z\s.,/]{1,35}\(\s*(?:reuters|ap|afp|pti|ani|ians|upi)\s*\)\s*[-–—:]\s*", re.I),
    re.compile(r"\(\s*(?:reuters|associated\s+press|ap\s+news|afp|pti|ani|ians|upi)\s*\)", re.I),
    re.compile(r"\b(?:reuters|associated\s+press|afp|press\s+trust\s+of\s+india)\s*[-–—:]\s*", re.I),
    re.compile(r"\bfeatured\s+image\s+via\s+\S+", re.I),
    re.compile(r"\bgetty\s+images\b", re.I),
    re.compile(r"\bread\s+more\s*:.*$", re.I),
]

_DEDUP_STRIP_RE = re.compile(r"[^a-z0-9\u0900-\u097f]+")
_MULTI_SPACE_RE = re.compile(r"\s+")

_FAKE_TOKENS = {"0", "fake", "false", "f", "misleading", "unreliable", "hoax"}
_REAL_TOKENS = {"1", "real", "true", "t", "reliable", "legitimate"}


def build_vectorizer() -> TfidfVectorizer:
    """TF-IDF settings tuned for news headlines + article bodies."""
    return TfidfVectorizer(
        max_features=20_000,
        ngram_range=(1, 3),
        min_df=2,
        max_df=0.92,
        sublinear_tf=True,
        strip_accents="unicode",
        analyzer="word",
        token_pattern=r"(?u)\b[a-z][a-z0-9']+\b",
    )


def strip_source_leakage(text: str) -> str:
    """Remove wire-service datelines and boilerplate that leak the label."""
    cleaned = str(text)
    for pattern in _SOURCE_LEAK_RE:
        cleaned = pattern.sub(" ", cleaned)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def _normalize_for_dedup(text: str) -> str:
    """Normalize text for duplicate detection (keeps English & Devanagari alnum)."""
    t = strip_source_leakage(text).lower()
    t = _DEDUP_STRIP_RE.sub(" ", t)
    return _MULTI_SPACE_RE.sub(" ", t).strip()


def _parse_label(value: Any, invert: bool = False) -> Optional[int]:
    """Map dataset labels to LABEL_FAKE (0) or LABEL_REAL (1)."""
    if pd.isna(value):
        return None
    s = str(value).strip().lower()
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]

    if s in _FAKE_TOKENS:
        label = LABEL_FAKE
    elif s in _REAL_TOKENS:
        label = LABEL_REAL
    else:
        return None

    if invert:
        return LABEL_REAL if label == LABEL_FAKE else LABEL_FAKE
    return label


def _pick_column(df: pd.DataFrame, candidates: List[str], explicit: Optional[str] = None) -> Optional[str]:
    """Pick an explicit column if provided, else match case-insensitively from candidates."""
    if explicit:
        if explicit in df.columns:
            return explicit
        lower_map = {c.lower(): c for c in df.columns}
        if explicit.lower() in lower_map:
            return lower_map[explicit.lower()]
        raise ValueError(f"Column '{explicit}' not found. Available columns: {list(df.columns)}")

    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def load_csv_dataset(
    csv_path: str,
    dataset_name: str,
    title_col: Optional[str] = None,
    text_col: Optional[str] = None,
    label_col: Optional[str] = None,
    source_col: Optional[str] = None,
    invert_labels: bool = False,
) -> pd.DataFrame:
    """
    Load a single human-labelled CSV into a standardized DataFrame with columns:
      content, label, dataset, source
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"{dataset_name} CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8", on_bad_lines="skip")

    resolved_label = _pick_column(df, ["label", "Label", "target", "class"], label_col)
    if not resolved_label:
        raise ValueError(
            f"Could not detect label column in {dataset_name}. "
            f"Available columns: {list(df.columns)}. Pass label_col explicitly."
        )

    resolved_title = _pick_column(df, ["title", "Title", "headline", "Statement", "statement"], title_col)
    resolved_text = _pick_column(df, ["text", "Text", "content", "article", "body"], text_col)
    if not resolved_title and not resolved_text:
        raise ValueError(
            f"Could not detect title/text columns in {dataset_name}. "
            f"Available columns: {list(df.columns)}."
        )

    resolved_source = _pick_column(df, ["source", "Source", "Web", "web", "publisher", "site"], source_col)

    title_series = df[resolved_title].fillna("").astype(str) if resolved_title else pd.Series("", index=df.index)
    text_series = df[resolved_text].fillna("").astype(str) if resolved_text else pd.Series("", index=df.index)

    if resolved_title and resolved_text and resolved_title != resolved_text:
        content = (title_series + " " + text_series).str.strip()
    elif resolved_text:
        content = text_series.str.strip()
    else:
        content = title_series.str.strip()

    labels = df[resolved_label].apply(lambda v: _parse_label(v, invert=invert_labels))
    sources = df[resolved_source].fillna("").astype(str).str.strip() if resolved_source else pd.Series("", index=df.index)

    out = pd.DataFrame({
        "content": content.apply(strip_source_leakage),
        "label": labels,
        "dataset": dataset_name,
        "source": sources,
    })
    out = out.dropna(subset=["label"])
    out["label"] = out["label"].astype(int)
    out = out[out["content"].str.len() >= 20].reset_index(drop=True)
    return out


def deduplicate_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Remove normalized duplicate articles and drop any text that has conflicting
    labels across rows (prevents noisy duplicates from leaking across splits).
    """
    initial = len(df)
    work = df.copy()
    work["_norm"] = work["content"].apply(_normalize_for_dedup)
    work = work[work["_norm"].str.len() >= 15]

    # Drop conflicting labels for identical normalized content
    label_counts = work.groupby("_norm")["label"].nunique()
    conflicting = set(label_counts[label_counts > 1].index)
    if conflicting:
        work = work[~work["_norm"].isin(conflicting)]

    before_dedup = len(work)
    work = work.drop_duplicates(subset=["_norm"], keep="first").reset_index(drop=True)
    dropped_dups = before_dedup - len(work)
    work = work.drop(columns=["_norm"])

    stats = {
        "initial_rows": initial,
        "conflicting_dropped": len(conflicting),
        "duplicates_dropped": dropped_dups,
        "clean_rows": len(work),
    }
    return work, stats


def load_real_datasets(
    welfake_csv: Optional[str] = None,
    ifnd_csv: Optional[str] = None,
    welfake_opts: Optional[Dict[str, Any]] = None,
    ifnd_opts: Optional[Dict[str, Any]] = None,
    balance: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Load WELFake and/or IFND real datasets, deduplicate, strip source leakage,
    and optionally balance Fake vs Real counts.
    """
    frames: List[pd.DataFrame] = []
    source_counts: Dict[str, int] = {}

    if welfake_csv:
        wf = load_csv_dataset(welfake_csv, "WELFake", **(welfake_opts or {}))
        frames.append(wf)
        source_counts["WELFake"] = len(wf)

    if ifnd_csv:
        ind = load_csv_dataset(ifnd_csv, "IFND", **(ifnd_opts or {}))
        frames.append(ind)
        source_counts["IFND"] = len(ind)

    if not frames:
        raise FileNotFoundError(
            "No real dataset provided. Download WELFake and/or IFND into dataset/ "
            "and pass --welfake / --ifnd to train_model.py. "
            "(Synthetic data from generate_dataset.py is disabled.)"
        )

    combined = pd.concat(frames, ignore_index=True)
    combined, dedup_stats = deduplicate_dataframe(combined)

    if balance:
        combined = _balance_classes(combined)

    combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)
    meta = {
        "datasets": source_counts,
        "dedup": dedup_stats,
        "balanced": balance,
    }
    return combined, meta


def _balance_classes(df: pd.DataFrame) -> pd.DataFrame:
    """Undersample majority class so Fake and Real counts match."""
    fake = df[df["label"] == LABEL_FAKE]
    real = df[df["label"] == LABEL_REAL]
    n = min(len(fake), len(real))
    if n == 0:
        return df
    fake = fake.sample(n=n, random_state=42)
    real = real.sample(n=n, random_state=42)
    return pd.concat([fake, real], ignore_index=True)


def _fake_class_index(model) -> int:
    classes = list(getattr(model, "classes_", [LABEL_FAKE, LABEL_REAL]))
    return classes.index(LABEL_FAKE)


def tune_fake_threshold(
    model,
    X_val,
    y_val: np.ndarray,
    min_fake_recall: float = 0.80,
) -> float:
    """Pick a decision threshold on P(fake) using validation split only."""
    fake_idx = _fake_class_index(model)
    probas = model.predict_proba(X_val)[:, fake_idx]
    y_fake = (y_val == LABEL_FAKE).astype(int)

    precisions, recalls, thresholds = precision_recall_curve(y_fake, probas)
    best_t = DEFAULT_FAKE_THRESHOLD
    best_f1 = -1.0

    for p, r, t in zip(precisions[:-1], recalls[:-1], thresholds):
        if r < min_fake_recall:
            continue
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)

    if best_f1 < 0:
        for p, r, t in zip(precisions[:-1], recalls[:-1], thresholds):
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
            if f1 > best_f1:
                best_f1 = f1
                best_t = float(t)

    return float(np.clip(best_t, 0.35, 0.55))


def _select_model(X_train, y_train, n_splits: int = 5):
    """Compare balanced LogisticRegression vs calibrated LinearSVC via CV."""
    min_class = int(np.bincount(y_train).min())
    folds = max(2, min(n_splits, min_class))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)

    lr = LogisticRegression(
        C=4.0,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=2000,
        random_state=42,
    )
    lr_scores = cross_val_score(lr, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)

    svc_base = LinearSVC(
        C=0.8,
        class_weight="balanced",
        max_iter=3000,
        random_state=42,
    )
    svc_cv = max(2, min(3, min_class))
    svc = CalibratedClassifierCV(svc_base, cv=svc_cv, method="sigmoid")
    svc_scores = cross_val_score(svc, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)

    if svc_scores.mean() >= lr_scores.mean():
        return svc, "LinearSVC_calibrated", float(svc_scores.mean())
    return lr, "LogisticRegression", float(lr_scores.mean())


def _split_train_val_test(
    df: pd.DataFrame,
    test_size: float = 0.20,
    val_size: float = 0.15,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """
    Split into train / val / test.
    Uses GroupShuffleSplit on `source` when non-empty source values exist
    with enough distinct groups; otherwise uses stratified split on deduped data.
    """
    if "source" in df.columns:
        non_empty = df["source"].fillna("").astype(str).str.strip()
        unique_groups = non_empty[non_empty != ""].nunique()
        if unique_groups >= 10:
            # Fill missing sources with row-level group ID so they don't collapse into one group
            groups = non_empty.where(non_empty != "", other="__row_" + df.index.astype(str))
            gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
            train_val_idx, test_idx = next(gss_test.split(df, df["label"], groups=groups))
            train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
            test_df = df.iloc[test_idx].reset_index(drop=True)

            tv_groups = groups.iloc[train_val_idx].reset_index(drop=True)
            gss_val = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
            train_idx, val_idx = next(gss_val.split(train_val_df, train_val_df["label"], groups=tv_groups))
            return (
                train_val_df.iloc[train_idx].reset_index(drop=True),
                train_val_df.iloc[val_idx].reset_index(drop=True),
                test_df,
                "group_by_source",
            )

    train_val_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df["label"]
    )
    train_df, val_df = train_test_split(
        train_val_df, test_size=val_size, random_state=random_state, stratify=train_val_df["label"]
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
        "stratified_deduplicated",
    )


def train_pipeline(
    df: pd.DataFrame,
    test_size: float = 0.20,
    val_size: float = 0.15,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Train, tune threshold on val split, and evaluate on strictly held-out test split.
    """
    if df is None or df.empty:
        raise ValueError("Training DataFrame is empty. Provide real WELFake/IFND data.")

    work, dedup_stats = deduplicate_dataframe(df)
    work["processed"] = work["content"].apply(preprocess)
    work = work[work["processed"].str.strip() != ""].reset_index(drop=True)

    train_df, val_df, test_df, split_strategy = _split_train_val_test(
        work, test_size=test_size, val_size=val_size, random_state=random_state
    )

    X_train, y_train = train_df["processed"], train_df["label"].values
    X_val, y_val = val_df["processed"], val_df["label"].values
    X_test, y_test = test_df["processed"], test_df["label"].values

    # Fit vectorizer ONLY on training data to prevent leakage
    vectorizer = build_vectorizer()
    X_train_vec = vectorizer.fit_transform(X_train)
    X_val_vec = vectorizer.transform(X_val)
    X_test_vec = vectorizer.transform(X_test)

    model, model_name, cv_f1 = _select_model(X_train_vec, y_train)
    model.fit(X_train_vec, y_train)

    fake_threshold = tune_fake_threshold(model, X_val_vec, y_val)

    fake_idx = _fake_class_index(model)
    probas_test = model.predict_proba(X_test_vec)[:, fake_idx]
    y_pred = np.where(probas_test >= fake_threshold, LABEL_FAKE, LABEL_REAL)

    accuracy = float(accuracy_score(y_test, y_pred))
    precision_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    recall_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    fake_precision = float(precision_score(y_test, y_pred, pos_label=LABEL_FAKE, zero_division=0))
    fake_recall = float(recall_score(y_test, y_pred, pos_label=LABEL_FAKE, zero_division=0))
    fake_f1 = float(f1_score(y_test, y_pred, pos_label=LABEL_FAKE, zero_division=0))

    real_precision = float(precision_score(y_test, y_pred, pos_label=LABEL_REAL, zero_division=0))
    real_recall = float(recall_score(y_test, y_pred, pos_label=LABEL_REAL, zero_division=0))
    real_f1 = float(f1_score(y_test, y_pred, pos_label=LABEL_REAL, zero_division=0))

    report = classification_report(
        y_test, y_pred, target_names=["Fake", "Real"], zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=[LABEL_FAKE, LABEL_REAL])
    # Rows = true [Fake, Real], Cols = pred [Fake, Real]
    cm_dict = {
        "true_fake_pred_fake": int(cm[0, 0]),
        "true_fake_pred_real": int(cm[0, 1]),
        "true_real_pred_fake": int(cm[1, 0]),
        "true_real_pred_real": int(cm[1, 1]),
    }

    return {
        "model": model,
        "vectorizer": vectorizer,
        "model_name": model_name,
        "split_strategy": split_strategy,
        "dedup": dedup_stats,
        "cv_f1_macro": cv_f1,
        "fake_threshold": fake_threshold,
        "accuracy": accuracy,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "fake_precision": fake_precision,
        "fake_recall": fake_recall,
        "fake_f1": fake_f1,
        "real_precision": real_precision,
        "real_recall": real_recall,
        "real_f1": real_f1,
        "classification_report": report,
        "confusion_matrix": cm,
        "confusion_matrix_dict": cm_dict,
        "samples": len(work),
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "test_samples": len(test_df),
        "fake_count": int((work["label"] == LABEL_FAKE).sum()),
        "real_count": int((work["label"] == LABEL_REAL).sum()),
    }


def save_artifacts(
    model,
    vectorizer,
    model_path: str,
    vectorizer_path: str,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    """Persist model, vectorizer, and optional metadata pickle."""
    import pickle

    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    with open(vectorizer_path, "wb") as f:
        pickle.dump(vectorizer, f)

    if meta is not None:
        meta_path = model_path.replace(".pkl", "_meta.pkl")
        with open(meta_path, "wb") as f:
            pickle.dump(meta, f)
