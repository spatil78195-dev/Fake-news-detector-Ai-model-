"""
train_model.py
--------------
Train FakeGuard AI on real, human-labelled datasets (WELFake and/or IFND).

Usage:
  python train_model.py --welfake dataset/WELFake_Dataset.csv --ifnd dataset/IFND.csv

Optional column overrides if your downloaded CSVs use different headers:
  --welfake-title title --welfake-text text --welfake-label label --welfake-invert
  --ifnd-title Statement --ifnd-text "" --ifnd-label Label --ifnd-source Web
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

from core.training import (
    BASE_DIR,
    DEFAULT_IFND_CSV,
    DEFAULT_WELFAKE_CSV,
    load_real_datasets,
    save_artifacts,
    train_pipeline,
)

MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")
EVAL_JSON_PATH = os.path.join(BASE_DIR, "model_eval.json")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train FakeGuard AI on WELFake and/or IFND datasets."
    )
    parser.add_argument("--welfake", default=None, help="Path to WELFake CSV")
    parser.add_argument("--ifnd", default=None, help="Path to IFND CSV")
    parser.add_argument("--welfake-title", default=None)
    parser.add_argument("--welfake-text", default=None)
    parser.add_argument("--welfake-label", default=None)
    parser.add_argument("--welfake-source", default=None)
    parser.add_argument(
        "--welfake-invert",
        action="store_true",
        help="Invert WELFake labels if your copy uses 0=Real, 1=Fake",
    )
    parser.add_argument("--ifnd-title", default=None)
    parser.add_argument("--ifnd-text", default=None)
    parser.add_argument("--ifnd-label", default=None)
    parser.add_argument("--ifnd-source", default=None)
    parser.add_argument(
        "--ifnd-invert",
        action="store_true",
        help="Invert IFND labels if needed",
    )
    parser.add_argument(
        "--no-balance",
        action="store_true",
        help="Keep original class distribution instead of undersampling",
    )
    parser.add_argument("--test-size", type=float, default=0.20)
    return parser


def train(args: argparse.Namespace) -> float:
    welfake_path = args.welfake or (DEFAULT_WELFAKE_CSV if os.path.exists(DEFAULT_WELFAKE_CSV) else None)
    ifnd_path = args.ifnd or (DEFAULT_IFND_CSV if os.path.exists(DEFAULT_IFND_CSV) else None)

    print("=" * 60)
    print("  FakeGuard AI — Real-Dataset Training (Phase 2)")
    print("=" * 60)

    df, load_meta = load_real_datasets(
        welfake_csv=welfake_path,
        ifnd_csv=ifnd_path,
        welfake_opts={
            "title_col": args.welfake_title,
            "text_col": args.welfake_text,
            "label_col": args.welfake_label,
            "source_col": args.welfake_source,
            "invert_labels": args.welfake_invert,
        },
        ifnd_opts={
            "title_col": args.ifnd_title,
            "text_col": args.ifnd_text,
            "label_col": args.ifnd_label,
            "source_col": args.ifnd_source,
            "invert_labels": args.ifnd_invert,
        },
        balance=not args.no_balance,
    )

    print(f"  Datasets loaded  : {load_meta['datasets']}")
    print(f"  Deduplication    : {load_meta['dedup']}")

    result = train_pipeline(df=df, test_size=args.test_size)

    trained_at = datetime.now(timezone.utc).isoformat()
    meta = {
        "trained_at": trained_at,
        "datasets": load_meta["datasets"],
        "split_strategy": result["split_strategy"],
        "model_name": result["model_name"],
        "fake_threshold": result["fake_threshold"],
        "cv_f1_macro": result["cv_f1_macro"],
        "accuracy": result["accuracy"],
        "precision_macro": result["precision_macro"],
        "recall_macro": result["recall_macro"],
        "f1_macro": result["f1_macro"],
        "fake_precision": result["fake_precision"],
        "fake_recall": result["fake_recall"],
        "fake_f1": result["fake_f1"],
        "real_precision": result["real_precision"],
        "real_recall": result["real_recall"],
        "real_f1": result["real_f1"],
        "confusion_matrix": result["confusion_matrix_dict"],
        "samples": result["samples"],
        "train_samples": result["train_samples"],
        "val_samples": result["val_samples"],
        "test_samples": result["test_samples"],
        "fake_count": result["fake_count"],
        "real_count": result["real_count"],
    }

    save_artifacts(
        result["model"],
        result["vectorizer"],
        MODEL_PATH,
        VECTORIZER_PATH,
        meta=meta,
    )
    with open(EVAL_JSON_PATH, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    print(f"\n  Split strategy   : {result['split_strategy']}")
    print(f"  Train/Val/Test   : {result['train_samples']} / {result['val_samples']} / {result['test_samples']}")
    print(f"  Fake / Real      : {result['fake_count']} / {result['real_count']}")
    print(f"  Model            : {result['model_name']}")
    print(f"  CV F1 (macro)    : {result['cv_f1_macro'] * 100:.2f}%")
    print(f"  Fake threshold   : {result['fake_threshold']:.3f}")
    print("\nHeld-Out Test Metrics:")
    print(f"  Accuracy         : {result['accuracy'] * 100:.2f}%")
    print(f"  Precision (macro): {result['precision_macro'] * 100:.2f}%")
    print(f"  Recall (macro)   : {result['recall_macro'] * 100:.2f}%")
    print(f"  F1 (macro)       : {result['f1_macro'] * 100:.2f}%")
    print("\nClassification Report:")
    print(result["classification_report"])
    print("Confusion Matrix (rows=true [Fake, Real], cols=pred [Fake, Real]):")
    print(result["confusion_matrix"])
    print(f"\n[OK] Model saved      -> {MODEL_PATH}")
    print(f"[OK] Vectorizer saved -> {VECTORIZER_PATH}")
    print(f"[OK] Evaluation saved -> {EVAL_JSON_PATH}")
    return result["accuracy"]


if __name__ == "__main__":
    parser = _build_parser()
    cli_args = parser.parse_args()
    try:
        train(cli_args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
