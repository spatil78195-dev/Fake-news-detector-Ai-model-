"""
scheduler/retrainer.py
----------------------
Retraining on model auto-labels is DISABLED (Phase 2).

Why:
  Retraining a classifier on predictions produced by itself amplifies errors
  (model collapse / confirmation bias) and invalidates evaluation metrics.

How to retrain properly:
  Download verified human-labelled datasets (WELFake and IFND) into dataset/
  and run locally (or on Colab), NOT on Render's free tier:
      python train_model.py --welfake dataset/WELFake_Dataset.csv --ifnd dataset/IFND.csv
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def retrain_model() -> dict:
    """Safely refuse automated self-label retraining."""
    message = (
        "Automatic retraining on model auto-labels is disabled. "
        "To update the model, run train_model.py locally with verified "
        "human-labelled datasets (WELFake and/or IFND)."
    )
    logger.warning("[Retrainer] %s", message)
    return {
        "success": False,
        "accuracy": None,
        "replaced": False,
        "disabled": True,
        "message": message,
    }
