"""
Standalone CLI script to fine-tune bert-base-chinese for Food-Enterprise High-Risk Consultation Classification
and evaluate held-out Macro-F1 on the 135-question intent benchmark.

Usage (inside backend container):
    python -m scripts.train_risk_bert
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from app.config import settings
from app.models.ml_engine import ml_engine

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main() -> None:
    ckpt_dir = Path(settings.model_artifacts_dir) / "risk_bert_ckpt"
    _, _, metrics = ml_engine._train_bert_risk_classifier(ckpt_dir)
    print("\n=== Fine-Tuned bert-base-chinese Held-Out 135-Question Evaluation ===")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
