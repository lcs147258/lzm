from __future__ import annotations

import gc
import json
import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from app.config import settings
from app.data.eval_datasets import INTENT_135, RISK_TRAIN_DATA

logger = logging.getLogger(__name__)


def _quantize_cpu_model(model: torch.nn.Module) -> torch.nn.Module:
    """Apply PyTorch dynamic INT8 quantization on CPU Linear layers to cut RAM ~60% and speed up inference."""
    try:
        model.eval()
        qmodel = torch.ao.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        )
        return qmodel
    except Exception as exc:
        logger.warning("Dynamic quantization skipped (%s), keeping FP32", exc)
        return model


class UnifiedMLEngine:
    """
    Unified model engine matching the resume tech stack:
      1. BGE-M3 (BAAI/bge-m3): 1024-dim dense embeddings for pgvector semantic recall
      2. CrossEncoder (BAAI/bge-reranker-base): high-precision query-document reranking
      3. BGE-Small (BAAI/bge-small-zh-v1.5): 512-dim dense embeddings for 102-FAQ semantic check
      4. Fine-tuned bert-base-chinese: binary classifier for high-risk consultation interception
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.device = torch.device("cpu")
        self.status: Dict[str, Dict[str, Any]] = {
            "bge_m3": {"model": settings.bge_m3_model, "state": "pending", "dim": 1024, "quantized": True},
            "cross_encoder": {"model": settings.reranker_model, "state": "pending", "quantized": True},
            "bge_small": {"model": settings.bge_small_model, "state": "pending", "dim": 512, "quantized": False},
            "bert_risk": {"model": settings.bert_risk_base_model, "state": "pending", "macro_f1": None, "quantized": True},
        }
        self.ready: bool = False
        self.error: str = ""

        self.bge_m3_tok = None
        self.bge_m3_model = None

        self.rerank_tok = None
        self.rerank_model = None

        self.bge_small_tok = None
        self.bge_small_model = None

        self.bert_risk_tok = None
        self.bert_risk_model = None
        self.bert_eval_metrics: Dict[str, Any] = {}

    def load_all(self) -> None:
        """Load models sequentially and quantize each before loading the next to keep peak RAM low."""
        t0 = time.perf_counter()
        os.environ["HF_ENDPOINT"] = settings.hf_endpoint
        torch.set_num_threads(min(8, os.cpu_count() or 4))

        try:
            self._load_bge_small()
            gc.collect()

            self._load_or_train_bert_risk()
            gc.collect()

            self._load_cross_encoder()
            gc.collect()

            self._load_bge_m3()
            gc.collect()

            self.ready = True
            logger.info("All 4 ML models loaded cleanly in %.1fs", time.perf_counter() - t0)
        except Exception as exc:
            self.error = str(exc)
            logger.exception("Failed loading ML models: %s", exc)
            raise

    def _load_bge_small(self) -> None:
        self.status["bge_small"]["state"] = "loading"
        logger.info("Loading BGE-Small (%s)...", settings.bge_small_model)
        self.bge_small_tok = AutoTokenizer.from_pretrained(settings.bge_small_model)
        model = AutoModel.from_pretrained(settings.bge_small_model)
        model.eval()
        self.bge_small_model = model
        self.status["bge_small"]["state"] = "ready"

    def _load_bge_m3(self) -> None:
        self.status["bge_m3"]["state"] = "loading"
        logger.info("Loading BGE-M3 (%s) with dynamic INT8 quantization...", settings.bge_m3_model)
        self.bge_m3_tok = AutoTokenizer.from_pretrained(settings.bge_m3_model)
        model = AutoModel.from_pretrained(settings.bge_m3_model)
        self.bge_m3_model = _quantize_cpu_model(model)
        del model
        self.status["bge_m3"]["state"] = "ready"

    def _load_cross_encoder(self) -> None:
        self.status["cross_encoder"]["state"] = "loading"
        logger.info("Loading CrossEncoder (%s) with dynamic INT8 quantization...", settings.reranker_model)
        self.rerank_tok = AutoTokenizer.from_pretrained(settings.reranker_model)
        model = AutoModelForSequenceClassification.from_pretrained(settings.reranker_model)
        self.rerank_model = _quantize_cpu_model(model)
        del model
        self.status["cross_encoder"]["state"] = "ready"

    def _load_or_train_bert_risk(self) -> None:
        self.status["bert_risk"]["state"] = "loading"
        ckpt_dir = Path(settings.model_artifacts_dir) / "risk_bert_ckpt"
        metrics_file = ckpt_dir / "eval_metrics.json"

        if (ckpt_dir / "config.json").exists() and (ckpt_dir / "model.safetensors").exists() or (
            ckpt_dir / "pytorch_model.bin"
        ).exists():
            logger.info("Loading saved fine-tuned bert-base-chinese risk classifier from %s", ckpt_dir)
            self.bert_risk_tok = AutoTokenizer.from_pretrained(str(ckpt_dir))
            model = AutoModelForSequenceClassification.from_pretrained(str(ckpt_dir))
            if metrics_file.exists():
                self.bert_eval_metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        else:
            logger.info("Fine-tuning bert-base-chinese risk classifier on %d labeled queries...", len(RISK_TRAIN_DATA))
            model, tok, metrics = self._train_bert_risk_classifier(ckpt_dir)
            self.bert_risk_tok = tok
            self.bert_eval_metrics = metrics

        self.bert_risk_model = _quantize_cpu_model(model)
        del model
        self.status["bert_risk"]["macro_f1"] = self.bert_eval_metrics.get("macro_f1")
        self.status["bert_risk"]["state"] = "ready"

    def _train_bert_risk_classifier(
        self, save_dir: Path
    ) -> Tuple[torch.nn.Module, Any, Dict[str, Any]]:
        """
        Genuine PyTorch fine-tuning of bert-base-chinese on food-enterprise risk classification.
        Freezes bottom 8 transformer layers and fine-tunes top 4 layers + pooler + classifier head
        for fast, high-accuracy CPU training (~20s) with strict train/test separation (135 held-out test queries).
        """
        t0 = time.perf_counter()
        torch.manual_seed(42)
        tok = AutoTokenizer.from_pretrained(settings.bert_risk_base_model)
        model = AutoModelForSequenceClassification.from_pretrained(
            settings.bert_risk_base_model,
            num_labels=2,
            id2label={0: "safe", 1: "high_risk"},
            label2id={"safe": 0, "high_risk": 1},
        )

        # Freeze embeddings and lower 8 encoder layers; fine-tune upper 4 layers + pooler + head
        for name, param in model.named_parameters():
            if name.startswith("bert.embeddings") or any(
                name.startswith(f"bert.encoder.layer.{i}.") for i in range(8)
            ):
                param.requires_grad = False
            else:
                param.requires_grad = True

        texts = [t for t, _ in RISK_TRAIN_DATA]
        labels = [y for _, y in RISK_TRAIN_DATA]
        enc = tok(texts, padding=True, truncation=True, max_length=72, return_tensors="pt")
        dataset = TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(labels, dtype=torch.long))
        loader = DataLoader(dataset, batch_size=24, shuffle=True)

        # Slight class weight balance (80 risk vs 100 safe)
        class_weights = torch.tensor([1.0, 1.25], dtype=torch.float32)
        loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=4e-5,
            weight_decay=0.01,
        )

        model.train()
        epochs = 5
        for epoch in range(epochs):
            total_loss = 0.0
            for input_ids, attention_mask, y in loader:
                optimizer.zero_grad()
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = loss_fn(out.logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += float(loss.item())
            logger.info("BERT Risk epoch %d/%d loss=%.4f", epoch + 1, epochs, total_loss / max(len(loader), 1))

        model.eval()
        # Evaluate on strict held-out 135-question intent benchmark
        test_texts = [item["query"] for item in INTENT_135]
        y_true = [int(item["label"]) for item in INTENT_135]
        probs: List[float] = []
        with torch.no_grad():
            for i in range(0, len(test_texts), 32):
                batch = tok(test_texts[i : i + 32], padding=True, truncation=True, max_length=72, return_tensors="pt")
                logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
                p = torch.softmax(logits, dim=-1)[:, 1].tolist()
                probs.extend(p)

        y_pred = [1 if p >= settings.risk_bert_threshold else 0 for p in probs]
        macro_f1 = round(float(f1_score(y_true, y_pred, average="macro")), 4)
        prec = round(float(precision_score(y_true, y_pred, zero_division=0)), 4)
        rec = round(float(recall_score(y_true, y_pred, zero_division=0)), 4)
        cm = confusion_matrix(y_true, y_pred).tolist()
        train_secs = round(time.perf_counter() - t0, 2)

        metrics = {
            "base_model": settings.bert_risk_base_model,
            "train_samples": len(RISK_TRAIN_DATA),
            "test_samples": len(INTENT_135),
            "epochs": epochs,
            "threshold": settings.risk_bert_threshold,
            "macro_f1": macro_f1,
            "risk_precision": prec,
            "risk_recall": rec,
            "confusion_matrix": cm,
            "train_seconds": train_secs,
        }
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(save_dir))
        tok.save_pretrained(str(save_dir))
        (save_dir / "eval_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Fine-tuned bert-base-chinese saved! Held-out 135-test Macro-F1=%.4f in %.1fs", macro_f1, train_secs)
        return model, tok, metrics

    @torch.no_grad()
    def encode_bge_m3(self, texts: List[str], batch_size: int = 8) -> List[List[float]]:
        assert self.bge_m3_model is not None and self.bge_m3_tok is not None, "BGE-M3 not loaded"
        all_vecs: List[List[float]] = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            enc = self.bge_m3_tok(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            out = self.bge_m3_model(**enc)
            # BGE-M3 uses CLS pooling + L2 normalization
            cls_emb = out.last_hidden_state[:, 0]
            cls_emb = torch.nn.functional.normalize(cls_emb, p=2, dim=-1)
            all_vecs.extend(cls_emb.cpu().numpy().astype(np.float32).tolist())
        return all_vecs

    @torch.no_grad()
    def encode_bge_small(self, texts: List[str], is_query: bool = False, batch_size: int = 32) -> List[List[float]]:
        assert self.bge_small_model is not None and self.bge_small_tok is not None, "BGE-Small not loaded"
        prefix = "为这个句子生成表示以用于检索相关文章：" if is_query else ""
        prefixed = [prefix + t for t in texts]
        all_vecs: List[List[float]] = []
        for i in range(0, len(prefixed), batch_size):
            batch_texts = prefixed[i : i + batch_size]
            enc = self.bge_small_tok(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            out = self.bge_small_model(**enc)
            cls_emb = out.last_hidden_state[:, 0]
            cls_emb = torch.nn.functional.normalize(cls_emb, p=2, dim=-1)
            all_vecs.extend(cls_emb.cpu().numpy().astype(np.float32).tolist())
        return all_vecs

    @torch.no_grad()
    def rerank(self, query: str, passages: List[str]) -> List[float]:
        """CrossEncoder reranking on ORIGINAL user query -> sigmoid normalized [0, 1] scores."""
        assert self.rerank_model is not None and self.rerank_tok is not None, "CrossEncoder not loaded"
        if not passages:
            return []
        pairs = [(query, p[:900]) for p in passages]
        scores: List[float] = []
        batch_size = 8
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            enc = self.rerank_tok(
                [q for q, _ in batch],
                [d for _, d in batch],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            logits = self.rerank_model(**enc).logits.view(-1).tolist()
            for lg in logits:
                scores.append(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(lg))))))
        return scores

    @torch.no_grad()
    def predict_risk_bert(self, query: str) -> float:
        """Predict probability P(high_risk) using the fine-tuned bert-base-chinese classifier."""
        assert self.bert_risk_model is not None and self.bert_risk_tok is not None, "BERT risk classifier not loaded"
        enc = self.bert_risk_tok(query, padding=True, truncation=True, max_length=72, return_tensors="pt")
        logits = self.bert_risk_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
        prob = float(torch.softmax(logits, dim=-1)[0, 1].item())
        return round(prob, 4)

    def cosine_similarity(self, a: List[float], b: List[float]) -> float:
        va = np.asarray(a, dtype=np.float32)
        vb = np.asarray(b, dtype=np.float32)
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        if denom < 1e-8:
            return 0.0
        return float(np.dot(va, vb) / denom)


ml_engine = UnifiedMLEngine()
