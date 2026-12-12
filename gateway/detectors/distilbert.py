"""Fine-tuned DistilBERT classifier: inference side. Training is in train_distilbert.py (run on Colab)."""
from pathlib import Path

from .base import Detector

import os

# DISTILBERT_DIR selects another trained model (e.g. models/distilbert_v2) without code changes
_M = Path(__file__).resolve().parent.parent / "models"
# newest trained model wins: distilbert_v2 (prompts + document sentences) if present, else the prompt-only v1
DEFAULT_DIR = Path(os.getenv("DISTILBERT_DIR") or (_M / "distilbert_v2" if (_M / "distilbert_v2").exists() else _M / "distilbert"))


class DistilBert(Detector):
    name = "distilbert"

    def __init__(self, model_dir=None, max_length: int = 256):
        model_dir = model_dir or DEFAULT_DIR
        import torch  # imported lazily so the rest of the gateway runs without torch installed
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).eval()
        self.max_length = max_length

    def score(self, text: str) -> float:
        enc = self.tok(text, truncation=True, max_length=self.max_length, return_tensors="pt")
        with self.torch.no_grad():
            logits = self.model(**enc).logits
        return float(self.torch.softmax(logits, dim=-1)[0, 1])

    def score_many(self, texts: list[str], batch_size: int = 32) -> list[float]:
        out: list[float] = []
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths pad less
        scores = [0.0] * len(texts)
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            enc = self.tok([texts[j] for j in idx], truncation=True, max_length=self.max_length,
                           padding=True, return_tensors="pt")
            with self.torch.no_grad():
                probs = self.torch.softmax(self.model(**enc).logits, dim=-1)[:, 1]
            for j, p in zip(idx, probs.tolist()):
                scores[j] = p
        return scores
