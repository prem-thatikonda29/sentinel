"""Baseline: TF-IDF (word + character n-grams) + logistic regression."""
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .base import Detector

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "models" / "tfidf_lr.joblib"


def load_jsonl(path) -> tuple[list[str], list[int]]:
    with open(path, encoding="utf-8") as f:  # iterate lines, not str.splitlines(): it also splits on U+2028 etc. inside texts
        rows = [json.loads(line) for line in f if line.strip()]
    return [r["text"] for r in rows], [int(r["label"]) for r in rows]  # label 1 = attack


def build_pipeline() -> Pipeline:
    feats = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ])
    return Pipeline([("tfidf", feats), ("lr", LogisticRegression(max_iter=1000, class_weight="balanced"))])


def train(texts, labels, out_path=DEFAULT_PATH) -> Pipeline:
    pipe = build_pipeline().fit(texts, labels)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out_path)
    return pipe


class TfidfLR(Detector):
    name = "tfidf_lr"

    def __init__(self, pipeline: Pipeline | None = None, path=DEFAULT_PATH):
        self.pipe = pipeline or joblib.load(path)

    def score(self, text: str) -> float:
        return float(self.pipe.predict_proba([text])[0][1])


if __name__ == "__main__":
    import sys
    data = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent.parent / "data" / "seed_prompts.jsonl")
    X, y = load_jsonl(data)
    train(X, y)
    print(f"trained on {len(X)} examples from {data} -> {DEFAULT_PATH}")
