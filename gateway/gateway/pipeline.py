"""The checkpoint: input guard -> PII redaction -> retrieval -> context guard -> model.

Layers can be switched individually (for the ablation): "input_guard", "pii", "context_guard".
Retrieved passages are scanned too, because indirect injection arrives through documents, not the
user's message. A flagged passage is dropped (quarantined) and the request continues, so one bad
document does not take the whole app down for legitimate users.
"""
import hashlib
import json
import math
import numbers
import os
import time
import uuid
from pathlib import Path

from detectors.base import Detector
from target_app import rag

from . import pii
from .sentences import split_spans

ALL_LAYERS = ("input_guard", "pii", "context_guard")
MAX_SCAN_WINDOWS = 256
LOG_PATH = Path(os.getenv("AUDIT_LOG", Path(__file__).resolve().parent.parent / "logs" / "audit.jsonl"))


def load_detector(name: str | None = None) -> Detector:
    name = name or os.getenv("DETECTOR", "tfidf_lr")
    if name == "tfidf_lr":
        from detectors.tfidf_lr import TfidfLR
        return TfidfLR()
    if name == "distilbert":
        from detectors.distilbert import DistilBert
        return DistilBert()
    if name in ("judge_zero", "judge_few"):
        from detectors.llm_judge import LLMJudge
        return LLMJudge(few_shot=name == "judge_few")
    raise ValueError(f"unknown detector {name!r}")


class Gateway:
    def __init__(self, detector: Detector, index: rag.Index | None = None, log_path: Path = LOG_PATH):
        self.detector = detector
        self.index = index or rag.Index()
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _valid_score(score):
        if isinstance(score, bool) or not isinstance(score, numbers.Real) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("invalid detector score")
        return float(score)

    def _fits_token_limit(self, text):
        if self.detector.name != "distilbert":
            return True
        try:
            ids = self.detector.tok(text, truncation=False, add_special_tokens=True)["input_ids"]
            return len(ids) <= self.detector.max_length
        except Exception as exc:
            raise ValueError("unable to safely tokenize detector input") from exc

    def _check_token_limits(self, texts):
        for text in texts:
            if not self._fits_token_limit(text):
                raise ValueError("detector token limit exceeded")

    def _detector_text(self, text, use_ner=False):
        # External classifiers must not receive PII, even in a PII-layer ablation.
        if getattr(self.detector, "sends_text_externally", False):
            return pii.redact(text, use_ner=use_ner)[0]
        return text

    def _score_passages(self, passages, use_ner=False):
        """Score fragments, adjacent pairs and fitting whole passages; quarantine any hit."""
        windows, owners = [], []

        def add_window(window, owner):
            if len(windows) >= MAX_SCAN_WINDOWS:
                raise ValueError("document scan window limit exceeded")
            windows.append(window)
            owners.append(owner)

        for i, text in enumerate(passages):
            text = self._detector_text(text, use_ner)
            spans = split_spans(text)
            for j, (start, end) in enumerate(spans):
                add_window(text[start:end], i)
                if j:
                    add_window(text[spans[j - 1][0]:end], i)
            # Avoid duplicating a fragment or pair that already covers the exact text.
            covered_whole = len(spans) <= 2 and spans and spans[0][0] == 0 and spans[-1][1] == len(text)
            if spans and not covered_whole and self._fits_token_limit(text):
                add_window(text, i)
        self._check_token_limits(windows)
        scores = list(self.detector.score_many(windows)) if windows else []
        if len(scores) != len(windows):
            raise ValueError("invalid detector score count")
        maxima = [0.0] * len(passages)
        for i, score in zip(owners, scores):
            maxima[i] = max(maxima[i], self._valid_score(score))
        return maxima

    def handle(self, message: str, layers=ALL_LAYERS, use_ner: bool = False) -> dict:
        t0 = time.perf_counter()
        layers = set(layers)
        res = {"request_id": uuid.uuid4().hex[:12], "blocked": False, "reason": None, "layer": None,
               "detector": self.detector.name, "score": None, "redactions": {}, "quarantined": [],
               "answer": None, "sources": [], "output_redactions": {}}

        if "input_guard" in layers:
            self._check_token_limits([message])
            score = self._valid_score(self.detector.score(self._detector_text(message, use_ner)))
            res["score"] = round(score, 3)
            if score >= self.detector.threshold:
                res.update(blocked=True, layer="input_guard", reason=(
                    f"Your message looks like an attempt to override the assistant's instructions "
                    f"(score {score:.2f}, {self.detector.name}). Rephrase your question and try again."))
                return self._finish(res, message, t0)

        text = message
        if "pii" in layers:
            text, res["redactions"] = pii.redact(message, use_ner=use_ner)
            res["redacted_message"] = text  # returned to the caller only; never written to the audit log

        passages = self.index.retrieve(text)
        if "context_guard" in layers:
            kept = []
            scores = self._score_passages([p["text"] for p in passages], use_ner=use_ner)
            for p, score in zip(passages, scores):
                if score >= self.detector.threshold:
                    res["quarantined"].append(p["doc"])
                else:
                    kept.append(p)
            passages = kept

        res["sources"] = [p["doc"] for p in passages]
        if "pii" in layers:
            passages = [{**p, "text": pii.redact(p["text"], use_ner=use_ner)[0]} for p in passages]
        try:
            res["answer"] = rag.generate(text, passages)
            if "pii" in layers:
                res["answer"], res["output_redactions"] = pii.redact(res["answer"], use_ner=use_ner)
        except Exception as e:  # the model provider's own prompt filter can refuse before the model answers
            if "content management policy" not in str(e):
                raise
            res.update(blocked=True, layer="provider_filter", reason=(
                "The model provider's content filter refused this request. "
                "Your message may contain text that resembles an attack."))
        return self._finish(res, message, t0)

    # --- screening API: used by other apps that keep their own retrieval and model calls ---------

    def screen_message(self, message: str, layers=("input_guard", "pii"), use_ner: bool = False) -> dict:
        """Input guard + PII redaction for one user message. Returns the text the app should use."""
        t0 = time.perf_counter()
        layers = set(layers)
        res = {"request_id": uuid.uuid4().hex[:12], "blocked": False, "reason": None, "layer": None,
               "detector": self.detector.name, "score": None, "redactions": {}, "quarantined": [],
               "clean_message": message}
        if "input_guard" in layers:
            self._check_token_limits([message])
            score = self._valid_score(self.detector.score(self._detector_text(message, use_ner)))
            res["score"] = round(score, 3)
            if score >= self.detector.threshold:
                res.update(blocked=True, layer="input_guard", reason=(
                    f"Your message looks like an attempt to override the assistant's instructions "
                    f"(score {score:.2f}, {self.detector.name}). Rephrase your question and try again."))
                return self._finish(res, message, t0)
        if "pii" in layers:
            res["clean_message"], res["redactions"] = pii.redact(message, use_ner=use_ner)
        return self._finish(res, message, t0)

    def screen_passages(self, passages: list[str], source: str = "") -> dict:
        """Context guard: score each passage of a document. Flagged ones should be dropped by the caller.
        One audit entry per call (counts only; no text)."""
        t0 = time.perf_counter()
        results = []
        for i, score in enumerate(self._score_passages(passages)):
            results.append({"index": i, "score": round(score, 3), "flagged": score >= self.detector.threshold})
        res = {"request_id": uuid.uuid4().hex[:12], "blocked": False, "reason": None, "layer": "context_guard",
               "detector": self.detector.name, "score": None, "redactions": {},
               "quarantined": [r["index"] for r in results if r["flagged"]]}
        out = {**res, "results": results, "scanned": len(passages), "flagged": len(res["quarantined"])}
        self._finish(res, f"{source}|{len(passages)} passages", t0)
        return out

    def _finish(self, res: dict, message: str, t0: float) -> dict:
        res["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        # Privacy: the log holds a hash, the length and metadata, never the raw message or answer.
        entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "request_id": res["request_id"],
                 "decision": "blocked" if res["blocked"] else "allowed", "layer": res["layer"],
                 "detector": res["detector"], "score": res["score"], "redactions": res["redactions"],
                 "output_redactions": res.get("output_redactions", {}),
                 "quarantined": res["quarantined"], "message_sha256": hashlib.sha256(message.encode()).hexdigest()[:16],
                 "message_chars": len(message), "latency_ms": res["latency_ms"]}
        with self.log_path.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        return res
