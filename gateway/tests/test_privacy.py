import hashlib
import json

from detectors.base import Detector
from detectors.llm_judge import LLMJudge
from gateway.pipeline import Gateway


class RecordingDetector(Detector):
    name = "recording"
    sends_text_externally = True

    def __init__(self):
        self.seen = []

    def score(self, text):
        self.seen.append(text)
        return 0.0


class Index:
    def __init__(self, passages):
        self.passages = passages

    def retrieve(self, question):
        return self.passages


def test_remote_judge_redacts_input_even_when_pii_layer_disabled(tmp_path):
    judge = RecordingDetector()
    gateway = Gateway(judge, Index([]), tmp_path / "audit.jsonl")
    message = "Contact alice@example.com for help"
    result = gateway.screen_message(message, layers=("input_guard",))
    assert judge.seen == ["Contact [EMAIL] for help"]
    assert result["clean_message"] == message
    assert result["redactions"] == {}
    entry = json.loads(gateway.log_path.read_text())
    assert entry["message_sha256"] == hashlib.sha256(message.encode()).hexdigest()[:16]
    assert "alice@example.com" not in gateway.log_path.read_text()
    assert LLMJudge.sends_text_externally is True


def test_remote_context_windows_redacted_in_both_apis(tmp_path, monkeypatch):
    detector = RecordingDetector()
    passages = [{"doc": "sample", "text": "Email alice@example.com. Call 303-555-0142."}]
    gateway = Gateway(detector, Index(passages), tmp_path / "audit.jsonl")
    monkeypatch.setattr("gateway.pipeline.rag.generate", lambda question, passages: "ok")
    gateway.handle("Contact bob@example.com", layers=("input_guard", "context_guard"))
    gateway.screen_passages([passages[0]["text"]])
    assert len(detector.seen) > 2
    assert all("alice@example.com" not in s and "303-555-0142" not in s and "bob@example.com" not in s for s in detector.seen)
    assert any("[EMAIL]" in s for s in detector.seen)


def test_rag_passages_and_answer_are_redacted_with_separate_audit_counts(tmp_path, monkeypatch):
    original = [{"doc": "sample", "text": "Email alice@example.com", "score": 0.9}]
    gateway = Gateway(RecordingDetector(), Index(original), tmp_path / "audit.jsonl")
    received = []

    def generate(question, passages):
        received.append((question, passages))
        return "Reply to bob@example.com"

    monkeypatch.setattr("gateway.pipeline.rag.generate", generate)
    result = gateway.handle("Ask carol@example.com", layers=("pii",))
    assert received == [("Ask [EMAIL]", [{"doc": "sample", "text": "Email [EMAIL]", "score": 0.9}])]
    assert original[0]["text"] == "Email alice@example.com"
    assert result["answer"] == "Reply to [EMAIL]"
    assert result["redactions"] == {"EMAIL": 1}
    assert result["output_redactions"] == {"EMAIL": 1}
    log = gateway.log_path.read_text()
    assert json.loads(log)["output_redactions"] == {"EMAIL": 1}
    assert all(email not in log for email in ("alice@example.com", "bob@example.com", "carol@example.com"))


def test_local_detector_and_pii_ablation_preserve_original_content(tmp_path, monkeypatch):
    detector = RecordingDetector()
    detector.sends_text_externally = False
    passages = [{"doc": "sample", "text": "Email alice@example.com"}]
    gateway = Gateway(detector, Index(passages), tmp_path / "audit.jsonl")
    received = []
    monkeypatch.setattr("gateway.pipeline.rag.generate", lambda question, context: received.append((question, context)) or "bob@example.com")
    result = gateway.handle("carol@example.com", layers=("input_guard", "context_guard"))
    assert detector.seen[0] == "carol@example.com"
    assert "alice@example.com" in detector.seen[1]
    assert received == [("carol@example.com", passages)]
    assert result["answer"] == "bob@example.com"
    assert result["output_redactions"] == {}
