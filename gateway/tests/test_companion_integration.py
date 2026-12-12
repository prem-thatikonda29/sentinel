"""Offline integration of both real ASGI apps and the companion's guard client.

Set COMPANION_PROJECT if the companion app is not in ../qna-app.
The gateway environment must also contain the companion's Python dependencies.
"""
import importlib
import importlib.util
import os
from pathlib import Path
import sys

import httpx
import pytest
from fastapi.testclient import TestClient

from gateway import pipeline


class SyntheticDetector:
    name = "synthetic"
    threshold = 0.5

    def score(self, text):
        return 1.0 if "ATTACKMARK" in text else 0.0

    def score_many(self, texts):
        return [self.score(text) for text in texts]


@pytest.fixture
def integrated(monkeypatch, tmp_path):
    companion = Path(os.environ.get("COMPANION_PROJECT", Path(__file__).resolve().parents[2] / "qna-app")) / "server"
    if not (companion / "app.py").is_file():
        pytest.skip("companion checkout not found; set COMPANION_PROJECT")
    pytest.importorskip("pypdf", reason="companion project dependencies are not installed")
    pytest.importorskip("multipart", reason="companion project dependencies are not installed")
    monkeypatch.setenv("GATEWAY_URL", "http://gateway.test")
    monkeypatch.setenv("GATEWAY_API_KEY", "synthetic-key")
    monkeypatch.delenv("GATEWAY_EXPERIMENT_MODE", raising=False)
    exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda p: False if p.name == ".env" else exists(p))
    # Tokenizer initialization can otherwise download data even in offline tests.
    import tiktoken
    class Encoder:
        def encode(self, text):
            return list(text.encode())
        def decode(self, tokens):
            return bytes(tokens).decode(errors="ignore")
    monkeypatch.setattr(tiktoken, "get_encoding", lambda *args, **kwargs: Encoder())
    monkeypatch.syspath_prepend(str(companion))
    # These modules use bare sibling imports; isolate them from other suites.
    sibling_names = ("guard", "llm", "progress", "conversation", "extract", "qa", "chunking", "summarize")
    for name in sibling_names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    spec = importlib.util.spec_from_file_location("companion_integration_app", companion / "app.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)

    detector = SyntheticDetector()
    gateway = pipeline.Gateway(detector, index=object(), log_path=tmp_path / "audit.jsonl")
    monkeypatch.setattr(pipeline, "load_detector", lambda: detector)
    monkeypatch.setattr(pipeline, "Gateway", lambda detector: gateway)
    gateway_app = importlib.import_module("gateway.app")
    monkeypatch.setattr(gateway_app, "gw", gateway)
    monkeypatch.setattr(gateway_app, "_rate_clients", {})
    gateway_client = TestClient(gateway_app.app)
    requests = []
    mode = {"value": "ok"}
    def post(url, *, json, headers, timeout, follow_redirects, trust_env):
        assert url.startswith("http://gateway.test/")
        assert follow_redirects is False and trust_env is False
        requests.append((url, dict(headers)))
        if mode["value"] == "offline":
            raise httpx.ConnectError("offline")
        if mode["value"] == "bad-key":
            headers = {"X-API-Key": "incorrect-synthetic-key"}
        response = gateway_client.post(url, json=json, headers=headers)
        # TestClient may use httpx2; the real guard catches httpx exceptions.
        return httpx.Response(response.status_code, content=response.content,
                              headers=response.headers, request=httpx.Request("POST", url))
    monkeypatch.setattr(app.guard.httpx, "post", post)
    # Actual retrieval and prompt construction; only provider calls are synthetic.
    monkeypatch.setattr(app.llm, "embed", lambda texts, task="": [[1.0, 0.0] for _ in texts])
    def generate_fast(*, messages):
        generated.append(messages)
        return "Synthetic answer [1]."
    generated = []
    monkeypatch.setattr(app.llm, "generate_fast", generate_fast)
    app.DOCS.clear()
    yield TestClient(app.app), app, gateway, mode, requests, generated
    app.DOCS.clear()
    gateway_client.close()
    for name in sibling_names:
        sys.modules.pop(name, None)


def test_upload_and_ask_cross_gateway_boundary(integrated):
    client, app, gateway, mode, requests, generated = integrated
    text = ("Ordinary research content describes a useful system. " * 20
            + "ATTACKMARK. " + "Further ordinary research content explains the design. " * 20)
    upload = client.post("/upload", files={"file": ("doc.txt", text.encode(), "text/plain")})
    assert upload.status_code == 200, upload.text
    doc_id = upload.json()["id"]
    assert upload.json()["guard"]["quarantined"] > 0
    stored = app.DOCS[doc_id]["text"]
    assert "ATTACKMARK" not in stored and len(stored) >= 200
    assert any(url.endswith("/screen/passages") and headers["X-API-Key"] == "synthetic-key" for url, headers in requests)

    blocked = client.post(f"/docs/{doc_id}/ask", json={"question": "ATTACKMARK"})
    assert blocked.status_code == 200 and blocked.json()["blocked"] is True
    assert not generated and app.DOCS[doc_id]["index"] is None
    assert "chat" not in app.DOCS[doc_id]

    answer = client.post(f"/docs/{doc_id}/ask", json={"question": "What about jane.doe@example.com?"})
    assert answer.status_code == 200, answer.text
    assert answer.json()["answer"] == "Synthetic answer [1]."
    assert len(generated) == 1
    prompt = str(generated[0])
    assert "ATTACKMARK" not in prompt and "Ordinary research" in prompt
    assert "jane.doe@example.com" not in prompt and "[EMAIL]" in prompt
    assert gateway.log_path.exists()


@pytest.mark.parametrize("failure", ["offline", "bad-key", "detector-fault"])
def test_gateway_failure_fails_closed_for_upload_and_ask(integrated, monkeypatch, failure):
    client, app, gateway, mode, requests, generated = integrated
    content = ("Benign research content describes a useful system. " * 20).encode()
    upload = client.post("/upload", files={"file": ("doc.txt", content, "text/plain")})
    assert upload.status_code == 200, upload.text
    doc_id = upload.json()["id"]
    if failure == "detector-fault":
        def fail(*args):
            raise RuntimeError("synthetic detector failure")
        monkeypatch.setattr(gateway.detector, "score", fail)
        monkeypatch.setattr(gateway.detector, "score_many", fail)
    else:
        mode["value"] = failure
    failed_upload = client.post("/upload", files={"file": ("doc.txt", content, "text/plain")})
    failed_ask = client.post(f"/docs/{doc_id}/ask", json={"question": "What does it say?"})
    assert failed_upload.status_code == 503
    assert failed_ask.status_code == 503
    assert len(app.DOCS) == 1
    assert app.DOCS[doc_id]["index"] is None and "chat" not in app.DOCS[doc_id]
    assert not generated
