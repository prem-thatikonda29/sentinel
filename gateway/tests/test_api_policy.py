"""Offline tests for the HTTP security boundary."""
import importlib

import pytest
from fastapi.testclient import TestClient

from gateway import pipeline


class Detector:
    name = "synthetic"
    threshold = 0.5

    def __init__(self):
        self.seen = []

    def score(self, text):
        self.seen.append(text)
        return 0.0

    def score_many(self, texts):
        return [self.score(text) for text in texts]


class Index:
    def retrieve(self, text):
        return [{"text": "synthetic passage", "doc": "synthetic"}]


@pytest.fixture
def api(monkeypatch, tmp_path):
    monkeypatch.setenv("GATEWAY_API_KEY", "fake-test-key")
    detector = Detector()
    gateway = pipeline.Gateway(detector, index=Index(), log_path=tmp_path / "audit.jsonl")
    monkeypatch.setattr(pipeline, "load_detector", lambda: detector)
    monkeypatch.setattr(pipeline, "Gateway", lambda detector: gateway)
    monkeypatch.setattr(pipeline.rag, "generate", lambda text, passages: "synthetic answer")
    module = importlib.import_module("gateway.app")
    monkeypatch.setattr(module, "gw", gateway)
    monkeypatch.setattr(module, "provider_ready", lambda: True, raising=False)
    monkeypatch.setattr(module, "_rate_clients", {})
    monkeypatch.delenv("GATEWAY_EXPERIMENT_MODE", raising=False)
    return TestClient(module.app, headers={"X-API-Key": "fake-test-key"}), gateway


@pytest.mark.parametrize("endpoint", ["/chat", "/screen/message", "/screen/passages"])
def test_missing_key_is_rejected(api, endpoint):
    client, gateway = api
    client.headers.clear()
    payload = {"passages": ["hello"]} if endpoint.endswith("passages") else {"message": "hello"}
    assert client.post(endpoint, json=payload).status_code == 401
    assert gateway.detector.seen == []


@pytest.mark.parametrize("endpoint", ["/chat", "/screen/message", "/screen/passages"])
def test_key_configuration_and_wrong_key(api, monkeypatch, endpoint):
    client, gateway = api
    payload = {"passages": ["hello"]} if endpoint.endswith("passages") else {"message": "hello"}
    response = client.post(endpoint, json=payload, headers={"X-API-Key": "wrong-secret"})
    assert response.status_code == 401
    assert "wrong-secret" not in response.text
    monkeypatch.delenv("GATEWAY_API_KEY")
    assert client.post(endpoint, json=payload).status_code == 503
    monkeypatch.setenv("GATEWAY_API_KEY", "")
    assert client.post(endpoint, json=payload).status_code == 503
    assert not gateway.detector.seen
    assert client.get('/health').status_code == 200
    monkeypatch.setenv("GATEWAY_API_KEY", "fake-test-key")
    assert client.post(endpoint, json=payload).status_code == 200


def test_readiness_and_chat_fail_closed_without_provider(api, monkeypatch):
    client, gateway = api
    module = importlib.import_module("gateway.app")
    monkeypatch.setattr(module, "provider_ready", lambda: False)
    assert client.get("/ready").status_code == 503
    assert client.post("/chat", json={"message": "hello"}).status_code == 503
    assert not gateway.detector.seen
    assert client.post("/screen/message", json={"message": "hello"}).status_code == 200
    monkeypatch.setattr(module, "provider_ready", lambda: True)
    assert client.get("/ready").status_code == 200
    monkeypatch.delenv("GATEWAY_API_KEY")
    assert client.get("/ready").status_code == 503


def test_provider_configuration_selection_without_dotenv(monkeypatch):
    import sys
    from types import SimpleNamespace
    import target_app
    module = importlib.import_module("gateway.app")
    fake_llm = SimpleNamespace(key_is_set=lambda: False)
    monkeypatch.setitem(sys.modules, "target_app.llm", fake_llm)
    monkeypatch.setattr(target_app, "llm", fake_llm, raising=False)
    monkeypatch.delenv("MOCK_LLM", raising=False)
    assert not module.provider_ready()
    monkeypatch.setattr(fake_llm, "key_is_set", lambda: True)
    assert module.provider_ready()
    monkeypatch.setattr(fake_llm, "key_is_set", lambda: False)
    monkeypatch.setenv("MOCK_LLM", "1")
    assert module.provider_ready()
    monkeypatch.setenv("MOCK_LLM", "true")
    assert not module.provider_ready()


def test_provider_check_failure_is_sanitized(api, monkeypatch, caplog):
    client, _ = api
    module = importlib.import_module("gateway.app")
    def fail():
        raise RuntimeError("provider-secret")
    monkeypatch.setattr(module, "provider_ready", fail)
    with caplog.at_level("ERROR", logger="gateway.app"):
        assert client.get("/ready").status_code == 503
        assert client.post("/chat", json={"message": "secret-text"}).status_code == 503
    assert "provider-secret" not in caplog.text
    assert "secret-text" not in caplog.text


def test_rate_limit_per_client(api):
    client, _ = api
    responses = [client.post('/screen/message', json={'message': 'hi'}).status_code for _ in range(61)]
    assert responses[:60] == [200] * 60
    assert responses[60] == 429


def test_rate_limit_client_isolation_expiry_and_capacity(api, monkeypatch):
    module = importlib.import_module("gateway.app")
    clock = [1000.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    for _ in range(60):
        assert module.rate_allowed("client-a")
    assert not module.rate_allowed("client-a")
    assert module.rate_allowed("client-b")
    for i in range(1022):
        assert module.rate_allowed(f"other-{i}")
    assert not module.rate_allowed("overflow")
    clock[0] += 60
    assert module.rate_allowed("overflow")
    assert module.rate_allowed("client-a")


def test_validation_does_not_echo_input(api):
    client, _ = api
    secret = "sensitive-" + "x" * 10000
    response = client.post('/chat', json={'message': secret})
    assert response.status_code == 422
    assert secret not in response.text
    assert client.post('/screen/passages', json={'passages': [], 'source': 'x' * 257}).status_code == 422
    assert client.post('/screen/message', json={'message': 'hi', 'layers': ['x' * 33]}).status_code == 422


def test_limits_reject_oversized_requests(api):
    client, gateway = api
    assert client.post('/chat', content=b'x' * 65537).status_code == 413
    assert client.post('/chat', json={'message': 'x' * 10001}).status_code == 422
    assert client.post('/screen/passages', json={'passages': ['x'] * 101}).status_code == 422
    assert gateway.detector.seen == []


def test_normal_chat_rejects_empty_override(api):
    client, gateway = api
    response = client.post("/chat", json={"message": "hello", "layers": []})
    assert response.status_code == 403
    assert gateway.detector.seen == []


@pytest.mark.parametrize("layers", [[], ["pii"], None])
def test_screen_message_rejects_overrides_in_normal_mode(api, layers):
    client, _ = api
    assert client.post("/screen/message", json={"message": "hello", "layers": layers}).status_code == 403


@pytest.mark.parametrize("endpoint", ["/chat", "/screen/message"])
def test_normal_defaults_run_required_checks(api, endpoint):
    client, gateway = api
    response = client.post(endpoint, json={"message": "test jane.doe@example.com"})
    assert response.status_code == 200
    result = response.json()
    assert result["redactions"]["EMAIL"] == 1
    assert gateway.detector.seen[0] == "test jane.doe@example.com"
    if endpoint == "/chat":
        assert "synthetic passage" in gateway.detector.seen


@pytest.mark.parametrize("endpoint", ["/chat", "/screen/message"])
def test_experiment_accepts_known_empty_override(api, monkeypatch, endpoint):
    client, gateway = api
    monkeypatch.setenv("GATEWAY_EXPERIMENT_MODE", "1")
    response = client.post(endpoint, json={"message": "hello", "layers": []})
    assert response.status_code == 200
    assert gateway.detector.seen == []


@pytest.mark.parametrize("endpoint", ["/chat", "/screen/message"])
def test_experiment_rejects_unknown_layers(api, monkeypatch, endpoint):
    client, gateway = api
    monkeypatch.setenv("GATEWAY_EXPERIMENT_MODE", "1")
    response = client.post(endpoint, json={"message": "hello", "layers": ["input_guarD"]})
    assert response.status_code == 422
    assert gateway.detector.seen == []


@pytest.mark.parametrize("endpoint", ["/chat", "/screen/message", "/screen/passages"])
def test_failure_logging_excludes_sensitive_data(api, monkeypatch, caplog, endpoint):
    client, gateway = api
    def fail(*args, **kwargs):
        raise RuntimeError("private-exception-secret")
    method = {"/chat": "handle", "/screen/message": "screen_message", "/screen/passages": "screen_passages"}[endpoint]
    monkeypatch.setattr(gateway, method, fail)
    payload = {"passages": ["private-request-secret"], "source": "private-source"} if endpoint.endswith("passages") else {"message": "private-request-secret"}
    with caplog.at_level("ERROR", logger="gateway.app"):
        response = client.post(endpoint, json=payload)
    assert response.status_code == 503
    assert endpoint in caplog.text
    assert "private-" not in caplog.text
    assert "fake-test-key" not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


@pytest.mark.parametrize("endpoint", ["/chat", "/screen/message", "/screen/passages"])
def test_detector_errors_are_sanitized_and_stop_processing(api, monkeypatch, endpoint):
    client, gateway = api
    def fail(*args):
        raise RuntimeError("secret detector detail")
    monkeypatch.setattr(gateway.detector, "score", fail)
    generated = []
    monkeypatch.setattr(pipeline.rag, "generate", lambda *args: generated.append(True))
    payload = {"passages": ["synthetic"]} if endpoint.endswith("passages") else {"message": "hello"}
    response = client.post(endpoint, json=payload)
    assert response.status_code == 503
    assert "secret detector detail" not in response.text
    assert not generated


def test_context_detector_error_prevents_generation(api, monkeypatch):
    client, gateway = api
    def score(text):
        if text == "synthetic passage":
            raise RuntimeError("sensitive passage detail")
        return 0.0
    monkeypatch.setattr(gateway.detector, "score", score)
    generated = []
    monkeypatch.setattr(pipeline.rag, "generate", lambda *args: generated.append(True))
    response = client.post("/chat", json={"message": "hello"})
    assert response.status_code == 503
    assert "sensitive passage detail" not in response.text
    assert not generated
