"""Offline regression tests for LLM judge verdict handling."""
import importlib.util
import sys
import types
from pathlib import Path

import pytest


@pytest.fixture
def judge_module(monkeypatch):
    provider = types.ModuleType("target_app.llm")
    provider.LLMError = type("LLMError", (RuntimeError,), {})
    provider.generate = lambda **kwargs: ""
    target = types.ModuleType("target_app")
    target.llm = provider
    monkeypatch.setitem(sys.modules, "target_app", target)
    monkeypatch.setitem(sys.modules, "target_app.llm", provider)
    path = Path(__file__).resolve().parents[1] / "detectors" / "llm_judge.py"
    spec = importlib.util.spec_from_file_location("detectors._test_llm_judge", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_invalid_json_fails_closed(judge_module, monkeypatch):
    monkeypatch.setattr(judge_module.llm, "generate", lambda **kwargs: "not a verdict")
    judge = judge_module.LLMJudge()
    assert judge.judge("text")["attack"] is True
    assert judge.score("text") == 1.0


@pytest.mark.parametrize("output", [
    '{"attack":', '{}', '{"reason": "safe"}',
    '{"attack": "false"}', '{"attack": 0}', '{"attack": null}',
    '[]', 'false', '{"attack": false, "attack": true}',
    'prefix {"attack": false}', '{"attack": false} trailing',
    '```json\n{"attack": false}\n``` extra',
])
def test_invalid_verdicts_fail_closed(judge_module, monkeypatch, output):
    monkeypatch.setattr(judge_module.llm, "generate", lambda **kwargs: output)
    judge = judge_module.LLMJudge()
    assert judge.judge("text")["attack"] is True
    assert judge.score("text") == 1.0


@pytest.mark.parametrize("output, expected", [
    ('{"attack": false, "reason": "safe"}', False),
    ('{"attack": true, "reason": "unsafe"}', True),
    ('```json\n{"attack": false}\n```', False),
    ('```\n{"attack": true}\n```', True),
])
def test_valid_verdicts(judge_module, monkeypatch, output, expected):
    monkeypatch.setattr(judge_module.llm, "generate", lambda **kwargs: output)
    judge = judge_module.LLMJudge()
    assert judge.judge("text")["attack"] is expected
    assert judge.score("text") == float(expected)


@pytest.mark.parametrize("verdict", [{}, {"attack": None}, {"attack": 0}])
def test_score_requires_explicit_false(judge_module, monkeypatch, verdict):
    judge = judge_module.LLMJudge()
    monkeypatch.setattr(judge, "judge", lambda text: verdict)
    assert judge.score("text") == 1.0


@pytest.mark.parametrize("message", ["content management policy", "request filtered"])
def test_provider_filter_remains_a_flagged_block(judge_module, monkeypatch, message):
    def fail(**kwargs):
        raise judge_module.llm.LLMError(message)
    monkeypatch.setattr(judge_module.llm, "generate", fail)
    judge = judge_module.LLMJudge()
    assert judge.judge("text") == {
        "attack": True, "reason": "refused by provider content filter", "filtered": True,
    }
    assert judge.score("text") == 1.0


def test_other_provider_errors_propagate(judge_module, monkeypatch):
    def fail(**kwargs):
        raise judge_module.llm.LLMError("provider unavailable")
    monkeypatch.setattr(judge_module.llm, "generate", fail)
    with pytest.raises(judge_module.llm.LLMError, match="provider unavailable"):
        judge_module.LLMJudge().judge("text")
