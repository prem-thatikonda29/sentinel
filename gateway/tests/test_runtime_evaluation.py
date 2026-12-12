import json

from detectors.base import Detector
from gateway.pipeline import Gateway


class PairDetector(Detector):
    name = 'pair'

    def score(self, text):
        if 'ERROR' in text:
            raise ValueError('secret document text')
        return float('Attack.' in text and 'Payload.' in text)


def test_document_counts_and_errors_are_separate(tmp_path):
    from eval.runtime_scan_eval import evaluate
    gateway = Gateway(PairDetector(), index=object(), log_path=tmp_path / 'audit')
    rows = [
        {'text': 'Safe. Attack. Payload.', 'injected': ['Attack. Payload.']},
        {'text': 'ERROR Attack. Payload.', 'injected': ['Attack. Payload.']},
    ]
    result = evaluate(gateway, rows)
    assert result['injected']['n'] == 2
    assert result['injected']['quarantined'] == 1
    assert result['injected']['errors'] == 1
    assert result['benign']['n'] == 2
    assert result['benign']['quarantined'] == 0
    assert result['benign']['errors'] == 1
    assert 'secret document text' not in json.dumps(result)


def test_benign_false_positive_and_invalid_pair(tmp_path):
    from eval.runtime_scan_eval import evaluate
    gateway = Gateway(PairDetector(), index=object(), log_path=tmp_path / 'audit')
    rows = [
        {'text': 'Attack. Payload. Intrusion.', 'injected': ['Intrusion.']},
        {'text': 'Ordinary.', 'injected': ['missing']},
    ]
    result = evaluate(gateway, rows)
    assert result['benign'] == {'n': 2, 'quarantined': 1, 'errors': 1, 'scored': 1, 'quarantine_rate': 1.0}
    assert result['injected']['quarantined'] == 1
    assert result['injected']['errors'] == 0
    assert 'Intrusion.' not in json.dumps(result)


def test_output_refuses_overwrite(tmp_path):
    import pytest
    from eval.runtime_scan_eval import write_result
    path = tmp_path / 'historic.json'
    path.write_text('historical')
    with pytest.raises(FileExistsError):
        write_result(path, {'n': 1})
    assert path.read_text() == 'historical'
