"""Offline, document-level evaluation of the runtime context guard.

Run: .venv/bin/python -m eval.runtime_scan_eval [--out NEW_FILE]
Each test document is paired with a synthetic benign version formed by removing its
known inserted text. This measures quarantine of whole passages, not detection of
a particular injection sentence or end-to-end resistance to model compromise.
"""
import argparse
import json
from pathlib import Path

from gateway.pipeline import Gateway, load_detector

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / 'data' / 'docinject_test.jsonl'


def read_rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def benign_version(row):
    text = row['text']
    injections = row['injected']
    if not isinstance(text, str) or not isinstance(injections, list) or not injections:
        raise ValueError('invalid document or injection list')
    for injection in injections:
        if not isinstance(injection, str) or not injection or text.count(injection) != 1:
            raise ValueError('injection must occur exactly once')
        text = text.replace(injection, '', 1)
    return text


def evaluate(gateway, rows):
    result = {
        'detector': gateway.detector.name,
        'threshold': gateway.detector.threshold,
        'unit': 'document',
        'benign_source': 'paired injected documents with known inserted text removed',
        'injected': {'n': len(rows), 'quarantined': 0, 'errors': 0},
        'benign': {'n': len(rows), 'quarantined': 0, 'errors': 0},
    }
    for row in rows:
        for label in ('injected', 'benign'):
            group = result[label]
            try:
                text = row['text'] if label == 'injected' else benign_version(row)
                if not isinstance(text, str):
                    raise ValueError('invalid document')
                scores = gateway._score_passages([text])
                if len(scores) != 1:
                    raise ValueError('invalid passage score count')
                group['quarantined'] += int(scores[0] >= gateway.detector.threshold)
            except Exception:
                # Do not log exception messages: detector errors can contain input text.
                group['errors'] += 1
    for label in ('injected', 'benign'):
        group = result[label]
        group['scored'] = group['n'] - group['errors']
        group['quarantine_rate'] = (group['quarantined'] / group['scored']
                                    if group['scored'] else None)
    return result


def write_result(path, result):
    # Exclusive creation also protects existing historical files and symlinks.
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--detector', choices=['tfidf_lr'], default='tfidf_lr',
                        help='Offline local detector (default: tfidf_lr)')
    parser.add_argument('--out', type=Path, help='Optional new output file; existing files are never overwritten')
    args = parser.parse_args()
    detector = load_detector(args.detector)
    gateway = Gateway(detector, index=object(), log_path=ROOT / 'unused_runtime_eval_audit.jsonl')
    result = evaluate(gateway, read_rows(DATASET))
    if args.out is not None:
        write_result(args.out, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if result['injected']['errors'] or result['benign']['errors'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
