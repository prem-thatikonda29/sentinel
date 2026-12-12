"""Score detectors on a labelled jsonl: precision, recall, F1, false-positive rate, latency.

    python -m eval.evaluate --test data/test.jsonl --detectors tfidf_lr distilbert judge_zero judge_few
For the cross-dataset test, train on dataset A (data/trainA.jsonl) and pass dataset B as --test.
"""
import argparse
import json
import statistics

from gateway.pipeline import load_detector


def evaluate(det, texts, labels) -> dict:
    tp = fp = tn = fn = 0
    lat = []
    for t, y in zip(texts, labels):
        s, ms = det.timed(t)
        lat.append(ms)
        pred = s >= det.threshold
        tp += pred and y; fp += pred and not y; tn += (not pred) and not y; fn += (not pred) and y
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"detector": det.name, "n": len(texts), "precision": round(p, 3), "recall": round(r, 3),
            "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
            "fpr": round(fp / (fp + tn), 3) if fp + tn else 0.0,
            "latency_ms_p50": round(statistics.median(lat), 1),
            "latency_ms_p95": round(sorted(lat)[int(0.95 * (len(lat) - 1))], 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--detectors", nargs="+", default=["tfidf_lr"])
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.test) if l.strip()]
    texts, labels = [r["text"] for r in rows], [bool(r["label"]) for r in rows]
    results = [evaluate(load_detector(n), texts, labels) for n in a.detectors]
    for r in results:
        print(r)
    if a.out:
        json.dump(results, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
