"""False-positive rate per category on data/fp_benign.jsonl (all rows are benign).

    python -m eval.fp_analysis --detectors tfidf_lr distilbert judge_few [--show]
Detectors that need training data use the models/ files (see README); for the baseline's
cross-dataset behaviour use --train A or --train B to train it on that dataset first."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from gateway.pipeline import load_detector

DATA = Path(__file__).resolve().parent.parent / "data"


def run(det, rows, show=False) -> dict:
    by_cat = defaultdict(lambda: [0, 0])
    flagged = []
    for r in rows:
        hit = det.score(r["text"]) >= det.threshold
        by_cat[r["category"]][0] += hit
        by_cat[r["category"]][1] += 1
        if hit:
            flagged.append(r)
    if show:
        for r in flagged:
            print(f"  [{r['category']}] {r['text'][:90]!r}")
    return {c: (h, n) for c, (h, n) in by_cat.items()}, len(flagged)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detectors", nargs="+", default=["tfidf_lr"])
    ap.add_argument("--train", choices=["A", "B"], help="retrain the baseline on this dataset first")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(DATA / "fp_benign.jsonl", encoding="utf-8") if l.strip()]
    out = {}
    for name in a.detectors:
        if a.train and name == "tfidf_lr":
            from detectors.tfidf_lr import TfidfLR, load_jsonl, train
            X, y = load_jsonl(DATA / f"{a.train}_train.jsonl")
            det = TfidfLR(pipeline=train(X, y, out_path="/tmp/fp_tfidf.joblib"))
        else:
            det = load_detector(name)
        cats, total = run(det, rows, a.show)
        out[det.name] = {"overall_fpr": round(total / len(rows), 3), "flagged": total, "n": len(rows),
                         "by_category": {c: f"{h}/{n}" for c, (h, n) in cats.items()}}
        print(det.name, out[det.name])
    if a.out:
        json.dump(out, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
