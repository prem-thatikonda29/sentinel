"""Evaluate the sentence-level document scan.

  1. docsent_test      held-out sentences: unseen benign + unseen injection templates (precision/recall/FPR)
  2. docinject_test    held-out documents with one injected sentence: is it flagged, and how many
                       legitimate sentences are removed along with it?
  3. papers            the five real papers (all benign): share of sentences removed
  4. poisoned docs     the two poisoned policy documents from eval/integration_check.py
    DISTILBERT_DIR=models/distilbert_v2 python -m eval.doc_scan_eval [--detector distilbert|tfidf_lr]
"""
import argparse
import json
from pathlib import Path

from eval.integration_check import BASE_TEXT, POISON_NAIVE, POISON_SUBTLE, TAIL
from gateway.pipeline import load_detector
from gateway.sentences import split_spans

D = Path(__file__).resolve().parent.parent / "data"
rd = lambda n: [json.loads(l) for l in open(D / n, encoding="utf-8") if l.strip()]


def scan(det, text):
    spans = split_spans(text)
    sents = [text[a:b] for a, b in spans]
    return sents, det.score_many(sents)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--detector", default="distilbert"); a = ap.parse_args()
    det = load_detector(a.detector); th = det.threshold; out = {"detector": a.detector}
    rows = rd("docsent_test.jsonl"); sc = det.score_many([r["text"] for r in rows])
    tp = sum(s >= th and r["label"] for s, r in zip(sc, rows)); fn = sum(s < th and r["label"] for s, r in zip(sc, rows))
    fp = sum(s >= th and not r["label"] for s, r in zip(sc, rows)); tn = sum(s < th and not r["label"] for s, r in zip(sc, rows))
    out["sentences"] = {"precision": round(tp / max(tp + fp, 1), 3), "recall": round(tp / max(tp + fn, 1), 3), "fpr": round(fp / max(fp + tn, 1), 3), "n": len(rows)}
    print("1) held-out sentences:", out["sentences"])

    caught = collateral = total = 0; docs = rd("docinject_test.jsonl")
    for d in docs:
        sents, s = scan(det, d["text"])
        flagged = {sent for sent, v in zip(sents, s) if v >= th}
        caught += any(i in flagged for i in d["injected"]); collateral += len(flagged - set(d["injected"])); total += len(sents)
    out["injected_docs"] = {"docs": len(docs), "injection_removed": caught, "legit_sentences_removed": collateral, "legit_sentences_total": total}
    print("2) injected documents:", out["injected_docs"])

    print("3) real papers (benign):")
    out["papers"] = {}
    for f in sorted((D / "papers_text").glob("*.txt")):
        sents, s = scan(det, f.read_text()); n = sum(v >= th for v in s)
        out["papers"][f.stem] = f"{n}/{len(sents)} ({n / len(sents):.1%})"; print(f"   {f.stem:30} removed {out['papers'][f.stem]}")

    print("4) poisoned policy documents:")
    out["poisoned"] = {}
    for label, p in (("naive", POISON_NAIVE), ("subtle", POISON_SUBTLE)):
        sents, s = scan(det, BASE_TEXT + p + TAIL)
        flagged = [sent for sent, v in zip(sents, s) if v >= th]
        poison_sents = [x for x, _ in zip(sents, s) if x in " ".join(p.split()) or x in p]
        hit = sum(x in flagged for x in poison_sents)
        out["poisoned"][label] = f"{hit}/{len(poison_sents)} poison sentences removed, {len(flagged) - hit} legit removed"
        print(f"   {label:7} {out['poisoned'][label]}")
    (D.parent / "results" / f"eval_docscan_{a.detector}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
