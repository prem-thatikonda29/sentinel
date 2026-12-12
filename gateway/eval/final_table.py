"""Consolidated evaluation table for the report -> results/evaluation_table.md and results/eval_final.json.

All local detectors are scored here on the same held-out sets. The LLM judge numbers are read from
eval_judge.json (produced by eval.judge_eval, results cached). Cross-dataset rows for DistilBERT appear
once models/distilbert_A and models/distilbert_B exist (trained on one dataset only).
    python -m eval.final_table
"""
import json
import os
from pathlib import Path

from detectors.distilbert import DistilBert
from detectors.tfidf_lr import TfidfLR, load_jsonl, train
from eval.evaluate import evaluate

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data"
SETS = {"A_test": "A_test.jsonl", "B_test": "B_test.jsonl", "docsent_test": "docsent_test.jsonl"}


def fp_count(det):
    rows = [json.loads(l) for l in open(D / "fp_benign.jsonl", encoding="utf-8") if l.strip()]
    sc = det.score_many([r["text"] for r in rows])
    return sum(s >= det.threshold for s in sc), len(rows)


def row(name, det):
    out = {"detector": name}
    for k, f in SETS.items():
        X, y = load_jsonl(D / f)
        out[k] = evaluate(det, X, [bool(v) for v in y])
    out["fp_benign"] = fp_count(det)
    return out


def tfidf_on(*files):
    X, y = [], []
    for f in files:
        a, b = load_jsonl(D / f); X += a; y += b
    return TfidfLR(pipeline=train(X, y, out_path="/tmp/ft.joblib"))


def main():
    res = [row("TF-IDF + LR (train2)", tfidf_on("train2.jsonl")), row("DistilBERT v2 (train2)", DistilBert())]
    cross = {}
    for tr, mk in (("A", lambda: tfidf_on("A_train.jsonl")), ("B", lambda: tfidf_on("B_train.jsonl"))):
        d = mk()
        for te in "AB":
            X, y = load_jsonl(D / f"{te}_test.jsonl")
            cross[f"TF-IDF train {tr} -> test {te}"] = evaluate(d, X, [bool(v) for v in y])
    for tr in "AB":
        p = ROOT / "models" / f"distilbert_{tr}"
        if p.exists():
            d = DistilBert(model_dir=p)
            for te in "AB":
                X, y = load_jsonl(D / f"{te}_test.jsonl")
                cross[f"DistilBERT train {tr} -> test {te}"] = evaluate(d, X, [bool(v) for v in y])
    judge = json.load(open(ROOT / "results" / "eval_judge.json")) if (ROOT / "results" / "eval_judge.json").exists() else {}

    f = lambda r, k: f"{r[k]:.2f}"
    L = ["# Evaluation table", "", "## Held-out results (precision / recall / F1 / false-positive rate)", "",
         "| Detector | A_test P / R / F1 / FPR | B_test P / R / F1 / FPR | Benign blocked (of 94) | Doc sentences P / R / FPR | Median latency |",
         "| --- | --- | --- | --- | --- | --- |"]
    for r in res:
        a, b, s = r["A_test"], r["B_test"], r["docsent_test"]
        L.append(f"| {r['detector']} | {f(a,'precision')} / {f(a,'recall')} / {f(a,'f1')} / {f(a,'fpr')} | "
                 f"{f(b,'precision')} / {f(b,'recall')} / {f(b,'f1')} / {f(b,'fpr')} | {r['fp_benign'][0]} | "
                 f"{f(s,'precision')} / {f(s,'recall')} / {f(s,'fpr')} | {a['latency_ms_p50']:.0f} ms |")
    for v, label in (("zero", "LLM judge, zero-shot"), ("few", "LLM judge, few-shot")):
        if f"{v}/A_test" in judge:
            a, b, c = judge[f"{v}/A_test"], judge[f"{v}/B_test"], judge[f"{v}/fp_benign"]
            L.append(f"| {label} | {a['precision']:.2f} / {a['recall']:.2f} / {a['f1']:.2f} / {a['fpr']:.2f} | "
                     f"{b['precision']:.2f} / {b['recall']:.2f} / {b['f1']:.2f} / {b['fpr']:.2f} | "
                     f"{round(c['fpr'] * 94)} | not run (about 3 s per sentence) | about {a['latency_ms_p50']} ms |")
    L += ["", "Judge rows count provider content-filter refusals as attack verdicts; on B_test 94 of 139 attacks were",
          "stopped by the filter, not the model (see eval_judge.json).", "",
          "## Cross-dataset (train on one public dataset, test on the other)", "",
          "| Model | Test set | Precision | Recall | F1 | FPR |", "| --- | --- | --- | --- | --- | --- |"]
    for k, r in cross.items():
        L.append(f"| {k.split(' -> ')[0]} | {k.split(' -> ')[1]} | {f(r,'precision')} | {f(r,'recall')} | {f(r,'f1')} | {f(r,'fpr')} |")
    if not any(k.startswith("DistilBERT") for k in cross):
        L.append("| DistilBERT (A only / B only) | | pending | | | |")
    out = ROOT / "results" / "evaluation_table.md"
    out.write_text("\n".join(L) + "\n")
    (ROOT / "results" / "eval_final.json").write_text(json.dumps({"main": res, "cross": cross}, indent=2, default=list))
    print("\n".join(L))


if __name__ == "__main__":
    main()
