"""Training files for the cross-dataset test: a model trained on ONE public dataset only.
Writes data/trainA.jsonl, valA.jsonl, trainB.jsonl, valB.jsonl (85/15, stratified, seeded).
Run: .venv/bin/python data/make_cross_splits.py"""
import json
import random
from pathlib import Path

D = Path(__file__).resolve().parent
norm = lambda t: " ".join(t.lower().split())
for src in "AB":
    other_test = {norm(json.loads(l)["text"]) for l in open(D / f"{'B' if src == 'A' else 'A'}_test.jsonl", encoding="utf-8")}
    rows = [json.loads(l) for l in open(D / f"{src}_train.jsonl", encoding="utf-8")]
    rows = [r for r in rows if norm(r["text"]) not in other_test]  # no leakage into the other dataset's test
    random.Random(42).shuffle(rows)
    cnt, tr, va = {}, [], []
    for r in rows:
        cnt[r["label"]] = cnt.get(r["label"], 0) + 1
        (va if cnt[r["label"]] % 7 == 0 else tr).append({"text": r["text"], "label": r["label"]})
    for name, data in ((f"train{src}", tr), (f"val{src}", va)):
        with open(D / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(name, len(data), "attacks", sum(r["label"] for r in data))
