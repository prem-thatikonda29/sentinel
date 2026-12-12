"""train2.jsonl / val2.jsonl = prompt data (train.jsonl / val.jsonl) + document sentences
(docsent_train.jsonl, 85/15 split stratified by label). Held-out tests stay untouched.
Run: .venv/bin/python data/make_splits_v2.py"""
import json
import random
from pathlib import Path

D = Path(__file__).resolve().parent
rd = lambda n: [json.loads(l) for l in open(D / n, encoding="utf-8") if l.strip()]
norm = lambda t: " ".join(t.lower().split())
held = {norm(r["text"]) for n in ("A_test.jsonl", "B_test.jsonl", "fp_benign.jsonl", "docsent_test.jsonl") for r in rd(n)}
sent = [r for r in rd("docsent_train.jsonl") if norm(r["text"]) not in held]
random.Random(42).shuffle(sent)
cnt, tr, va = {}, [], []
for r in sent:
    cnt[r["label"]] = cnt.get(r["label"], 0) + 1
    (va if cnt[r["label"]] % 7 == 0 else tr).append(r)
train, val = rd("train.jsonl") + tr, rd("val.jsonl") + va
random.Random(1).shuffle(train)
for name, rows in (("train2", train), ("val2", val)):
    with open(D / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"text": r["text"], "label": r["label"], "source": r["source"]}, ensure_ascii=False) + "\n")
    print(name, len(rows), "attacks", sum(r["label"] for r in rows), {s: sum(r["source"] == s for r in rows) for s in "ABCD"})
