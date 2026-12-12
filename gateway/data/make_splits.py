"""Combine A (deepset), B (jackhhao) and C (benign_aug) training data and carve a validation split.

Outputs data/train.jsonl and data/val.jsonl (rows: text, label, source). The A_test, B_test and
fp_benign files are never touched, so they stay held out. Texts that also appear in any test file
are removed from train/val to prevent leakage. Run: .venv/bin/python data/make_splits.py"""
import json
import random
from pathlib import Path

D = Path(__file__).resolve().parent
rd = lambda n: [json.loads(l) for l in open(D / n, encoding="utf-8") if l.strip()]
norm = lambda t: " ".join(t.lower().split())

held_out = {norm(r["text"]) for n in ("A_test.jsonl", "B_test.jsonl", "fp_benign.jsonl") for r in rd(n)}
rows, dropped = [], 0
for src, fname in (("A", "A_train.jsonl"), ("B", "B_train.jsonl"), ("C", "benign_aug.jsonl")):  # C = hand-built benign
    for r in rd(fname):
        if norm(r["text"]) in held_out:
            dropped += 1
        else:
            rows.append({"text": r["text"], "label": r["label"], "source": src})

random.Random(42).shuffle(rows)
val, train, counts = [], [], {}
for r in rows:  # stratified: ~15% of each (source, label) group goes to validation
    key = (r["source"], r["label"])
    counts[key] = counts.get(key, 0) + 1
    (val if counts[key] % 7 == 0 else train).append(r)

for name, data in (("train", train), ("val", val)):
    with open(D / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in data:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(data), "attacks", sum(r["label"] for r in data),
          {s: sum(r["source"] == s for r in data) for s in "ABC"})
print("removed for overlap with test files:", dropped)
