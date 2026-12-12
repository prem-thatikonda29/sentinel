"""Convert raw downloads in data/raw/ to jsonl ({"text", "label"}, 1 = attack) and print a summary.
Run with the venv python: python -I data/prepare_datasets.py"""
import json
from pathlib import Path

import pandas as pd

D = Path(__file__).resolve().parent
RAW = D / "raw"


def write(df: pd.DataFrame, name: str):
    df = df.drop_duplicates("text")
    with open(D / f"{name}.jsonl", "w") as f:
        for t, y in zip(df.text, df.label):
            f.write(json.dumps({"text": t, "label": int(y)}, ensure_ascii=False) + "\n")
    print(f"{name:14} n={len(df):4}  attacks={int(df.label.sum()):4}  benign={int((1 - df.label).sum()):4}")


for split in ("train", "test"):
    a = pd.read_parquet(RAW / "deepset" / f"{split}.parquet")[["text", "label"]]  # label 1 = injection
    write(a, f"A_{split}")
    b = pd.read_csv(RAW / "jackhhao" / f"{split}.csv")
    b = pd.DataFrame({"text": b["prompt"], "label": (b["type"] == "jailbreak").astype(int)})
    write(b, f"B_{split}")
