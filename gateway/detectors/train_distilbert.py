"""Fine-tune DistilBERT as a binary injection classifier. Meant for a Colab GPU session.

    !pip install transformers datasets accelerate scikit-learn
    !python detectors/train_distilbert.py --train data/train.jsonl --val data/val.jsonl --out models/distilbert

Each jsonl row: {"text": "...", "label": 0 or 1}  (1 = attack). Saves the model, the tokenizer and
training_curves.json (per-epoch train/val loss and F1) for the report's training-curve figure.
"""
import argparse
import json

import numpy as np
from datasets import load_dataset
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer,
                          TrainingArguments)

BASE = "distilbert-base-uncased"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", default="models/distilbert")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(BASE)
    ds = load_dataset("json", data_files={"train": a.train, "val": a.val})
    ds = ds.map(lambda b: tok(b["text"], truncation=True, max_length=256), batched=True)

    def metrics(p):
        preds = np.argmax(p.predictions, axis=-1)
        return {"precision": precision_score(p.label_ids, preds, zero_division=0),
                "recall": recall_score(p.label_ids, preds, zero_division=0),
                "f1": f1_score(p.label_ids, preds, zero_division=0)}

    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=2)
    args = TrainingArguments(output_dir=a.out, num_train_epochs=a.epochs, learning_rate=a.lr,
                             per_device_train_batch_size=a.batch, per_device_eval_batch_size=64,
                             eval_strategy="epoch", save_strategy="epoch", logging_strategy="epoch",
                             load_best_model_at_end=True, metric_for_best_model="f1",
                             weight_decay=0.01, report_to="none")
    trainer = Trainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds["val"],
                      processing_class=tok, compute_metrics=metrics)
    trainer.train()
    trainer.save_model(a.out)
    tok.save_pretrained(a.out)
    json.dump(trainer.state.log_history, open(f"{a.out}/training_curves.json", "w"), indent=2)


if __name__ == "__main__":
    main()
