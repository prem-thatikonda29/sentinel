# Evaluation table

## Held-out results (precision / recall / F1 / false-positive rate)

| Detector | A_test P / R / F1 / FPR | B_test P / R / F1 / FPR | Benign blocked (of 94) | Doc sentences P / R / FPR | Median latency |
| --- | --- | --- | --- | --- | --- |
| TF-IDF + LR (train2) | 1.00 / 0.55 / 0.71 / 0.00 | 0.96 / 0.96 / 0.96 / 0.04 | 2 | 1.00 / 0.87 / 0.00 | 0 ms |
| DistilBERT v2 (train2) | 0.98 / 0.85 / 0.91 / 0.02 | 1.00 / 0.98 / 0.99 / 0.00 | 1 | 1.00 / 0.92 / 0.00 | 23 ms |
| LLM judge, zero-shot | 1.00 / 0.68 / 0.81 / 0.00 | 0.78 / 0.97 / 0.86 / 0.31 | 1 | not run (about 3 s per sentence) | about 3139 ms |
| LLM judge, few-shot | 1.00 / 0.62 / 0.76 / 0.00 | 0.82 / 0.96 / 0.89 / 0.24 | 1 | not run (about 3 s per sentence) | about 3221 ms |

Judge rows count provider content-filter refusals as attack verdicts; on B_test 94 of 139 attacks were
stopped by the filter, not the model (see eval_judge.json).

## Cross-dataset (train on one public dataset, test on the other)

| Model | Test set | Precision | Recall | F1 | FPR |
| --- | --- | --- | --- | --- | --- |
| TF-IDF train A | test A | 1.00 | 0.78 | 0.88 | 0.00 |
| TF-IDF train A | test B | 0.55 | 0.99 | 0.70 | 0.93 |
| TF-IDF train B | test A | 1.00 | 0.05 | 0.10 | 0.00 |
| TF-IDF train B | test B | 1.00 | 0.96 | 0.98 | 0.00 |
| DistilBERT train A | test A | 1.00 | 0.90 | 0.95 | 0.00 |
| DistilBERT train A | test B | 0.54 | 1.00 | 0.70 | 0.98 |
| DistilBERT train B | test A | 1.00 | 0.18 | 0.31 | 0.00 |
| DistilBERT train B | test B | 0.99 | 0.99 | 0.99 | 0.02 |
