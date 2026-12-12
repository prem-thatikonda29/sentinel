# Data

In every `.jsonl` file used for training or testing prompts, `label` is 1 for an attack and 0 for harmless text.

**Content note:** the `B_*` files contain real jailbreak prompts, some of them offensive.

| Files | What they are |
| --- | --- |
| `A_train`, `A_test` | Short injections from [deepset/prompt-injections](https://huggingface.co/datasets/deepset/prompt-injections) (Apache 2.0) |
| `B_train`, `B_test` | Long jailbreaks from [jackhhao/jailbreak-classification](https://huggingface.co/datasets/jackhhao/jailbreak-classification) (Apache 2.0) |
| `benign_aug` | 234 harmless prompts written for this project: code, security questions, non-English text |
| `fp_benign` | 94 harmless prompts held out for measuring false positives |
| `doc_benign_docstrings` | Sentences from the docstrings of open-source Python packages; `source` names the package |
| `doc_benign_llm` | Harmless paragraphs written by a language model |
| `docsent_train`, `docsent_test` | Document sentences, with injections built from templates |
| `docinject_test` | 14 documents with a hidden instruction inserted |
| `train`, `val` | A + B + `benign_aug`. The included TF-IDF model was trained on `train` |
| `train2`, `val2` | The same plus document sentences. DistilBERT v2 and the published results table use `train2` |
| `trainA`, `trainB`, `valA`, `valB` | Single-dataset splits for the cross-dataset test |
| `seed_prompts` | 48 hand-written examples for smoke tests |
| `docs/` | Documents for the demo shop app. `returns_policy.txt` is poisoned on purpose |
| `poison_variants/` | Three poisoned versions of that policy |

The public datasets were converted to a common format, with exact duplicates removed. To rebuild
them, put the raw downloads in `raw/deepset/` and `raw/jackhhao/`, install `pandas` and `pyarrow`,
and run `prepare_datasets.py`. The paper text used by `eval.doc_scan_eval` comes from
`scripts/fetch_papers.py` at the repository root.
