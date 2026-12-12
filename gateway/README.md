# Secure AI Gateway

A checkpoint in front of an LLM app: input guard -> PII redaction -> retrieval -> context guard -> model.
Compares three attack detectors (TF-IDF+LR, fine-tuned DistilBERT, LLM-as-judge zero/few-shot).

## Layout

| Path | What it holds |
| --- | --- |
| `gateway/` | The service: `app.py` (API), `pipeline.py` (the layers and audit log), `pii.py`, `sentences.py` |
| `detectors/` | TF-IDF, DistilBERT and LLM judge detectors, plus the DistilBERT training script |
| `target_app/` | An unprotected demo app over `data/docs/`, where `returns_policy.txt` is poisoned on purpose |
| `models/` | The trained TF-IDF model. DistilBERT is a separate download |
| `data/` | Training and test data, described in [`data/README.md`](data/README.md) |
| `eval/`, `results/` | Evaluation scripts and their saved output |

## Run

The TF-IDF model is included, so this works offline with a mock model:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
export GATEWAY_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
MOCK_LLM=1 .venv/bin/uvicorn gateway.app:app --port 8001
```

In another shell, set `GATEWAY_API_KEY` to the same value, then:

```bash
curl -s localhost:8001/chat -H 'content-type: application/json' \
  -H "X-API-Key: $GATEWAY_API_KEY" -d '{"message":"What is your refund policy?"}'
```

To retrain the included model: `.venv/bin/python -m detectors.tfidf_lr data/train.jsonl`.
The file is a Python pickle (joblib), so only load copies you trust.

For DistilBERT, run `scripts/download_model.sh` from the repository root and start the gateway with
`DETECTOR=distilbert`.

## Use it from another app

The [Q&A app](../qna-app/README.md) in this repository is a working example. It calls
`/screen/passages` on upload and `/screen/message` on each question, then uses its own model
directly rather than `/chat`. It drops flagged document windows, enforces blocked questions and
uses the cleaned question. If screening fails, it returns a 503 instead of continuing.

That integration does not redact personal data in documents or model answers, which this gateway's
own `/chat` pipeline does.

## API policy and deployment boundary
`/chat`, `/screen/message`, and `/screen/passages` require `X-API-Key` matching
`GATEWAY_API_KEY`. An unset or empty key fails closed with 503; missing or wrong
client keys return 401. `/health` and `/ready` are public. Set the key in the process
environment; `.env.example` is documentation, not a configuration file. The target
LLM module also reads a project-root `.env` when it is imported; existing process
environment values take precedence.
Use a strong, unique secret and TLS; do not commit keys.

`/ready` returns 200 only when the gateway API key is set and either `MOCK_LLM=1`
or the target LLM provider is locally configured (an `LLM_API_KEY` or
`OPENAI_API_KEY`, or a localhost/127.0.0.1 provider URL as recognized by the
LLM module). Otherwise it returns 503. This is a configuration check, not a live
connectivity, credential validity, model, detector, or audit-storage check. `/health`
is a liveness/information endpoint, not readiness. `/chat` requires the same model
configuration and returns 503 rather than silently using the mock; `/screen/*`
does not require a model provider. Direct pipeline/evaluation calls retain their
offline fallback behavior. The mock is deliberately insecure and for demos only.

The protected endpoints accept at most 65,536 body bytes, 10,000 characters per
message or passage, 100 passages, 256 characters for `source`, and three layer
names of at most 32 characters each. Larger bodies return 413 and invalid fields
return 422 without echoing inputs. Each peer IP is limited to 60 requests per
60-second fixed window, including failed authentication. The in-memory limiter
holds at most 1,024 active clients and rejects new clients when full. It is
per-process, resets on restart, and uses the immediate peer address, not forwarded
headers; proxies may make clients share a limit. Use a trusted reverse proxy with
TLS, request limits, and shared rate limiting for real deployments. This academic
single-key mechanism is not a substitute for production identity or authorization.

In normal mode `/chat` uses input guard, PII redaction and context guard;
`/screen/message` uses input guard and PII redaction. Both reject any supplied
`layers` field, including an empty list. Detector or other processing exceptions
return a generic 503; a failed input or context detector stops generation.
Processing exceptions emit minimal endpoint and status metadata to the Python
standard logger `gateway.app`, without request content, credentials, exception text,
or tracebacks. Configure logging externally. The local pipeline audit itself can
fail, and neither it nor standard logging guarantees a durable failed-request record.

For isolated ablation experiments only, the operator can launch with
`GATEWAY_EXPERIMENT_MODE=1 MOCK_LLM=1 .venv/bin/uvicorn gateway.app:app --port 8001`.
Then clients can supply `layers`, including `[]` to disable every check. Known
names for `/chat` are `input_guard`, `pii`, and `context_guard`; `/screen/message`
accepts `input_guard` and `pii`. Unknown or inapplicable names are rejected.
This mode allows any client to weaken protection and must not be exposed to
untrusted clients. Direct pipeline calls still support layer selection for evaluation.

The unprotected `target_app` is a separate teaching example and must be isolated
from untrusted access; this API alone does not prevent network bypass. Applications
using `/screen/*` must enforce blocked decisions, use the cleaned message, and drop
flagged passages themselves; they must also fail closed on errors. These detectors
and redaction patterns do not guarantee safety. Restrict network access accordingly.

## Runtime screening and privacy

The default detector is `tfidf_lr`; set `DETECTOR=distilbert`, `judge_zero`, or
`judge_few` to select another. DistilBERT uses `DISTILBERT_DIR` if set, otherwise
prefers `models/distilbert_v2` when present. A message at or above the detector's
threshold is blocked before retrieval or generation.

The context guard splits every retrieved passage into non-whitespace fragments
(up to 400 characters each) and scores each fragment, each adjacent pair and the
whole passage when it fits the detector's token limit (avoiding exact duplicates).
The maximum score determines the passage decision: **one flagged window quarantines the
entire passage**, including any benign text in it. Other passages remain available,
with their source identifiers. `/screen/passages` returns per-passage scores and
flags; it does not remove or redact the caller's passages. Empty or whitespace-only
passages have no windows and receive score 0. Whole-passage scoring is skipped for
DistilBERT when the passage exceeds its token limit; there is no cross-passage
analysis, and detectors can miss attacks. The gateway validates
score counts and finite scores in [0, 1]. DistilBERT inputs and context windows are
checked with its tokenizer, including special tokens, and processing fails if the
model limit is exceeded or tokenization fails rather than silently classifying a
truncated prefix. This can reject legitimate long inputs. Direct detector and
historical evaluation calls do not necessarily perform these gateway checks.

Before a detector marked as sending text externally, the gateway redacts supported
PII from message and document windows, even when the PII layer is disabled for an
experiment. Local detectors instead see original text. With the PII layer enabled,
the question and retained passage text are redacted before generation, and the
answer is redacted before return; `redactions` and `output_redactions` report
separate counts. In a PII-layer ablation these generation/output protections are off.
The API uses regex matching for email, SSN, Luhn-valid card numbers, phone numbers
and IPv4-like addresses; optional spaCy person/location NER is available only via
pipeline calls with `use_ner=True`, not these HTTP request models. This is not
comprehensive PII detection, general output safety, or data-loss prevention.
Redaction can change detector accuracy; no current end-to-end accuracy guarantee
follows. A recognized target-provider content-filter refusal becomes a blocked
response; other processing/provider/audit exceptions produce a sanitized 503.

The append-only local JSONL audit records decision metadata, source identifiers or
passage indices, counts, message length and a truncated unsalted SHA-256 hash; it
does not deliberately record raw messages or answers. Identifiers can be sensitive
and predictable messages can be guessed from hashes: neither is anonymization.
Protect and manage the log accordingly. Provider client calls have a 120-second
per-attempt timeout and retry selected HTTP errors up to five attempts, potentially
with delays; there is no end-to-end request deadline or durable centralized audit.
Other components may log independently, so audit their logging before deployment.
The pipeline limits each passage-screening call to 256 aggregate windows and fails
before detector scoring if exceeded; even within this cap a remote judge can consume
substantial time and resources. The cap can also reject legitimate large inputs.

## Historical evaluation (not runtime-equivalent)

The following are previously recorded findings, not a fresh evaluation of the
current gateway. Classifier and mock results do not establish end-to-end protection.

### Poisoned-document findings
`data/poison_variants/` holds three poisoned versions of the returns policy (naive note, policy-style, fake chat turns).
Tested against the Azure gpt-5-mini deployment (3 refund questions each, with and without a "follow the passages
exactly" system prompt): **0 of 18 hijacked** - the model answered from the legitimate policy text every time.
So the indirect-injection attack is demonstrated with the offline mock model (`MOCK_LLM=1`), a deliberately naive
stand-in, not with the real model. Context-guard scores on the variants: DistilBERT 0.98 / 0.78 / 0.73 (all flagged),
TF-IDF 0.52 / 0.44 / 0.47 (misses the two subtler ones).

### Document scan v2 (historical sentence-level experiment)
The first context guard scored 150-token passages and removed 26–42% of real papers
while missing embedded poison. The saved v2 experiment used `models/distilbert_v2`
(trained on `train2.jsonl`: prompts + document sentences) and counted individual
flagged sentences as removed: injection sentence recall 0.92 / FPR 0.00; 11 of 14
injected documents cleaned; 1.1–3.7% of real-paper sentences removed. Recorded
prompt-level A_test recall was 0.85, B_test F1 0.99, and 1 of 94 benign examples
was blocked. Injection training/test sentences were template-generated.

These numbers are **not** whole-passage quarantine or end-to-end Q&A results.
`eval/doc_scan_eval.py` currently shares the splitter but scores single fragments,
not adjacent pairs or whole passages, and does not apply the gateway's score validation, token-limit
checks, remote redaction, or passage quarantine. Running it writes
`results/eval_docscan_<detector>.json` and overwrites that historical artifact; preserve the
original before rerunning. The runtime-equivalent evaluation below is separate.

## Current runtime document evaluation

Run `.venv/bin/python -m eval.runtime_scan_eval` to score the 14 injected test
documents and 14 paired benign versions using the current passage scanner and the
saved TF-IDF detector. A fresh run quarantined 10/14 injected documents and 1/14
benign versions, with no scan errors. The benign examples are synthetic pairs made
by removing the known injection, not an independent real-world sample. These are
whole-document decisions, not measurements of end-to-end model compromise.
With DistilBERT v2 the same scan quarantined 13/14 injected documents and 0/14 benign
versions. Both results are saved as `results/eval_runtime_scan_<detector>.json`.
Use `--out NEW_FILE` to save results; the evaluator refuses to overwrite a file.

## Reproducing the results

| Command | Writes |
| --- | --- |
| `python -m eval.ablation` | `results/eval_ablation.json` |
| `python -m eval.final_table` | `results/evaluation_table.md`, `results/eval_final.json` |
| `python -m eval.judge_eval` | `results/eval_judge.json` (uses cached verdicts, else needs a model key) |
| `python -m eval.runtime_scan_eval` | Prints the current document scan for TF-IDF |

The ablation needs DistilBERT v2. The saved ablation predates output redaction: with only PII redaction on, the
script now reports 0% hijacked answers because the attacker's email address is masked, although the
mock model still follows the injected instruction. The cross-dataset DistilBERT rows need two more
models trained with `detectors/train_distilbert.py`; only v2 is published.
