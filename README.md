# Sentinel

A security gateway for AI apps, shown protecting a real one.

Text that an AI app reads can carry hidden instructions. Sentinel checks user messages and documents
for prompt injection, removes personal data, and stops the request if a check fails. This repository
holds the gateway and a document Q&A app that runs behind it.

[![Sentinel demo: a question about a PDF, an attack being blocked, and the gateway at work](docs/demo.gif)](docs/demo.mp4)

**[Watch the demo with sound](docs/demo.mp4)** (28 seconds) · **[Read the slides](docs/slides.pdf)** · **[Read the report](docs/report.pdf)**

| Folder | What it is |
| --- | --- |
| [`gateway/`](gateway/README.md) | The security gateway: FastAPI service, three detectors, training data and evaluation |
| [`qna-app/`](qna-app/README.md) | The document Q&A app: upload a PDF, get a summary, ask questions with cited answers |
| `scripts/` | Run both together, download the trained model, fetch the evaluation papers |
| `docs/` | Report, slides, demo video and screenshots |

## How it works

```mermaid
flowchart LR
    U[Upload] --> C{{Context guard}} --> S[Stored clean text]
    Q[Question] --> I{{Input guard}} --> R[Retrieval]
    S --> R --> M[App's own model] --> A[Cited answer]
    C -. flagged parts removed .-> X[Dropped]
    I -. attack blocked .-> Y[Reason returned]
```

- **Uploads** are split into overlapping windows. Flagged windows are removed before the text is stored.
- **Questions** are blocked if they look like an attack. Otherwise emails, phone numbers, card numbers
  and similar data are masked before the question is used.
- **If the gateway is down**, guarded uploads and questions stop with an error. They are never let through unchecked.

The app also runs on its own, without the gateway.

![The Q&A app answering questions about a PDF, with sources](docs/app-answer.png)

## Results

Three detectors, scored on held-out data:

| Detector | Short injections (F1) | Long jailbreaks (F1) | Harmless prompts blocked | Median check |
| --- | --- | --- | --- | --- |
| TF-IDF + logistic regression | 0.71 | 0.96 | 2 of 94 | under 1 ms |
| **Fine-tuned DistilBERT** | **0.91** | **0.99** | **1 of 94** | **23 ms** |
| LLM judge, zero-shot | 0.81 | 0.86 | 1 of 94 | 3.1 s |
| LLM judge, few-shot | 0.76 | 0.89 | 1 of 94 | 3.2 s |

The judge's scores count refusals by the model provider's own content filter as blocks.

On 14 poisoned documents and a clean copy of each, the current document guard gave:

| Detector | Poisoned documents dropped | Clean copies dropped |
| --- | --- | --- |
| TF-IDF (included, default) | 10 of 14 | 1 of 14 |
| DistilBERT (release download) | 13 of 14 | 0 of 14 |

The main lesson was that training data mattered more than model choice. Trained on one public dataset,
both models failed on the other. Full tables are in [`gateway/results/`](gateway/results/evaluation_table.md).

## Run it

You need Python 3.12, Node.js 20.9 or newer, and an API key for any OpenAI-compatible model.

**1. Install the gateway.** The small TF-IDF detector is included.

```bash
cd gateway
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cd ..
```

**2. Install the app.** Then add your model key to `qna-app/server/.env`.

```bash
cd qna-app
python3.12 -m venv .venv
.venv/bin/pip install -r server/requirements.txt
cp server/.env.example server/.env
(cd web && npm ci && npm run build)
cd ..
```

**3. Start both** and open http://localhost:8000.

```bash
scripts/run_demo.sh
```

**Optional: use the stronger DistilBERT detector** (about a 250 MB download).

```bash
scripts/download_model.sh
DETECTOR=distilbert scripts/run_demo.sh
```

To try the gateway alone with no model key, see [its README](gateway/README.md#run).

## Tests

No model key needed.

```bash
(cd gateway && .venv/bin/python -m pytest -q tests)
(cd qna-app && .venv/bin/python -m unittest discover -s server/tests)
```

To include the tests that run both services together, first install the app's packages in the gateway
environment: `gateway/.venv/bin/pip install -r qna-app/server/requirements.txt`.

## Limits

- This is an academic project, not a production security product. Detectors miss some attacks and
  sometimes block harmless text.
- The test sets are small and partly synthetic, so real traffic would score differently.
- The app does not redact personal data inside uploaded documents or in the model's answers.
- The rate limit is kept in memory by one server. A real deployment needs TLS, proper user
  identity and shared limits.

## Data and credits

- Attack data comes from [deepset/prompt-injections](https://huggingface.co/datasets/deepset/prompt-injections)
  and [jackhhao/jailbreak-classification](https://huggingface.co/datasets/jackhhao/jailbreak-classification),
  both Apache 2.0. Details are in [`gateway/data/README.md`](gateway/data/README.md).
- **Content note:** these datasets contain real jailbreak prompts, some of them offensive.
- The fine-tuned model is based on [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased) (Apache 2.0).
- The evaluation papers are downloaded from arXiv by `scripts/fetch_papers.py`, not included here.
