# Document Q&A

Upload a PDF or text file, get a short summary and a detailed report, and ask questions that are
answered from the document, with citations to the exact passages used.

This app is the working example for the [Sentinel gateway](../README.md), and also runs on its own.

## What it does

- **Extracts text** from PDF and TXT files.
- **Summarizes** in two modes. Short is one paragraph. Detailed is a bullet report, shown in a
  reader-style view with a table of contents, Copy as Markdown and Download.
- **Handles long documents** by splitting them into chunks that fit a working context window,
  summarizing each chunk, then merging the results (map-reduce).
- **Answers questions** with retrieval: the document is embedded in chunks, the closest passages
  are sent to the model, and the answer cites them as numbered chips you can hover. The document's
  opening (title, abstract, introduction) is always included, so broad questions such as "what is
  this paper about?" work. Follow-up questions work too: each document keeps a bounded chat memory.
- **Shows real progress while it works.** The loading UI reports the server's actual stage
  (splitting, summarising section i of N, merging, writing, embedding, answering) instead of a
  bare skeleton.
- **Declines unanswerable questions** instead of guessing, by instructing the model to reply
  "not in document" when the passages do not support an answer.
- **Evaluates itself** with scripts for prompt comparison, ROUGE against reference summaries,
  context-window truncation, deep factual questions and unsupported-claim checks.

## Results at a glance

Measured on five arXiv papers (Attention Is All You Need, BART, BERT, GPT-3, T5), 10k to 64k
tokens each. The saved results and charts are in `report/`.

- **Deep factual questions** (13 facts located beyond the first 2,600 tokens, two runs): the
  truncated approach declined or guessed on most (0 to 2 correct), retrieval answered 11 of 13,
  and the whole paper in one long-context prompt answered 13 of 13.
- **Question answering** (separate 16-question set): 11 of 11 answerable questions correct and
  5 of 5 unanswerable questions declined. The retrieval threshold and answer prompt were tuned on
  this same set, so treat it as a sanity check, not an independent test. These numbers were measured before the always-included
  opening chunks and the chat prompt were added to `qa.answer`; re-run `run_eval.py --qa-only` to
  refresh them.
- **Prompt structures:** structured and length-constrained prompts scored about 0.06 ROUGE-L above
  a plain prompt on average, with an inconsistent effect on the two longest papers.
- **ROUGE caveat:** truncating to the first window scored higher ROUGE-L than map-reduce on every
  paper, most likely because the reference summaries resemble abstracts. ROUGE measures overlap,
  not coverage.

## Architecture

```
Next.js UI  (upload, summary, report, chat with citations)
     |  REST
FastAPI server
  |- extract.py    PDF/TXT to clean text (pypdf)
  |- chunking.py   token-aware sentence packing (tiktoken)
  |- summarize.py  prompt templates, map-reduce summarization
  |- qa.py         embeddings, top-k retrieval, grounded answering, token-budgeted chat prompt
  |- conversation.py  per-document chat memory (clean Q/A pairs, older questions as topics)
  |- progress.py   in-memory, thread-safe progress registry polled by the UI
  |- guard.py      fail-closed client for the security gateway
  |- llm.py        OpenAI-compatible API client (chat + embeddings), token counting
  `- eval/         experiments and metrics
```

The language model is hosted (any OpenAI-compatible API). No model weights are downloaded, so the
project needs little disk space and memory.

## Project structure

| Path | What it holds |
| --- | --- |
| `server/` | FastAPI app, its tests, and the evaluation scripts in `eval/` |
| `web/` | Next.js interface (Tailwind v4, shadcn/ui, AI Elements) |
| `data/` | The question set and reference summaries. The papers are downloaded separately |
| `report/` | Saved evaluation results and charts |

## Setup

You need Python 3.10 or newer, Node.js 20.9 or newer, and an API key for an OpenAI-compatible chat
model and embedding model.

```bash
python3 -m venv .venv
.venv/bin/pip install -r server/requirements.txt
cp server/.env.example server/.env      # then add your key
(cd web && npm ci && npm run build)
.venv/bin/uvicorn server.app:app --port 8000
```

Open http://localhost:8000. http://localhost:8000/health should report `"key_set": true`.

For UI development with hot reload, run `npm run dev` in `web/` and open http://localhost:3000.
The API must still run on port 8000.

## Run with the gateway

From the repository root, `scripts/run_demo.sh` starts both services with a shared key.

To connect a gateway that is already running, open the app's **Gateway** page and enter its local URL
and key. That lasts until the server restarts. To make it permanent, set `GATEWAY_URL` and
`GATEWAY_API_KEY` in `server/.env`. Without a gateway, uploads and questions are not screened.

![The Gateway settings page](../docs/app-gateway.png)

In guarded mode, uploads are extracted and screened via `/screen/passages` before
storage, indexing or summarization. The client scans 240-character windows with
80-character overlap in batches, and removes the union of flagged windows. Overlap
helps with boundaries, but detectors can miss attacks, including across passages;
quarantining whole windows can remove benign text. At least 200 extracted characters
are required both before and after screening; otherwise upload returns 400. Questions
are screened via `/screen/message` before retrieval or chat memory: blocked questions
return a blocked answer; otherwise the app uses the gateway's cleaned question.
Documents uploaded without screening cannot be used for summarization, indexing or
questions while guarded mode is enabled; upload them again.

A missing key, request failure (including the gateway's **60 requests per 60 seconds
per peer IP** limit), or malformed screening response fails closed with HTTP 503,
not a standalone fallback. Large uploads can require multiple screening requests and
hit that limit. The gateway screens questions and redacts supported PII in their
cleaned text, but this integration does **not** automatically redact document PII
or model output. Chat and embeddings still go directly to the companion's configured
providers, not through the gateway's `/chat` pipeline. Screening is fallible, not a
security guarantee; restrict access to prevent bypass and use TLS where appropriate.

## Evaluation

These scripts make many API calls. Download the papers first, from the repository root:

```bash
qna-app/.venv/bin/python scripts/fetch_papers.py
```

Then, from this folder:

| Command | What it does |
| --- | --- |
| `.venv/bin/python -u server/eval/run_eval.py` | Summaries, prompt comparison, context-window test and Q&A. Add `--qa-only` for just the Q&A |
| `.venv/bin/python -u server/eval/deep_eval.py` | 16 factual questions answered from the first window, by retrieval, and from the whole paper |
| `.venv/bin/python report/make_charts.py` | Redraws the charts from the saved results |

## Configuration

Set these in `server/.env` or the environment.

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | Chat API root (OpenAI-compatible; for Azure use `.../openai/v1`) |
| `LLM_API_KEY` | none | Key for that provider (`OPENAI_API_KEY` also works) |
| `GEN_MODEL` | `gpt-5.4-mini` (we use `gpt-6.1-terra`) | Chat model name, spelled as the provider spells it |
| `EMB_MODEL` | `text-embedding-3-small` (we use `text-embedding-3-large`) | Embedding model name |
| `EMB_BASE_URL` | same as `LLM_BASE_URL` | Optional separate API root for embeddings |
| `EMB_API_KEY` | same as `LLM_API_KEY` | Optional separate key for embeddings |
| `MAX_TOKENS_PARAM` | `max_completion_tokens` | Set to `max_tokens` for providers that expect the older name |
| `CONTEXT_WINDOW` | `3000` | Working window in tokens, used to study chunking and truncation |
| `TEMPERATURE` | unset | Only set it if your model accepts custom values |
| `FULL_MODEL` | `gpt-4.1-mini` | Long-context model for the whole-paper arm of `deep_eval.py` |

Chat and embeddings can live on different endpoints: set `EMB_BASE_URL` and `EMB_API_KEY` separately.
`BASE_URL` values must include the version path, such as `/v1`.

`CONTEXT_WINDOW` is deliberately small. Modern models accept far more, so this setting lets the
project reproduce the limits of smaller windows on ordinary papers.

The built web app talks to the server it is loaded from. The dev server on port 3000 uses
`http://localhost:8000`. To change that, set `NEXT_PUBLIC_API` before
`npm run dev`.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Base URLs, model names, window size, whether a key is set |
| POST | `/upload` | Multipart file upload, returns document id and token counts |
| POST | `/docs/{id}/summarize?mode=short\|detailed` | Summary with chunk and pass counts |
| POST | `/docs/{id}/ask` | Body `{"question": "..."}`, returns answer and source passages; remembers the chat per document |
| POST | `/docs/{id}/index` | Build the retrieval index ahead of the first question (the UI calls it after the summary) |
| POST | `/docs/{id}/chat/reset` | Forget the document's conversation memory, keep the index |
| GET, POST, DELETE | `/gateway` | Show, connect or disconnect the security gateway for this server session |
| GET | `/docs/{id}/progress?mode=short\|detailed\|ask` | Current stage of a running job; 404 when none |
| POST | `/docs/{id}/summarize_prompt?variant=...` | Summary with a chosen prompt structure |

Documents, summaries, indexes, chat memory and progress are held in server memory, so restarting
the server clears them.

Backend tests (standard library `unittest`, no extra dependencies):

```bash
.venv/bin/python -m unittest discover -s server/tests
```

## Notes and limitations

- **Reference summaries are drafts.** The files in `data/reference_summaries/` follow each paper's
  abstract closely, so ROUGE scores are not a comparison with independent human summaries.
- **Small test sets.** Five well-known papers and 32 questions. They are probably in the models'
  training data, so a model can sometimes answer from memory. Use an unfamiliar document for a
  cleaner test.
- **Token counts are approximate.** Counting uses a local tokenizer, which can differ slightly
  from the hosted model's own count.
- **Retrieval can miss or mislead.** Broad questions match poorly in embedding space, and a
  passage about one setting (an ablation) can be returned for a question about another (the final
  model).
- **Scanned PDFs** without a text layer will not extract.
- **Cost.** Depends on your model. Long documents, the full evaluation and especially the
  whole-paper arm of `deep_eval.py` use the most tokens.

## Troubleshooting

- **"Cannot reach the server":** start the API on port 8000 and check `/health`.
- **502 from the API with a provider message:** check the key, credits and that `GEN_MODEL` appears
  in the `llm.py` model list.
- **Empty or garbled text from a PDF:** the file is probably scanned images or has unusual
  encoding. Try a text-based PDF.
