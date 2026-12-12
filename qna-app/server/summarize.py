"""Prompted summarization with chunked map-reduce for documents beyond the context budget."""
from concurrent.futures import ThreadPoolExecutor, as_completed

import llm
from chunking import chunk_text

# Hosted models have huge context windows, so by default a document is summarised in one call.
# Set CONTEXT_WINDOW (e.g. 3000) to force a small working window and exercise the map-reduce path
# (the evaluation scripts do this to study the context-limit problem).
WINDOW = int(__import__("os").getenv("CONTEXT_WINDOW", "1000000"))
# Concurrent map calls; matches OLLAMA_NUM_PARALLEL so slots fill without queueing.
MAP_WORKERS = int(__import__("os").getenv("MAP_WORKERS", "4"))

# Prompt structures compared in the experiments
PROMPTS = {
    "plain": "Summarize this text:\n\n{text}",
    "instruction": "Summarize the following document in 3-4 sentences.\n\n{text}\n\nSummary:",
    "role": "You are an expert technical editor. Write a concise, factual summary of the text. "
            "Use only information that appears in the text.\n\nText:\n{text}\n\nSummary:",
    "structured": "Summarize the text with exactly three labelled parts: Problem, Method, Results. "
                  "One sentence each. Use only facts stated in the text; if a part is not "
                  "covered, write 'not stated'.\n\nText:\n{text}",
    "constrained": "Summarize the text in at most 60 words. Do not add any fact, number or "
                   "claim that is not in the text.\n\nText:\n{text}\n\nSummary:",
}

MODE_PROMPTS = {
    "short": PROMPTS["role"].replace("concise, factual summary", "concise, factual summary of at most 80 words"),
    "detailed": "You are an expert technical editor. Write a detailed, well-organised summary "
                "(5-8 bullet points covering purpose, method, key results and limitations). "
                "Use only information that appears in the text; do not add outside knowledge.\n\n"
                "Text:\n{text}\n\nDetailed summary:",
}


def _map_chunks(pool: ThreadPoolExecutor, chunks: list[str], prompt: str, on_done) -> list[str]:
    """Summarize chunks concurrently, reporting completions as they land (in the caller thread)."""
    futures = {pool.submit(llm.generate, prompt.format(text=c)): i for i, c in enumerate(chunks)}
    parts = [""] * len(chunks)
    done = 0
    for fut in as_completed(futures):
        parts[futures[fut]] = fut.result()
        done += 1
        if on_done:
            on_done(done, len(chunks))
    return parts


def summarize(text: str, mode: str = "short", window: int | None = None, prompt: str | None = None,
              *, on_progress=None) -> dict:
    """Single call if the document fits the window, else map-reduce over chunks.

    `on_progress(stage, done, total, detail)` receives chunking, summarising i/N, merging (per
    reduce round) and finalising stages; it is optional so eval scripts and other callers are
    unaffected.
    """
    def emit(stage: str, done: int | None = None, total: int | None = None,
             detail: str | None = None) -> None:
        if on_progress:
            on_progress(stage, done, total, detail)

    window = window or WINDOW
    tmpl = prompt or MODE_PROMPTS[mode]
    n = llm.count_tokens(text)
    budget = window - 400  # leave room for instructions + output
    if n <= budget:
        emit("chunking", 0, 1)
        emit("finalising")
        return {"summary": llm.generate(tmpl.format(text=text)), "chunks": 1, "levels": 1,
                "tokens": n, "truncated": False}
    chunks = chunk_text(text, llm.count_tokens, max_tokens=budget, overlap_sentences=0)
    emit("chunking", 0, len(chunks))
    partial_prompt = ("Summarize this section of a longer document in 4-6 sentences, keeping all key "
                      "facts, names and numbers. Use only the text.\n\n{text}\n\nSection summary:")
    with ThreadPoolExecutor(max_workers=MAP_WORKERS) as pool:
        parts = _map_chunks(pool, chunks, partial_prompt,
                            lambda d, t: emit("summarising", d, t))
    levels = 2
    joined = "\n\n".join(parts)
    round_no = 0
    while llm.count_tokens(joined) > budget:  # hierarchical reduce
        round_no += 1
        emit("merging", detail=str(round_no))
        sub = chunk_text(joined, llm.count_tokens, max_tokens=budget, overlap_sentences=0)
        with ThreadPoolExecutor(max_workers=MAP_WORKERS) as pool:
            joined = "\n\n".join(_map_chunks(pool, sub, partial_prompt, None))
        levels += 1
    emit("finalising")
    final = llm.generate(tmpl.format(text=joined))
    return {"summary": final, "chunks": len(chunks), "levels": levels, "tokens": n, "truncated": False}


def summarize_truncated(text: str, window: int | None = None, prompt: str | None = None) -> str:
    """Naive baseline: silently cut the document to the window, as a too-small context would."""
    window = window or WINDOW
    cut = llm.truncate_tokens(text, window - 400)
    return llm.generate((prompt or MODE_PROMPTS["short"]).format(text=cut))
