"""Retrieval-augmented question answering over an uploaded document."""
import os
import re

import numpy as np

import llm
from chunking import chunk_text
from conversation import SYSTEM_PROMPT, Conversation

MIN_SIM = 0.20  # only skip the LLM for near-zero matches; the model itself refuses unanswerable questions
NOT_FOUND = "The document does not appear to contain this information."
# words that make a short question depend on the previous one ("and its limitations?")
_FOLLOW_UP = re.compile(r"\b(it|its|they|them|their|that|those|these|he|she|also|more|else|again|former|latter)\b", re.I)
LEAD_CHUNKS = 2  # always give the model the document opening, in addition to retrieved passages


class DocIndex:
    def __init__(self, text: str, chunk_tokens: int = 250, *, on_progress=None):
        self.chunks = chunk_text(text, llm.count_tokens, max_tokens=chunk_tokens)
        vectors: list[list[float]] = []
        if on_progress:
            on_progress("indexing", 0, len(self.chunks), None)
        for i in range(0, len(self.chunks), 100):
            vectors += llm.embed(self.chunks[i:i + 100])
            if on_progress:
                on_progress("indexing", min(i + 100, len(self.chunks)), len(self.chunks), None)
        e = np.array(vectors, dtype=float)
        self.emb = e / np.linalg.norm(e, axis=1, keepdims=True)

    def retrieve(self, q: str, k: int = 6):
        return self.retrieve_with_lead(q, k, 0)[0]

    def retrieve_with_lead(self, q: str, k: int = 6, lead: int = LEAD_CHUNKS):
        """Top-k hits plus the document's first `lead` chunks (title/abstract/intro), scored with
        the same query vector. Broad questions ("what is this paper about?") match no specific
        passage, so similarity search alone returns noise; the opening answers them."""
        qe = np.array(llm.embed([q], "RETRIEVAL_QUERY")[0], dtype=float)
        qe /= np.linalg.norm(qe)
        sims = self.emb @ qe
        hits = [(int(i), float(sims[i]), self.chunks[i]) for i in np.argsort(-sims)[:k]]
        seen = {h[0] for h in hits}
        extra = [(i, float(sims[i]), self.chunks[i]) for i in range(min(lead, len(self.chunks)))
                 if i not in seen]
        return hits, extra


def _retrieval_query(question: str, last_question: str | None) -> str:
    """A short follow-up ("and its limitations?") embeds poorly alone, so prepend the previous
    question. Self-contained questions are embedded unchanged."""
    if last_question and _FOLLOW_UP.search(question):
        return f"{last_question} {question}"
    return question


def _build_messages(question: str, hits: list, n_lead: int, conv: Conversation | None):
    """Assemble the chat: system prompt (+ memory of older topics), the remembered Q/A turns as real
    user/assistant messages, then one final user message holding the retrieved passages and the
    question. Nothing is trimmed: the model's context window is large. Returns (messages, hits_kept);
    passage numbers always match `hits_kept` so citations stay aligned."""
    hits = list(hits)
    pairs = conv.pairs() if conv else []
    topics = conv.topics() if conv else []

    def render() -> list[dict]:
        system = SYSTEM_PROMPT
        if topics:
            system += ("\nQuestions already asked earlier (no longer shown in full): "
                       + "; ".join(topics[-8:]))
        context = "\n\n".join(f"[{i + 1}] {h[2]}" for i, h in enumerate(hits))
        opening = [i + 1 for i, h in enumerate(hits) if h[0] < LEAD_CHUNKS]
        note = (f"Passage(s) {', '.join(map(str, opening))} are the opening of the document (title, "
                "abstract, introduction). For broad questions about the document as a whole (its topic, "
                "problem, contents or main results), answer by summarising the opening passages.\n\n"
                if opening else "")
        msgs = [{"role": "system", "content": system}]
        for q, a in pairs:
            msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        msgs.append({"role": "user", "content": f"Passages:\n{context}\n\n{note}Question: {question}"})
        return msgs

    return render(), hits


def answer(index: DocIndex, question: str, k: int = 6, *, conversation: Conversation | None = None,
           on_progress=None) -> dict:
    """With a `conversation`, earlier grounded turns are sent as chat history (bounded by the token
    budget) and this turn is recorded in it afterwards if it was answered from the document."""
    def emit(stage: str) -> None:
        if on_progress:
            on_progress(stage, None, None, None)

    last_q = conversation.last_question() if conversation else None
    emit("embedding")
    hits, extra = index.retrieve_with_lead(_retrieval_query(question, last_q), k)
    top = hits[0][1]
    if top < MIN_SIM:
        return {"answer": NOT_FOUND, "grounded": False, "top_similarity": top, "sources": []}
    hits = extra + hits  # opening first; numbering and `sources` stay aligned for citations
    messages, hits = _build_messages(question, hits, len(extra), conversation)
    emit("answering")
    out = llm.generate_fast(messages=messages)
    # Guard: an answer that is only citation markers carries no information. Retry once.
    if "NOT_IN_DOCUMENT" not in out and len(re.sub(r"\[\d+\]|\s", "", out)) < 3:
        retry = messages[:-1] + [{"role": "user", "content": messages[-1]["content"] +
                                  "\n(Remember: the answer must be a full sentence, not only a citation.)"}]
        out = llm.generate_fast(messages=retry)
    grounded = "NOT_IN_DOCUMENT" not in out and len(re.sub(r"\[\d+\]|\s", "", out)) >= 3
    if grounded and conversation is not None:
        conversation.add(question, out)
    return {"answer": out if grounded else NOT_FOUND, "grounded": grounded, "top_similarity": top,
            "sources": [{"chunk": i, "score": round(s, 3), "text": t} for i, s, t in hits]}
