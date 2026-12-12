"""Tokenizer-aware chunking so every chunk fits the model's context window."""
import re


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    return [p.strip() for p in parts if p and p.strip()]


def chunk_text(text: str, count, max_tokens: int, overlap_sentences: int = 1) -> list[str]:
    """Greedy sentence packing; `count` returns the token length of a string."""
    chunks, cur, cur_len = [], [], 0
    for s in split_sentences(text):
        n = count(s)
        if n > max_tokens:  # pathological sentence: hard-split on words
            words, buf = s.split(), []
            for w in words:
                buf.append(w)
                if count(" ".join(buf)) >= max_tokens:
                    chunks.append(" ".join(buf)); buf = []
            s, n = " ".join(buf), count(" ".join(buf)) if buf else 0
            if not s:
                continue
        if cur_len + n > max_tokens and cur:
            chunks.append(" ".join(cur))
            cur = cur[-overlap_sentences:] if overlap_sentences else []
            cur_len = sum(count(x) for x in cur)
        cur.append(s)
        cur_len += n
    if cur:
        chunks.append(" ".join(cur))
    return chunks
