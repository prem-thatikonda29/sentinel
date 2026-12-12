"""Offset-based document segmentation; every non-whitespace character is retained."""
import re

_SEP = re.compile(r"(?<=[.!?])\s+|\n\s*\n")
MIN_CHARS = 0  # Short fragments can contain instructions too.
MAX_CHARS = 400


def split_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    pos = 0
    for match in list(_SEP.finditer(text)) + [None]:
        end = match.start() if match else len(text)
        while end - pos > MAX_CHARS:
            cut = text.rfind(" ", pos, pos + MAX_CHARS)
            cut = cut if cut > pos else pos + MAX_CHARS
            if text[pos:cut].strip():
                spans.append((pos, cut))
            pos = cut  # Never discard the character at a hard cut.
        if text[pos:end].strip():
            spans.append((pos, end))
        pos = match.end() if match else len(text)
    return spans
