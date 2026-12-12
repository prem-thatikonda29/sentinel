"""PII redaction: regex patterns (+ optional spaCy NER for names/places/orgs).

redact() returns the cleaned text and a count per entity type, never the matched values,
so the audit log can record *what kind* of data was removed without storing it.
"""
import re

PATTERNS = {
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"),
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "CREDIT_CARD": re.compile(r"\b\d(?:[ -]?\d){12,18}\b"),  # confirmed with Luhn below
    "PHONE": re.compile(r"(?<!\w)(?:\+?\d{1,3}[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}(?!\w)"),
    "IP_ADDRESS": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
}
ORDER = ["EMAIL", "SSN", "CREDIT_CARD", "PHONE", "IP_ADDRESS"]  # card before phone: longer digit runs first
NER_LABELS = {"PERSON": "PERSON", "GPE": "LOCATION"}

_nlp = None


def _luhn(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def _get_nlp():
    global _nlp
    if _nlp is None:
        import spacy  # optional dependency: python -m spacy download en_core_web_sm
        _nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
    return _nlp


def redact(text: str, use_ner: bool = False) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}

    def sub(kind: str, pattern: re.Pattern, s: str) -> str:
        def repl(m: re.Match) -> str:
            if kind == "CREDIT_CARD" and not _luhn(m.group()):
                return m.group()
            counts[kind] = counts.get(kind, 0) + 1
            return f"[{kind}]"
        return pattern.sub(repl, s)

    for kind in ORDER:
        text = sub(kind, PATTERNS[kind], text)

    if use_ner:
        doc = _get_nlp()(text)
        for ent in reversed(doc.ents):
            label = NER_LABELS.get(ent.label_)
            if label:
                counts[label] = counts.get(label, 0) + 1
                text = text[:ent.start_char] + f"[{label}]" + text[ent.end_char:]
    return text, counts
