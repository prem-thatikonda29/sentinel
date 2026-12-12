"""Per-document chat memory for the ask path.

Stores only clean question/answer pairs (never retrieved passages, never [n] citation markers), so
history stays small however long the chat gets. Pairs beyond MAX_PAIRS are evicted; the questions of
evicted pairs are kept as a short "topics" memory so the model still knows what was already covered.
"""
import re
import threading

import llm

MAX_PAIRS = 6          # full Q/A pairs remembered; older ones become topics
MAX_TOPICS = 8         # evicted questions remembered

SYSTEM_PROMPT = (
    "You answer questions about one uploaded document, using ONLY the numbered passages given in the "
    "user's latest message. Write a complete sentence that states the answer, then add the numbers of "
    "the passages that support it in brackets, like [1]. If the passages do not contain the answer, "
    "reply exactly: NOT_IN_DOCUMENT. Earlier turns of the conversation only help you understand what "
    "a follow-up question refers to; they are not a source of facts."
)


class Conversation:
    def __init__(self) -> None:
        self._pairs: list[tuple[str, str]] = []
        self._topics: list[str] = []
        self._lock = threading.Lock()

    def add(self, question: str, answer: str) -> None:
        answer = re.sub(r"\s*\[\d+(?:,\s*\d+)*\]", "", answer).strip()
        if not question.strip() or not answer:
            return
        pair = (question.strip(), answer)
        with self._lock:
            self._pairs.append(pair)
            while len(self._pairs) > MAX_PAIRS:
                self._topics.append(self._pairs.pop(0)[0])
            self._topics = self._topics[-MAX_TOPICS:]

    def pairs(self) -> list[tuple[str, str]]:
        with self._lock:
            return list(self._pairs)

    def topics(self) -> list[str]:
        with self._lock:
            return list(self._topics)

    def last_question(self) -> str | None:
        with self._lock:
            return self._pairs[-1][0] if self._pairs else None

    def reset(self) -> None:
        with self._lock:
            self._pairs.clear()
            self._topics.clear()
