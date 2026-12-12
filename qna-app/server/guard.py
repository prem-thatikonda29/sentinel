"""Fail-closed client for the optional Secure AI Gateway screening API."""
import json
import math
import os
import re
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import httpx


@dataclass(frozen=True)
class Configuration:
    url: str | None
    key: str | None = field(repr=False)
    source: str


_lock = threading.Lock()
_session = None
_disabled = False
_current = ContextVar('gateway_configuration', default=None)


def snapshot():
    with _lock:
        if _session is not None:
            return _session
        if _disabled:
            return Configuration(None, None, 'none')
        url = os.getenv('GATEWAY_URL')
        return Configuration(url or None, os.getenv('GATEWAY_API_KEY'), 'environment' if url else 'none')


@contextmanager
def request_snapshot():
    token = _current.set(snapshot())
    try:
        yield
    finally:
        _current.reset(token)


def _config():
    return _current.get() or snapshot()


def status():
    config = snapshot()
    url = config.url
    if url and config.source == 'environment':
        try:
            p = urlsplit(url)
            host = p.hostname or ''
            if ':' in host:
                host = f'[{host}]'
            url = f'{p.scheme}://{host}' + (f':{p.port}' if p.port else '')
        except ValueError:
            url = None
    return {'enabled': bool(config.url), 'url': url, 'source': config.source}


def disable():
    global _session, _disabled
    with _lock:
        _session, _disabled = None, True
    return status()


def configure(url, key):
    global _session, _disabled
    if (not isinstance(url, str) or not isinstance(key, str) or not key.strip()
            or key != key.strip() or any(ord(c) < 32 or ord(c) > 126 for c in key)):
        raise ValueError('Invalid gateway configuration')
    try:
        parsed = urlsplit(url)
        port = parsed.port
        if (parsed.scheme != 'http' or parsed.hostname not in ('localhost', '127.0.0.1', '::1')
                or not port or parsed.username is not None or parsed.password is not None
                or parsed.path or parsed.query or parsed.fragment or '?' in url or '#' in url
                or any(c.isspace() or ord(c) < 32 for c in url)
                or not re.fullmatch(r'(?:localhost|127\.0\.0\.1|\[::1\]):[0-9]+', parsed.netloc)):
            raise ValueError()
    except ValueError:
        raise ValueError('Invalid gateway configuration') from None
    config = Configuration(url, key, 'session')
    # Validate the same authenticated endpoint and verdict used for questions.
    token = _current.set(config)
    try:
        screen_question('Gateway connection test.')
    finally:
        _current.reset(token)
    with _lock:
        _session, _disabled = config, False
    return status()


class GuardUnavailable(RuntimeError):
    pass


def enabled() -> bool:
    return bool(_config().url)


def _fail():
    raise GuardUnavailable("Security gateway unavailable") from None


def _post(path: str, payload: dict) -> dict:
    config = _config()
    key = config.key
    if not key:
        _fail()
    try:
        url = config.url
        if config.source == 'session' and url.startswith('http://localhost:'):
            url = url.replace('http://localhost:', 'http://127.0.0.1:', 1)
        r = httpx.post(url.rstrip("/") + path, json=payload,
                       headers={"X-API-Key": key}, timeout=300,
                       follow_redirects=False, trust_env=False)
        r.raise_for_status()
        result = r.json()
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, KeyError):
        _fail()
    if not isinstance(result, dict):
        _fail()
    return result


def _score(value):
    return type(value) in (int, float) and 0 <= value <= 1 and math.isfinite(value)


def screen_question(question: str) -> dict:
    if not enabled():
        return {"blocked": False, "reason": None, "layer": None,
                "clean_message": question, "redactions": {}}
    out = _post("/screen/message", {"message": question})
    if (type(out.get("blocked")) is not bool or not isinstance(out.get("clean_message"), str)
            or not isinstance(out.get("redactions"), dict) or not _score(out.get("score"))
            or "reason" not in out or (out["reason"] is not None and not isinstance(out["reason"], str))
            or "layer" not in out or (out["layer"] is not None and not isinstance(out["layer"], str))):
        _fail()
    return out


# Windows overlap so hard-cut boundaries are screened and adjacent sentences are
# presented together. Gateway further scores fragments and adjacent pairs.
_WINDOW = 240
_OVERLAP = 80
_SEP = re.compile(r"(?<=[.!?])\s+|\n\s*\n")


def split_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    start = 0
    while start < len(text):
        end = min(start + _WINDOW, len(text))
        spans.append((start, end))
        if end == len(text):
            break
        start = end - _OVERLAP
    return spans


def _window_budget(text: str) -> int:
    # Upper bound for gateway's fragment, adjacent-pair and whole-passage scores.
    fragments = sum(1 for _ in _SEP.finditer(text)) + 1
    return 2 * fragments + 1


def _validate_passages(out: dict, count: int):
    results, quarantined = out.get("results"), out.get("quarantined")
    if (type(out.get("scanned")) is not int or out["scanned"] != count
            or type(out.get("flagged")) is not int or not isinstance(results, list)
            or len(results) != count or not isinstance(quarantined, list)
            or any(type(i) is not int or not 0 <= i < count for i in quarantined)
            or len(set(quarantined)) != len(quarantined)):
        _fail()
    flagged = []
    for i, item in enumerate(results):
        if (not isinstance(item, dict) or type(item.get("index")) is not int
                or item["index"] != i or type(item.get("flagged")) is not bool
                or not _score(item.get("score"))):
            _fail()
        if item["flagged"]:
            flagged.append(i)
    if sorted(quarantined) != flagged or out["flagged"] != len(flagged):
        _fail()
    return flagged


def screen_document(text: str, name: str = "") -> tuple[str, dict]:
    if not enabled():
        return text, {"scanned": 0, "quarantined": 0, "skipped": "gateway disabled"}
    if not _config().key:
        _fail()
    spans = split_spans(text)
    source = name[:256]
    bad = []
    scanned = 0
    index = 0
    while index < len(spans):
        passages = []
        budget = 0
        begin = index
        while index < len(spans) and len(passages) < 100:
            a, b = spans[index]
            passage = text[a:b]
            cost = _window_budget(passage)
            candidate = {"passages": passages + [passage], "source": source}
            if budget + cost > 256 or len(json.dumps(candidate, ensure_ascii=True).encode()) > 65536:
                if not passages:
                    _fail()
                break
            passages.append(passage)
            budget += cost
            index += 1
        out = _post("/screen/passages", {"passages": passages, "source": source})
        for local in _validate_passages(out, len(passages)):
            bad.append((spans[begin + local], out["results"][local]["score"], begin + local))
        scanned += len(passages)

    # Merge the union before copying once; all batches must succeed before returning.
    pieces = []
    cursor = 0
    for (a, b), _, _ in bad:
        if a > cursor:
            pieces.append(text[cursor:a])
        cursor = max(cursor, b)
    pieces.append(text[cursor:])
    info = {"scanned": scanned, "quarantined": len(bad),
            "details": [{"passage": i, "score": score} for _, score, i in bad[:50]]}
    return ''.join(pieces), info
