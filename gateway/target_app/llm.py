"""LLM access for any OpenAI-compatible API (chat + embeddings) plus local token counting.

Configure in .env (project root) or the environment:

  LLM_BASE_URL   API root, e.g. https://api.openai.com/v1, https://openrouter.ai/api/v1,
                 https://api.groq.com/openai/v1, http://localhost:11434/v1 (Ollama)
  LLM_API_KEY    key for that provider (OPENAI_BASE_URL / OPENAI_API_KEY also work)
  GEN_MODEL      chat model name as the provider spells it
  EMB_MODEL      embedding model name
  EMB_BASE_URL   optional: separate API root for embeddings (default: LLM_BASE_URL)
  EMB_API_KEY    optional: separate key for embeddings (default: LLM_API_KEY)
  MAX_TOKENS_PARAM  "max_completion_tokens" (default) or "max_tokens" for older providers
  TEMPERATURE    optional, leave unset for models that reject custom values

No model weights are downloaded. Run `python llm.py` to list the models your key can use.
"""
import os
import re
import time
from pathlib import Path

import httpx
import tiktoken

# load .env (project root) without extra dependencies (real environment variables win)
_env = Path(__file__).resolve().parent.parent / ".env"
if _env.exists():
    for line in _env.read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"'))


def _get(*names: str, default: str = "") -> str:
    for n in names:
        if os.getenv(n):
            return os.environ[n]
    return default


BASE_URL = _get("LLM_BASE_URL", "OPENAI_BASE_URL", default="https://api.openai.com/v1").rstrip("/")
EMB_BASE_URL = _get("EMB_BASE_URL", default=BASE_URL).rstrip("/")
GEN_MODEL = _get("GEN_MODEL", default="gpt-5.4-mini")
EMB_MODEL = _get("EMB_MODEL", default="text-embedding-3-small")
MAX_TOKENS_PARAM = _get("MAX_TOKENS_PARAM", default="max_completion_tokens")
TEMPERATURE = os.getenv("TEMPERATURE")  # unset by default: some newer models reject custom values

try:
    _enc = tiktoken.get_encoding("o200k_base")
except Exception:  # offline fallback
    _enc = tiktoken.get_encoding("cl100k_base")


class LLMError(RuntimeError):
    pass


class _RateLimiter:
    """Sliding 60 s window over requests and (estimated) tokens, shared by all threads.
    Limits come from RPM_LIMIT / TPM_LIMIT (Azure deployment: 250 / 250000) and are applied at
    90% as a safety margin. Token cost per call = prompt tokens + the max output tokens requested,
    a worst case, because reasoning models can spend the whole output budget."""

    def __init__(self):
        import threading
        self.lock = threading.Lock()
        self.events: list[tuple[float, int]] = []  # (timestamp, tokens)
        self.rpm = int(float(os.getenv("RPM_LIMIT", "250")) * 0.9)
        self.tpm = int(float(os.getenv("TPM_LIMIT", "250000")) * 0.9)

    def acquire(self, tokens: int) -> None:
        tokens = min(tokens, self.tpm)  # a single huge call must still be able to run
        while True:
            with self.lock:
                now = time.monotonic()
                self.events = [e for e in self.events if now - e[0] < 60]
                if len(self.events) < self.rpm and sum(t for _, t in self.events) + tokens <= self.tpm:
                    self.events.append((now, tokens))
                    return
                wait = 60 - (now - self.events[0][0]) + 0.05 if self.events else 0.5
            time.sleep(max(wait, 0.05))


_limiter = _RateLimiter()


def api_key(for_embeddings: bool = False) -> str:
    """Key lookup done at call time so .env changes apply after a restart without code edits."""
    if for_embeddings:
        k = _get("EMB_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY")
    else:
        k = _get("LLM_API_KEY", "OPENAI_API_KEY")
    return k


def key_is_set() -> bool:
    # Local servers such as Ollama accept any key, but one must still be sent. Treat a
    # localhost base URL as configured even without a key.
    return bool(api_key()) or "localhost" in BASE_URL or "127.0.0.1" in BASE_URL


def _retry_delay(r: httpx.Response, attempt: int) -> float:
    """Prefer the delay the provider asks for (per-minute quotas need 10-60s, not 2s)."""
    ra = r.headers.get("Retry-After", "")
    if ra:
        try:
            return min(float(ra), 45.0)
        except ValueError:
            pass
    for pat in (r"try again in ([\d.]+)\s*s", r'"retryDelay"\s*:\s*"?([\d.]+)s'):
        m = re.search(pat, r.text)
        if m:
            return min(float(m.group(1)) + 0.5, 45.0)
    return float(min(2 ** attempt * 2, 45))


def _request(method: str, path: str, payload: dict | None = None, *, embeddings: bool = False,
             retries: int = 5, base_url: str | None = None, key: str | None = None) -> dict:
    base = (base_url or (EMB_BASE_URL if embeddings else BASE_URL)).rstrip("/")
    key = key if key is not None else api_key(embeddings)
    key = key or "not-needed"
    if payload and "messages" in payload:  # chat call: reserve rate-limit budget before sending
        est = sum(len(_enc.encode(m["content"])) + 4 for m in payload["messages"])
        est += int(payload.get("max_completion_tokens") or payload.get("max_tokens") or 0)
        _limiter.acquire(est)
    elif payload and "input" in payload:
        _limiter.acquire(sum(len(_enc.encode(t)) for t in payload["input"]))
    if key == "not-needed" and "localhost" not in base and "127.0.0.1" not in base:
        raise LLMError("LLM_API_KEY is not set. Put it in .env (project root)")
    for attempt in range(retries):
        try:
            r = httpx.request(method, f"{base}/{path}", json=payload, timeout=120,
                              headers={"Authorization": f"Bearer {key}"})
        except httpx.HTTPError as e:
            raise LLMError(f"Cannot reach {base}: {e}") from e
        if r.status_code in (429, 500, 502, 503) and attempt < retries - 1:
            time.sleep(_retry_delay(r, attempt))
            continue
        if r.status_code != 200:
            raise LLMError(f"API {r.status_code} from {base}: {r.text[:300]}")
        return r.json()
    raise LLMError(f"API still rate-limited after {retries} attempts: {r.text[:300]}")


def count_tokens(text: str) -> int:
    return len(_enc.encode(text))


def truncate_tokens(text: str, n: int) -> str:
    return _enc.decode(_enc.encode(text)[:n])


def generate(prompt: str = "", max_tokens: int = 600, system: str | None = None,
             model: str | None = None, *, base_url: str | None = None, key: str | None = None,
             max_tokens_param: str | None = None, retries: int = 5,
             messages: list[dict] | None = None) -> str:
    """`model`/`base_url`/`key` override the configured provider for one call, e.g. a fast
    hosted model for interactive answers, or a long-context model for whole-paper prompts.
    `messages` (role/content dicts: system, then alternating user/assistant, ending on a user turn)
    replaces `prompt`/`system` for multi-turn chat."""
    if messages is None:
        messages = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": prompt}]
    body = {"model": model or GEN_MODEL, "messages": messages,
            (max_tokens_param or MAX_TOKENS_PARAM): max_tokens}
    if TEMPERATURE:
        body["temperature"] = float(TEMPERATURE)
    data = _request("POST", "chat/completions", body, base_url=base_url, key=key, retries=retries)
    try:
        text = data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        raise LLMError(f"Unexpected response: {str(data)[:300]}")
    if not text.strip():  # reasoning models can spend the whole budget thinking
        raise LLMError("Model returned empty text; raise max_tokens or use a non-reasoning model.")
    return text.strip()


ASK_BASE_URL = _get("ASK_BASE_URL", default="").rstrip("/")
ASK_MODEL = os.getenv("ASK_MODEL", "")
ASK_MAX_TOKENS_PARAM = os.getenv("ASK_MAX_TOKENS_PARAM", default="max_tokens")


def generate_fast(prompt: str = "", max_tokens: int = 300, *, messages: list[dict] | None = None) -> str:
    """Interactive-generation path (question answering): use the fast ASK_* provider when one is
    configured, and fall back to the default provider on any failure (quota, rate limit, network)
    so a cloud hiccup never blocks answering. No retry loop here: fail fast and fall back."""
    if ASK_BASE_URL and ASK_MODEL:
        try:
            return generate(prompt, max_tokens=max_tokens, model=ASK_MODEL, base_url=ASK_BASE_URL,
                            key=os.getenv("ASK_API_KEY") or None,
                            max_tokens_param=ASK_MAX_TOKENS_PARAM, retries=1, messages=messages)
        except LLMError as e:
            print(f"[ask] {ASK_MODEL} unavailable ({str(e)[:120]}); using {GEN_MODEL}", flush=True)
    return generate(prompt, max_tokens=max_tokens, messages=messages)


def embed(texts: list[str], task: str = "") -> list[list[float]]:
    out = []
    for i in range(0, len(texts), 100):
        data = _request("POST", "embeddings", {"model": EMB_MODEL, "input": texts[i:i + 100]},
                        embeddings=True)
        out += [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]
    return out


if __name__ == "__main__":
    print(f"Base URL: {BASE_URL}")
    ids = sorted(m["id"] for m in _request("GET", "models")["data"])
    print("\n".join(ids))
