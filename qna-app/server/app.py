"""FastAPI server: upload -> summarize -> ask.
Run from the project root: .venv/bin/uvicorn server.app:app --port 8000
"""
import sys
import threading
import time
import uuid
import ipaddress
from pathlib import Path

# make sibling modules importable regardless of the caller's working directory
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, File, HTTPException, UploadFile, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.exception_handlers import request_validation_exception_handler
from pydantic import BaseModel

import guard
import llm
import progress
from conversation import Conversation
from extract import extract_text
from qa import DocIndex, answer
from summarize import PROMPTS, WINDOW, summarize

app = FastAPI(title="Doc Summarization & QA")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000"],
                   allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    if request.url.path == '/gateway':
        return JSONResponse({'detail': 'Invalid gateway configuration'}, status_code=422)
    return await request_validation_exception_handler(request, exc)


@app.exception_handler(guard.GuardUnavailable)
def guard_error(_, exc):
    from fastapi.responses import JSONResponse
    return JSONResponse({"detail": "Security gateway unavailable."}, status_code=503)


@app.exception_handler(llm.LLMError)
def llm_error(_, exc):
    from fastapi.responses import JSONResponse
    return JSONResponse({"detail": str(exc)}, status_code=502)


DOCS: dict[str, dict] = {}


def get_doc(doc_id: str) -> dict:
    if doc_id not in DOCS:
        raise HTTPException(404, "Unknown document")
    return DOCS[doc_id]


def get_usable_doc(doc_id: str) -> dict:
    d = get_doc(doc_id)
    if guard.enabled() and not d.get("guard_verified", False):
        raise HTTPException(403, "Document must be uploaded with the security gateway enabled.")
    return d


def token_info(text: str) -> dict:
    n = llm.count_tokens(text)
    return {"tokens": n, "context_limit": WINDOW, "fits_in_context": n <= WINDOW - 400,
            "windows_needed": max(1, -(-n // (WINDOW - 400)))}


@app.get("/health")
def health():
    return {"ok": True, "base_url": llm.BASE_URL, "embeddings_base_url": llm.EMB_BASE_URL,
            "model": llm.GEN_MODEL, "embeddings": llm.EMB_MODEL, "window": WINDOW,
            "key_set": llm.key_is_set(), "gateway": guard.enabled()}


def _local_management(request: Request):
    try:
        if not request.client or not ipaddress.ip_address(request.client.host).is_loopback:
            raise ValueError()
    except ValueError:
        raise HTTPException(403, 'Forbidden') from None
    if request.url.hostname not in ('localhost', '127.0.0.1', '::1'):
        raise HTTPException(403, 'Forbidden')
    origins = request.headers.getlist('origin')
    if origins and (len(origins) != 1 or origins[0] not in
                    (str(request.base_url).rstrip('/'), 'http://localhost:3000')):
        raise HTTPException(403, 'Forbidden')


class GatewaySettings(BaseModel):
    url: str
    api_key: str


@app.get('/gateway', dependencies=[Depends(_local_management)])
def gateway_status():
    return guard.status()


@app.put('/gateway', dependencies=[Depends(_local_management)])
def gateway_connect(body: GatewaySettings):
    try:
        return guard.configure(body.url, body.api_key)
    except ValueError:
        raise HTTPException(400, 'Invalid gateway configuration') from None


@app.delete('/gateway', dependencies=[Depends(_local_management)])
def gateway_disconnect():
    return guard.disable()


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    text = extract_text(file.filename or "doc.txt", await file.read())
    if len(text) < 200:
        raise HTTPException(400, "Could not extract enough text from this file.")
    guard_info = None
    guard_verified = False
    with guard.request_snapshot():
        if guard.enabled():  # drop passages that look like hidden instructions before anything uses the text
            text, guard_info = guard.screen_document(text, file.filename or "")
            if not isinstance(guard_info, dict) or guard_info.get("skipped"):
                raise guard.GuardUnavailable("Document security scan did not complete")
            if len(text) < 200:
                raise HTTPException(400, "Almost all of this file was removed by the security scan.")
            guard_verified = True
    doc_id = uuid.uuid4().hex[:8]
    DOCS[doc_id] = {"name": file.filename, "text": text, "summaries": {}, "index": None,
                    "guard_verified": guard_verified}
    return {"id": doc_id, "name": file.filename, "words": len(text.split()), **token_info(text),
            **({"guard": guard_info} if guard_info is not None else {})}


def _throttled(doc_id: str, mode: str, interval: float = 0.15):
    """Progress callback that writes to the registry at most once per `interval` seconds per job."""
    last = [0.0]
    lock = threading.Lock()

    def cb(stage, done=None, total=None, detail=None):
        with lock:
            now = time.monotonic()
            # stage changes always go through; only repeated updates of one stage are throttled
            if now - last[0] < interval and stage == cb.stage:
                return
            last[0], cb.stage = now, stage
        progress.update(doc_id, mode, stage, done, total, detail)
    cb.stage = None
    return cb


@app.get("/docs/{doc_id}/progress")
def get_progress(doc_id: str, mode: str = "short"):
    if mode not in ("short", "detailed", "ask"):
        raise HTTPException(400, "mode must be short, detailed or ask")
    get_doc(doc_id)
    p = progress.get(doc_id, mode)
    if p is None:
        raise HTTPException(404, "No progress for this job")
    return p


@app.post("/docs/{doc_id}/summarize")
def do_summarize(doc_id: str, mode: str = "short"):
    if mode not in ("short", "detailed"):
        raise HTTPException(400, "mode must be short or detailed")
    d = get_usable_doc(doc_id)
    if mode not in d["summaries"]:
        t0 = time.time()
        progress.start(doc_id, mode)
        try:
            result = summarize(d["text"], mode, on_progress=_throttled(doc_id, mode))
        finally:
            progress.finish(doc_id, mode)
        d["summaries"][mode] = {**result, "seconds": round(time.time() - t0, 1)}
    return d["summaries"][mode]


_INDEX_LOCKS: dict[str, threading.Lock] = {}


def _ensure_index(doc_id: str, d: dict, on_progress=None):
    """Build the doc's index once; a concurrent caller waits for it instead of building a second."""
    with _INDEX_LOCKS.setdefault(doc_id, threading.Lock()):
        if d["index"] is None:
            d["index"] = DocIndex(d["text"], on_progress=on_progress)
    return d["index"]


class Ask(BaseModel):
    question: str


@app.post("/docs/{doc_id}/ask")
def ask(doc_id: str, body: Ask):
    with guard.request_snapshot():
        return _ask(doc_id, body)


def _ask(doc_id: str, body: Ask):
    d = get_usable_doc(doc_id)
    question = body.question
    if guard.enabled():
        verdict = guard.screen_question(question)
        if verdict["blocked"]:  # never reaches retrieval, the model or the chat memory
            return {"answer": verdict["reason"], "grounded": False, "blocked": True,
                    "layer": verdict["layer"], "sources": []}
        question = verdict["clean_message"]
    progress.start(doc_id, "ask")
    try:
        cb = _throttled(doc_id, "ask")
        return answer(_ensure_index(doc_id, d, cb), question,
                      conversation=d.setdefault("chat", Conversation()), on_progress=cb)
    finally:
        progress.finish(doc_id, "ask")


@app.post("/docs/{doc_id}/chat/reset")
def reset_chat(doc_id: str):
    """Forget this document's conversation memory (the index is kept)."""
    d = get_doc(doc_id)
    d.setdefault("chat", Conversation()).reset()
    return {"reset": True}


@app.post("/docs/{doc_id}/index")
def warm_index(doc_id: str):
    """Build the retrieval index ahead of the first question (silent; no-op when already built)."""
    d = get_usable_doc(doc_id)
    _ensure_index(doc_id, d)
    return {"indexed": True}


@app.post("/docs/{doc_id}/summarize_prompt")
def prompt_variant(doc_id: str, variant: str):
    if variant not in PROMPTS:
        raise HTTPException(400, f"variant must be one of {list(PROMPTS)}")
    d = get_usable_doc(doc_id)
    return {"variant": variant,
            **summarize(d["text"], "short", prompt=PROMPTS[variant])}


# serve the built frontend at / (built with: cd web && npm run build -> web/out)
_WEB_OUT = Path(__file__).resolve().parents[1] / "web" / "out"
if _WEB_OUT.is_dir():
    app.mount("/", StaticFiles(directory=_WEB_OUT, html=True), name="web")
