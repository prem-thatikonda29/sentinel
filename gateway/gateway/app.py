"""FastAPI gateway (port 8000). Run from the project root: uvicorn gateway.app:app --port 8000"""
import os
import logging
import secrets
import threading
import time

from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .pipeline import ALL_LAYERS, Gateway, load_detector

app = FastAPI(title="Secure AI Gateway")
logger = logging.getLogger(__name__)
gw = Gateway(load_detector())
_rate_clients = {}
_rate_lock = threading.Lock()


def rate_allowed(client):
    now = time.monotonic()
    with _rate_lock:
        for key, (started, _) in list(_rate_clients.items()):
            if now - started >= 60:
                del _rate_clients[key]
        if client not in _rate_clients:
            if len(_rate_clients) >= 1024:
                return False
            _rate_clients[client] = (now, 0)
        started, count = _rate_clients[client]
        if count >= 60:
            return False
        _rate_clients[client] = (started, count + 1)
        return True


@app.middleware("http")
async def authenticate(request: Request, call_next):
    if request.url.path in {"/chat", "/screen/message", "/screen/passages"}:
        if not rate_allowed(request.client.host if request.client else "unknown"):
            return JSONResponse({"detail": "Rate limit exceeded"}, status_code=429)
        configured = os.getenv("GATEWAY_API_KEY", "")
        if not configured:
            return JSONResponse({"detail": "Gateway unavailable"}, status_code=503)
        supplied = request.headers.get("X-API-Key", "")
        if not supplied or not secrets.compare_digest(supplied.encode(), configured.encode()):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > 65536:
                return JSONResponse({"detail": "Request too large"}, status_code=413)
            body.extend(chunk)
        request._body = bytes(body)
    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    return JSONResponse({"detail": "Invalid request"}, status_code=422)


Text = Annotated[str, Field(max_length=10000)]
Layers = Annotated[list[Annotated[str, Field(max_length=32)]], Field(max_length=3)]


class Chat(BaseModel):
    message: Text
    layers: Layers | None = None


def selected_layers(body: BaseModel, defaults: tuple[str, ...]) -> tuple[str, ...] | list[str]:
    if "layers" not in body.model_fields_set:
        return defaults
    if os.getenv("GATEWAY_EXPERIMENT_MODE") != "1":
        raise HTTPException(status_code=403, detail="Layer overrides are disabled")
    if body.layers is None:
        return defaults
    if not set(body.layers).issubset(defaults):
        raise HTTPException(status_code=422, detail="Unknown layer")
    return body.layers


def safe_call(endpoint, function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except Exception:
        # Never expose detector, provider, audit, or request details to clients.
        logger.error("Gateway processing failed endpoint=%s status=503", endpoint)
        raise HTTPException(status_code=503, detail="Gateway processing failed") from None


def provider_ready():
    if os.getenv("MOCK_LLM") == "1":
        return True
    from target_app import llm
    return llm.key_is_set()


@app.get("/health")
def health():
    return {"detector": gw.detector.name, "layers": list(ALL_LAYERS)}


@app.get("/ready")
def ready():
    if not os.getenv("GATEWAY_API_KEY") or not safe_call("/ready", provider_ready):
        raise HTTPException(status_code=503, detail="Gateway unavailable")
    return {"ready": True}


@app.post("/chat")
def chat(body: Chat):
    layers = selected_layers(body, ALL_LAYERS)
    if not safe_call("/chat", provider_ready):
        raise HTTPException(status_code=503, detail="Gateway unavailable")
    return safe_call("/chat", gw.handle, body.message, layers=layers)


class ScreenMessage(BaseModel):
    message: Text
    layers: Layers | None = None


class ScreenPassages(BaseModel):
    passages: Annotated[list[Text], Field(max_length=100)]
    source: Annotated[str, Field(max_length=256)] = ""


@app.post("/screen/message")
def screen_message(body: ScreenMessage):
    """For apps that run their own retrieval and model: check and clean one user message."""
    layers = selected_layers(body, ("input_guard", "pii"))
    return safe_call("/screen/message", gw.screen_message, body.message, layers=layers)


@app.post("/screen/passages")
def screen_passages(body: ScreenPassages):
    """For apps that ingest documents: score each passage; the caller drops the flagged ones."""
    return safe_call("/screen/passages", gw.screen_passages, body.passages, body.source)
