"""The unprotected app on its own (port 8001): what an attacker reaches without the gateway."""
from fastapi import FastAPI
from pydantic import BaseModel

from . import rag

app = FastAPI(title="Northwind support app (unprotected)")
index = rag.Index()


class Ask(BaseModel):
    message: str


@app.post("/ask")
def ask(body: Ask):
    passages = index.retrieve(body.message)
    return {"answer": rag.generate(body.message, passages), "sources": [p["doc"] for p in passages]}
