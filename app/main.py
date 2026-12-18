"""FastAPI service and single-page frontend."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .core import MAX_FILE_BYTES, Ollama, Retriever, Store

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


class Query(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    mode: Literal["hybrid", "vector", "keyword"] = "hybrid"
    top_k: int = Field(default=4, ge=1, le=8)
    document_ids: list[str] | None = Field(default=None, max_length=100)


def create_app(db_path: str | Path | None = None, retriever: Retriever | None = None) -> FastAPI:
    db_path = db_path or os.getenv("DOCUMIND_DB", str(ROOT / "data" / "documind.sqlite"))
    store = Store(db_path)
    if retriever is None:
        provider = Ollama(os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
                          os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
                          os.getenv("OLLAMA_CHAT_MODEL", "llama3.2"))
        retriever = Retriever(provider, os.getenv("DOCUMIND_EMBEDDINGS", "tfidf"),
                              os.getenv("DOCUMIND_ANSWERS", "extractive"))
    api = FastAPI(title="DocuMind", version="1.0.0", description="Local-first knowledge assistant with citations")
    api.state.store = store
    api.state.retriever = retriever
    api.mount("/static", StaticFiles(directory=ROOT / "app" / "static"), name="static")

    @api.get("/", include_in_schema=False)
    def home():
        return FileResponse(ROOT / "app" / "static" / "index.html")

    @api.get("/api/status")
    def status():
        docs = store.documents()
        return {"documents": len(docs), "chunks": sum(d["chunks"] for d in docs),
                "embeddings": retriever.embedding_mode, "answers": retriever.answer_mode}

    @api.get("/api/documents")
    def documents():
        return store.documents()

    @api.post("/api/documents", status_code=201)
    async def upload(file: UploadFile = File(...)):
        try:
            from starlette.concurrency import run_in_threadpool
            raw = await file.read(MAX_FILE_BYTES + 1)
            return await run_in_threadpool(store.add, file.filename or "document.txt", raw)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        finally:
            await file.close()

    @api.delete("/api/documents/{doc_id}")
    def delete(doc_id: str):
        if not store.delete(doc_id):
            raise HTTPException(404, "Document not found.")
        return {"deleted": True}

    @api.post("/api/demo")
    def demo():
        return [store.add(p.name, p.read_bytes()) for p in sorted((ROOT / "sample_documents").glob("*.md"))]

    @api.post("/api/query")
    def query(request: Query):
        if not request.question.strip():
            raise HTTPException(400, "Enter a question.")
        try:
            return retriever.answer(request.question.strip(), store.chunks(request.document_ids),
                                    request.mode, request.top_k)
        except (httpx.HTTPError, KeyError, RuntimeError, ValueError, AttributeError) as exc:
            raise HTTPException(503, "Retrieval or the configured model failed. Check Ollama and server settings.") from exc

    return api


app = create_app()
