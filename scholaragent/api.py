from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import httpx
import pymupdf
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse

from .agent import Request, ResearchRun
from .kb import MAX_PDF_BYTES
from .runtime import Settings
from .tools import Arxiv, ResearchTools

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(api: FastAPI):
        api.state.kb = await asyncio.to_thread(settings.open_kb)
        async with httpx.AsyncClient(timeout=25, follow_redirects=False) as model_client:
            async with httpx.AsyncClient(
                timeout=20, follow_redirects=False,
                headers={"User-Agent": "ScholarAgent/0.1 (local academic research assistant)"},
            ) as arxiv_client:
                api.state.client = model_client
                api.state.arxiv = Arxiv(arxiv_client)
                yield

    api = FastAPI(title="ScholarAgent", lifespan=lifespan)

    @api.get("/health")
    async def health() -> dict:
        return {"mode": settings.mode, "model": settings.model_id if settings.mode == "real" else "mock-extractive",
                "device": settings.device}

    @api.get("/documents")
    async def documents() -> list[dict]:
        return await asyncio.to_thread(api.state.kb.documents)

    @api.post("/documents")
    async def upload(file: UploadFile) -> dict:
        data = await file.read(MAX_PDF_BYTES + 1)
        try:
            name = Path((file.filename or "Document").replace("\\", "/")).name
            return await asyncio.to_thread(api.state.kb.add_pdf, data, name)
        except (ValueError, pymupdf.FileDataError) as error:
            raise HTTPException(422, str(error)) from error

    @api.get("/documents/{doc_id}/pdf")
    async def open_pdf(doc_id: str) -> Response:
        if len(doc_id) != 64 or any(c not in "0123456789abcdef" for c in doc_id):
            raise HTTPException(404, "Document unavailable")
        pdf = await asyncio.to_thread(api.state.kb.pdf, doc_id)
        if pdf is None:
            raise HTTPException(404, "Document unavailable")
        return Response(pdf, media_type="application/pdf", headers={
            "Content-Disposition": 'attachment; filename="source.pdf"',
            "X-Content-Type-Options": "nosniff",
        })

    @api.post("/runs")
    async def run(request: Request) -> StreamingResponse:
        try:
            model = settings.language_model(api.state.client)
        except ValueError as error:
            raise HTTPException(503, str(error)) from error
        if request.online and settings.mode == "mock":
            raise HTTPException(422, "Offline Mock does not run network tools")
        run_id = uuid4().hex
        tools = ResearchTools(api.state.kb, api.state.arxiv if request.online else None)
        job = ResearchRun(request, model, tools)
        log_dir = settings.root / "runs"
        log_dir.mkdir(parents=True, exist_ok=True)

        async def stream():
            with (log_dir / f"{run_id}.jsonl").open("x", encoding="utf-8") as log:
                def write_event(event: dict) -> str:
                    line = json.dumps({"run_id": run_id, "mode": settings.mode, **event}, ensure_ascii=False)
                    log.write(line + "\n")
                    log.flush()
                    return line + "\n"

                yield write_event({"event": "started", "elapsed_ms": 0,
                                   "utc": datetime.now(timezone.utc).isoformat(),
                                   "request": request.model_dump()})
                try:
                    async for event in job.events():
                        yield write_event(event)
                except asyncio.CancelledError:
                    write_event({"event": "error", "kind": "client_disconnected"})
                    raise
                except Exception:
                    logger.exception("Run %s failed unexpectedly", run_id)
                    yield write_event({"event": "error", "kind": "internal_error"})

        return StreamingResponse(stream(), media_type="application/x-ndjson", headers={
            "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
        })

    return api


app = create_app()
