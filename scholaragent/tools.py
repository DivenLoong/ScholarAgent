from __future__ import annotations

import asyncio
import re
from typing import TYPE_CHECKING
from dataclasses import asdict
from time import monotonic
from urllib.parse import urlsplit

import httpx
from defusedxml import ElementTree

from .kb import MAX_PDF_BYTES, Evidence, KnowledgeBase, extract_pdf

if TYPE_CHECKING:
    from .agent import Action

ARXIV_ID = re.compile(r"(?:\d{4}\.\d{4,5}|[a-zA-Z-]+(?:\.[A-Z]{2})?/\d{7})v[1-9]\d*")
ATOM = {"a": "http://www.w3.org/2005/Atom"}


class Arxiv:
    def __init__(self, client: httpx.AsyncClient) -> None:
        self.client = client
        self.lock = asyncio.Lock()
        self.last_call = float("-inf")
        self.search_cache: dict[str, list[dict]] = {}
        self.pdf_cache: dict[str, list[Evidence]] = {}

    async def search(self, query: str) -> list[dict]:
        async with self.lock:
            if query in self.search_cache:
                return self.search_cache[query]
            await asyncio.sleep(max(0.0, 3.0 - (monotonic() - self.last_call)))
            self.last_call = monotonic()
            keywords = list(dict.fromkeys(re.findall(r"[a-zA-Z0-9]+", query)))[:10]
            if not keywords:
                return []
            response = await self.client.get("https://export.arxiv.org/api/query", params={
                "search_query": " AND ".join(f"all:{term}" for term in keywords),
                "start": 0, "max_results": 5,
            })
            response.raise_for_status()
            if len(response.content) > 1_000_000:
                raise ValueError("arXiv returned an oversized response")
            results = []
            for entry in ElementTree.fromstring(response.content).findall("a:entry", ATOM):
                path = urlsplit(entry.findtext("a:id", "", ATOM)).path
                identifier = path.removeprefix("/abs/")
                if ARXIV_ID.fullmatch(identifier):
                    results.append({
                        "id": identifier, "title": " ".join(entry.findtext("a:title", "", ATOM).split()),
                        "abstract": " ".join(entry.findtext("a:summary", "", ATOM).split()),
                        "source": f"https://arxiv.org/abs/{identifier}",
                    })
            if len(self.search_cache) >= 128:
                self.search_cache.pop(next(iter(self.search_cache)))
            self.search_cache[query] = results
            return results

    async def read(self, identifier: str, page: int) -> list[Evidence]:
        if not ARXIV_ID.fullmatch(identifier):
            raise ValueError("Expected a versioned arXiv ID")
        async with self.lock:
            if identifier not in self.pdf_cache:
                async with self.client.stream("GET", f"https://arxiv.org/pdf/{identifier}") as response:
                    response.raise_for_status()
                    data = bytearray()
                    async for block in response.aiter_bytes():
                        data.extend(block)
                        if len(data) > MAX_PDF_BYTES:
                            raise ValueError("arXiv PDF exceeds upload limit")
                chunks = await asyncio.to_thread(
                    extract_pdf, bytes(data), identifier, f"https://arxiv.org/pdf/{identifier}"
                )
                if len(self.pdf_cache) >= 16:
                    self.pdf_cache.pop(next(iter(self.pdf_cache)))
                self.pdf_cache[identifier] = chunks
            return [chunk for chunk in self.pdf_cache[identifier] if chunk.page == page]


class ResearchTools:
    def __init__(self, kb: KnowledgeBase, arxiv: Arxiv | None = None) -> None:
        self.kb, self.arxiv = kb, arxiv

    async def execute(self, action: Action, mode: str, depth: int, top_k: int
                      ) -> tuple[list[Evidence], list[dict], list[dict]]:
        tool = action.tool
        if tool == "local_search":
            evidence, candidates = await asyncio.to_thread(
                self.kb.search, action.query, mode, depth, top_k
            )
            return evidence, candidates, []
        if tool == "read_local":
            evidence = await asyncio.to_thread(self.kb.read, action.doc_id, action.page)
            return evidence, [{"evidence": asdict(chunk)} for chunk in evidence], []
        if self.arxiv and tool == "arxiv_search":
            return [], [], await self.arxiv.search(action.query)
        if self.arxiv and tool == "read_arxiv":
            evidence = await self.arxiv.read(action.doc_id, action.page)
            return evidence, [{"evidence": asdict(chunk)} for chunk in evidence], []
        raise ValueError("Tool is unavailable")
