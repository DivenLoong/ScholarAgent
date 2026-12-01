"""Verify the real arXiv search and PDF-read tools with a public paper."""

import asyncio
import json
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import httpx

from scholaragent.tools import Arxiv


async def main() -> None:
    start = monotonic()
    query = "retrieval augmented generation knowledge intensive NLP tasks"
    async with httpx.AsyncClient(timeout=25, follow_redirects=False,
                                 headers={"User-Agent": "ScholarAgent/0.1"}) as client:
        arxiv = Arxiv(client)
        results = await arxiv.search(query)
        match = next((item for item in results if item["id"].startswith("2005.11401v")), None)
        if match is None:
            raise RuntimeError("Original RAG paper did not appear in the arXiv search results")
        chunks = await arxiv.read(match["id"], 1)
        if not chunks:
            raise RuntimeError("arXiv PDF page returned no chunks")
    result = {"mode": "real-network", "query": query, "paper": match,
              "result_ids": [item["id"] for item in results], "evidence": asdict(chunks[0]),
              "elapsed_ms": round((monotonic() - start) * 1000)}
    Path("docs/arxiv-smoke.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
    print("PASS: real arXiv search and original PDF read", match["id"])


if __name__ == "__main__":
    asyncio.run(main())
