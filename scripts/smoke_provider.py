"""Send one bounded DeepSeek request and record only public research output."""

from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

import httpx

from scholaragent.agent import OpenAICompatible, Report
from scholaragent.kb import extract_pdf


async def run(args, secret: str) -> None:
    chunks = extract_pdf(args.pdf.read_bytes(), args.pdf.name)
    evidence = next(chunk for chunk in chunks if "RAG-Sequence" in chunk.text and "RAG-Token" in chunk.text)
    query = "What distinguishes RAG-Sequence from RAG-Token in the original RAG paper?"
    started = monotonic()
    output = {"kind": "provider_smoke", "model": "deepseek-flash",
              "utc": datetime.now(timezone.utc).isoformat(), "question": query}
    try:
        async with httpx.AsyncClient(timeout=25, follow_redirects=False) as client:
            model = OpenAICompatible(client, "https://api.deepseek.com", secret, "deepseek-flash")
            response = await model.complete("report", {"question": query, "evidence": [{
                "id": "E1", "title": evidence.title, "page": evidence.page, "text": evidence.text,
            }]}, 300)
        result = Report.model_validate_json(response.text)
        if not result.claims or any(set(claim.evidence_ids) != {"E1"} for claim in result.claims):
            raise ValueError("Expected valid claims supported by E1")
        output.update({"status": "ok", "prompt_tokens": response.prompt, "completion_tokens": response.output,
                       "report": result.model_dump(), "evidence": {"page": evidence.page, "id": evidence.id}})
    except httpx.HTTPStatusError as error:
        output.update({"status": "error", "http_status": error.response.status_code})
    except (httpx.TransportError, ValueError, KeyError, IndexError, StopIteration) as error:
        output.update({"status": "error", "error_type": type(error).__name__})
    output["elapsed_ms"] = round(1000 * (monotonic() - started))
    args.out.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Provider smoke:", output["status"], output.get("http_status", output.get("error_type", "")))
    if output["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=Path("workspace/public/rag-2005.11401v4.pdf"))
    parser.add_argument("--out", type=Path, default=Path("docs/deepseek-provider-smoke.json"))
    args = parser.parse_args()
    token = os.environ.get("SCHOLAR_API_KEY") or getpass.getpass("DeepSeek key (hidden): ")
    asyncio.run(run(args, token))
