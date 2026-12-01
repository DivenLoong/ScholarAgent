from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np

from .agent import Completion, LanguageModel, OpenAICompatible
from .kb import KnowledgeBase, LocalModels, terms

EMBEDDING = "intfloat/e5-base-v2"
EMBEDDING_REVISION = "f52bf8ec8c7124536f0efb74aca902b2995e5bcd"
RERANKER = "BAAI/bge-reranker-base"
RERANKER_REVISION = "2cfc18c9415c912f9d8155881c133215df768a70"


@dataclass(frozen=True)
class Settings:
    root: Path
    mode: str
    device: str
    base_url: str
    model_id: str
    models_path: Path | None = None

    @classmethod
    def from_env(cls) -> Settings:
        mode = os.environ.get("SCHOLAR_MODE", "real")
        if mode not in {"mock", "real", "local-smoke"}:
            raise ValueError("SCHOLAR_MODE must be mock, local-smoke or real")
        path = os.environ.get("SCHOLAR_MODELS_DIR")
        return cls(
            Path(os.environ.get("SCHOLAR_HOME", "workspace")) / mode,
            mode, os.environ.get("SCHOLAR_DEVICE", "cpu"),
            os.environ.get("SCHOLAR_API_BASE", "https://api.deepseek.com"),
            os.environ.get("SCHOLAR_MODEL", "deepseek-flash"), Path(path) if path else None,
        )

    def open_kb(self, path: Path | None = None) -> KnowledgeBase:
        if self.mode == "mock":
            models = MockRetrieval()
        else:
            models = LocalModels(
                EMBEDDING, EMBEDDING_REVISION, RERANKER, RERANKER_REVISION, self.device,
                self.models_path,
            )
        return KnowledgeBase(path or self.root / "knowledge.sqlite3", models)

    def language_model(self, client: httpx.AsyncClient) -> LanguageModel:
        if self.mode != "real":
            return ExtractiveMock()
        secret = (os.environ.get("SCHOLAR_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
                  or os.environ.get("OPENAI_API_KEY"))
        if not secret:
            raise ValueError("Set SCHOLAR_API_KEY before starting a real run")
        url = httpx.URL(self.base_url)
        local = url.scheme == "http" and url.host in {"localhost", "127.0.0.1", "::1"}
        if (url.scheme != "https" and not local) or not url.host or url.userinfo or url.query or url.fragment:
            raise ValueError("Configure a valid HTTPS endpoint or a loopback HTTP endpoint")
        return OpenAICompatible(client, self.base_url, secret, self.model_id)


class MockRetrieval:
    fingerprint = "mock-feature-hash-v1"

    def embed(self, texts: list[str], *, query: bool) -> np.ndarray:
        output = np.zeros((len(texts), 256), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in terms(text):
                digest = hashlib.blake2s(word.encode(), digest_size=4).digest()
                output[i, int.from_bytes(digest, "little") % output.shape[1]] += 1
        return output

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        target = set(terms(query))
        documents = [set(terms(text)) for text in texts]
        return [len(target.intersection(found)) / math.sqrt(max(1, len(found))) for found in documents]


class ExtractiveMock:
    """Deterministic offline workflow stub with observable, evidence-derived output."""
    name = "mock-extractive"

    async def complete(self, stage: str, data: dict, output_limit: int) -> Completion:
        if stage == "plan":
            value = {"aspects": [data["question"]]}
        elif stage == "action":
            value = {"tool": "local_search", "query": data["question"]}
        elif stage == "coverage":
            value = {"supported": [{"aspect": 0, "evidence_ids": [data["evidence"][0]["id"]]}]}
        else:
            value = {"claims": [{"text": item["text"][:220], "evidence_ids": [item["id"]]}
                                for item in data["evidence"][:1]],
                     "limitations": ["Mock generation. The text is an extract from retrieved evidence."]}
        return Completion(json.dumps(value, ensure_ascii=False))
