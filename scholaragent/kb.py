from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import RLock
from typing import Protocol

import faiss
import numpy as np
import pymupdf
from rank_bm25 import BM25Okapi

PDF_LOCK = RLock()
CHUNK_VERSION = "page-regex-220-overlap-35-v1"
MAX_PDF_BYTES = 25 * 1024 * 1024
MAX_PAGES = 300


@dataclass(frozen=True)
class Evidence:
    id: str
    doc_id: str
    title: str
    page: int
    text: str
    source: str | None = None


class Models(Protocol):
    fingerprint: str

    def embed(self, texts: list[str], *, query: bool) -> np.ndarray: ...
    def rerank(self, query: str, texts: list[str]) -> list[float]: ...


class LocalModels:
    def __init__(self, embedding: str, embedding_revision: str,
                 reranker: str, reranker_revision: str, device: str,
                 models_path: Path | None = None) -> None:
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.fingerprint = f"{embedding}@{embedding_revision}:e5-v1"
        self.encoder = SentenceTransformer(
            str(models_path / "embedding") if models_path else embedding,
            revision=embedding_revision, device=device, trust_remote_code=False,
            local_files_only=models_path is not None,
        )
        self.encoder.max_seq_length = 384
        self.ranker_class = CrossEncoder
        self.ranker_name = str(models_path / "reranker") if models_path else reranker
        self.ranker_options = {"revision": reranker_revision, "device": device, "max_length": 384,
                               "trust_remote_code": False, "local_files_only": models_path is not None}
        self.ranker = None
        self.lock = RLock()

    def embed(self, texts: list[str], *, query: bool) -> np.ndarray:
        prefix = "query: " if query else "passage: "
        with self.lock:
            return self.encoder.encode(
                [prefix + text for text in texts], normalize_embeddings=True, batch_size=8,
                show_progress_bar=False,
            )

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        with self.lock:
            if self.ranker is None:
                self.ranker = self.ranker_class(self.ranker_name, **self.ranker_options)
            scores = self.ranker.predict(
                [(query, text) for text in texts], batch_size=4, show_progress_bar=False
            )
        return [float(score) for score in scores]


def extract_pdf(content: bytes, name: str, source: str | None = None) -> list[Evidence]:
    if not 0 < len(content) <= MAX_PDF_BYTES or b"%PDF-" not in content[:1024]:
        raise ValueError("Expected a PDF of at most 25 MiB")
    doc_id = hashlib.sha256(content).hexdigest()
    results = []
    with PDF_LOCK, pymupdf.open(stream=content, filetype="pdf") as document:
        if document.needs_pass or len(document) > MAX_PAGES:
            raise ValueError("Encrypted PDFs and PDFs over 300 pages are unsupported")
        title = (document.metadata.get("title") or name).strip()[:250] or name[:250]
        for page in document:
            text = " ".join(page.get_text(sort=True).split())
            tokens = list(re.finditer(r"[A-Za-z0-9]+|[^\s]", text))
            start = 0
            while start < len(tokens):
                end = min(start + 220, len(tokens))
                results.append(Evidence(
                    f"{doc_id}:{page.number + 1}:{start}", doc_id, title,
                    page.number + 1, text[tokens[start].start():tokens[end - 1].end()], source,
                ))
                if end == len(tokens):
                    break
                start += 185
    if not results:
        raise ValueError("No extractable text. Scanned PDFs require OCR before upload")
    return results


def terms(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+|[\u3400-\u9fff]", text.casefold())


class KnowledgeBase:
    def __init__(self, path: Path, models: Models) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.models = models
        self.fingerprint = f"{CHUNK_VERSION}:{models.fingerprint}"
        self.lock = RLock()
        self.generation = -1
        self.chunks: list[Evidence] = []
        self.index: faiss.Index | None = None
        self.bm25: BM25Okapi | None = None
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS documents (id TEXT PRIMARY KEY, title TEXT, pdf BLOB)")
            db.execute("CREATE TABLE IF NOT EXISTS chunks (id TEXT PRIMARY KEY, doc_id TEXT, body TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS snapshot (id INTEGER PRIMARY KEY, generation INTEGER, fingerprint TEXT, vector BLOB)")
        self.refresh()

    def connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=30)

    def refresh(self) -> None:
        with self.lock, self.connect() as db:
            db.execute("BEGIN")
            row = db.execute("SELECT generation, fingerprint, vector FROM snapshot WHERE id=1").fetchone()
            if row is None or row[0] == self.generation:
                return
            generation, fingerprint, vector = row
            if fingerprint != self.fingerprint:
                raise ValueError("Index configuration changed. Create a separate knowledge base for this configuration")
            chunks = [Evidence(**json.loads(body)) for body, in db.execute("SELECT body FROM chunks ORDER BY rowid")]
            index = faiss.deserialize_index(np.frombuffer(vector, dtype=np.uint8))
            if index.ntotal != len(chunks):
                raise ValueError("Index and evidence counts disagree")
            corpus = [terms(f"{chunk.title} {chunk.text}") or [""] for chunk in chunks]
            self.bm25 = BM25Okapi(corpus)
            self.index, self.chunks, self.generation = index, chunks, generation

    def add_pdf(self, content: bytes, name: str, source: str | None = None) -> dict:
        chunks = extract_pdf(content, name, source)
        doc_id, title = chunks[0].doc_id, chunks[0].title
        with self.lock, self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT title FROM documents WHERE id=?", (doc_id,)).fetchone()
            if existing:
                return {"id": doc_id, "title": existing[0], "inserted": False}
            row = db.execute("SELECT generation, fingerprint, vector FROM snapshot WHERE id=1").fetchone()
            if row and row[1] != self.fingerprint:
                raise ValueError("Index configuration changed")
            vectors = np.ascontiguousarray(self.models.embed(
                [f"{chunk.title}\n{chunk.text}" for chunk in chunks], query=False,
            ), dtype=np.float32)
            if vectors.ndim != 2 or vectors.shape[0] != len(chunks) or not np.isfinite(vectors).all():
                raise ValueError("Invalid embedding batch")
            faiss.normalize_L2(vectors)
            index = (faiss.deserialize_index(np.frombuffer(row[2], dtype=np.uint8))
                     if row else faiss.IndexFlatIP(vectors.shape[1]))
            index.add(vectors)
            db.execute("INSERT INTO documents VALUES (?, ?, ?)", (doc_id, title, content))
            db.executemany("INSERT INTO chunks VALUES (?, ?, ?)", [
                (chunk.id, doc_id, json.dumps(asdict(chunk), ensure_ascii=False)) for chunk in chunks
            ])
            db.execute("INSERT OR REPLACE INTO snapshot VALUES (1, ?, ?, ?)", (
                row[0] + 1 if row else 0, self.fingerprint, faiss.serialize_index(index).tobytes(),
            ))
        return {"id": doc_id, "title": title, "inserted": True, "chunks": len(chunks)}

    def documents(self) -> list[dict]:
        with self.connect() as db:
            return [{"id": key, "title": title} for key, title in db.execute(
                "SELECT id, title FROM documents ORDER BY title, id"
            )]

    def pdf(self, doc_id: str) -> bytes | None:
        with self.connect() as db:
            row = db.execute("SELECT pdf FROM documents WHERE id=?", (doc_id,)).fetchone()
        return row[0] if row else None

    def read(self, doc_id: str, page: int) -> list[Evidence]:
        with self.connect() as db:
            chunks = [Evidence(**json.loads(body)) for body, in db.execute(
                "SELECT body FROM chunks WHERE doc_id=? ORDER BY rowid", (doc_id,)
            )]
        return [chunk for chunk in chunks if chunk.page == page]

    def search(self, query: str, mode: str, depth: int = 20, top_k: int = 8
               ) -> tuple[list[Evidence], list[dict]]:
        if mode not in {"dense", "hybrid", "rerank"}:
            raise ValueError("Unknown retrieval mode")
        with self.lock:
            self.refresh()
            if self.index is None:
                return [], []
            vector = np.ascontiguousarray(self.models.embed([query], query=True), dtype=np.float32)
            faiss.normalize_L2(vector)
            similarities, indices = self.index.search(vector, min(depth, len(self.chunks)))
            dense = {int(i): (rank, float(score)) for rank, (i, score) in
                     enumerate(zip(indices[0], similarities[0]), start=1)}
            sparse = {}
            if mode != "dense" and self.bm25 is not None:
                tokens = terms(query)
                scores = self.bm25.get_scores(tokens)
                matches = set(tokens)
                hits = np.lexsort((np.arange(len(scores)), -scores))
                eligible = [int(i) for i in hits if matches.intersection(self.bm25.doc_freqs[i])]
                sparse = {i: (rank, float(scores[i])) for rank, i in enumerate(eligible[:depth], start=1)}
            candidates = {}
            for i in dense.keys() | sparse.keys():
                d, s = dense.get(i), sparse.get(i)
                candidates[i] = {
                    "evidence": asdict(self.chunks[i]), "dense_rank": d[0] if d else None,
                    "dense_score": d[1] if d else None, "bm25_rank": s[0] if s else None,
                    "bm25_score": s[1] if s else None,
                    "rrf_score": (sum(1 / (60 + hit[0]) for hit in (d, s) if hit)
                                  if mode != "dense" else None),
                    "reranker_score": None,
                }
            metric = "dense_score" if mode == "dense" else "rrf_score"
            ordered = sorted(candidates, key=lambda i: (-candidates[i][metric], self.chunks[i].id))
            for rank, i in enumerate(ordered, start=1):
                candidates[i]["fusion_rank"] = rank if mode != "dense" else None
            if mode == "rerank":
                reranked = ordered[:depth]
                scores = self.models.rerank(query, [self.chunks[i].text for i in reranked])
                if len(scores) != len(reranked) or not np.isfinite(scores).all():
                    raise ValueError("Invalid reranking scores")
                for i, score in zip(reranked, scores):
                    candidates[i]["reranker_score"] = score
                reranked.sort(key=lambda i: (-candidates[i]["reranker_score"], candidates[i]["fusion_rank"]))
                ordered = reranked + ordered[depth:]
            for rank, i in enumerate(ordered, start=1):
                candidates[i]["rank"] = rank
                candidates[i]["selected"] = rank <= top_k
            return [self.chunks[i] for i in ordered[:top_k]], [candidates[i] for i in ordered]
