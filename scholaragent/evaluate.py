from __future__ import annotations

import argparse
import asyncio
import getpass
import hashlib
import json
import platform
import os
import random
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

import httpx
import numpy as np
from pydantic import Field, StringConstraints

from .agent import PROMPT_VERSION, Request, ResearchRun, Strict
from .runtime import EMBEDDING_REVISION, RERANKER_REVISION, Settings
from .tools import ResearchTools

METHODS = ("dense", "hybrid", "rerank", "fixed", "adaptive")
Hash = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class Document(Strict):
    file: str
    sha256: Hash
    source: str
    family: str
    title: str | None = None


class Gold(Strict):
    sha256: Hash
    page: int = Field(ge=1)
    anchor: str = Field(min_length=1)


class Question(Strict):
    id: str
    question: str = Field(min_length=3, max_length=320)
    kind: Literal["fact", "comparison", "synthesis", "unanswerable"]
    answer_points: list[str]
    evidence: list[Gold]


class Snapshot(Strict):
    split: Literal["dev", "test"]
    documents: list[Document]
    questions: list[Question]


class Config(Strict):
    model: str
    device: str
    seed: int
    max_rounds: int
    time_limit: float
    token_limit: int
    depth: int
    top_k: int
    jobs: int = Field(default=1, ge=1, le=8)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dump(path: Path, data: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def validate(snapshot: Snapshot, root: Path, kb) -> None:
    known = {doc.sha256 for doc in snapshot.documents}
    if not known or len(known) != len(snapshot.documents):
        raise ValueError("Each document needs a unique binary hash")
    if (len({q.id for q in snapshot.questions}) != len(snapshot.questions)
            or len({q.question for q in snapshot.questions}) != len(snapshot.questions)):
        raise ValueError("Question IDs and question text must be unique")
    for doc in snapshot.documents:
        path = (root / doc.file).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("PDF paths must stay inside the snapshot directory")
        data = path.read_bytes()
        if sha(data) != doc.sha256:
            raise ValueError(f"PDF hash mismatch for {doc.file}")
        kb.add_pdf(data, doc.title or path.name, doc.source)
    for q in snapshot.questions:
        if q.kind == "unanswerable":
            if q.evidence or q.answer_points:
                raise ValueError(f"Unanswerable question must not have gold points: {q.id}")
            continue
        if not q.evidence or not q.answer_points:
            raise ValueError(f"Missing rubric or evidence: {q.id}")
        for gold in q.evidence:
            if gold.sha256 not in known or not any(normalized(gold.anchor) in normalized(chunk.text)
                   for chunk in kb.read(gold.sha256, gold.page)):
                raise ValueError(f"Gold anchor not found in a source chunk: {q.id}, page {gold.page}")


def scores(question: Question, events: list[dict]) -> dict:
    result = next((event for event in reversed(events) if event["event"] == "result"), None)
    hits = [event for event in events if event["event"] == "retrieval"]
    evidence = result["evidence"] if result else {}
    claims = result["report"]["claims"] if result else []
    cited = [evidence[key] for claim in claims for key in claim["evidence_ids"] if key in evidence]
    visible = [evidence[key] for key in result["report_context_ids"]] if result else []

    def matches(gold: Gold, found: list[dict]) -> bool:
        return any(e["doc_id"] == gold.sha256 and e["page"] == gold.page
                   and normalized(gold.anchor) in normalized(e["text"]) for e in found)

    row = {"rounds": result["rounds"] if result else len(hits),
           "tokens": result["prompt_tokens"] + result["output_tokens"] if result else None,
           "prompt_tokens": result["prompt_tokens"] if result else None,
           "output_tokens": result["output_tokens"] if result else None,
           "failed_call_reservations": result["failed_call_reservations"] if result else None,
           "estimated_calls": result["estimated_calls"] if result else None,
           "latency_ms": events[-1]["elapsed_ms"] if events else None,
           "termination": result["reason"] if result else "exception",
           "citation_resolvable": len(cited) / sum(len(c["evidence_ids"]) for c in claims) if claims else None,
           "failure": None}
    for k in (1, 3, 5, 8):
        pool = [candidate["evidence"] for event in hits for candidate in event["candidates"][:k]]
        docs = {g.sha256 for g in question.evidence}
        row[f"document_recall_at_{k}"] = len(docs & {e["doc_id"] for e in pool}) / len(docs) if docs else None
        row[f"evidence_recall_at_{k}"] = (
            sum(matches(gold, pool) for gold in question.evidence) / len(question.evidence) if docs else None)
    row["context_evidence_coverage"] = (sum(matches(g, visible) for g in question.evidence)
                                        / len(question.evidence) if question.evidence else None)
    row["cited_gold_coverage"] = (sum(matches(g, cited) for g in question.evidence)
                                  / len(question.evidence) if question.evidence else None)
    if (not result or any(e["event"] == "error" and e.get("stage") == "report"
                          and e.get("kind") != "invalid_citation" for e in events)
            or any(text.startswith("Report generation ended") for text in result["report"]["limitations"])):
        row["failure"] = "runtime_or_generation"
    elif question.kind == "unanswerable":
        row["abstained"] = not claims
        if claims:
            row["failure"] = "answered_unanswerable"
    elif not row["evidence_recall_at_8"]:
        row["failure"] = "retrieval_miss"
    elif (row["context_evidence_coverage"] or 0) < row["evidence_recall_at_8"]:
        row["failure"] = "context_selection"
    elif not claims:
        row["failure"] = "no_supported_claims"
    return row


def aggregate(rows: list[dict]) -> list[dict]:
    output = []
    for method in METHODS:
        current = [row for row in rows if row["strategy"] == method]
        if not current:
            continue
        item = {"strategy": method, "n": len(current),
                "failures": sum(row["failure"] is not None for row in current)}
        retrieval = [k for k in current[0] if k.startswith(("document_recall_", "evidence_recall_"))]
        for key in [*retrieval, "rounds", "tokens", "estimated_calls", "prompt_tokens", "output_tokens",
                    "failed_call_reservations", "citation_resolvable", "answer_accuracy", "citation_correctness",
                    "cited_gold_coverage", "context_evidence_coverage", "abstained"]:
            values = [row[key] for row in current if row.get(key) is not None]
            item[key] = statistics.fmean(values) if values else None
        latencies = [row["latency_ms"] for row in current if row["latency_ms"] is not None]
        if latencies:
            item["p50_ms"], item["p95_ms"] = [float(x) for x in np.percentile(latencies, [50, 95])]
        output.append(item)
    return output


def paired_differences(rows: list[dict], seed: int = 20261130) -> list[dict]:
    indexed = {(row["id"], row["strategy"]): row for row in rows}
    identifiers = sorted({row["id"] for row in rows})
    rng = np.random.default_rng(seed)
    output = []
    for baseline in METHODS[:-1]:
        for metric in ("evidence_recall_at_8", "context_evidence_coverage", "answer_accuracy",
                       "citation_correctness", "rounds", "tokens", "latency_ms"):
            paired = []
            for question in identifiers:
                adaptive = indexed.get((question, "adaptive"), {}).get(metric)
                control = indexed.get((question, baseline), {}).get(metric)
                if adaptive is not None and control is not None:
                    paired.append(adaptive - control)
            result = {"baseline": baseline, "metric": metric, "n": len(paired),
                      "adaptive_minus_baseline": statistics.fmean(paired) if paired else None,
                      "bootstrap_95pct": None}
            if len(paired) > 1:
                draws = rng.choice(paired, size=(2000, len(paired)), replace=True).mean(axis=1)
                result["bootstrap_95pct"] = np.percentile(draws, [2.5, 97.5]).tolist()
            output.append(result)
    return output


async def execute(args) -> None:
    settings = Settings.from_env()
    config = Config.model_validate_json(args.config.read_bytes())
    snapshot = Snapshot.model_validate_json(args.snapshot.read_bytes())
    if not snapshot.questions:
        raise ValueError("Snapshot has no questions")
    if snapshot.split == "test":
        if settings.mode != "real" or not args.dev_snapshot or not args.approved_test_calls or not args.freeze:
            raise ValueError("Test runs require real mode, dev snapshot, --freeze and --approved-test-calls")
        frozen = json.loads(args.freeze.read_text(encoding="utf-8"))
        if frozen != lock_inputs(args.config, args.dev_snapshot, args.snapshot):
            raise ValueError("The run inputs differ from the frozen test protocol")
        dev = Snapshot.model_validate_json(args.dev_snapshot.read_bytes())
        used = {d.family for d in dev.documents}
        if (dev.split != "dev" or used.intersection(d.family for d in snapshot.documents)
                or {d.sha256 for d in dev.documents}.intersection(d.sha256 for d in snapshot.documents)):
            raise ValueError("Development and test documents overlap or have invalid split labels")
    if settings.device != config.device or (settings.mode == "real" and settings.model_id != config.model):
        raise ValueError("Runtime settings disagree with frozen configuration")
    args.out.mkdir(parents=True, exist_ok=args.resume)
    rng = random.Random(config.seed)
    ordering = [(q, method) for q in snapshot.questions for method in METHODS]
    rng.shuffle(ordering)
    if args.limit:
        if snapshot.split == "test":
            raise ValueError("A frozen test run must execute the full protocol")
        selected = {question.id for question in snapshot.questions[:args.limit]}
        ordering = [pair for pair in ordering if pair[0].id in selected]
    if snapshot.split == "test" and len(ordering) * config.token_limit > 4_800_000:
        raise ValueError("Frozen test batch exceeds its 4.8 million Token reservation")
    provenance = {"mode": settings.mode, "model": config.model if settings.mode == "real" else "mock-extractive",
                  "device": settings.device, "platform": platform.platform(), "python": platform.python_version(),
                  "prompt_version": PROMPT_VERSION, "snapshot_sha256": sha(args.snapshot.read_bytes()),
                  "config_sha256": sha(args.config.read_bytes()), "embedding_revision": EMBEDDING_REVISION,
                  "reranker_revision": RERANKER_REVISION, "jobs": config.jobs,
                  "started": datetime.now(timezone.utc).isoformat()}
    provenance_file = args.out / "provenance.json"
    order_file = args.out / "order.json"
    planned = [{"id": q.id, "strategy": method} for q, method in ordering]
    if args.resume and provenance_file.exists():
        previous = json.loads(provenance_file.read_text(encoding="utf-8"))
        if any(previous.get(key) != value for key, value in provenance.items() if key != "started"):
            raise ValueError("Resume environment differs from the saved evaluation")
        if json.loads(order_file.read_text(encoding="utf-8")) != planned:
            raise ValueError("Resume ordering differs from the saved evaluation")
        provenance = previous
    else:
        dump(provenance_file, provenance)
        dump(order_file, planned)
    print(f"Indexing {len(snapshot.documents)} pinned PDFs for {snapshot.split}", flush=True)
    kb = settings.open_kb(args.out / "snapshot.sqlite3")
    validate(snapshot, args.snapshot.parent, kb)
    if snapshot.split == "test":
        # Fail before paid requests if locally pinned models are unavailable. Warm both models.
        kb.search("scientific language processing research results", "rerank", config.depth, config.top_k)
    rows = []
    review = []
    stop = asyncio.Event()
    semaphore = asyncio.Semaphore(config.jobs)
    print(f"Comparing five retrieval strategies on {snapshot.split}, mode={settings.mode}, "
          f"{len(ordering)} runs.", flush=True)
    async with httpx.AsyncClient(timeout=25, follow_redirects=False) as client:
        model = settings.language_model(client)
        async def run_one(i: int, question: Question, method: str) -> dict | None:
            trace = args.out / f"trace-{i:04}.json"
            if trace.exists():
                return json.loads(trace.read_text(encoding="utf-8"))
            marker = args.out / f"started-{i:04}.json"
            events = []
            async with semaphore:
                if stop.is_set():
                    return None
                if marker.exists():
                    events.append({"event": "error", "kind": "interrupted_possible_billing", "elapsed_ms": None})
                else:
                    dump(marker, planned[i - 1])
                    job = ResearchRun(Request(question=question.question, strategy=method, local_read=False,
                                              **config.model_dump(exclude={"model", "device", "seed", "jobs"})),
                                      model, ResearchTools(kb))
                    try:
                        async for event in job.events():
                            events.append(event)
                    except Exception as error:
                        events.append({"event": "error", "kind": type(error).__name__,
                                       "elapsed_ms": round((config.time_limit - job.remaining()) * 1000)})
                    if any(event.get("status") in {401, 402, 403} for event in events):
                        stop.set()
            result = next((event for event in events if event["event"] == "result"), {})
            blind = sha(f"{config.seed}:{i}".encode())[:12]
            cited_ids = {key for claim in result.get("report", {}).get("claims", [])
                         for key in claim["evidence_ids"]}
            item = {"id": blind, "question": question.question,
                           "rubric": question.answer_points, "unanswerable": question.kind == "unanswerable",
                           "report": result.get("report"), "citations": {
                               key: item for key, item in result.get("evidence", {}).items() if key in cited_ids},
                           "answer_accuracy": None, "citation_correctness": None, "notes": ""}
            row = {"id": question.id, "review_id": blind, "kind": question.kind,
                   "strategy": method, **scores(question, events)}
            item["technical_failure"] = row["failure"] == "runtime_or_generation"
            if any(event.get("kind") == "interrupted_possible_billing" for event in events):
                row["failed_call_reservations"] = config.token_limit
            artifact = {"question_id": question.id, "strategy": method, "events": events, "row": row,
                        "review": item, "sequence": i}
            dump(trace, artifact)
            return artifact

        pending = [run_one(i, q, method) for i, (q, method) in enumerate(ordering, 1)]
        collected = {}
        for task in asyncio.as_completed(pending):
            artifact = await task
            if artifact is None:
                continue
            collected[artifact["sequence"]] = artifact
            rows = [collected[key]["row"] for key in sorted(collected)]
            review = [collected[key]["review"] for key in sorted(collected)]
            dump(args.out / "rows.json", rows)
            row = artifact["row"]
            print(f"{len(rows)}/{len(ordering)} {row['strategy']} {row['id']}: {row['termination']}", flush=True)
    dump(args.out / "blind-review.json", review)
    usage = {key: sum(row.get(key) or 0 for row in rows)
             for key in ("prompt_tokens", "output_tokens", "failed_call_reservations")}
    dump(args.out / "summary.json", {"provenance": provenance, "strategies": aggregate(rows), "usage": usage,
                                     "planned": len(ordering), "completed": len(rows),
                                     "paired_differences": paired_differences(rows)})
    if stop.is_set():
        raise RuntimeError("Provider authorization or balance blocked the remaining evaluation")
    if args.model_judge:
        if snapshot.split != "test" or len(rows) != len(ordering):
            raise ValueError("Assisted judge requires a completed, approved real test run")
        from .judge import model_review

        print("Running method-blind semantic scoring within the approved batch budget.", flush=True)
        reviewed = await model_review(args.out, settings, 6.0)
        join_review(args.out, reviewed, source="model-assisted")


def join_review(out: Path, reviewed: Path, source: str = "human") -> None:
    rows = json.loads((out / "rows.json").read_text(encoding="utf-8"))
    provenance = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    data = json.loads(reviewed.read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in data}
    if len(by_id) != len(data) or set(by_id) != {r["review_id"] for r in rows}:
        raise ValueError("Review IDs must match the frozen run")
    for row in rows:
        for metric in ("answer_accuracy", "citation_correctness"):
            value = by_id[row["review_id"]][metric]
            if value is not None and (type(value) not in {int, float} or not 0 <= value <= 1):
                raise ValueError(f"Invalid review score for {metric}")
            row[metric] = value
        row["review_notes"] = by_id[row["review_id"]]["notes"]
        if row["failure"] is None and row["answer_accuracy"] is not None and row["answer_accuracy"] < 1:
            row["failure"] = "semantic_answer_error"
        if (row["failure"] is None and row["citation_correctness"] is not None
                and row["citation_correctness"] < 1):
            row["failure"] = "citation_grounding_error"
    dump(out / "rows-reviewed.json", rows)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    summary.update({"provenance": provenance, "strategies": aggregate(rows),
                    "paired_differences": paired_differences(rows), "review_source": source,
                    "review_coverage": {metric: sum(row[metric] is not None for row in rows)
                                        for metric in ("answer_accuracy", "citation_correctness")}})
    dump(out / "summary.json", summary)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run or score a frozen ScholarAgent evaluation")
    entries = parser.add_subparsers(dest="action", required=True)
    runner = entries.add_parser("run")
    runner.add_argument("--snapshot", type=Path, required=True)
    runner.add_argument("--dev-snapshot", type=Path)
    runner.add_argument("--freeze", type=Path)
    runner.add_argument("--config", type=Path, required=True)
    runner.add_argument("--out", type=Path, required=True)
    runner.add_argument("--approved-test-calls", action="store_true")
    runner.add_argument("--ask-api-key", action="store_true")
    runner.add_argument("--resume", action="store_true")
    runner.add_argument("--model-judge", action="store_true")
    runner.add_argument("--limit", type=int)
    review = entries.add_parser("score")
    review.add_argument("--out", type=Path, required=True)
    review.add_argument("--review", type=Path, required=True)
    freeze = entries.add_parser("freeze")
    freeze.add_argument("--snapshot", type=Path, required=True)
    freeze.add_argument("--dev-snapshot", type=Path, required=True)
    freeze.add_argument("--config", type=Path, required=True)
    freeze.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "run":
        if args.ask_api_key and not os.environ.get("SCHOLAR_API_KEY"):
            os.environ["SCHOLAR_API_KEY"] = getpass.getpass("API key (hidden): ")
        asyncio.run(execute(args))
    elif args.action == "score":
        join_review(args.out, args.review)
    else:
        inputs = lock_inputs(args.config, args.dev_snapshot, args.snapshot)
        with args.out.open("x", encoding="utf-8") as output:
            json.dump(inputs, output, ensure_ascii=False, indent=2)
            output.write("\n")


def lock_inputs(config: Path, dev: Path, test: Path) -> dict:
    source = Path(__file__).parent
    root = source.parent
    return {
        "config": sha(config.read_bytes()), "development": sha(dev.read_bytes()),
        "test": sha(test.read_bytes()), "dependency_lock": sha((root / "uv.lock").read_bytes()),
        "files": {path.relative_to(root).as_posix(): sha(path.read_bytes())
                  for path in sorted(source.glob("*.py"))},
        "prompt_version": PROMPT_VERSION,
    }


if __name__ == "__main__":
    main()
