"""Model-assisted, method-blind semantic scoring under the approved batch budget."""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from pathlib import Path

import httpx
from pydantic import Field

from .agent import Strict, messages
from .runtime import Settings

PEAK_INPUT = 0.30 / 1_000_000
PEAK_OUTPUT = 1.20 / 1_000_000
OUTPUT_CAP = 650


class Score(Strict):
    id: str
    answer_accuracy: float = Field(ge=0, le=1)
    citation_correctness: float | None = Field(ge=0, le=1)
    notes: str = Field(max_length=600)


class ScoreBatch(Strict):
    scores: list[Score] = Field(max_length=5)


async def model_review(out: Path, settings: Settings, budget_usd: float) -> Path:
    from .evaluate import dump, sha

    current = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    usage = current["usage"]
    spent = usage["prompt_tokens"] * PEAK_INPUT + (
        usage["output_tokens"] + usage["failed_call_reservations"]
    ) * PEAK_OUTPUT
    review = json.loads((out / "blind-review.json").read_text(encoding="utf-8"))
    grouped = defaultdict(list)
    for item in review:
        grouped[item["question"]].append(item)
    judge_dir = out / "model-review"
    judge_dir.mkdir(exist_ok=True)
    used = 0.0
    for marker in judge_dir.glob("reserved-*.json"):
        used += json.loads(marker.read_text(encoding="utf-8"))["charge_upper_usd"]
    semaphore = asyncio.Semaphore(5)
    async with httpx.AsyncClient(timeout=25, follow_redirects=False) as client:
        model = settings.language_model(client)

        async def score(items: list[dict]) -> None:
            nonlocal used
            first = items[0]
            active = []
            for item in items:
                report = item["report"]
                if report is None or not report["claims"]:
                    item["answer_accuracy"] = float(bool(
                        report and item["unanswerable"] and not item["technical_failure"]))
                    item["notes"] = "Deterministic empty-report scoring."
                else:
                    active.append(item)
            if not active:
                return
            active.sort(key=lambda item: item["id"])
            group_id = sha("\n".join(item["id"] for item in active).encode())[:16]
            marker = judge_dir / f"reserved-{group_id}.json"
            record = judge_dir / f"judged-{group_id}.json"
            async with semaphore:
                if record.exists():
                    result = json.loads(record.read_text(encoding="utf-8"))
                    for item in active:
                        item.update(result.get("scores", {}).get(item["id"], {}))
                    return
                if marker.exists():
                    return
                payload = {"question": first["question"], "unanswerable": first["unanswerable"],
                           "rubric": first["rubric"],
                           "reports": [{"id": item["id"], "report": item["report"], "citations": {
                               key: {"page": ref["page"], "title": ref["title"], "text": ref["text"]}
                               for key, ref in item["citations"].items()}}
                               for item in active]}
                input_bound = 32 + sum(len(m["content"].encode("utf-8")) for m in messages("judge", payload))
                upper = input_bound * PEAK_INPUT + OUTPUT_CAP * PEAK_OUTPUT
                if spent + used + upper > budget_usd:
                    return
                used += upper
                dump(marker, {"charge_upper_usd": upper, "input_bound": input_bound})
                try:
                    answer = await model.complete("judge", payload, OUTPUT_CAP)
                    parsed = ScoreBatch.model_validate_json(answer.text)
                    grades = {grade.id: grade.model_dump(exclude={"id"}) for grade in parsed.scores}
                    if set(grades) != {item["id"] for item in active}:
                        raise ValueError("Judge IDs differ from expected set")
                    for item in active:
                        item.update(grades[item["id"]])
                    dump(record, {"scores": grades, "prompt_tokens": answer.prompt,
                                  "output_tokens": answer.output, "model": answer.provider_model or model.name})
                except (httpx.HTTPError, ValueError, KeyError, IndexError) as error:
                    dump(record, {"scores": {}, "error": type(error).__name__})

        await asyncio.gather(*(score(items) for items in grouped.values()))
    target = out / "reviewed-model-assisted.json"
    dump(target, review)
    dump(judge_dir / "usage.json", {"generation_upper_usd": spent,
                                  "judge_reservations_usd": used, "cap_usd": budget_usd,
                                  "grading": "method-blind same-provider model with deterministic empty-report scoring"})
    return target
