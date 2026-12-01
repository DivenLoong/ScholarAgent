"""Prepare deterministic, PDF-aligned QASPER development and test subsets."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import tarfile
import time
from pathlib import Path

import httpx

from scholaragent.evaluate import dump
from scholaragent.kb import MAX_PDF_BYTES, extract_pdf

SPLITS = {"dev": (9, 20, 4, 4), "test": (27, 80, 16, 16)}
ID = re.compile(r"\d{4}\.\d{4,5}")
WORD = re.compile(r"[a-zA-Z0-9]+")


def words(text: str) -> list[re.Match[str]]:
    return list(WORD.finditer(text))


def negative_count(paper: dict) -> int:
    return sum(bool(qa["answers"]) and all(item["answer"]["unanswerable"] for item in qa["answers"])
               for qa in paper["qas"])


def anchor_index(chunks) -> dict:
    index = {}
    for chunk in chunks:
        tokens = words(chunk.text)
        values = [match.group().casefold() for match in tokens]
        for i in range(len(tokens) - 11):
            key = tuple(values[i:i + 12])
            anchor = chunk.text[tokens[i].start():tokens[i + 11].end()]
            index.setdefault(key, (chunk.page, anchor))
    return index


def align(answer: dict, index: dict, digest: str) -> list[dict]:
    result = []
    for sentence in dict.fromkeys(answer["evidence"]):
        clean = re.sub(r"(?:BIBREF|TABREF|FIGREF|FORMULA)\d+", " ", sentence)
        tokens = WORD.findall(clean.casefold())
        for i in range(len(tokens) - 11):
            match = index.get(tuple(tokens[i:i + 12]))
            if match:
                page, anchor = match
                result.append({"sha256": digest, "page": page, "anchor": anchor})
                break
        else:
            return []
    return result


def questions(paper: dict, identifier: str, index: dict, digest: str) -> list[dict]:
    title = " ".join(paper["title"].split())
    result = []
    for qa in paper["qas"]:
        question = " ".join(qa["question"].split())
        prompt = f'For the paper "{title}": {question}'
        if len(prompt) > 320:
            continue
        answers = [a["answer"] for a in qa["answers"]]
        if not answers:
            continue
        key = qa["question_id"][:16]
        if all(a["unanswerable"] for a in answers):
            entry = {"kind": "unanswerable", "answer_points": [], "evidence": []}
        else:
            if any(a["unanswerable"] for a in answers):
                continue
            preferred = []
            for a in answers:
                answer = ("yes" if a["yes_no"] is True else "no" if a["yes_no"] is False else
                          a["free_form_answer"] or "; ".join(a["extractive_spans"]))
                if not answer or re.search(r"(?:BIBREF|TABREF|FIGREF|FORMULA)\d+", answer):
                    continue
                gold = align(a, index, digest)
                if gold:
                    preferred.append((answer, gold))
            if not preferred:
                continue
            answer, gold = preferred[0]
            entry = {"kind": "synthesis" if len(gold) > 1 else "fact", "answer_points": [answer],
                     "evidence": gold}
        result.append({"id": key, "question": prompt, **entry, "_family": identifier})
    return result


def download(client: httpx.Client, path: Path, identifier: str) -> bytes:
    if path.is_file() and path.stat().st_size > 0:
        return path.read_bytes()
    url = f"https://arxiv.org/pdf/{identifier}v1"
    try:
        with client.stream("GET", url) as response:
            response.raise_for_status()
            data = bytearray()
            for block in response.iter_bytes():
                data.extend(block)
                if len(data) > MAX_PDF_BYTES:
                    raise ValueError("PDF limit exceeded")
    finally:
        time.sleep(3.0)
    if b"%PDF-" not in data[:1024]:
        raise ValueError("Expected PDF response")
    path.write_bytes(data)
    return data


def combine(a: dict, b: dict) -> dict:
    return {"id": f"paired-{a['id']}-{b['id']}", "kind": "comparison",
            "question": f"Compare the reported findings by answering both parts. {a['question']} {b['question']}",
            "answer_points": [f"First paper: {a['answer_points'][0]}", f"Second paper: {b['answer_points'][0]}"],
            "evidence": a["evidence"] + b["evidence"]}


def prepare(split: str, args) -> None:
    pdf_count, count, paired_count, no_answer_count = SPLITS[split]
    archive = args.source / ("qasper-train-dev-v0.3.tgz" if split == "dev"
                             else "qasper-test-and-evaluator-v0.3.tgz")
    with tarfile.open(archive) as source, source.extractfile(f"qasper-{split}-v0.3.json") as payload:
        papers = json.load(payload)
    root = args.out / split
    pdfs = root / "papers"
    pdfs.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261130 + (split == "test"))
    ranked = sorted(k for k in papers if ID.fullmatch(k))
    rng.shuffle(ranked)
    # Prefer papers with enough annotations to build a bounded, diverse subset.
    ranked.sort(key=lambda k: -min(len(papers[k]["qas"]), 7))
    negative_ranked = iter(sorted(ranked, key=lambda k: -min(negative_count(papers[k]), 3)))
    general_ranked = iter(ranked)
    documents, candidates, negatives, unavailable = [], [], [], []
    tried = set()
    with httpx.Client(timeout=18, follow_redirects=False, headers={"User-Agent": "ScholarAgent/0.1"}) as client:
        for _ in range(args.max_attempts):
            if len(documents) >= pdf_count:
                break
            order = negative_ranked if split == "test" and len(negatives) < no_answer_count else general_ranked
            identifier = next((item for item in order if item not in tried), None)
            if identifier is None:
                break
            tried.add(identifier)
            path = pdfs / f"{identifier}v1.pdf"
            try:
                data = download(client, path, identifier)
                digest = hashlib.sha256(data).hexdigest()
                table = anchor_index(extract_pdf(data, identifier))
                items = questions(papers[identifier], identifier, table, digest)
            except (httpx.HTTPError, ValueError, RuntimeError) as error:
                unavailable.append({"family": identifier, "error": type(error).__name__})
                continue
            found = [q for q in items if q["kind"] != "unanswerable"]
            if len(found) < 2:
                unavailable.append({"family": identifier, "error": "Too few PDF-aligned answers"})
                continue
            documents.append({"file": f"papers/{path.name}", "sha256": digest,
                              "source": f"https://arxiv.org/pdf/{identifier}v1", "family": identifier,
                              "title": " ".join(papers[identifier]["title"].split())})
            candidates.extend(found)
            negatives.extend(q for q in items if q["kind"] == "unanswerable")
            print(f"{split} {len(documents)}/{pdf_count}: {identifier} {len(found)} aligned, "
                  f"{len(negatives)} unanswerable total", flush=True)
    rng.shuffle(candidates)
    rng.shuffle(negatives)
    paired = []
    used = set()
    for a in candidates:
        if len(paired) >= paired_count or a["id"] in used:
            continue
        for b in candidates:
            merged = combine(a, b)
            if a["_family"] != b["_family"] and b["id"] not in used and len(merged["question"]) <= 320:
                used.update({a["id"], b["id"]})
                paired.append(merged)
                break
    standalone = count - paired_count - no_answer_count
    eligible = [q for q in candidates if q["id"] not in used]
    eligible.sort(key=lambda q: q["kind"] != "synthesis")
    if (len(documents) != pdf_count or len(negatives) < no_answer_count
            or len(paired) < paired_count or len(eligible) < standalone):
        dump(root / "preparation-incomplete.json", {"documents": documents, "unavailable": unavailable,
             "eligible": len(eligible), "paired": len(paired), "unanswerable": len(negatives)})
        raise ValueError(f"Did not meet prespecified dataset sizes for {split}")
    selected = [*paired, *negatives[:no_answer_count], *eligible[:standalone]]
    for q in selected:
        q.pop("_family", None)
    rng.shuffle(selected)
    dump(root / "snapshot.json", {"split": split, "documents": documents, "questions": selected})
    dump(root / "preparation.json", {"source_archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                                    "unavailable": unavailable, "source": "QASPER v0.3"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("workspace/public"))
    parser.add_argument("--out", type=Path, default=Path("workspace/benchmark"))
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--max-attempts", type=int, default=110)
    settings = parser.parse_args()
    prepare(settings.split, settings)
