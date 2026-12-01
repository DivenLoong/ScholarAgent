"""Validate both PDF snapshots and their gold evidence locally."""

import argparse
from collections import Counter
from pathlib import Path

from scholaragent.evaluate import Snapshot, dump, sha, validate
from scholaragent.kb import KnowledgeBase
from scholaragent.runtime import MockRetrieval


def audit(path: Path, output: Path) -> dict:
    snapshot = Snapshot.model_validate_json(path.read_bytes())
    kb = KnowledgeBase(output / f"{snapshot.split}.sqlite3", MockRetrieval())
    validate(snapshot, path.parent, kb)
    return {"split": snapshot.split, "sha256": sha(path.read_bytes()), "documents": len(snapshot.documents),
            "questions": len(snapshot.questions), "kinds": dict(Counter(q.kind for q in snapshot.questions)),
            "families": [doc.family for doc in snapshot.documents],
            "pdf_hashes": [doc.sha256 for doc in snapshot.documents]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("docs/dataset-audit.json"))
    args = parser.parse_args()
    audit_dir = Path("workspace/snapshot-audit")
    dev, test = audit(args.dev, audit_dir), audit(args.test, audit_dir)
    if dev["split"] != "dev" or test["split"] != "test":
        raise ValueError("Unexpected split labels")
    if (dev["documents"], dev["questions"], test["documents"], test["questions"]) != (9, 20, 27, 80):
        raise ValueError("Dataset does not meet approved document and question counts")
    if set(dev["families"]) & set(test["families"]) or set(dev["pdf_hashes"]) & set(test["pdf_hashes"]):
        raise ValueError("Development and test snapshots have document overlap")
    dump(args.out, {"status": "ok", "dev": dev, "test": test, "split_overlap": 0})
    print("PASS: frozen PDF hashes and gold anchors, 9+27 papers, 20+80 questions, zero overlap")
