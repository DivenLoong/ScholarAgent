"""Run the development pilot, freeze inputs, and conduct the authorized real evaluation."""

import argparse
import asyncio
import getpass
import json
import os
from pathlib import Path

from scholaragent.evaluate import Snapshot, execute, lock_inputs, validate
from scholaragent.runtime import Settings


async def main(args) -> None:
    model_path = Path(os.environ.get("SCHOLAR_MODELS_DIR", "workspace/models"))
    os.environ["SCHOLAR_MODELS_DIR"] = str(model_path)
    os.environ["SCHOLAR_MODE"] = "real"
    settings = Settings.from_env()
    for manifest, run_dir in ((args.dev, args.pilot), (args.test, args.out)):
        snapshot = Snapshot.model_validate_json(manifest.read_bytes())
        run_dir.mkdir(parents=True, exist_ok=args.resume)
        kb = settings.open_kb(run_dir / "snapshot.sqlite3")
        print(f"Preparing the real {snapshot.split} index for {len(snapshot.documents)} pinned PDFs.", flush=True)
        validate(snapshot, manifest.parent, kb)
        del kb
    ranker = model_path / "reranker" / "model.safetensors"
    if not ranker.is_file():
        print("Waiting for the pinned, validated BGE weight file.", flush=True)
        async with asyncio.timeout(1500):
            while not ranker.is_file():
                await asyncio.sleep(5)
    shared = dict(config=args.config, dev_snapshot=args.dev, freeze=args.freeze)
    await execute(argparse.Namespace(
        snapshot=args.dev, out=args.pilot, approved_test_calls=False, limit=1, resume=True,
        model_judge=False, **shared,
    ))
    pilot = json.loads((args.pilot / "rows.json").read_text(encoding="utf-8"))
    if len(pilot) != 5 or any(row["failure"] == "runtime_or_generation" for row in pilot):
        raise RuntimeError("Development smoke check failed before formal calls")
    inputs = lock_inputs(args.config, args.dev, args.test)
    if args.freeze.exists():
        if json.loads(args.freeze.read_text(encoding="utf-8")) != inputs:
            raise ValueError("Existing freeze file differs. Freeze a new experiment path before proceeding")
    else:
        with args.freeze.open("x", encoding="utf-8") as report:
            json.dump(inputs, report, indent=2)
    print("Five-strategy development pilot completed. Inputs frozen. Starting 400 formal runs.", flush=True)
    await execute(argparse.Namespace(
        snapshot=args.test, out=args.out, approved_test_calls=True, limit=None, resume=True,
        model_judge=True, **shared,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", default=Path("workspace/benchmark/dev/snapshot.json"), type=Path)
    parser.add_argument("--test", default=Path("workspace/benchmark-release/test/snapshot.json"), type=Path)
    parser.add_argument("--config", default=Path("evaluation/cpu.json"), type=Path)
    parser.add_argument("--pilot", default=Path("workspace/evaluations/real-development-pilot"), type=Path)
    parser.add_argument("--out", default=Path("workspace/evaluations/formal-20261130"), type=Path)
    parser.add_argument("--freeze", default=Path("evaluation/frozen.json"), type=Path)
    parser.add_argument("--approved-budget", type=float, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.approved_budget != 6:
        parser.error("This suite is bounded by the approved USD 6 protocol")
    if not os.environ.get("SCHOLAR_API_KEY"):
        os.environ["SCHOLAR_API_KEY"] = getpass.getpass("API key (hidden): ")
    asyncio.run(main(args))
