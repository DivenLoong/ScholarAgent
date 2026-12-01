"""Download the pinned public models into a project-local model directory."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

from scholaragent.runtime import EMBEDDING, EMBEDDING_REVISION, RERANKER, RERANKER_REVISION


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("workspace/models"))
    parser.add_argument("--only", choices=("embedding", "reranker"))
    args = parser.parse_args()
    for folder, model, revision in [
        ("embedding", EMBEDDING, EMBEDDING_REVISION), ("reranker", RERANKER, RERANKER_REVISION)
    ]:
        if args.only and folder != args.only:
            continue
        print(f"Downloading {model}@{revision}", flush=True)
        snapshot_download(
            model, revision=revision, local_dir=args.out / folder, token=False,
            allow_patterns=["*.json", "model.safetensors", "*.txt", "*.model", "LICENSE*"],
            ignore_patterns=["onnx/*", "openvino/*"],
            max_workers=3,
        )


if __name__ == "__main__":
    main()
