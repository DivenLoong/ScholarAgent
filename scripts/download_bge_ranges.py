"""Resume the pinned BGE safetensors download in verified HTTP ranges."""

from __future__ import annotations

import argparse
import hashlib
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from scholaragent.runtime import RERANKER, RERANKER_REVISION

SHA256 = "ced967c45fd1902eb92716c9ceeca7c95a936770ea9db611f5a841b926e33fbd"
URL = f"https://huggingface.co/{RERANKER}/resolve/{RERANKER_REVISION}/model.safetensors?download=true"
BLOCK_SIZE = 16 * 1024**2


def main(path: Path, workers: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cache = path.parent / "weight-ranges"
    cache.mkdir(exist_ok=True)
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        response = client.get(URL, headers={"Range": "bytes=0-0"})
        if response.status_code != 206:
            raise ValueError(f"Expected ranged response, got {response.status_code}")
        total = int(response.headers["content-range"].split("/")[-1])

        def download(start: int) -> Path:
            end = min(start + BLOCK_SIZE, total) - 1
            length = end - start + 1
            part = cache / f"{start:012d}.part"
            if part.exists() and part.stat().st_size == length:
                return part
            for attempt in range(3):
                try:
                    with client.stream("GET", URL, headers={"Range": f"bytes={start}-{end}"}) as result:
                        expected = f"bytes {start}-{end}/{total}"
                        if result.status_code != 206 or result.headers.get("content-range") != expected:
                            raise ValueError("Invalid content range")
                        with part.open("wb") as output:
                            for block in result.iter_bytes():
                                output.write(block)
                    if part.stat().st_size != length:
                        raise ValueError("Incomplete block")
                    print(f"{end + 1}/{total} bytes reached", flush=True)
                    return part
                except (ValueError, httpx.HTTPError):
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)
            raise RuntimeError("Range download exhausted retries")

        with ThreadPoolExecutor(max_workers=workers) as executor:
            parts = list(executor.map(download, range(0, total, BLOCK_SIZE)))
    digest = hashlib.sha256()
    staging = path.with_suffix(".staging")
    with staging.open("wb") as file:
        for part in parts:
            with part.open("rb") as source:
                while block := source.read(1024 * 1024):
                    file.write(block)
                    digest.update(block)
    if digest.hexdigest() != SHA256:
        raise ValueError("BGE model SHA-256 mismatch")
    staging.replace(path)
    print(f"Verified {path}: {digest.hexdigest()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("workspace/models/reranker/model.safetensors"))
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    args = parser.parse_args()
    main(args.out, args.workers)
