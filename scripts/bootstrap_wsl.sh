#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
runtime="${SCHOLAR_WSL_RUNTIME:-${XDG_DATA_HOME:-$HOME/.local/share}/scholaragent}"
mkdir -p "$runtime/bin"
if ! command -v uv >/dev/null && [[ ! -x "$runtime/bin/uv" ]]; then
    curl --fail --silent --show-error --location \
        https://github.com/astral-sh/uv/releases/download/0.12.11/uv-x86_64-unknown-linux-gnu.tar.gz \
        --output "$runtime/uv-0.12.11.tar.gz"
    tar -xzf "$runtime/uv-0.12.11.tar.gz" -C "$runtime/bin" --strip-components=1 \
        uv-x86_64-unknown-linux-gnu/uv
fi
export PATH="$runtime/bin:$PATH"
export UV_PROJECT_ENVIRONMENT="$runtime/venv"
export UV_PYTHON_INSTALL_DIR="$runtime/python"
export UV_CACHE_DIR="$runtime/cache"
uv python install --no-bin 3.11
uv sync --locked --python 3.11 "$@"
"$UV_PROJECT_ENVIRONMENT/bin/python" --version
printf 'Runtime: %s\n' "$UV_PROJECT_ENVIRONMENT"
