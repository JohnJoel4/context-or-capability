#!/usr/bin/env bash
# CPU cross-check with llama.cpp (Linux/macOS). Downloads the two GGUF files first.
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/fetch_models.py
for m in qwen3-0.6b qwen3-1.7b; do
  python src/run.py --name "$m-cpu" --backend llamacpp --model "models/$m-q4_k_m.gguf" --mode standard
done
