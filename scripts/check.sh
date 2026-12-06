#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "==> ruff check"
uv run ruff check . .agents/skills/verify-daedalus/scripts/verify_daedalus.py

echo "==> mypy"
uv run mypy src tests

echo "==> node --check (UI static JS)"
shopt -s nullglob
js_files=(src/daedalus/ui/static/js/*.js)
if (( ${#js_files[@]} == 0 )); then
  echo "ERROR: no JS files found under src/daedalus/ui/static/js/" >&2
  exit 1
fi
for js_file in "${js_files[@]}"; do
  node --check "$js_file"
done

js_tests=(tests/js/*.test.mjs)
if (( ${#js_tests[@]} > 0 )); then
  echo "==> node --test (JS unit tests)"
  node --test "${js_tests[@]}"
fi

echo "==> pytest (offline default)"
uv run pytest

echo "==> daedalus validate (all configs)"
uv run daedalus validate \
  --registry configs/registry.yaml \
  --ddpm configs/ddpm_fashion_mnist.yaml \
  --ddpm configs/ddpm_fashion_mnist_full.yaml \
  --ddpm configs/ddpm_pixel_sprites.yaml \
  --lora configs/lora_pokemon.yaml \
  --lora configs/lora_lol.yaml \
  --lora configs/lora_anime.yaml \
  --benchmark configs/benchmark_styles.yaml

echo "All checks passed."
