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
validate_args=()
for cfg in configs/*.yaml; do
  base="$(basename "$cfg")"
  case "$base" in
    registry.yaml) validate_args+=(--registry "$cfg") ;;
    ddpm_*.yaml) validate_args+=(--ddpm "$cfg") ;;
    lora_*.yaml) validate_args+=(--lora "$cfg") ;;
    benchmark_*.yaml) validate_args+=(--benchmark "$cfg") ;;
    *)
      echo "ERROR: unclassified config file $cfg — update scripts/check.sh" >&2
      exit 1
      ;;
  esac
done
uv run daedalus validate "${validate_args[@]}"

echo "All checks passed."
