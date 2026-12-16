# CLI Config Validation & Repo Checks

`daedalus validate` parses and cross-validates the declarative model/adapter/checkpoint registry alongside DDPM, LoRA, and Benchmark YAML configurations, failing loudly with field paths on broken references or schema errors. `./scripts/check.sh` bundles static checks, JS unit tests, Python tests, and dynamic config validation into a single baseline gate.

## Sub-features

- `check-sh-baseline` runs the full offline repo gate via `./scripts/check.sh` (`ruff check . .agents/skills/verify-daedalus/scripts/verify_daedalus.py`, `mypy src tests`, `node --test tests/js/*.test.mjs`, `pytest` including per-file `node --check`, 9 modular CSS file manifest checks under `src/daedalus/ui/static/css/`, and zero `transition: all` / `:focus-visible` / `prefers-reduced-motion` invariants in `tests/test_frontend_static.py`, and dynamic `configs/*.yaml` globbing into `daedalus validate`), plus `./scripts/check.sh --fast` (skips `pytest`, runs per-file `node --check` directly for fast inner-loop checks).
- `cli-validate-repo-configs` validates all 8 repository YAML configs cleanly with exit code `0`.
- `cli-validate-reject-invalid` exits with code `1` and prints field-level diagnostics to `stderr` when a YAML file has duplicate IDs or unknown Base Model / Style Adapter references.

## How to get to it (user POV)

- Run `./scripts/check.sh` from the repository root for the full baseline check, `./scripts/check.sh --fast` for fast static + JS + config checks without `pytest`, or `uv run daedalus validate` (with optional `--registry`, `--ddpm`, `--lora`, `--benchmark` flags) for targeted config validation.

## Driving it with CLI

Preconditions:

- Dependencies installed via `uv sync` and `node` available on `PATH`.

- **Run the full baseline check script.** Run `./scripts/check.sh`. Exit code is `0`; confirms `ruff` (including `verify_daedalus.py`), `mypy`, `node --check`, `node --test tests/js/*.test.mjs`, offline `pytest`, and dynamic `daedalus validate` across all `configs/*.yaml` files pass.
- **Run Studio JS unit tests directly.** Run `node --test tests/js/*.test.mjs`. Exit code is `0` covering `api.js`, `state.js` event bus, `ui-helpers.js`, `compare-model.js`, and `benchmark-model.js`.
- **Validate all 8 repository configs directly.** Run `uv run daedalus validate --registry configs/registry.yaml --ddpm configs/ddpm_fashion_mnist.yaml --ddpm configs/ddpm_fashion_mnist_full.yaml --ddpm configs/ddpm_pixel_sprites.yaml --lora configs/lora_anime.yaml --lora configs/lora_lol.yaml --lora configs/lora_pokemon.yaml --benchmark configs/benchmark_styles.yaml`. Exit code is `0`, `stderr` is empty, and `stdout` prints eight `OK ...` summary lines.
- **Verify `daedalus benchmark --no-trigger-words` CLI flag.** Run `uv run daedalus benchmark --config configs/benchmark_styles.yaml --registry configs/registry.yaml --mock --slot 0 --max-prompts 1 --no-trigger-words --runs-dir "$VERIFY_DIR/cli-runs"`. Exit code is `0` and persisted `manifest.json` records `apply_trigger_words: false`.
- **Verify invalid port rejection on `daedalus ui`.** Run `uv run daedalus ui --port 99999`. Exit code is `1` and `stderr` prints `Invalid --port 99999`.

## Gotchas

- `daedalus validate` defaults to `configs/registry.yaml` only when no config flags are passed; passing `--lora` or `--benchmark` without `--registry` skips cross-reference checks against the registry.
- `./scripts/check.sh` globs `configs/*.yaml` dynamically by filename prefix (`registry.yaml`, `ddpm_*.yaml`, `lora_*.yaml`, `benchmark_*.yaml`) and exits `1` on any unclassified YAML file.
