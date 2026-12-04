# CLI Config Validation

`daedalus validate` parses and cross-validates the declarative model/adapter/checkpoint registry alongside DDPM, LoRA, and Benchmark YAML configurations, failing loudly with field paths on broken references or schema errors.

## Sub-features

- `cli-validate-repo-configs` validates all repository sample YAML configs cleanly with exit code `0`.
- `cli-validate-reject-invalid` exits with code `1` and prints field-level diagnostics to `stderr` when a YAML file has duplicate IDs or unknown Base Model / Style Adapter references.

## How to get to it (user POV)

- Run `uv run daedalus validate` in a terminal from the repository root (with optional `--registry`, `--ddpm`, `--lora`, `--benchmark` flags).

## Driving it with CLI

Preconditions:

- Dependencies installed via `uv sync`.

- **Validate all sample configs.** Run `uv run daedalus validate --registry configs/registry.yaml --ddpm configs/ddpm_fashion_mnist.yaml --ddpm configs/ddpm_pixel_sprites.yaml --lora configs/lora_pokemon.yaml --lora configs/lora_lol.yaml --benchmark configs/benchmark_styles.yaml`. Exit code is `0`, `stderr` is empty, and `stdout` prints six `OK ...` summary lines.
- **Verify invalid port rejection on `daedalus ui`.** Run `uv run daedalus ui --port 99999`. Exit code is `1` and `stderr` prints `Invalid --port 99999`.

## Gotchas

- `daedalus validate` defaults to `configs/registry.yaml` only when no config flags are passed; passing `--lora` or `--benchmark` without `--registry` skips cross-reference checks against the registry.
