# Contributing to Daedalus

You do not need a local GPU to work on Daedalus. The Studio UI under `src/daedalus/ui/static/` uses plain HTML, CSS, and vanilla ES modules with no build step. Local 32x32 DDPM sampling runs on CPU, and `--mode mock` exercises Generate, Comparison, and Benchmark flows in seconds.

## Development setup

1. Install [`uv`](https://docs.astral.sh/uv/) and sync the environment:

   ```bash
   git clone https://github.com/mzloe/daedalus.git
   cd daedalus
   uv sync
   ```

2. Enable the repository git hooks if you want local checks to run before commits:

   ```bash
   git config core.hooksPath .githooks
   ```

3. Start the Studio UI locally in mock mode without a GPU Worker:

   ```bash
   uv run daedalus ui --mode mock
   ```

## Local checks and verification

Run the single repository check command before opening a pull request:

```bash
./scripts/check.sh
```

This script runs `ruff`, `mypy`, `node --check`, `node --test` when JavaScript tests exist, offline `pytest`, and `daedalus validate` on all configs.

To verify live access to external assets on Hugging Face Hub and Riot Data Dragon, run the opt-in preflight suite:

```bash
uv run pytest -m live
```

If you change files under `src/daedalus/ui/`, `src/daedalus/runs/`, or `src/daedalus/cli/`, run the full Playwright UI verification script against an isolated state directory and confirm zero browser console or page errors:

```bash
uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-all --state-dir /tmp/daedalus-verify
```

See [`.agents/skills/verify-daedalus/SKILL.md`](.agents/skills/verify-daedalus/SKILL.md) for single-workspace commands, screenshot inspection steps, and cleanup instructions.

## Project conventions

- **Domain language.** Use the canonical terms in [`GLOSSARY.md`](GLOSSARY.md) in code, tests, UI copy, and docs: `Base Model`, `Style Adapter`, `Scratch Checkpoint`, `Noise Schedule`, `Slot`, `Comparison`, `Benchmark`, `Run`, and `Worker`.
- **Coding standards.** Follow [`CODING_STANDARDS.md`](CODING_STANDARDS.md) for review rules on module boundaries, error handling, testing, and documentation.
- **Architecture decisions.** Read [`docs/adr/`](docs/adr/) before changing module boundaries, CLIP metrics, Worker transport, or Studio UI structure. Keep domain logic in pure functions and frozen dataclasses, and keep FastAPI, PyTorch, and disk I/O shells thin.
- **No binary artifacts in git.** Do not commit `.pt` or `.safetensors` files. Publish trained Style Adapter and Scratch Checkpoint files to Hugging Face Hub and register them in [`configs/registry.yaml`](configs/registry.yaml).

## What needs work

### Studio UI and UX overhaul

This is the top priority. The current Studio UI works end to end, but its design and ergonomics need real work. Key gaps include weak visual hierarchy across workspaces, unclear Base Model, Style Adapter, and Slot pickers, cramped or broken layouts on narrow screens, and uneven spacing and contrast. Before editing `src/daedalus/ui/static/`, inspect the saved visual references in [`docs/design/refs/`](docs/design/refs/) and read [`docs/design/studio-ui-reference.md`](docs/design/studio-ui-reference.md) alongside [`docs/adr/0004-studio-ui-layout-and-blind-mode.md`](docs/adr/0004-studio-ui-layout-and-blind-mode.md). Those references give human contributors and AI agents concrete visual targets.

### Larger-n CLIP Benchmark suites

[`configs/benchmark_styles.yaml`](configs/benchmark_styles.yaml) currently uses `n = 5` prompts per Slot. That small sample produces high variance, including a `0.1174` sample standard deviation on `Pokemon (0.8)` style similarity across creature, architecture, and two-person prompts. Adding multi-category suites of 20 to 50 prompts reduces variance and makes prompt-adherence and style-similarity trade-offs statistically tighter.

### New Stage 2 Style Adapters

Train additional SDXL 1.0 LoRA Style Adapters with [`notebooks/stage2_lora_training.ipynb`](notebooks/stage2_lora_training.ipynb). Commit each reference CLIP centroid JSON under [`artifacts/centroids/`](artifacts/centroids/), publish the `.safetensors` file to Hugging Face Hub, and register the Style Adapter with its `trigger_word` in [`configs/registry.yaml`](configs/registry.yaml).

### Stage 1 DDPM training and sampling

Extend [`src/daedalus/ddpm/`](src/daedalus/ddpm/) and the configs under [`configs/`](configs/) with linear versus cosine Noise Schedule comparisons, exponential moving average weights, classifier-free guidance, or 64x64 resolution training and sampling.

### Cross-platform verification and Worker options

Update [`.agents/skills/verify-daedalus/scripts/verify_daedalus.py`](.agents/skills/verify-daedalus/scripts/verify_daedalus.py) to auto-detect Chromium on macOS and Windows instead of assuming Linux `/usr/bin/chromium`. Add optional named Cloudflare Tunnel support alongside Quick Tunnels for exposing a remote Worker, and test Apple Silicon MPS and Windows CUDA setups.
