# Contributing to Daedalus

Thanks for your interest in contributing. You do not need a local GPU to work on Daedalus: the Studio UI (`src/daedalus/ui/static/`) is plain HTML, CSS, and ES modules with no build step, 32x32 DDPM sampling runs on CPU, and `--mode mock` exercises Compare, Generate, and Benchmark flows locally in seconds.

## Development setup

1. Install [`uv`](https://docs.astral.sh/uv/) and sync the environment:

   ```bash
   git clone https://github.com/mzloe/daedalus.git
   cd daedalus
   uv sync
   ```

2. Run the Studio UI locally in mock mode to test changes without a GPU Worker:

   ```bash
   uv run daedalus ui --mode mock
   ```

## Before opening a pull request

Run the full check suite locally:

```bash
uv run pytest
uv run ruff check . .agents/skills/verify-daedalus/scripts/verify_daedalus.py
uv run mypy src tests
uv run daedalus validate
node --check src/daedalus/ui/static/js/*.js
```

If you change anything under `src/daedalus/ui/`, `src/daedalus/runs/`, or `src/daedalus/cli/`, also run the Playwright verification harness documented in [`.agents/skills/verify-daedalus/SKILL.md`](.agents/skills/verify-daedalus/SKILL.md) against an isolated state directory and confirm zero browser console or page errors.

## Project conventions

- **Domain language:** Use the canonical terms in [`GLOSSARY.md`](GLOSSARY.md) (`Base Model`, `Style Adapter`, `Scratch Checkpoint`, `Noise Schedule`, `Slot`, `Comparison`, `Benchmark`, `Run`, `Worker`) in code, tests, UI copy, and docs.
- **Architecture decisions:** Check [`docs/adr/`](docs/adr/) before changing module seams, metrics, Worker transport, or UI structure. Keep domain logic in pure functions and frozen dataclasses, and keep FastAPI, PyTorch, and disk I/O shells thin.
- **No heavy binaries in git:** Do not commit `.pt` or `.safetensors` checkpoints. Publish trained weights to Hugging Face Hub and register them in [`configs/registry.yaml`](configs/registry.yaml).

## Good places to start

- **Add a Style Adapter:** Train a rank-16 SDXL LoRA with [`notebooks/stage2_lora_training.ipynb`](notebooks/stage2_lora_training.ipynb), commit its reference CLIP centroid JSON under `artifacts/centroids/`, and add an entry with its `trigger_word` to [`configs/registry.yaml`](configs/registry.yaml).
- **Add a Benchmark prompt suite:** Copy [`configs/benchmark_styles.yaml`](configs/benchmark_styles.yaml) to test new subjects (for example portraits, interiors, or line art) at larger sample sizes.
- **Experiment with Stage 1 DDPM:** Compare linear and cosine noise schedules in [`configs/ddpm_fashion_mnist.yaml`](configs/ddpm_fashion_mnist.yaml), or add EMA weights or classifier-free guidance under [`src/daedalus/ddpm/`](src/daedalus/ddpm/).
