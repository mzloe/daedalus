# Daedalus verification map

This directory is the maintained source for verifying the user-facing behavior of Daedalus. Read this index before driving the app, then follow the matching feature recipe.

## Baseline preconditions

- **Fast full-suite pass (`drive-all`):** Run `uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-all --state-dir "$VERIFY_DIR"` (add `--include-flaky-worker` to include partial-completion & banner-recovery testing). It generates disposable synthetic Stage 1 Scratch Checkpoints inside `$VERIFY_DIR/checkpoints`, launches isolated `local` and `mock` Studio servers on ephemeral ports, runs `doctor` + all 6 drives, writes a combined `$VERIFY_DIR/proof/summary.json`, and tears down only its own PIDs while preserving `$VERIFY_DIR/proof/`.
- **Targeted single-feature pass:** Launch Daedalus Studio on an ephemeral `127.0.0.1` port with a disposable `--state-dir` outside the repository (for example `/tmp/daedalus-verify-<run_id>`), pass `--seed`, and run `verify_daedalus.py doctor --state-dir "$VERIFY_DIR"` requiring `healthy: true`, `api_status: "ok"`, `app_title: "Daedalus Studio"`, and `/usr/bin/chromium` present.
- Never drive an instance that was not started by the current verification run.

## Driving conventions

- Prefer stable HTML `id` selectors (`#sidebar`, `#nav-gallery`, `#composer-prompt`, `#run-inspector`, `#lightbox-modal`, etc.) over coordinates or fragile DOM indices.
- Assert zero browser `console.error` messages and zero uncaught `pageerror` exceptions on every browser journey.
- Verify on-disk side effects (`manifest.json`, PNG assets, `benchmark/scores.csv`) alongside UI state.
- Visually inspect every captured PNG screenshot for layout, contrast, clipping, image framing, and hierarchy issues.
- Stop only the PID started by this run during cleanup. Never remove proof artifacts in `$VERIFY_DIR/proof/`.

## Proof and skip reporting

- Capture both the user action and the resulting state, not only a final static screen.
- UI proof includes PNG screenshots and `$VERIFY_DIR/proof/report.json`.
- CLI proof includes the exact command, stdout, stderr, and exit code.
- Report any unreachable or not-yet-implemented path honestly in `Gotchas` with its concrete prerequisite; never weaken a journey to fake a pass.

## Features

- [Generate](./generate.md) covers the dedicated single-image generation workspace (`#nav-generate`), unified borderless SDXL + Scratch DDPM model picker, clear `Local CPU | Remote Worker` compute toggle, `Auto trigger words` toggle (`#generate-trigger-words`), 1-Slot SDXL generation with per-tile micro-actions (`#generate-copy-prompt-btn`, `#generate-copy-seed-btn`, `#generate-expand-btn`), unconditional 1-Checkpoint DDPM sampling, and automatic Run persistence.
- [Studio Shell & Worker Pool](./studio-shell.md) covers the full-bleed FastAPI dark obsidian/charcoal layout (9 modular CSS files under `src/daedalus/ui/static/css/`), collapsible left sidebar with `#sidebar-run-search` quick filter and Recent Runs history, bounded non-overlapping flex scrollers, bottom-right interruptible toasts (`#toast-container`), pinned Worker Pool status modal, header compute indicators, and workspace switching.
- [Worker Pool & Remote GPU Worker](./worker-pool.md) covers `daedalus worker` (`daedalus.workers.runtime` + domain `worker_routes.py` modules) bearer-token HTTP endpoints (`GET /health`, `POST /v1/generate`, `POST /v1/score`, `POST /v1/ddpm/sample`), the unified `daedalus.workers` pool (`WorkerPoolStore.post_json`) & `daedalus.workers.execution` backend resolution, `/api/workers` CRUD/health probing, interactive `#worker-modal`, live multi-Worker dispatch, disconnect failover, `--include-flaky-worker` partial-completion & recovery, and `notebooks/colab_worker_tunnel.ipynb`.
- [Compare](./compare.md) covers the redesigned borderless model selector strip (`#header-slot-bar`), streamlined Slot editor with quick style presets, 2-adapter blend disclosure, & per-Slot `#slot-popover-trigger-toggle` override, Run-wide `#composer-trigger-words`, live streaming N-way Comparison execution (`/api/compare/run`), Blind-Mode-safe per-pane micro-actions (`data-pane-copy-seed`, `data-pane-copy-prompt`, `data-pane-expand`), optional denoising progression strips, Odysseus-style Blind Mode voting & Reveal persistence (`/api/compare/{run_id}/blind`), Local CPU inline guard handling, and reloaded Runs.
- [Quantitative CLIP Benchmark](./benchmark.md) covers `daedalus benchmark` (including `--slot`, `--max-prompts`, `--no-trigger-words`, remote Worker flags, and exit code `3` on `[Partial]` Benchmark save), immutable `BenchmarkPlan` (`plan_benchmark`), Worker `POST /v1/score`, streaming `/api/benchmark/run`, `#benchmark-trigger-words`, offline Plotly `Bars | Trade-off` charts (`benchmark-chart.js`), ranked `mean ± std` tables, CSV/JSON exports, and Run persistence.
- [Scratch DDPM](./scratch-ddpm.md) covers Stage 1 `daedalus ddpm train` / `daedalus ddpm sample`, the unified `DdpmSampler` seam (`LocalDdpmSampler` / `RemoteDdpmSampler`), `/api/ddpm` checkpoint discovery (with unavailable local-only checkpoints collapsed), live Local CPU & Remote Worker DDIM sampling (`#ddpm-compute-target`), bounded flex scrolling above the docked control bar, wide denoising progression strips, Lightbox zoom, and automatic Run persistence into Runs Gallery.
- [Runs Gallery](./runs-gallery.md) covers offline visual grid browsing across local and showcase Runs, origin/kind/search filtering, Run Inspector (natural-aspect Slot images, full `prompts × slots` Benchmark matrix, Lightbox zoom, wide denoising strips, CLIP Benchmark tables, collapsed Manifest JSON), Reload into Compare, and live disk refresh.
- [CLI Config Validation & Repo Checks](./cli-validate.md) covers `./scripts/check.sh` (dynamic `configs/*.yaml` globbing, `ruff`, `mypy`, `node --check`, `node --test tests/js/*.test.mjs`, `pytest` including modular CSS & zero `transition: all` invariants in `tests/test_frontend_static.py`) and `daedalus validate` on valid and invalid YAML registries and configs.
- [Exploratory UI QA Checklist](./exploratory-qa.md) covers the dual-viewport (`1440×900` + `1024×768`), cross-workspace round-trip, negative/error/recovery (including `--include-flaky-worker` partial completion & stale-banner clearing, Blind Mode vote/Tie/reveal/reset persistence), `#sidebar-run-search`, bottom-right interruptible toasts, bounded non-overlapping docks, zero `transition: all`, and visual-inspection QA pass.
