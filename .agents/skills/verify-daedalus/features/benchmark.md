# Quantitative CLIP Benchmark

## Sub-features

- Declarative Benchmark YAML suite selector (`configs/benchmark_styles.yaml`) resolved into an immutable `BenchmarkPlan` via `plan_benchmark()` (`src/daedalus/evaluation/engine.py`), showing fixed prompts, interactive clickable candidate Slot toggles (`#benchmark-slot-toggle-<idx>`, `#benchmark-select-all-slots`, `#benchmark-change-slots-btn`), `Auto trigger words` toggle (`#benchmark-trigger-words`, checked by default, disabled while running), locked seed, and generation presets.
- Authenticated remote Worker CLIP scoring endpoint (`POST /v1/score` in `src/daedalus/evaluation/worker_routes.py`, mounted by `src/daedalus/workers/runtime.py`, HTTP `401` on missing/invalid bearer token, no SSE per ADR-0003; keeps SDXL resident with single CUDA OOM fallback) and local `--mock` / lazy OpenCLIP scorers.
- CLI execution (`daedalus benchmark --config ... --registry ... --mode {gpu,remote,mock} [--mock] [--slot <label-or-index>] [--max-prompts <N>] [--no-trigger-words] [--worker-url <URL> --worker-token <TOKEN>] [--runs-dir <PATH>]`) backed by `src/daedalus/workers/execution.py` (`resolve_execution_backends`), printing live per-cell progress and a formatted Slot ranking table with sample count `n` and `mean ± std` spread.
- Partial-save exit contract (`EXIT_CODE_PARTIAL_BENCHMARK = 3`): if a Benchmark fails mid-suite (e.g., Worker pool exhausts) after completing `>= 1` cell, `stream_benchmark_and_save_run()` persists a `[Partial]` Benchmark **Run** on disk (`manifest.json`, `benchmark/scores.csv`, `benchmark/scores.json`, completed PNGs), prints the partial ranking table plus `PARTIAL benchmark:` diagnostics to `stderr`, and exits with code **`3`** (exit `0` on full completion; exit `1` on config/startup error or zero completed cells).
- Live streaming NDJSON Benchmark execution in Studio UI (`POST /api/benchmark/run`, zero-DOM state reducer in `src/daedalus/ui/static/js/benchmark-model.js`) with progress strip (`#benchmark-progress`), automatic Worker failover via `WorkerPoolStore.post_json` + `daedalus.workers.execution`, and partial-save preservation (`benchmark_saved` with `partial: true` followed by `error` with `partial_saved: true`, surfaced in `#benchmark-notice-banner`).
- 100% offline interactive Plotly grouped bar chart (`#benchmark-plotly-chart`, bundled `/api/vendor/plotly.min.js`, pure figure builders in `src/daedalus/ui/static/js/benchmark-chart.js`, `±1 std` whiskers) comparing Prompt Accuracy (CLIP Text) vs. Style Match (CLIP Style) per Slot, with a `Bars | Trade-off` view toggle (`#benchmark-chart-mode`).
- Ranked Slot Summary table (`#benchmark-ranking-table`), Per-Prompt Breakdown table (`#benchmark-per-prompt-table`) with Lightbox thumbnails, `scores.csv` / `scores.json` export links, and automatic persistence into Runs Gallery.
- Full Saved Benchmark Run Inspector in Runs Gallery (`#run-slot-grid.is-benchmark-matrix`, `#run-benchmark-bars`, `#run-benchmark-detail-table`) displaying all `prompts × slots` generated images grouped by prompt alongside the summary bar cards and clickable per-prompt Lightbox thumbnails.

## How to get to it (user POV)

1. Click **Benchmark** (`#nav-benchmark`) in the left sidebar.
2. Select a declarative prompt suite in the slim top header (`#benchmark-suite-select`) and review its candidate Slots, `Auto trigger words` toggle (`#benchmark-trigger-words`), and fixed prompts.
3. Click **Run Benchmark** (`#benchmark-run-btn`) while running in `--mock` mode or with a healthy remote GPU Worker connected in Worker Pool.
4. Watch per-prompt progress finish, inspect the interactive Plotly Alignment-vs-Style chart and ranked tables, click any generated thumbnail to open the Lightbox, or click **Inspect Run** to view the saved Benchmark Run in Runs Gallery.

## Driving it with Playwright (`verify_daedalus.py`)

```bash
export VERIFY_DIR="/tmp/daedalus-verify-bench-$(date +%Y%m%d-%H%M%S)"
uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py launch --state-dir "$VERIFY_DIR" --mode mock --seed
uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py doctor --state-dir "$VERIFY_DIR"
uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-benchmark --state-dir "$VERIFY_DIR"
uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py cleanup --state-dir "$VERIFY_DIR"
```

CLI proof (full mock suite, subset flags, `--no-trigger-words`, and remote Worker flags):

```bash
# Full deterministic suite (exit 0)
uv run daedalus benchmark --config configs/benchmark_styles.yaml --registry configs/registry.yaml --mock --runs-dir "$VERIFY_DIR/cli-runs"

# Subset smoke run (--slot + --max-prompts + --no-trigger-words, exit 0)
uv run daedalus benchmark --config configs/benchmark_styles.yaml --registry configs/registry.yaml --mock --slot 0 --slot "Pokemon (0.8)" --max-prompts 2 --no-trigger-words --runs-dir "$VERIFY_DIR/cli-runs"

# Remote Worker mode (repeatable --worker-url / --worker-token for failover; exits 3 if a [Partial] Run is saved after mid-suite failure, 1 if 0 cells complete)
uv run daedalus benchmark --config configs/benchmark_styles.yaml --registry configs/registry.yaml --mode remote --worker-url "http://127.0.0.1:<port>" --worker-token "<token>" --max-prompts 2 --runs-dir "$VERIFY_DIR/cli-runs"
```

Expected observable state:
- Zero browser `console.error` or `pageerror` events.
- `#benchmark-trigger-words` renders visible and checked by default (`benchmark_trigger_words_default_checked: true` in `benchmark_report.json`).
- `#benchmark-plotly-chart.js-plotly-plot svg.main-svg` renders cleanly offline with visible dimensions and unclipped axes/legend/error bars.
- `#benchmark-ranking-table` and `#benchmark-per-prompt-table` display all Slots and prompt cells with tabular numbers (`mean ± std`, `n`).
- Saved Benchmark Run Inspector (`#run-slot-grid.is-benchmark-matrix`) renders all prompt groups (`>= 5` groups, `>= 20` output cards for the full 5×4 suite) and clickable thumbnails in `#run-benchmark-detail-table`.
- Saved Run on disk contains `manifest.json`, `benchmark/scores.csv`, `benchmark/scores.json`, and generated PNGs under `benchmark/images/`.
- CLI returns exit code `0` on full completion, exit code `3` when a `[Partial]` Benchmark Run is preserved after mid-suite failure, and exit code `1` on invalid flags/configs or zero completed cells.

## Gotchas

- Launching Studio in `--mode local` with no connected remote Workers intentionally displays an inline guidance banner (`#benchmark-notice-banner`) instead of failing; attach a healthy Worker via `#worker-modal` or launch with `--mode mock`.
- Real GPU OpenCLIP scoring requires installing `[gpu]` extras (`uv sync --no-group cpu --extra gpu` / `open-clip-torch`) on Colab/CUDA; `--mock` exercises the exact same streaming, aggregation, Plotly, and persistence seams on CPU laptops.
- Active Style Adapter `trigger_word`s are automatically injected during image generation by default (`apply_slot_trigger_words`), and can be turned off via `#benchmark-trigger-words` in Studio or `--no-trigger-words` in CLI; CLIP text alignment always scores against the raw neutral suite prompt.
