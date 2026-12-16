---
name: verify-daedalus
description: "Verify the Daedalus full-bleed FastAPI Studio UI and CLI against the live running app using Playwright with system /usr/bin/chromium. Reach for this skill after any change to src/daedalus/ui/, src/daedalus/runs/, src/daedalus/cli/, src/daedalus/workers/, or visual/workflow features."
---

# Verify Daedalus

Daedalus exposes two user surfaces:

1. **Primary surface — Local FastAPI Studio UI (`daedalus ui`):** full-bleed dark-obsidian/charcoal SPA backed by 9 modular stylesheets (`src/daedalus/ui/static/css/*.css`), with a collapsible left sidebar (navigation, `#sidebar-run-search` quick filter, Recent Runs history, pinned Worker Pool status button), slim context header (active Comparison Slot pills or Gallery filters), bounded non-overlapping flex scrollers above docked Prompt Composers with collapsed `Parameters` popovers and `Auto trigger words` toggles, per-tile micro-actions, bottom-right interruptible toasts, and a visual Runs Gallery with Run Inspector & Lightbox.
2. **Secondary surface — `daedalus` CLI:** declarative config validation (`daedalus validate`) plus training, worker, sampling, and benchmark subcommands.

Before driving any feature, read the maintained feature map in [`features/README.md`](features/README.md) and follow the matching feature recipe (or [`features/exploratory-qa.md`](features/exploratory-qa.md) for cross-workspace, dual-viewport, and negative/recovery QA).

## One-Command Full Verification (`drive-all`)

For end-to-end verification across all 6 Studio journeys in a single command (zero repo pollution, automatic synthetic DDPM checkpoints, isolated `local` + `mock` Studio instances on ephemeral ports, combined `summary.json`, and guaranteed PID-scoped teardown):

```bash
export VERIFY_DIR="/tmp/daedalus-verify-$(date +%Y%m%d-%H%M%S)"
uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-all \
  --state-dir "$VERIFY_DIR"
```

Add `--include-flaky-worker` to also run the flaky-Worker partial-completion + recovery banner-clearing drive:

```bash
uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-all \
  --state-dir "$VERIFY_DIR" \
  --include-flaky-worker
```

What `drive-all` does:
- Generates tiny deterministic synthetic Stage 1 Scratch Checkpoints inside `$VERIFY_DIR/checkpoints` (zero tracked or untracked files added to the repo).
- Launches an isolated `local` Studio server (`$VERIFY_DIR/local`) and an isolated `mock` Studio server (`$VERIFY_DIR/mock`) on ephemeral ports, and runs `doctor` on both.
- Runs all 6 drives (`drive-gallery`, `drive-ddpm`, `drive-worker` on `local`; `drive-generate`, `drive-compare`, `drive-benchmark` on `mock`), plus `drive-flaky-worker` when `--include-flaky-worker` is set, clearing the Worker Pool between local drives so each starts clean.
- Always stops ONLY the PIDs it launched inside a `finally:` block while preserving `$VERIFY_DIR/proof/` intact.
- Writes a single combined `$VERIFY_DIR/proof/summary.json` summarizing every drive (`passed`, `console_errors`, `page_errors`, `screenshot_count`, `report_path`) and exits non-zero if any drive fails or logs any console/page error.

## Launch (Single-Feature Targeted Verification)

Always launch an isolated verification instance with its own ephemeral port and disposable `--state-dir` outside the git repository so concurrent runs never collide or pollute the working tree:

```bash
export VERIFY_DIR="/tmp/daedalus-verify-$(date +%Y%m%d-%H%M%S)"
uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py launch \
  --state-dir "$VERIFY_DIR" \
  --mode local \
  --seed
```

What `launch` does:
- Picks a free ephemeral TCP port on `127.0.0.1` (`--port 0`).
- Creates isolated `$VERIFY_DIR/runs`, `$VERIFY_DIR/runs/showcase`, and `$VERIFY_DIR/proof`.
- Seeds three representative Runs (a Showcase Comparison with denoising strips and revealed Blind Mode, a Local CLIP Benchmark with CSV/JSON tables, and a Local Scratch DDPM Run).
- Starts `daedalus ui` in its own process group, records PID/port/paths in `$VERIFY_DIR/server.json`, and blocks until both `/api/health` (returning `status == "ok"` and `title == "Daedalus Studio"`) and `/` return HTTP `200`.

Never drive an existing Studio instance that was not launched for this verification run.

## Doctor

Run the read-only health check before driving (and immediately if anything behaves unexpectedly):

```bash
uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py doctor \
  --state-dir "$VERIFY_DIR"
```

`doctor` confirms:
- The PID recorded in `server.json` is alive.
- System `/usr/bin/chromium` is present.
- `http://127.0.0.1:<port>/api/health` returns HTTP `200` with `status == "ok"` and `title == "Daedalus Studio"`.
- Isolated `runs/` and `runs/showcase/` directories exist and report the expected persisted Run counts.

## Drive

Drive the Studio UI via Playwright against system `/usr/bin/chromium` (`executable_path="/usr/bin/chromium"`), targeting stable HTML IDs (ADR-0004):

```bash
# Dedicated Single-Image Generation (SDXL 1-Slot + unconditional Scratch DDPM; requires --mode mock + --checkpoints-dir):
uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-generate \
  --state-dir "$VERIFY_DIR"

# Gallery, Shell, Inspector, Reload & Disk Refresh:
uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-gallery \
  --state-dir "$VERIFY_DIR"

# Live Scratch DDPM CPU + Remote Worker comparison (requires local checkpoints via --checkpoints-dir):
uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-ddpm \
  --state-dir "$VERIFY_DIR"

# Live N-way Compare (3-Slot blend, denoising strips, Blind Mode vote/reveal & persistence; requires --mode mock):
uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-compare \
  --state-dir "$VERIFY_DIR"

# Live Remote Worker Pool (two real local Workers, HTTP 401 auth, live Compare & real disconnect failover; uses --mode local):
uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-worker \
  --state-dir "$VERIFY_DIR"

# Live Quantitative CLIP Benchmark (offline Plotly chart, ranking tables, CSV/JSON artifacts; requires --mode mock):
uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-benchmark \
  --state-dir "$VERIFY_DIR"
```

Key stable handles:
- Sidebar & shell: `#sidebar`, `#sidebar-toggle`, `#nav-new-generation`, `#nav-generate`, `#nav-compare`, `#nav-benchmark`, `#nav-ddpm`, `#nav-gallery`, `#sidebar-run-search`, `#sidebar-recent-runs`, `#worker-status-btn`, `#worker-status-label`, `#worker-status-dot`, `#worker-modal`, `#worker-endpoints-list`, `#worker-add-form`, `#worker-url-input`, `#worker-token-input`, `#worker-label-input`, `#worker-add-btn`, `#workspace-header`, `#workspace-canvas`, `#toast-container`
- Generate workspace: `#header-generate-bar`, `#generate-model-btn`, `#generate-model-popover`, `#generate-compare-shortcut-btn`, `#generate-compute-toggle`, `#view-generate`, `#generate-hero`, `#generate-notice-banner`, `#generate-feed`, `#generate-result-img`, `#generate-copy-prompt-btn`, `#generate-copy-seed-btn`, `#generate-expand-btn`, `#generate-strips-section`, `#generate-reset-btn`, `#generate-sdxl-composer`, `#generate-prompt`, `#generate-settings-btn`, `#generate-settings-popover`, `#generate-trigger-words`, `#generate-submit`, `#generate-ddpm-composer`, `#gen-ddpm-seed`, `#gen-ddpm-steps`, `#gen-ddpm-grid-size`, `#gen-ddpm-strip`, `#generate-ddpm-submit`
- Compare controls: `#view-compare`, `#header-slot-bar`, `#add-slot-btn`, `#compare-compute-btn`, `#header-shuffle-btn`, `#slot-editor-popover`, `#slot-blend-toggle`, `#slot-popover-trigger-toggle`, `#compare-feed`, `#compare-arena-grid`, `[data-pane-copy-seed]`, `[data-pane-copy-prompt]`, `[data-pane-expand]`, `#compare-strips-section`, `#compare-notice-banner`, `#arena-vote-btn-0`, `#arena-tie-btn`, `#arena-reveal-btn`, `#arena-reset-btn`, `#composer-box`, `#composer-prompt`, `#composer-blind-toggle`, `#composer-blind-pill`, `#composer-settings-btn`, `#composer-settings-popover`, `#param-negative-prompt`, `#param-seed`, `#param-steps`, `#param-cfg`, `#param-resolution`, `#param-denoising-strip`, `#composer-trigger-words`, `#composer-submit`
- Benchmark workspace: `#header-benchmark-bar`, `#benchmark-suite-select`, `#benchmark-suite-pills`, `#benchmark-compute-btn`, `#benchmark-run-btn`, `#benchmark-open-gallery-btn`, `#view-benchmark`, `#benchmark-notice-banner`, `#benchmark-progress`, `#benchmark-progress-bar`, `#benchmark-trigger-words`, `#benchmark-overview`, `#benchmark-slot-toggle-0`, `#benchmark-select-all-slots`, `#benchmark-change-slots-btn`, `#benchmark-results`, `#benchmark-chart-mode`, `#benchmark-plotly-chart`, `#benchmark-ranking-table`, `#benchmark-per-prompt-table`, `#benchmark-csv-link`, `#benchmark-json-link`, `#benchmark-inspect-saved-btn`
- Scratch DDPM workspace: `#header-ddpm-bar`, `#ddpm-checkpoint-bar`, `#header-ddpm-pill`, `#ddpm-refresh-ckpts-btn`, `#ddpm-open-gallery-btn`, `#view-ddpm`, `#ddpm-workspace`, `#ddpm-canvas-body`, `#ddpm-checkpoint-cards`, `#ddpm-unavailable-details`, `#ddpm-results-grid`, `#ddpm-strips-section`, `#ddpm-strips`, `#ddpm-control-bar`, `#ddpm-seed`, `#ddpm-seed-random`, `#ddpm-steps`, `#ddpm-compute-target`, `#ddpm-grid-size`, `#ddpm-capture-strip`, `#ddpm-run-btn`
- Runs Gallery & Inspector: `#view-gallery`, `#gallery-origin-filter`, `#gallery-kind-filter`, `#gallery-search`, `#gallery-refresh-btn`, `#gallery-count-status`, `#gallery-grid`, `#run-inspector`, `#inspector-back-btn`, `#gallery-reload-btn`, `#run-slot-grid`, `#run-strips`, `#run-benchmark-section`, `#run-benchmark-bars`, `#run-benchmark-summary-table`, `#run-benchmark-detail-table`, `#run-manifest-details`, `#lightbox-modal`

## Evidence

All proof artifacts are written to `$VERIFY_DIR/proof/` (outside the repo, never deleted during cleanup):
- When running `drive-all`: a combined `$VERIFY_DIR/proof/summary.json` plus per-drive subdirectories (`gallery/`, `ddpm/`, `worker/`, `generate/`, `compare/`, `benchmark/`, and optionally `flaky-worker/`) containing numbered PNG screenshots and each drive's JSON report.
- When running individual drives: numbered PNG screenshots capturing both actions and resulting states (e.g. `00_generate_hero_initial.png` through `09_runs_gallery_after_disk_refresh.png`) and the drive's JSON report (`report.json`, `ddpm_report.json`, etc.) recording zero browser `console.error` / `pageerror` events, full-bleed sidebar/canvas geometry, Blind Mode & Parameters popover sync, Worker Pool modal, Lightbox zoom, Reload-into-Compare round-trip, Benchmark CLIP score display, and direct on-disk checks (`manifest.json`, PNG files, `benchmark/scores.csv`, `benchmark/scores.json`).

**Visual inspection requirement:** Open and visually inspect captured PNG screenshots directly after running the harness, and consult [`features/exploratory-qa.md`](features/exploratory-qa.md) for dual-viewport (`1440×900` + `1024×768`), cross-workspace round-trip, and negative/recovery checks. Fix any visual or UX issues found, then re-run verification before declaring done.

## Cleanup

Always tear down ONLY the PIDs recorded in `$VERIFY_DIR/server.json` (and any lingering Worker PIDs in `$VERIFY_DIR/workers.json`, including after failed runs). Never kill by process name (`pkill uvicorn` / `pkill python`). Cleanup removes `server.json` / `workers.json` and stops the launched process groups while **preserving `$VERIFY_DIR/proof/` intact**:

```bash
uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py cleanup \
  --state-dir "$VERIFY_DIR"
```

Confirm after cleanup that the drive report (`$VERIFY_DIR/proof/summary.json`, `report.json`, or `<drive>_report.json`) and all `.png` screenshots still exist.

## Helpers

- [`.agents/skills/verify-daedalus/scripts/verify_daedalus.py`](scripts/verify_daedalus.py) — executable Python harness providing `drive-all`, `launch`, `doctor`, `drive-generate`, `drive-gallery`, `drive-ddpm`, `drive-compare`, `drive-worker`, `drive-benchmark`, and `cleanup`. Run `uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py --help` for options.
- [`features/exploratory-qa.md`](features/exploratory-qa.md) — Exploratory UI QA checklist covering dual viewports, cross-workspace round-trips, negative/error/recovery states, and visual inspection gates.

## Feature Map

Keep [`features/README.md`](features/README.md) updated whenever new workspaces, CLI commands, or workflows land (follow `maintain-verification-skill`).
