---
name: verify-daedalus
description: "Verify the Daedalus dark-slate Gradio Studio UI and CLI against the real running app using Playwright with system /usr/bin/chromium. Reach for this skill after any change to src/daedalus/ui/, src/daedalus/runs/, src/daedalus/cli/, or visual/workflow features."
---

# Verify Daedalus

Daedalus exposes two user surfaces:

1. **Primary surface — Local Gradio Studio UI (`daedalus ui`):** dark-slate 30/70 studio workbench with a compact top Worker Pool status header and four tabs (`Compare`, `Benchmark`, `Scratch DDPM`, `Runs Gallery`).
2. **Secondary surface — `daedalus` CLI:** declarative config validation (`daedalus validate`) plus training, worker, sampling, and benchmark subcommands.

Before driving any feature, read the maintained feature map in [`features/README.md`](features/README.md) and follow the matching feature recipe.

## Launch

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
- Starts `daedalus ui` in its own process group, records PID/port/paths in `$VERIFY_DIR/server.json`, and blocks until both `/config` (returning `"Daedalus Studio"`) and `/` return HTTP `200`.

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
- `http://127.0.0.1:<port>/config` returns HTTP `200` with `title == "Daedalus Studio"`.
- Isolated `runs/` and `runs/showcase/` directories exist and report the expected persisted Run counts.

## Drive

Drive the Studio UI via Playwright against system `/usr/bin/chromium` (`executable_path="/usr/bin/chromium"`), targeting stable `elem_id` selectors and ARIA roles (ADR-0004):

```bash
uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-gallery \
  --state-dir "$VERIFY_DIR"
```

Key stable handles:
- Header & tabs: `#studio-header`, `#header-worker-pool-accordion`, `#studio-tabs`, ARIA tabs `"Compare"`, `"Benchmark"`, `"Scratch DDPM"`, `"Runs Gallery"`
- Compare controls: `#compare-control-rail`, `#compare-visual-canvas`, `#compare-prompt`, `#compare-blind-mode`, `#compare-run-btn`, `#compare-advanced-accordion`, `#compare-seed`, `#compare-steps`, `#compare-guidance-scale`, `#compare-resolution`, `#compare-capture-strip`
- Runs Gallery controls: `#gallery-control-rail`, `#gallery-visual-canvas`, `#gallery-filter-origin`, `#gallery-filter-kind`, `#gallery-filter-search`, `#gallery-refresh-btn`, `#gallery-reload-params-btn`, `#gallery-count-status`, `#gallery-run-select`, `#gallery-run-meta`, `#gallery-reloaded-panel`, `#gallery-canvas-header`, `#gallery-slot-images`, `#gallery-denoising-strips`, `#gallery-benchmark-summary-table`, `#gallery-benchmark-detail-table`, `#gallery-manifest-accordion`

## Evidence

All proof artifacts are written to `$VERIFY_DIR/proof/` (outside the repo, never deleted during cleanup):
- Numbered full-page PNG screenshots capturing both actions and resulting states (`01_studio_compare_initial.png` through `07_runs_gallery_after_disk_refresh.png`).
- `report.json` recording zero browser `console.error` / `pageerror` events, 30/70 bounding-box layout ratio, parameter reload round-trip, and direct on-disk checks (`manifest.json`, PNG files, `benchmark/scores.csv`).

**Visual inspection requirement:** Open and visually inspect every captured PNG screenshot directly after running the harness. Check contrast, alignment, spacing, clipping, image scaling, and progressive disclosure. Fix any visual or UX issues found, then re-run verification before declaring done.

## Cleanup

Always tear down ONLY the PID recorded in `$VERIFY_DIR/server.json` (including after failed runs). Never kill by process name (`pkill gradio` / `pkill python`). Cleanup removes `server.json` and stops the server process group while **preserving `$VERIFY_DIR/proof/` intact**:

```bash
uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py cleanup \
  --state-dir "$VERIFY_DIR"
```

Confirm after cleanup that `$VERIFY_DIR/proof/report.json` and all `.png` screenshots still exist.

## Helpers

- [`.agents/skills/verify-daedalus/scripts/verify_daedalus.py`](scripts/verify_daedalus.py) — executable Python harness providing `launch`, `doctor`, `drive-gallery`, and `cleanup`. Run `uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py --help` for options.

## Feature Map

Keep [`features/README.md`](features/README.md) updated whenever new tabs, CLI commands, or workflows land (follow `maintain-verification-skill`).
