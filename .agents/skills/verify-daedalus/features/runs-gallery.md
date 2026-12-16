# Runs Gallery

Runs Gallery lets a user browse persisted local and committed showcase Runs completely offline in a visual thumbnail grid, filter by origin/kind/search, inspect full-bleed Slot outputs with Lightbox zoom, wide non-clipped denoising strips, CLIP Benchmark tables, and collapsed Manifest JSON, refresh new runs from disk, and reload any Run into Compare.

## Sub-features

- `gallery-visual-grid` lists local and showcase Runs newest-first in `#gallery-grid` with diptych/single thumbnails, origin/kind badges, prompt excerpts, and live count status (`#gallery-count-status`).
- `gallery-filters` filters Runs via `#gallery-origin-filter` (`All | Local | Showcase`), `#gallery-kind-filter` (`All | Comparison | Benchmark | DDPM`), and `#gallery-search`.
- `gallery-run-inspector` displays full Run parameters, side-by-side natural-aspect (`1:1`) Slot output cards (`#run-slot-grid`, or full `prompts × slots` matrix `#run-slot-grid.is-benchmark-matrix` for Benchmark Runs), click-to-zoom `#lightbox-modal`, wide non-clipped denoising progression strips (`#run-strips`), CLIP Benchmark summary bars & tables (`#run-benchmark-section`, `#run-benchmark-bars`, clickable detail-table thumbnails), and collapsed Manifest JSON (`#run-manifest-details`).
- `gallery-reload-into-compare` copies the inspected Comparison or Benchmark Run's prompt, negative prompt, seed, steps, CFG scale, resolution, strip toggle, `Auto trigger words` settings (Run-wide & per-Slot), and Slots into Compare and switches directly to the docked Compare Arena (`#gallery-reload-btn`; hidden on `ddpm` Runs).
- `gallery-disk-refresh` discovers newly persisted Runs on disk when clicking `#gallery-refresh-btn`, updating both `#gallery-grid` and `#sidebar-recent-runs` (searchable live via `#sidebar-run-search`).

## How to get to it (user POV)

- Click `Runs Gallery` (`#nav-gallery`) in the left sidebar, or click any entry in `Recent Runs` (`#sidebar-recent-runs`) to jump straight to its Run Inspector.

## Driving it with verify_daedalus.py

Preconditions:

- Daedalus Studio is launched with `--seed` and `verify_daedalus.py doctor --state-dir "$VERIFY_DIR"` reports `healthy: true` with 3 seeded Runs (2 local, 1 showcase).

- **Run full gallery journey.** Run `uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-gallery --state-dir "$VERIFY_DIR"`. Exit code is `0` and `$VERIFY_DIR/proof/report.json` reports `"passed": true` with zero `console_errors` and zero `page_errors`.
- **Confirm newest-first visual grid.** Captured in `04_runs_gallery_grid.png`.
- **Filter Showcase + inspect strips + Lightbox.** Captured in `05_run_inspector_showcase_strips.png` and `06_run_inspector_lightbox.png`.
- **Reload into Compare.** Captured in `07_compare_reloaded_arena.png`.
- **Inspect Benchmark CLIP scores.** Captured in `08_run_inspector_benchmark_scores.png`.
- **Verify live disk refresh & `#sidebar-run-search`.** Writes a 4th Run directly via `save_run()`, clicks `#gallery-refresh-btn`, confirms 4 Runs appear in `#gallery-grid` and `#sidebar-recent-runs`, verifies `#sidebar-run-search` filters Recent Runs live (including empty state and `Escape` clear), and verifies disk artifacts (`manifest.json`, PNGs, `benchmark/scores.csv`). Captured in `09_runs_gallery_after_disk_refresh.png`.

## Gotchas

- `/api/runs/{run_id}/assets/{asset_path:path}` resolves assets exclusively through `resolve_run_asset`, rejecting path traversal attempts with HTTP `400`.
- `runs/showcase` is nested inside `runs/` by default; `list_runs` excludes the resolved showcase directory when scanning local runs so showcase entries are never double-counted.
- Always visually inspect every screenshot in `$VERIFY_DIR/proof/` after the automated run passes; DOM checks do not catch subtle typography, alignment, or contrast issues.
