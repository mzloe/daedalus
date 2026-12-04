# Runs Gallery

Runs Gallery lets a user browse persisted local and committed showcase Runs completely offline, filter by source/kind/search, inspect output images, denoising strips, CLIP Benchmark tables, and manifest metadata, refresh new runs from disk, and reload any Run's parameters into active Studio state and Compare controls.

## Sub-features

- `gallery-list-newest` lists local and showcase Runs unified in newest-first order with live count status.
- `gallery-filter-origin` filters Runs between `All`, `Local`, and `Showcase`.
- `gallery-filter-kind` filters Runs between `All`, `Comparison`, `Benchmark`, and `DDPM`.
- `gallery-preview-assets` previews Slot PNG images, optional denoising strips, Benchmark score tables, and collapsed Manifest JSON.
- `gallery-reload-params` copies the selected Run's prompt, negative prompt, seed, steps, CFG scale, resolution, and strip toggle into visible reloaded-parameter feedback, Studio state, and Compare controls.
- `gallery-disk-refresh` discovers newly persisted Runs on disk when clicking `Refresh Runs`.

## How to get to it (user POV)

- Launch `daedalus ui` and click the `Runs Gallery` tab in the top studio tab bar.

## Driving it with verify_daedalus.py

Preconditions:

- Daedalus Studio is launched with `--seed` and `verify_daedalus.py doctor --state-dir "$VERIFY_DIR"` reports `healthy: true` with 3 seeded Runs (2 local, 1 showcase).

- **Run full gallery journey.** Run `uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-gallery --state-dir "$VERIFY_DIR"`. Exit code is `0` and `$VERIFY_DIR/proof/report.json` reports `"passed": true` with zero `console_errors` and zero `page_errors`.
- **Confirm newest-first initial load.** Harness clicks ARIA tab `"Runs Gallery"`. `#gallery-canvas-header` displays `Scratch DDPM Epoch 15 vs Epoch 50` (newest timestamp), `#gallery-count-status` shows 3 Runs, and all `#gallery-slot-images img` report `naturalWidth > 0`. Captured in `02_runs_gallery_initial.png`.
- **Filter Showcase + inspect denoising strips.** Harness selects `Showcase` in `#gallery-filter-origin`. `#gallery-canvas-header` updates to `Flame Fox: Base vs Pokemon Adapter` with `Showcase` and `Blind Revealed` badges, and `#gallery-denoising-strips img` loads non-zero width images. Captured in `03_runs_gallery_showcase_strip.png`.
- **Reload Parameters.** Harness clicks `#gallery-reload-params-btn`. `#gallery-reloaded-panel [data-reloaded-run-id]` displays `20261203_140000_comparison_flame-fox` and the reloaded prompt/seed/steps/CFG/resolution. Captured in `04_runs_gallery_reloaded_params.png`.
- **Confirm Compare controls synced.** Harness clicks ARIA tab `"Compare"` and expands `#compare-advanced-accordion`. `#compare-prompt textarea` holds the reloaded fox prompt and `#compare-seed input` equals `2026`. Captured in `05_compare_with_reloaded_params.png`.
- **Inspect Benchmark scores.** Harness returns to `Runs Gallery`, sets Origin to `All` and Kind to `Benchmark`. `#gallery-benchmark-summary-table` becomes visible and displays `0.3211` and `0.4348`. Captured in `06_runs_gallery_benchmark_scores.png`.
- **Verify live disk refresh.** Harness writes a 4th Run directly via `save_run()` into `$VERIFY_DIR/runs`, resets Kind to `All`, and clicks `#gallery-refresh-btn`. `#gallery-canvas-header` updates to `Live Disk Refresh Verification` and disk checks confirm `manifest.json`, PNGs, and `benchmark/scores.csv` exist. Captured in `07_runs_gallery_after_disk_refresh.png`.

## Gotchas

- Gradio 6 requires `allowed_paths` to include the resolved `--runs-dir` and `--showcase-dir` or gallery images will fail to serve from `/tmp/...`. `launch_studio` configures both automatically.
- `runs/showcase` is nested inside `runs/` by default; `list_runs` excludes the resolved showcase directory when scanning local runs so showcase entries are never double-counted.
- Always visually inspect every screenshot in `$VERIFY_DIR/proof/` after the automated run passes; DOM checks do not catch clipped labels or low contrast.
