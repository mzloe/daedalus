# Compare

Compare lets a user configure 2 to N active Comparison Slots in the top bar (bare Base Model, single weighted Style Adapter in `0.0–1.0`, or a 2-Style-Adapter blend, with optional per-Slot trigger-word overrides) and execute live side-by-side Comparisons under a shared prompt, negative prompt, locked seed, step count, CFG scale, `Auto trigger words` default, and resolution preset (`768px Fast` / `1024px HD`), with optional denoising progression strips, automatic Run persistence, and Odysseus-style Blind Mode (ADR-0004). Zero-DOM state transitions live in `src/daedalus/ui/static/js/compare-model.js` and shared composer bindings in `src/daedalus/ui/static/js/composer-controls.js`.

## Sub-features

- `compare-slot-pills` renders sleek borderless model selector tabs separated by subtle `vs` dividers inside `#header-slot-bar` plus `+ Add Slot` (`#add-slot-btn`) and live compute status (`#compare-compute-btn`); clicking any model tab opens `#slot-editor-popover` with quick style preset chips, primary adapter + strength slider (`0.0–1.0`), collapsible `#slot-blend-details` (`#slot-blend-toggle`) for a 2-adapter blend, per-Slot `#slot-popover-trigger-toggle` override (shown when active Style Adapter(s) define trigger words; inherits `#composer-trigger-words` unless toggled), or Slot removal (enforcing at least 2 Slots on Compare; single-image generation lives on `#nav-generate`).
- `compare-hero-composer` renders the centered Daedalus landing hero, clickable starter prompt chips, synced Blind Mode toggles (`#composer-blind-toggle` & `#composer-blind-pill`), inline notice banner (`#compare-notice-banner` for Local CPU guidance or validation errors), and `#composer-box` with collapsed `#composer-settings-popover` (including `#composer-trigger-words`, checked by default).
- `compare-live-execution` dispatches `POST /api/compare/run` (NDJSON streaming `plan`, `slot_started`, `worker_failover`, `slot_completed`, `run_saved` with `partial` / `completed_slots` metadata, `error`), transitions from hero to the bounded flex scroller (`#compare-feed`) above the non-overlapping docked composer, streams each Slot's natural-aspect PNG inside `#compare-arena-grid` with compact Blind-Mode-safe per-pane header micro-actions (`[data-pane-copy-seed]`, `[data-pane-copy-prompt]`, `[data-pane-expand]`) and optional denoising progression strips (`#compare-strips-section`, clickable for Lightbox zoom), and automatically persists the completed (or `[Partial]`) Run to disk while refreshing the sidebar Recent Runs & Runs Gallery immediately.
- `compare-blind-mode` masks Slot identities behind randomized `Model A`, `Model B`, `Model C`, ... labels (`data-blind-masked="true"`) with full-width per-pane `#arena-vote-btn-<idx>` buttons and centered `#arena-tie-btn` / `#arena-reveal-btn` / `#arena-reset-btn`; voting stays masked while persisting via `POST /api/compare/{run_id}/blind`, and clicking Reveal uncovers every true Slot config, highlights `.arena-pane.is-winner`, and persists the revealed state + blind order + winner to `manifest.json`.
- `compare-reloaded-arena` accepts parameters (including Run-wide & per-Slot `apply_trigger_words`), Slots, strips, and Blind Mode state reloaded from Runs Gallery into the docked Compare Arena.

## How to get to it (user POV)

- Launch `daedalus ui --mock` for instant deterministic zero-GPU live Comparisons (or `daedalus ui` in Local CPU mode to verify the inline Worker Pool / `--mock` notice), then click `Compare` (`#nav-compare`) in the left sidebar.

## Driving it with verify_daedalus.py

Preconditions:

- For live Comparisons: launch with `--mode mock --seed` and confirm `verify_daedalus.py doctor --state-dir "$VERIFY_DIR"` reports `healthy: true`.
- For Gallery reload & shell checks: `--mode local --seed` also works with `drive-gallery`.

- **Verify live 3-Slot Comparison (with 2-adapter blend, trigger-word toggles, per-pane micro-actions & denoising strips) + Blind Mode before/after Reveal.** Run:
  ```bash
  uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-compare \
    --state-dir "$VERIFY_DIR"
  ```
  Verify:
  - `01_compare_slot_blend_editor.png` shows Slot 3 configured as a 2-adapter blend (`Pokemon · 0.6 + LoL Splash · 0.5`) with `[0.0, 1.0]` strength sliders and `#slot-popover-trigger-toggle` visible (`compare_report.json` confirms `slot_popover_trigger_toggle_works: true` and `composer_trigger_words_default_checked: true`).
  - `02_compare_normal_3slot_arena.png` & `03_compare_normal_denoising_strips.png` show 3 visually distinct streamed artwork PNGs with per-pane `[data-pane-copy-seed]`, `[data-pane-copy-prompt]`, and `[data-pane-expand]` micro-actions (`compare_pane_micro_actions_rendered: true`) and 3 horizontal `t=1000 → t=0` denoising strips, plus immediate sidebar Recent Runs refresh.
  - `04_compare_blind_before_reveal.png` shows anonymous `Model A`, `Model B`, `Model C` panes with zero leaked real adapter names, `✓ Picked Model A` selected while still masked, and `Tie` / `👁 Reveal` / `↻ Reset` controls.
  - `05_compare_blind_after_reveal.png` shows true Slot identities revealed, the chosen winner pane highlighted (`.is-winner` + `★ Winner`), and persisted `blind_state` verified in `manifest.json` on disk.
  - `06_runs_gallery_with_live_comparisons.png` shows both new Runs persisted and browsable in Runs Gallery.
- **Verify hero, Parameters popover & Reloaded Arena.** Run `uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-gallery --state-dir "$VERIFY_DIR"`.

## Gotchas

- In Local CPU mode (`daedalus ui` without `--mock` and 0 Workers configured), clicking `#composer-submit` guards inline (`evaluateCompareGuard`) and renders `#compare-notice-banner` with a `Worker Pool` action button and zero `console.error` noise; direct `POST /api/compare/run` API requests reject with HTTP `503`.
