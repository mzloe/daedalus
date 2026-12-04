# Compare

Compare lets a user build an N-way side-by-side generation across Base Models and weighted Style Adapters sharing one prompt, locked seed, step count, CFG scale, and resolution, with optional Odysseus-style Blind Mode masking Slot labels until Reveal.

## Sub-features

- `compare-controls` exposes Prompt, Base Model, Style Adapters, Blind Mode toggle, Run Comparison button, and collapsed Advanced Settings (negative prompt, seed, steps, CFG, resolution preset, denoising strip toggle).
- `compare-reloaded-params` accepts parameters reloaded from Runs Gallery directly into its controls.
- `compare-live-execution` *(pending Ticket #6)* streams completed Slots and Blind Mode reveal into `#compare-visual-canvas` and persists a new Run.

## How to get to it (user POV)

- Launch `daedalus ui` (Compare is the default initial tab) or click the `Compare` tab.

## Driving it with verify_daedalus.py

Preconditions:

- Daedalus Studio is launched with `--seed` and `verify_daedalus.py doctor --state-dir "$VERIFY_DIR"` reports `healthy: true`.

- **Verify Compare scaffold & reloaded params.** Run `uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-gallery --state-dir "$VERIFY_DIR"`. Verify `01_studio_compare_initial.png` shows the 30/70 Compare workspace with collapsed Advanced Settings, and `05_compare_with_reloaded_params.png` shows the reloaded prompt and seed (`2026`) populated after clicking `Reload Parameters` in Runs Gallery.

## Gotchas

- Live per-Slot inference execution, mock Slot streaming, and Blind Mode Reveal buttons are scheduled for Ticket #6; clicking `Run Comparison` before Ticket #6 lands does not yet generate images. Update this recipe when Ticket #6 lands.
