# Compare

Compare lets a user configure N active Comparison Slots in the top bar and compare Base Models and weighted Style Adapters side-by-side under a shared prompt, locked seed, step count, CFG scale, and resolution, with optional Odysseus-style Blind Mode masking Slot labels until Reveal.

## Sub-features

- `compare-slot-pills` renders active Comparison Slots (`#header-slot-bar`) and `+ Add Slot` (`#add-slot-btn`); clicking a pill opens `#slot-editor-popover` to adjust Base Model, primary/secondary Style Adapters & strengths, or remove a Slot.
- `compare-hero-composer` renders the centered Daedalus landing hero, clickable starter prompt chips, synced Blind Mode toggles (`#composer-blind-toggle` & `#composer-blind-pill`), and `#composer-box` with collapsed `#composer-settings-popover`.
- `compare-reloaded-arena` accepts parameters and Slots reloaded from Runs Gallery, transitioning to the docked arena view (`#compare-feed` above sticky `#composer-box`) with split Slot panes and Blind Mode Vote/Reveal/Reset controls.
- `compare-live-execution` *(pending Ticket #6)* dispatches per-Slot inference via `/api/compare`, streams completed outputs, and persists a new Run.

## How to get to it (user POV)

- Launch `daedalus ui` (Compare is the initial default view) or click `Compare` / `+ New Comparison` in the left sidebar.

## Driving it with verify_daedalus.py

Preconditions:

- Daedalus Studio is launched with `--seed` and `verify_daedalus.py doctor --state-dir "$VERIFY_DIR"` reports `healthy: true`.

- **Verify hero, Blind Mode sync, Parameters popover & Reloaded Arena.** Run `uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-gallery --state-dir "$VERIFY_DIR"`. Verify `01_compare_hero_initial.png` shows the centered hero with 3 Slot pills and collapsed Parameters popover, `02_compare_blind_and_params_popover.png` shows Blind Mode synced and `#composer-settings-popover` fully within viewport, and `07_compare_reloaded_arena.png` shows the docked Compare Arena with the reloaded Flame Fox prompt and seed `2026`.

## Gotchas

- Live per-Slot inference execution, mock Slot streaming, and persistent Blind Mode Reveal writes are scheduled for Ticket #6 (`/api/compare`). Update this recipe when Ticket #6 lands.
