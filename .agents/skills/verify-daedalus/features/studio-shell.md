# Studio Shell & Worker Pool Header

The Studio Shell frames all Daedalus workflows in a dark-slate two-column layout (30% left control rail, 70% right visual canvas) beneath a compact Worker Pool status header, with progressive disclosure keeping technical parameters tucked inside collapsed Advanced Settings accordions.

## Sub-features

- `shell-header-status` displays brand identity, registry/run counts, and the active Worker Pool status pill (`Local CPU`, `Mock`, `Connected`, or `Local GPU`).
- `shell-two-column-ratio` renders the left control rail (~30% width) side-by-side with the right visual canvas (~70% width) on desktop viewports (`1440x900`).
- `shell-progressive-disclosure` keeps `Advanced Settings` and `Worker Pool Connection` accordions collapsed on initial load.
- `shell-tabs` switches cleanly across `Compare`, `Benchmark`, `Scratch DDPM`, and `Runs Gallery`.

## How to get to it (user POV)

- Run `daedalus ui` (or `daedalus ui --mock`) and open the reported local URL in a browser.

## Driving it with verify_daedalus.py

Preconditions:

- Daedalus Studio is launched and `verify_daedalus.py doctor --state-dir "$VERIFY_DIR"` reports `healthy: true`.

- **Verify header & layout.** Run `uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-gallery --state-dir "$VERIFY_DIR"`. `#studio-header` renders `"Daedalus Studio"` and the active status pill, `#compare-control-rail` and `#compare-visual-canvas` share the same horizontal row (`delta y < 20px`) with rail width ratio between `0.22` and `0.38`, and `#compare-seed` is hidden until `#compare-advanced-accordion` is opened. Captured in `01_studio_compare_initial.png`.

## Gotchas

- Headless Chromium defaults to `prefers-color-scheme: light` unless dark mode is enforced; Daedalus forces dark-slate styling via both `FORCE_DARK_JS` and CSS custom properties so visual captures match the real dark-slate experience.
- Remote Worker Pool HTTP health checks and failover buttons wire into `#header-worker-pool-accordion` in Ticket #7.
