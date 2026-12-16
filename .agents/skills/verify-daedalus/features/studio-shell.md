# Studio Shell & Worker Pool

The Studio Shell frames all Daedalus workflows as a full-bleed FastAPI web application styled by 9 modular stylesheets under `src/daedalus/ui/static/css/` (`tokens.css`, `shell.css`, `controls.css`, `generate.css`, `compare.css`, `gallery.css`, `benchmark.css`, `ddpm.css`, `modals.css`, linked directly in `index.html` and mirrored via `@import` in `styles.css`): a collapsible `252px` deep-obsidian left sidebar (`#sidebar`), a slim `52px` context-aware top bar (`#workspace-header`), and a dominant dark charcoal canvas (`#workspace-canvas`, ~82% of desktop width) with a pinned bottom Worker Pool status button (`#worker-status-btn`) opening `#worker-modal`.

## Sub-features

- `shell-sidebar-navigation` switches cleanly across `Generate` (`#nav-generate`, default landing view), `Compare` (`#nav-compare`), `Benchmark` (`#nav-benchmark`), `Scratch DDPM` (`#nav-ddpm`), and `Runs Gallery` (`#nav-gallery`), with `+ New Generation` (`#nav-new-generation`) resetting Generate to hero state and `#sidebar-toggle` collapsing the sidebar.
- `shell-recent-runs` lists recent local and showcase Runs in `#sidebar-recent-runs` with live quick filtering via `#sidebar-run-search` (`filterSidebarRuns` in `ui-helpers.js`; `Escape` clears the active query, empty match renders `No matching runs`, hidden when `#sidebar` is collapsed); clicking any entry opens that Run directly inside `#run-inspector`.
- `shell-worker-modal` displays the live Worker Pool mode dot/label (`Local CPU`, `Mock`, `Connected (N)`, `Workers Offline`, `Local GPU`) in `#worker-status-btn` and header compute buttons (`#compare-compute-btn`, `#benchmark-compute-btn`, `#header-ddpm-pill`) and opens `#worker-modal` for endpoint inspection.
- `shell-bounded-scrollers-and-toasts` locks outer `#workspace-canvas` scroll via `:has()` when docked `Generate` (`#generate-feed`), docked `Compare` (`#compare-feed`), or `Scratch DDPM` (`#ddpm-canvas-body`) uses its own bounded flex scroller above a non-overlapping bottom dock; bottom-right interruptible toasts (`#toast-container`, `showToast` in `state.js`) cap at 1 visible toast, auto-lift above active bottom docks via `:has()`, pause on hover/focus, and dismiss on click or `Escape`.
- `shell-full-bleed-proportions` holds sidebar width ~252px and visual canvas >= 78% of desktop viewport (`1440x900`), with zero `transition: all`, explicit `:focus-visible` outlines, and `@media (prefers-reduced-motion: reduce)` support across all 9 modular CSS files.

## How to get to it (user POV)

- Run `daedalus ui` (or `daedalus ui --mock`) and open the reported local URL in a browser.

## Driving it with verify_daedalus.py

Preconditions:

- Daedalus Studio is launched and `verify_daedalus.py doctor --state-dir "$VERIFY_DIR"` reports `healthy: true`.

- **Verify shell geometry, `#sidebar-run-search`, & Worker modal.** Run `uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-gallery --state-dir "$VERIFY_DIR"`. Verify `00_generate_hero_initial.png` shows the default Generate landing view, `01_compare_hero_initial.png` shows the obsidian sidebar (~252px), slim top header, and dominant center canvas (>= 78% width), `03_worker_pool_modal.png` shows `#worker-modal` cleanly opened from `#worker-status-btn`, and `report.json` confirms `sidebar_run_search_filters_and_clears: true`.

## Gotchas

- See [Worker Pool & Remote GPU Worker](./worker-pool.md) for the live two-Worker registration, health testing, and disconnect failover recipe (`drive-worker`).
