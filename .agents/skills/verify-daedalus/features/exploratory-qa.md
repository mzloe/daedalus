# Exploratory UI QA Checklist

The automated `drive-all` harness verifies happy-path contracts, while this exploratory clicker checklist codifies the human-style edge-case pass for header clipping, stale error banners, cross-workspace state leaks, Blind Mode reload regressions, and partial-completion recovery.

Run `drive-all` (with `--include-flaky-worker`) first as your baseline, then walk the checklist below after any meaningful UI, routing, or state-management change.

## Baseline Automation First

```bash
export VERIFY_DIR="/tmp/daedalus-verify-$(date +%Y%m%d-%H%M%S)"
uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-all \
  --state-dir "$VERIFY_DIR" \
  --include-flaky-worker
```

Confirm `$VERIFY_DIR/proof/summary.json` reports `"passed": true`, `0` console errors, `0` page errors, and clean PID teardown before starting manual or scripted exploratory clicking.

## 1. Dual Viewports (`1440×900` Desktop + `1024×768` Narrow Laptop)

Inspect every workspace (`Generate`, `Compare`, `Benchmark`, `Scratch DDPM`, `Runs Gallery`, and `Run Inspector`) at both **`1440×900`** and **`1024×768`**:

- **Top bar (`#workspace-header`) clipping & wrapping:** Verify Slot pills (`#header-slot-bar`), `+ Add Slot` (`#add-slot-btn`), compute indicators (`#compare-compute-btn`, `#benchmark-compute-btn`, `#header-ddpm-pill`), and Benchmark suite controls never clip off-screen, overlap each other, or force horizontal page overflow (`document.documentElement.scrollWidth <= window.innerWidth`).
- **Sidebar collapse, `#sidebar-run-search` & bounded non-overlapping docks:** Toggle `#sidebar-toggle` closed and open (confirm `#sidebar-run-search` hides cleanly when collapsed); type queries into `#sidebar-run-search` to filter `#sidebar-recent-runs` live and confirm `Escape` clears the query; verify `#sidebar-recent-runs` scrolls cleanly without pushing the pinned `#worker-status-btn` footer off-screen; verify docked `Generate` (`#generate-feed`), docked `Compare` (`#compare-feed`), and `Scratch DDPM` (`#ddpm-canvas-body`) scroll cleanly above their non-overlapping bottom docks while `#workspace-canvas` locks outer scroll via `:has()` (zero double nested scrollbars).
- **Popovers & modals within viewport:** Open `#generate-model-popover`, `#slot-editor-popover` (including `#slot-popover-trigger-toggle` on adapter Slots), `#generate-settings-popover` (`#generate-trigger-words`), `#composer-settings-popover` (`#composer-trigger-words`), `#worker-modal`, and `#lightbox-modal` at `1024×768` and confirm every primary action button stays inside the viewport without clipping.
- **Bottom-right interruptible toasts (`#toast-container`):** Trigger toasts (Worker add/remove, copy micro-actions, Blind Mode vote, Gallery refresh) and confirm toasts anchor bottom-right, auto-lift above active bottom docks in docked `Generate` / `Compare` / `DDPM`, cap at 1 visible toast, pause dismiss on hover/focus, dismiss on click or `Escape`, and never obscure the active composer submit button or top-bar controls.
- **Multi-column Comparison, natural aspect framing & per-tile micro-actions (4–6 Slots):** Add Slots up to 4–6 in `#header-slot-bar` and inspect `#compare-arena-grid`, `#compare-strips-section`, `#run-slot-grid`, and `#run-slot-grid.is-benchmark-matrix` at both viewports — verify images render at natural `1:1` aspect ratio with zero dark pillar-boxing, per-tile micro-actions (`#generate-copy-prompt-btn`, `#generate-copy-seed-btn`, `#generate-expand-btn` on Generate; `[data-pane-copy-seed]`, `[data-pane-copy-prompt]`, `[data-pane-expand]` on Compare, Blind-Mode safe) align cleanly without crowding titles or leaking hidden Slot identities, and denoising strips remain wide and unclipped.
- **Modular CSS & motion invariants:** Confirm all 9 stylesheets under `src/daedalus/ui/static/css/` load cleanly (`200 OK`), zero `transition: all` declarations exist (`tests/test_frontend_static.py`), keyboard `:focus-visible` outlines remain legible, and `prefers-reduced-motion: reduce` is respected.

## 2. Cross-Workspace Round-Trips

Exercise rapid navigation and state handoffs across workspaces to catch stale state or broken reloads:

- **Reload into Compare from every Run kind:**
  - Open a **Comparison** Run (normal and Blind Mode) in `#run-inspector` → click `#gallery-reload-btn` → confirm prompt, seed, steps, CFG, resolution, denoising strip flag, Slots, and Blind Mode state hydrate accurately into `#view-compare`.
  - Open a **Benchmark** Run in `#run-inspector` → confirm `#gallery-reload-btn` either reloads compatible Slots cleanly into Compare or handles non-comparison parameters gracefully without console errors or corrupted Slot state.
  - Open a **Scratch DDPM** Run in `#run-inspector` → verify Inspector renders checkpoint grids, wide denoising strips, and Lightbox zoom cleanly, `#gallery-reload-btn` stays hidden for `ddpm` Runs, and navigating back to `#nav-ddpm` or `#nav-compare` never leaves stale DDPM Slot configs inside the SDXL Compare bar.
- **Rapid workspace switching:** Switch `Generate` (`#nav-generate`) ↔ `Compare` (`#nav-compare`) ↔ `Benchmark` (`#nav-benchmark`) ↔ `Scratch DDPM` (`#nav-ddpm`) ↔ `Runs Gallery` (`#nav-gallery`) rapidly (including with popovers open and after clicking `+ New Generation` / `#nav-new-generation`). Verify open popovers close on view change, active nav highlights stay in sync, and no stale feed or header bar bleeds into the next workspace.
- **Generate → Compare shortcut:** Configure a Base Model + Style Adapter in `Generate`, click `#generate-compare-shortcut-btn`, and confirm `Compare` activates cleanly with valid Slots.

## 3. Negative, Error, and Recovery States

Verify every failure path degrades gracefully with clear user feedback and recovers cleanly without a page reload:

- **Local CPU with 0 Workers (`--mode local`, no Workers attached):**
  - **Generate (SDXL):** Clicking `#generate-submit` shows an inline notice pointing to Worker Pool or `--mock` without triggering an uncaught error or dead spinner. Switching to a local **Scratch Checkpoint** in `#generate-model-popover` still runs cleanly on Local CPU.
  - **Compare:** Clicking `#composer-submit` displays `#compare-notice-banner` with a working Worker Pool action button and zero `console.error` noise.
  - **Benchmark:** Clicking `#benchmark-run-btn` displays `#benchmark-notice-banner` explaining that a Remote GPU Worker or `--mock` is required, without leaving `#benchmark-progress` stuck in a running state.
- **Invalid Worker URL & authentication errors (`#worker-modal`):**
  - Submit malformed URLs (missing scheme, invalid host) and unreachable URLs → confirm clear inline validation/offline feedback in `#worker-modal`, never crashing the modal or leaking raw bearer tokens.
  - Submit a valid Worker URL with a wrong bearer token → confirm the Worker reports unhealthy/unauthorized (`HTTP 401`), `#worker-status-label` reflects offline status, and fixing/removing the entry restores clean `Local CPU` or `Connected (N)` state.
- **Flaky-Worker partial completion + recovery banner clearing (unified `daedalus.workers` pool):**
  - Automated via `verify_daedalus.py drive-all --state-dir "$VERIFY_DIR" --include-flaky-worker` (proof saved under `$VERIFY_DIR/proof/flaky-worker/`).
  - Verify that when a Worker fails mid-Comparison after completing Slot 1 of 3, Studio saves the `[Partial]` Run on disk (with 1 completed Slot), shows the partial-completion notice in `#compare-notice-banner`, and keeps completed Slots visible.
  - Attach a healthy recovery Worker, reset and run a new 3-Slot Comparison, and confirm all 3 Slots complete and the stale partial/error `#compare-notice-banner` clears automatically.
- **Blind Mode full lifecycle & reload persistence:**
  - Run a 2–3 Slot Blind Mode Comparison: confirm zero real **Style Adapter** names or **Base Model** labels leak anywhere in `#compare-feed` before reveal.
  - Test voting (`#arena-vote-btn-0`), switching vote to `#arena-tie-btn` (`Tie`), clicking `#arena-reveal-btn` (`Reveal`), refreshing the page (`F5`) / re-opening the Run from `#view-gallery`, and confirming the persisted `blind_state` (order, vote/tie, revealed status, winner highlight) matches `manifest.json` on disk.
  - Click `#arena-reset-btn` (`Reset`) and verify Compare returns cleanly to Hero state with no leftover winner badge or stale notice banner.

## 4. Console, Page Errors, and Visual Inspection Gate

Every exploratory pass must enforce all three gates before signing off:

1. **Zero `console.error` messages** in Chromium DevTools / Playwright console listener across every normal, negative, and recovery interaction.
2. **Zero uncaught `pageerror` exceptions** (no unhandled promise rejections or DOM null-dereference errors during rapid switching or partial streams).
3. **Visual inspection of every captured screenshot:** Open every PNG in `$VERIFY_DIR/proof/` directly and verify typography, dark-surface contrast, border alignment, image aspect framing, Lightbox centering, chart legibility, and progressive disclosure. Fix any visual or UX defect found, re-run `drive-all`, and re-inspect the updated screenshots before reporting done.
