# Full-bleed dark Studio UI shell and Blind Mode comparison

Daedalus's local Studio UI (`daedalus ui`) is a full-bleed dark-obsidian/charcoal single-page web application served directly by FastAPI with clean modular HTML, CSS, and vanilla ES-module JavaScript (zero Node build step, zero Gradio visual chrome). It pairs a collapsible left navigation and Recent Runs sidebar (`252px`, deep obsidian `#0c0d10`) with a slim context-aware top bar (`52px`) and a dominant full-bleed visual canvas (`#17191f`, ~80%+ of desktop viewport), progressive disclosure for generation parameters, a pinned Worker Pool status control (`#worker-status-btn`) in the left sidebar footer, stable element IDs for automated Playwright verification, and Odysseus-style **Blind Mode** comparison.

## Evolution from Gradio

The initial Ticket `#3` scaffold used Gradio Blocks in a 30/70 two-column layout. In practice, Gradio's nested form chrome, horizontal tab bars, and rigid component styling made the Studio feel like a demo form rather than a dedicated AI workbench. Moving to a thin FastAPI shell (`create_studio_app` in `src/daedalus/ui/app.py`) serving static HTML/CSS/ES modules and JSON Run APIs preserves **ADR-0001** (pure immutable domain types and presenters with zero web-framework imports) while giving full control over layout density, image framing, popovers, lightbox inspection, and Blind Mode arena interactions.

## Design Sources

Annotated visual screenshots from these upstream references are archived in [`docs/design/refs/`](../design/refs/) and analyzed in [Studio UI Design References](../design/studio-ui-reference.md).

- **Odysseus** ([`odysseus-dev/odysseus`](https://github.com/odysseus-dev/odysseus)): Deep obsidian collapsible left sidebar with live status indicator, centered minimal landing hero with warm coral accent, unified rounded dark prompt composer with inline controls, and **Blind Model Comparison Mode** (split side-by-side `Model A` / `Model B` panes, per-pane voting footers, and centered `Tie` / `Reveal` / `Reset` controls).
- **Open WebUI**: Slim top bar carrying active Slot/model selector pills (`#header-slot-bar`) and `+ Add Slot`, keeping workspace switching in the left sidebar rather than horizontal tab chrome.
- **Midjourney Web** & **LMArena**: Visual thumbnail grid for Runs Gallery with click-to-inspect detail view, click-to-zoom Lightbox, wide unclipped denoising progression strips, and side-by-side anonymous evaluation.
- **Fooocus**: Progressive disclosure — keeping prompt, Blind Mode toggle, and primary run action immediately visible while tucking Negative Prompt, Locked Seed, Steps, CFG Scale, Resolution (`768px Fast` / `1024px HD`), and Denoising Strip toggle inside a collapsed `Parameters` popover (`#composer-settings-popover`).

## Blind Mode Contract

When **Blind Mode** is enabled on a **Comparison**:
1. Completed **Slot** outputs are displayed in a **randomized order** (seeded or freshly shuffled per **Comparison**).
2. Real **Base Model**, **Style Adapter**, and strength labels are hidden behind anonymous tags (`Model A`, `Model B`, `Model C`, ...).
3. The evaluator may optionally select a preferred winner (or Tie) while labels remain hidden.
4. Clicking **Reveal** uncovers the true **Slot** configuration for every tile, highlights the chosen winner (if any), and persists the blind order and pick inside the **Run** manifest.

## Consequences

- Every primary navigation control, workspace container, composer input, popover, modal, and Runs Gallery inspector surface exposes a stable HTML `id` (`#sidebar`, `#nav-generate`, `#nav-compare`, `#nav-gallery`, `#generate-model-btn`, `#generate-prompt`, `#generate-compute-toggle`, `#header-slot-bar`, `#composer-box`, `#composer-prompt`, `#composer-settings-popover`, `#worker-status-btn`, `#worker-modal`, `#gallery-grid`, `#run-inspector`, `#lightbox-modal`, `#gallery-reload-btn`, etc.) so `.agents/skills/verify-daedalus` can drive real workflows in Chromium and assert zero console errors.
- FastAPI cleanly exposes `/api/health`, `/api/bootstrap`, `/api/runs`, `/api/runs/{run_id}`, and path-traversal-safe `/api/runs/{run_id}/assets/{asset_path:path}`, plus typed router mount hooks (`ddpm`, `compare`, `workers`, `benchmark`) for downstream tickets.
- Blind Mode state remains pure immutable data (`RunBlindState`) so reveal and persistence behavior is deterministic and easy to inspect.
