# Dark-slate 30/70 studio UI layout and Blind Mode comparison

Daedalus's local Gradio UI uses a dark-slate two-column studio layout (30% left control rail, 70% right visual canvas) with collapsible Advanced Settings, a compact top **Worker** Pool status bar, stable element IDs on all interactive controls for automated browser verification, and an optional **Blind Mode** on the Compare tab.

## Design Sources

- **Odysseus** ([`odysseus-dev/odysseus`](https://github.com/odysseus-dev/odysseus)): Dark-first minimalist workspace and **Blind Model Comparison Mode**, where multiple candidate outputs are presented anonymously side-by-side so the evaluator judges quality without label bias before revealing which model produced each result.
- **InvokeAI** & **SwarmUI**: Persistent left control rail paired with a dominant visual canvas and tabbed workspaces, avoiding Gradio's default vertical wall of sliders.
- **Fooocus**: Progressive disclosure — keeping prompt, primary action, and **Slot** selection immediately visible while tucking technical parameters (steps, CFG scale, seed, resolution preset, denoising strip toggle) into a collapsed Advanced Settings accordion.

## Blind Mode Contract

When **Blind Mode** is enabled on a **Comparison**:
1. Completed **Slot** outputs are displayed in a **randomized order** (seeded or freshly shuffled per **Comparison**).
2. Real **Base Model**, **Style Adapter**, and strength labels are hidden behind anonymous tags (`Model A`, `Model B`, `Model C`, ...).
3. The evaluator may optionally select a preferred winner while labels remain hidden.
4. Clicking **Reveal** uncovers the true **Slot** configuration for every tile, highlights the chosen winner (if any), and persists the blind order and pick inside the **Run** manifest.

## Consequences

- Every interactive Gradio control exposes a stable `elem_id` so the project's `verify-daedalus` Playwright/Chromium verification harness can drive tabs, toggle Blind Mode, assert zero browser console errors, and capture visual proof screenshots reliably.
- Blind Mode state lives in pure data (mapping anonymous labels to **Slot** indices) so reveal and persistence behavior is deterministic and easy to inspect.
