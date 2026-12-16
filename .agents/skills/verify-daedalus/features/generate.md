# Generate (Dedicated Single-Image Workspace)

Generate is Daedalus Studio's default single-image workspace (`#nav-generate`, `#view-generate`), separate from side-by-side `Compare`. It provides a unified borderless model picker (`#generate-model-btn` / `#generate-model-popover`) for both prompt-conditioned **SDXL 1.0 + Style Adapters** (including optional 2-adapter blends) and unconditional **From-Scratch DDPM Checkpoints**, paired with an explicit `Local CPU | Remote Worker` compute toggle (`#generate-compute-toggle`), shared composer parameter controls (`src/daedalus/ui/static/js/composer-controls.js`) including `Auto trigger words` (`#generate-trigger-words`), and natural-aspect result framing with per-tile micro-actions.

## Sub-features

- `generate-model-picker` opens `#generate-model-popover` with two distinct sections: **Text-to-Image · SDXL 1.0** (Base Model, Style Adapter presets, strength slider, and collapsed `+ Blend 2nd Style Adapter` disclosure) and **From-Scratch DDPM** (only real locally available or Hugging Face–hosted Scratch Checkpoints — zero broken placeholder cards).
- `generate-compute-toggle` exposes `#generate-compute-toggle` (`Local CPU` | `Remote Worker` with live status dot `#generate-remote-dot`) in `#header-generate-bar`; clicking `Remote Worker` while disconnected opens `#worker-modal`.
- `generate-sdxl-single` runs a 1-Slot `POST /api/compare/run` request with prompt, collapsed `#generate-settings-popover` parameters (including `#generate-trigger-words`, checked by default to prepend active Style Adapter trigger words), optional denoising strip, and a natural-aspect centered single-image output (`#generate-result-img`) inside the bounded flex scroller (`#generate-feed`) with one-click per-tile micro-actions (`#generate-copy-prompt-btn`, `#generate-copy-seed-btn`, `#generate-expand-btn`) and click-to-zoom Lightbox, automatically persisting a 1-Slot Run to disk.
- `generate-ddpm-single` adapts the composer cleanly to `#generate-ddpm-composer` (hiding the unused text prompt box and clearly labeling unconditional sampling from Gaussian noise) and executes a 1-Checkpoint `POST /api/ddpm/compare` request on Local CPU or Remote GPU Worker, rendering `#generate-copy-seed-btn` and `#generate-expand-btn` (keeping `#generate-copy-prompt-btn` hidden for unconditional runs) and persisting a 1-Slot DDPM Run to disk.

## How to get to it (user POV)

- Launch `daedalus ui --mock` (or `daedalus ui --checkpoints-dir <dir>` for Local CPU DDPM) — `Generate` is the default initial view, or click `Generate` (`#nav-generate`) / `+ New Generation` (`#nav-new-generation`) in the left sidebar.

## Driving it with verify_daedalus.py

Preconditions:

- Launch Studio with `--mode mock --seed --checkpoints-dir "$VERIFY_DIR/checkpoints"` (with >= 1 local `.pt` checkpoint for CPU DDPM sampling) and confirm `verify_daedalus.py doctor --state-dir "$VERIFY_DIR"` reports `healthy: true`.

- **Verify single-image SDXL + unconditional Scratch DDPM generation.** Run:
  ```bash
  uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-generate \
    --state-dir "$VERIFY_DIR"
  ```
  Verify:
  - `gen_01_hero_and_model_picker.png` shows the clean Odysseus/Open-WebUI hero with `#generate-model-popover` listing both SDXL Style Adapters and ready/hosted Scratch DDPM checkpoints (zero broken placeholder cards).
  - `gen_02_sdxl_single_result.png` shows a single-image SDXL generation at natural aspect ratio with `#generate-copy-prompt-btn`, `#generate-copy-seed-btn`, `#generate-expand-btn`, and denoising strip persisted as a 1-Slot Run on disk (`generate_report.json` also confirms `generate_trigger_words_default_checked: true` and `generate_micro_actions_visible: true`).
  - `gen_03_ddpm_unconditional_composer.png` shows the composer cleanly adapted to unconditional DDPM sampling (no text prompt box).
  - `gen_04_ddpm_single_result.png` shows a single Scratch DDPM image grid + denoising strip persisted on disk, with zero browser console/page errors.

## Gotchas

- Single-image SDXL uses 1-Slot `POST /api/compare/run` (`blind_mode=false`), while Blind Mode continues to require >= 2 Slots on the dedicated `Compare` page.
- In `--mode local` with 0 Workers configured, submitting an SDXL prompt guards inline (`evaluateSdxlGenerateGuard`) and shows `#generate-notice-banner` (zero HTTP `503` console noise), while switching to a local **Scratch Checkpoint** samples cleanly on Local CPU.
