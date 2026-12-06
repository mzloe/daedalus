# Scratch DDPM Workspace

Stage 1 from-scratch DDPM/DDIM lab for training milestone **Scratch Checkpoints** via CLI (`daedalus ddpm train`), sampling on CPU (`daedalus ddpm sample`), and comparing 1 to 4 **Scratch Checkpoints** side-by-side live on **Local CPU** or **Remote GPU Worker** (`#ddpm-compute-target`) inside Daedalus Studio with persisted **Runs**, wide denoising progression strips, and zero broken placeholder cards (unavailable local-only checkpoints are tucked under collapsed `#ddpm-unavailable-details`).

## Source entry points

- Core math, U-Net, trainer, checkpoint I/O, pure routing policy, CPU DDIM sampler, Worker IO/mock sampler, and Remote Worker DDPM transport: `src/daedalus/ddpm/` (`schedule.py`, `unet.py`, `datasets.py`, `checkpoint.py`, `routing.py`, `trainer.py`, `sampler.py`, `worker_io.py`, `worker_routes.py`, `remote.py`)
- CLI subcommands: `src/daedalus/cli/main.py` (`daedalus ddpm train`, `daedalus ddpm sample`)
- FastAPI router: `src/daedalus/ui/routers/ddpm.py` (`GET /api/ddpm/checkpoints`, `POST /api/ddpm/compare`) mounted at `/api/ddpm` in `src/daedalus/ui/app.py`
- Studio SPA workspace: `src/daedalus/ui/static/js/ddpm.js`, `#header-ddpm-bar`, `#view-ddpm`, `#ddpm-workspace` in `src/daedalus/ui/static/index.html`
- Colab T4 Stage 1 launcher: `notebooks/stage1_ddpm_training.ipynb`

## Stable selectors

- Header checkpoint bar & actions: `#header-ddpm-bar`, `#ddpm-checkpoint-bar`, `.ddpm-ckpt-pill`, `#header-ddpm-pill`, `#ddpm-refresh-ckpts-btn`, `#ddpm-open-gallery-btn`
- Canvas overview & live results: `#view-ddpm`, `#ddpm-workspace`, `#ddpm-canvas-body`, `#ddpm-checkpoint-cards`, `#ddpm-unavailable-details`, `#ddpm-run-header`, `#ddpm-results-grid`, `#ddpm-strips-section`, `#ddpm-strips`, `#ddpm-inspect-run-btn`
- Bottom-docked Odysseus-style control bar: `#ddpm-control-bar`, `#ddpm-seed`, `#ddpm-seed-random`, `#ddpm-steps`, `#ddpm-steps-value`, `#ddpm-compute-target`, `#ddpm-grid-size`, `#ddpm-capture-strip`, `#ddpm-selected-count`, `#ddpm-run-status`, `#ddpm-reset-btn`, `#ddpm-run-btn`

## Verification recipe

1. Produce at least 2 real local `.pt` **Scratch Checkpoints** in an isolated directory (e.g. `$VERIFY_DIR/checkpoints`) via `daedalus ddpm train --synthetic`:
   ```bash
   uv run daedalus ddpm train \
     --config configs/ddpm_fashion_mnist.yaml \
     --device cpu --synthetic --epochs 3 --base-channels 16 --max-batches 2 \
     --output-dir "$VERIFY_DIR/checkpoints"
   ```
2. Launch Studio with `--checkpoints-dir "$VERIFY_DIR/checkpoints"` and verify `doctor` passes:
   ```bash
   uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py launch \
     --state-dir "$VERIFY_DIR" --mode local --seed \
     --checkpoints-dir "$VERIFY_DIR/checkpoints"
   uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py doctor \
     --state-dir "$VERIFY_DIR"
   ```
3. Run `drive-ddpm` via Playwright/Chromium:
   ```bash
   uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-ddpm \
     --state-dir "$VERIFY_DIR"
   ```
   Confirms:
   - `#ddpm-checkpoint-bar` shows discovered local `.pt` checkpoints and remotely hosted Hugging Face entries (4 Pixel Sprites + 4 Fashion-MNIST milestones) without broken `Not on Disk` placeholder cards (any unavailable local-only checkpoints are tucked inside collapsed `#ddpm-unavailable-details`).
   - Driving `#ddpm-seed`, `#ddpm-steps`, `#ddpm-grid-size`, `#ddpm-capture-strip`, and clicking `#ddpm-run-btn` executes real Local CPU DDIM sampling (`POST /api/ddpm/compare` with `execution_target="cpu"`).
   - Attaching a live local `daedalus worker --mock` via `#worker-modal`, switching `#ddpm-compute-target` to `Remote Worker`, and sampling Hugging Face–registered checkpoints executes live Remote Worker DDPM sampling (`POST /v1/ddpm/sample`) and saves a Run with `execution_mode="remote"`.
   - `#ddpm-results-grid` displays side-by-side PNG grids (`naturalWidth > 0`) and `#ddpm-strips` displays wide unclipped denoising progression strips (`width > height * 2`), clickable for Lightbox zoom.
   - Sidebar Recent Runs and Runs Gallery (`#view-gallery`) automatically include the newly saved `kind="ddpm"` Runs.
   - `manifest.json`, `slots/slot_00.png`, `slots/slot_01.png`, and `strips/slot_00_strip.png` exist on disk under `$VERIFY_DIR/runs/<run_id>/`.
   - Zero browser `console.error` and zero uncaught `pageerror` events.
4. Visually inspect all captured screenshots (`ddpm_01_*.png` through `ddpm_06_*.png`) and run `cleanup` to stop only the launched PID.

## Gotchas

- `POST /api/ddpm/compare` supports `execution_target` (`"cpu"`, `"remote"`, or `"auto"`): Local CPU runs against local `.pt` files; Remote Worker sends authenticated `POST /v1/ddpm/sample` calls with automatic multi-Worker failover so Hugging Face–hosted checkpoints can be sampled on Colab GPU without downloading `.pt` files locally.
- Default `base_channels=64` produces a ~3.91M parameter U-Net; use `--base-channels 16` for fast <5s CPU verification smoke runs.
