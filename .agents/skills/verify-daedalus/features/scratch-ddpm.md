# Scratch DDPM Workspace

Stage 1 from-scratch DDPM/DDIM lab for training milestone **Scratch Checkpoints** via CLI (`daedalus ddpm train`), sampling on CPU (`daedalus ddpm sample`), and comparing 1 to 4 **Scratch Checkpoints** side-by-side live on **Local CPU** or **Remote Worker** (`#ddpm-compute-target`) inside Daedalus Studio with persisted **Runs**, wide denoising progression strips, and zero broken placeholder cards (unavailable local-only checkpoints are tucked under collapsed `#ddpm-unavailable-details`).

## Sub-features

- `ddpm-cli-train-sample` runs `daedalus ddpm train` (supports `--synthetic` + `--base-channels 16` for fast CPU smoke runs) and `daedalus ddpm sample` (writes PNG grids + strips or canonical `--runs-dir` Runs) backed by the unified `DdpmSampler` seam in `src/daedalus/ddpm/sampler.py` (`LocalDdpmSampler`, `MockDdpmSampler`, `RemoteDdpmSampler`, `resolve_ddpm_execution_target`), `checkpoint.py`, `records.py`, and `worker_routes.py`.
- `ddpm-checkpoint-discovery` lists locally available `.pt` files and Hugging Face–hosted **Scratch Checkpoints** via `GET /api/ddpm/checkpoints` into `#ddpm-checkpoint-bar` (`.ddpm-ckpt-pill`) and `#ddpm-checkpoint-cards`, collapsing unavailable local-only entries under `#ddpm-unavailable-details` with zero `Not on Disk` placeholder cards.
- `ddpm-local-and-remote-sampling` drives `#ddpm-seed`, `#ddpm-seed-random`, `#ddpm-steps`, `#ddpm-compute-target` (`Local CPU` | `Remote Worker`), `#ddpm-grid-size` (`2x2` | `4x4`), `#ddpm-capture-strip`, and `#ddpm-run-btn` via `POST /api/ddpm/compare`; Remote Worker sampling dispatches authenticated `POST /v1/ddpm/sample` calls (mounted by `src/daedalus/workers/runtime.py`) through the shared `daedalus.workers` pool (`WorkerPoolStore.post_json`) with automatic failover.
- `ddpm-results-strips-gallery` renders side-by-side natural-aspect PNG grids (`#ddpm-results-grid`) and wide unclipped denoising progression strips (`#ddpm-strips`, clickable for `#lightbox-modal`) inside the bounded flex scroller (`#ddpm-canvas-body`) above the non-overlapping docked `#ddpm-control-bar`, and persists `kind="ddpm"` Runs directly into `#sidebar-recent-runs` and `#view-gallery`.

## How to get to it (user POV)

- Click `Scratch DDPM` (`#nav-ddpm`) in the left sidebar (with `--checkpoints-dir <dir>` for Local CPU `.pt` checkpoints, or a healthy Remote Worker attached in `#worker-modal` for Hugging Face–hosted checkpoints).
- Use `#ddpm-refresh-ckpts-btn` (`Scan`) to rescan local checkpoints or `#ddpm-open-gallery-btn` (`Saved Runs`) to jump to DDPM Runs in Gallery.

## Driving it with verify_daedalus.py

Preconditions:

- Produce at least 2 real local `.pt` **Scratch Checkpoints** in an isolated directory (`$VERIFY_DIR/checkpoints`) via `daedalus ddpm train --synthetic` (or let `drive-all` generate them automatically):
  ```bash
  uv run daedalus ddpm train \
    --config configs/ddpm_fashion_mnist.yaml \
    --device cpu --synthetic --epochs 3 --base-channels 16 --max-batches 2 \
    --output-dir "$VERIFY_DIR/checkpoints"
  ```
- Launch Studio with `--checkpoints-dir "$VERIFY_DIR/checkpoints"` and confirm `doctor` passes:
  ```bash
  uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py launch \
    --state-dir "$VERIFY_DIR" --mode local --seed \
    --checkpoints-dir "$VERIFY_DIR/checkpoints"
  uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py doctor \
    --state-dir "$VERIFY_DIR"
  ```

Run `drive-ddpm` via Playwright/Chromium:

```bash
uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-ddpm \
  --state-dir "$VERIFY_DIR"
```

Expected observable state:
- `#ddpm-checkpoint-bar` shows discovered local `.pt` checkpoints and remotely hosted Hugging Face entries (Pixel Sprites and Fashion-MNIST milestones) without `Not on Disk` placeholder cards (`#ddpm-unavailable-details` stays collapsed).
- Driving `#ddpm-seed`, `#ddpm-steps`, `#ddpm-grid-size`, `#ddpm-capture-strip`, and `#ddpm-run-btn` executes real Local CPU DDIM sampling (`POST /api/ddpm/compare` with `execution_target="cpu"`).
- Attaching a live local `daedalus worker --mock` via `#worker-modal`, switching `#ddpm-compute-target` to `Remote Worker`, and sampling Hugging Face–registered checkpoints executes live Remote Worker DDPM sampling (`POST /v1/ddpm/sample`) and saves a Run with `execution_mode="remote"`.
- `#ddpm-results-grid` displays side-by-side PNG grids (`naturalWidth > 0`) and `#ddpm-strips` displays wide unclipped denoising progression strips (`width > height * 2`), clickable for Lightbox zoom.
- Sidebar Recent Runs and Runs Gallery (`#view-gallery`) automatically include the newly saved `kind="ddpm"` Runs.
- `manifest.json`, `slots/slot_00.png`, `slots/slot_01.png`, and `strips/slot_00_strip.png` exist on disk under `$VERIFY_DIR/runs/<run_id>/`, with zero browser `console.error` or `pageerror` events.
- Visually inspect `ddpm_01_*.png` through `ddpm_06_*.png`, then run `cleanup`.

## Gotchas

- `POST /api/ddpm/compare` supports `execution_target` (`"cpu"`, `"remote"`, or `"auto"`): Local CPU runs `LocalDdpmSampler` against local `.pt` files; Remote Worker runs `RemoteDdpmSampler` via authenticated `POST /v1/ddpm/sample` calls with automatic multi-Worker failover (`WorkerPoolStore.post_json`) so Hugging Face–hosted checkpoints can be sampled on GPU without downloading `.pt` files locally.
- Default `base_channels=64` produces a ~3.91M parameter U-Net; use `--base-channels 16` for fast <5s CPU verification smoke runs.
- Colab T4 Stage 1 training launcher lives in `notebooks/stage1_ddpm_training.ipynb`.
