# Worker Pool & Remote GPU Worker

Daedalus executes live SDXL Comparisons via one or more remote HTTP **Workers** (`daedalus worker`, launched on Colab behind free Cloudflare Quick Tunnels or locally with `--mock`) managed interactively inside the local Studio UI's **Worker Pool** modal (`#worker-modal`) without restarting the app (ADR-0003).

## Sub-features

- `worker-http-auth` starts an authenticated FastAPI Worker (`daedalus worker --mock` or CUDA SDXL, assembled in `src/daedalus/workers/runtime.py` with shared `GpuBackendCache` and slim domain route modules `src/daedalus/inference/worker_routes.py`, `src/daedalus/evaluation/worker_routes.py`, `src/daedalus/ddpm/worker_routes.py`) exposing discrete short-lived HTTP endpoints (`GET /health`, `POST /v1/generate`, `POST /v1/score`, `POST /v1/ddpm/sample`, no SSE per ADR-0003) that reject missing or invalid bearer tokens with HTTP `401`. `POST /v1/generate` honors `apply_trigger_words`, and `POST /v1/score` keeps SDXL resident with single CUDA OOM fallback.
- `worker-pool-modal` lets users add `(url, token, label)` Workers (`#worker-url-input`, `#worker-token-input`, `#worker-label-input`, `#worker-add-btn`), probe live health & latency (`[data-worker-test]`), switch primary Worker in one click (`[data-worker-activate]`), and remove Workers (`[data-worker-remove]`) via `/api/workers` without echoing raw bearer tokens back to the browser.
- `worker-status-pill` updates `#worker-status-btn` (`#worker-status-label` + `#worker-status-dot`) live between `Local CPU` (blue), `Mock` (amber), `Connected (N)` (green), and `Workers Offline` (red).
- `worker-auto-failover` routes per-Slot generation (`RemoteWorkerAdapter` in `src/daedalus/inference/worker_routes.py`), CLIP scoring (`RemoteWorkerClipScorer` in `src/daedalus/evaluation/worker_routes.py`), and Scratch DDPM sampling (`RemoteDdpmSampler` in `src/daedalus/ddpm/sampler.py`) through the unified `daedalus.workers` pool (`WorkerPoolStore.post_json` in `src/daedalus/workers/store.py` + `daedalus.workers.execution` availability probes & per-request failover drainers; legacy `inference/worker.py` and `inference/remote.py` removed), automatically failing over to the next healthy Worker on timeout (`120s` default), connection drop, or `5xx` — preserving already-completed Slots/cells, emitting a `worker_failover` notice banner (`#compare-notice-banner` / `#benchmark-notice-banner`), and persisting the completed (or `[Partial]`, if all Workers exhaust) Run on disk with per-Slot `worker_label`.
- `worker-partial-and-recovery` persists completed Slots as a `[Partial]` Run when the active Worker fails mid-Comparison with no backup (`#compare-notice-banner`), and automatically clears the stale partial/error banner once a healthy recovery Worker completes a subsequent Comparison.
- `colab-launcher-notebook` (`notebooks/colab_worker_tunnel.ipynb`) clones the repo, installs `.[gpu]`, downloads `cloudflared`, launches `daedalus worker`, and prints the ephemeral `https://*.trycloudflare.com` URL and session bearer token.

## How to get to it (user POV)

- Start Studio in Local CPU mode (`daedalus ui --mode local`) and click the pinned `Worker Pool` button (`#worker-status-btn`) at the bottom of the left sidebar.
- Start one or more Workers (`daedalus worker --mock --port 8001 --label "Worker 1"` or `notebooks/colab_worker_tunnel.ipynb`), paste each URL and bearer token into `#worker-modal`, and run Comparisons normally.

## Driving it with verify_daedalus.py

Preconditions:

- Launch Studio in Local CPU mode (`--mode local --seed`) and confirm `verify_daedalus.py doctor --state-dir "$VERIFY_DIR"` reports `healthy: true`.

- **Verify two-Worker registration, live HTTP Compare, and real disconnect failover.** Run:
  ```bash
  uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-worker \
    --state-dir "$VERIFY_DIR"
  ```
  `drive-worker` launches two real local `daedalus worker --mock` processes on ephemeral ports, confirms unauthenticated `GET /health` returns HTTP `401`, adds and tests both Workers in `#worker-modal` (`worker_01_modal_two_connected.png`), executes a live 3-Slot Comparison over real HTTP to Worker 1 (`worker_02_live_comparison_worker1.png`), terminates Worker 1's process to trigger real failover during a second 3-Slot Comparison to Worker 2 (`worker_03_failover_to_worker2.png`), inspects the updated Offline/Primary modal state (`worker_04_modal_after_failover.png`), verifies both remote Runs on disk, and cleanly stops both Worker PIDs while preserving `$VERIFY_DIR/proof/`.
- **Verify mid-Comparison partial save + recovery banner clearing (`--include-flaky-worker`).** Run:
  ```bash
  uv run python .agents/skills/verify-daedalus/scripts/verify_daedalus.py drive-all \
    --state-dir "$VERIFY_DIR" \
    --include-flaky-worker
  ```
  Inspect `$VERIFY_DIR/proof/flaky-worker/flaky_worker_report.json`, `flaky_01_partial_completion.png` (Slot 1 saved in `[Partial]` Run after HTTP `503` on Slot 2, notice shown in `#compare-notice-banner`), and `flaky_02_recovered_clean_banner.png` (3/3 Slots completed on healthy Recovery Worker with `#compare-notice-banner` cleared).

## Gotchas

- Real CUDA SDXL 1.0 inference requires a CUDA GPU and `[gpu]` extras (`uv sync --no-group cpu --extra gpu` / `pip install -e '.[gpu]'`); local verification uses `--mock` Workers over real HTTP sockets to exercise the full auth, serialization, unified `daedalus.workers` pool, UI, and failover paths without GPU hardware.
