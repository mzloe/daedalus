"""Remote multi-Worker failover client for Scratch DDPM sampling (ADR-0003)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import httpx
from PIL import Image

from daedalus.ddpm.checkpoint import format_dataset_label
from daedalus.ddpm.records import DdpmError
from daedalus.ddpm.sampler import parse_grid_spec
from daedalus.ddpm.worker_routes import (
    DdpmWorkerSampleRequest,
    DdpmWorkerSampleResult,
    parse_ddpm_sample_result,
    serialize_ddpm_sample_request,
)
from daedalus.inference.remote import (
    WorkerFailoverEvent,
    WorkerPoolExhaustedError,
    WorkerPoolState,
    post_worker_json_with_failover,
)
from daedalus.runs import (
    RunManifest,
    RunParameters,
    RunRecord,
    RunSlotConfig,
    RunSlotOutput,
    allocate_unique_run_id,
    save_run,
)

DEFAULT_DDPM_WORKER_TIMEOUT_SECONDS = 120.0


def sample_checkpoint_remote(
    pool_state: WorkerPoolState,
    *,
    checkpoint_id: str,
    ddim_steps: int = 50,
    seed: int = 42,
    grid_size: str = "2x2",
    capture_strip: bool = True,
    timeout_seconds: float = DEFAULT_DDPM_WORKER_TIMEOUT_SECONDS,
    client: httpx.Client | None = None,
    client_factory: Callable[[float], httpx.Client] | None = None,
    on_failover: Callable[[WorkerFailoverEvent], None] | None = None,
) -> tuple[DdpmWorkerSampleResult, WorkerPoolState]:
    """Sample one registered Scratch Checkpoint on the remote Worker Pool with failover."""
    req = DdpmWorkerSampleRequest(
        checkpoint_id=checkpoint_id,
        ddim_steps=ddim_steps,
        seed=seed,
        grid_size=grid_size,
        capture_strip=capture_strip,
    )
    payload = serialize_ddpm_sample_request(req)

    try:
        resp = post_worker_json_with_failover(
            pool_state,
            path="/v1/ddpm/sample",
            payload=payload,
            timeout_seconds=timeout_seconds,
            operation_label="DDPM sampling",
            client=client,
            client_factory=client_factory,
            on_failover=on_failover,
        )
    except WorkerPoolExhaustedError as exc:
        raise DdpmError(str(exc)) from exc

    result = parse_ddpm_sample_result(
        resp.data,
        fallback_worker_label=resp.endpoint.label,
    )
    return result, resp.pool_state


def compare_remote_checkpoints_and_save_run(
    checkpoint_ids: Sequence[str],
    *,
    pool_state: WorkerPoolState,
    runs_dir: Path | str,
    ddim_steps: int = 50,
    seed: int = 42,
    grid_size: str = "2x2",
    capture_strip: bool = True,
    title: str | None = None,
    timeout_seconds: float = DEFAULT_DDPM_WORKER_TIMEOUT_SECONDS,
    client: httpx.Client | None = None,
    client_factory: Callable[[float], httpx.Client] | None = None,
    on_failover: Callable[[WorkerFailoverEvent], None] | None = None,
) -> tuple[RunRecord, tuple[DdpmWorkerSampleResult, ...], WorkerPoolState]:
    """Sample 1+ registered Scratch Checkpoints via the Worker Pool and persist a DDPM Run."""
    if not checkpoint_ids:
        raise DdpmError("At least one Scratch Checkpoint is required for DDIM sampling.")

    rows, cols = parse_grid_spec(grid_size)
    current_state = pool_state
    results: list[DdpmWorkerSampleResult] = []
    slot_outputs: list[RunSlotOutput] = []
    slot_images: dict[int, Image.Image] = {}
    slot_strips: dict[int, Image.Image] = {}

    for slot_idx, ckpt_id in enumerate(checkpoint_ids):
        res, current_state = sample_checkpoint_remote(
            current_state,
            checkpoint_id=ckpt_id,
            ddim_steps=ddim_steps,
            seed=seed,
            grid_size=f"{rows}x{cols}",
            capture_strip=capture_strip,
            timeout_seconds=timeout_seconds,
            client=client,
            client_factory=client_factory,
            on_failover=on_failover,
        )
        results.append(res)
        image_rel = f"slots/slot_{slot_idx:02d}.png"
        strip_rel = f"strips/slot_{slot_idx:02d}_strip.png" if res.strip_image is not None else None
        slot_images[slot_idx] = res.grid_image
        if res.strip_image is not None:
            slot_strips[slot_idx] = res.strip_image

        effective_label = res.label.strip() or (
            res.meta.name or f"Epoch {res.meta.epoch} ({res.meta.noise_schedule})"
        )
        slot_outputs.append(
            RunSlotOutput(
                slot=RunSlotConfig(
                    slot_index=slot_idx,
                    label=effective_label,
                    scratch_checkpoint_id=ckpt_id,
                ),
                image_relpath=image_rel,
                strip_relpath=strip_rel,
                elapsed_seconds=round(res.elapsed_seconds, 3),
                worker_label=res.worker_label,
            )
        )

    first_meta = results[0].meta
    now = datetime.now(UTC)
    epochs_label = " vs ".join(f"E{r.meta.epoch}" for r in results)
    unique_datasets = list(dict.fromkeys(r.meta.dataset for r in results))
    datasets_label = " + ".join(format_dataset_label(ds) for ds in unique_datasets)
    resolved_title = (
        title.strip()
        if title and title.strip()
        else f"Scratch DDPM {datasets_label} ({epochs_label})"
    )
    base_runs_dir = Path(runs_dir)
    slug_datasets = "-".join(unique_datasets)
    run_id = allocate_unique_run_id(
        base_runs_dir,
        "ddpm",
        created_at=now,
        slug=f"{slug_datasets}-{epochs_label}",
    )

    prompt_desc = (
        f"Unconditional {first_meta.in_channels}x{first_meta.image_size}x{first_meta.image_size} "
        f"{first_meta.dataset} · {first_meta.noise_schedule} DDIM "
        f"({ddim_steps} steps, {rows}x{cols})"
    )
    manifest = RunManifest(
        run_id=run_id,
        kind="ddpm",
        title=resolved_title,
        created_at=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        parameters=RunParameters(
            prompt=prompt_desc,
            negative_prompt="",
            seed=seed,
            steps=ddim_steps,
            guidance_scale=1.0,
            resolution=first_meta.image_size,
            capture_strip=capture_strip,
            execution_mode="remote",
            extra=(
                ("dataset", first_meta.dataset),
                ("noise_schedule", first_meta.noise_schedule),
                ("grid_size", f"{rows}x{cols}"),
                ("in_channels", str(first_meta.in_channels)),
                ("compute_target", "remote"),
            ),
        ),
        slots=tuple(slot_outputs),
        notes=(
            f"Deterministic remote Worker DDIM comparison across {len(results)} "
            "Scratch Checkpoint(s)."
        ),
    )

    record = save_run(
        manifest,
        runs_dir=base_runs_dir,
        slot_images=slot_images,
        slot_strips=slot_strips if slot_strips else None,
        origin="local",
    )
    return record, tuple(results), current_state
