"""Remote multi-Worker failover client for Scratch DDPM sampling (ADR-0003)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import httpx

from daedalus.ddpm.records import (
    DEFAULT_DDPM_WORKER_TIMEOUT_SECONDS,
    DdpmError,
    DdpmSampleOptions,
    DdpmSlotRunInput,
    DdpmWorkerSampleRequest,
    DdpmWorkerSampleResult,
)
from daedalus.ddpm.sampler import parse_grid_spec, save_ddpm_run
from daedalus.ddpm.worker_routes import (
    parse_ddpm_sample_result,
    serialize_ddpm_sample_request,
)
from daedalus.inference.remote import (
    WorkerFailoverEvent,
    WorkerPoolExhaustedError,
    WorkerPoolState,
    post_worker_json_with_failover,
)
from daedalus.runs import RunRecord


def sample_checkpoint_remote(
    pool_state: WorkerPoolState,
    *,
    checkpoint_id: str,
    options: DdpmSampleOptions | None = None,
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
    opts = options or DdpmSampleOptions(
        ddim_steps=ddim_steps,
        seed=seed,
        grid_size=grid_size,
        capture_strip=capture_strip,
        timeout_seconds=timeout_seconds,
    )
    req = DdpmWorkerSampleRequest(
        checkpoint_id=checkpoint_id,
        ddim_steps=opts.ddim_steps,
        seed=opts.seed,
        grid_size=opts.grid_size,
        capture_strip=opts.capture_strip,
    )
    payload = serialize_ddpm_sample_request(req)

    try:
        resp = post_worker_json_with_failover(
            pool_state,
            path="/v1/ddpm/sample",
            payload=payload,
            timeout_seconds=opts.timeout_seconds,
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
    options: DdpmSampleOptions | None = None,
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

    opts = options or DdpmSampleOptions(
        ddim_steps=ddim_steps,
        seed=seed,
        grid_size=grid_size,
        capture_strip=capture_strip,
        timeout_seconds=timeout_seconds,
    )
    rows, cols = parse_grid_spec(opts.grid_size)
    normalized_opts = DdpmSampleOptions(
        ddim_steps=opts.ddim_steps,
        seed=opts.seed,
        grid_size=f"{rows}x{cols}",
        capture_strip=opts.capture_strip,
        strip_frames=opts.strip_frames,
        timeout_seconds=opts.timeout_seconds,
    )

    current_state = pool_state
    results: list[DdpmWorkerSampleResult] = []
    slot_inputs: list[DdpmSlotRunInput] = []

    for ckpt_id in checkpoint_ids:
        res, current_state = sample_checkpoint_remote(
            current_state,
            checkpoint_id=ckpt_id,
            options=normalized_opts,
            client=client,
            client_factory=client_factory,
            on_failover=on_failover,
        )
        results.append(res)
        slot_inputs.append(
            DdpmSlotRunInput(
                checkpoint_id=ckpt_id,
                label=res.label,
                meta=res.meta,
                grid_image=res.grid_image,
                strip_image=res.strip_image,
                elapsed_seconds=res.elapsed_seconds,
                worker_label=res.worker_label,
            )
        )

    record = save_ddpm_run(
        slot_inputs,
        runs_dir=runs_dir,
        options=normalized_opts,
        execution_mode="remote",
        title=title,
        extra_fields=(("compute_target", "remote"),),
    )
    return record, tuple(results), current_state
