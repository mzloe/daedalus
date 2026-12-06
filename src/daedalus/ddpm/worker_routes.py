"""Authenticated Worker HTTP endpoint (`POST /v1/ddpm/sample`) and boundary codecs.

Follows ADR-0001 and ADR-0003:
- Discrete short-lived HTTP POST per Scratch Checkpoint (no SSE, safe under Cloudflare tunnels).
- Strict boundary validation on both incoming requests and Worker responses.
- Delegates checkpoint path resolution / HF Hub download IO and mock sampling to `worker_io.py`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, cast

import torch
from fastapi import APIRouter, Body, HTTPException
from PIL import Image

from daedalus.ddpm.records import (
    DdpmError,
    DdpmWorkerSampleRequest,
    DdpmWorkerSampleResult,
    ScratchCheckpointMeta,
)
from daedalus.ddpm.sampler import parse_grid_spec, sample_checkpoint
from daedalus.ddpm.worker_io import resolve_worker_checkpoint_path, sample_checkpoint_mock
from daedalus.registry import (
    ChannelCount,
    NoiseScheduleKind,
    Registry,
    ScratchCheckpoint,
    find_scratch_checkpoint,
)
from daedalus.workers.codec import decode_image_base64_png, encode_image_base64_png

_VALID_SCHEDULES: frozenset[str] = frozenset({"linear", "cosine"})


def serialize_ddpm_sample_request(request: DdpmWorkerSampleRequest) -> dict[str, object]:
    """Serialize a DdpmWorkerSampleRequest into JSON for Worker `POST /v1/ddpm/sample`."""
    return {
        "checkpoint_id": request.checkpoint_id,
        "ddim_steps": int(request.ddim_steps),
        "seed": int(request.seed),
        "grid_size": request.grid_size,
        "capture_strip": bool(request.capture_strip),
    }


def parse_ddpm_sample_request(
    raw: Mapping[str, Any],
    registry: Registry,
) -> tuple[DdpmWorkerSampleRequest, ScratchCheckpoint]:
    """Parse and validate an incoming Worker `/v1/ddpm/sample` JSON payload."""
    if not isinstance(raw, Mapping):
        raise DdpmError("DDPM Worker sample payload must be a JSON object.")

    ckpt_id = raw.get("checkpoint_id")
    if not isinstance(ckpt_id, str) or not ckpt_id.strip():
        raise DdpmError("checkpoint_id must be a non-empty string.")
    cleaned_id = ckpt_id.strip()

    entry = find_scratch_checkpoint(registry, cleaned_id)
    if entry is None:
        raise DdpmError(f"Unknown Scratch Checkpoint '{cleaned_id}' in Worker Registry.")

    raw_steps = raw.get("ddim_steps", 50)
    if (
        isinstance(raw_steps, bool)
        or not isinstance(raw_steps, int)
        or not (1 <= raw_steps <= 1000)
    ):
        raise DdpmError(f"ddim_steps must be an integer in [1, 1000], got {raw_steps!r}.")

    raw_seed = raw.get("seed", 42)
    if isinstance(raw_seed, bool) or not isinstance(raw_seed, int) or raw_seed < 0:
        raise DdpmError(f"seed must be a non-negative integer, got {raw_seed!r}.")

    raw_grid = raw.get("grid_size", "2x2")
    if not isinstance(raw_grid, str) or not raw_grid.strip():
        raise DdpmError("grid_size must be a string like '2x2' or '4x4'.")
    rows, cols = parse_grid_spec(raw_grid)

    raw_strip = raw.get("capture_strip", True)
    if not isinstance(raw_strip, bool):
        raise DdpmError("capture_strip must be a boolean.")

    req = DdpmWorkerSampleRequest(
        checkpoint_id=cleaned_id,
        ddim_steps=raw_steps,
        seed=raw_seed,
        grid_size=f"{rows}x{cols}",
        capture_strip=raw_strip,
    )
    return req, entry


def serialize_ddpm_sample_result(result: DdpmWorkerSampleResult) -> dict[str, object]:
    """Encode a DdpmWorkerSampleResult into JSON with base64 PNGs for HTTP transport."""
    return {
        "checkpoint_id": result.checkpoint_id,
        "label": result.label,
        "grid_png_b64": encode_image_base64_png(result.grid_image),
        "strip_png_b64": (
            encode_image_base64_png(result.strip_image) if result.strip_image is not None else None
        ),
        "elapsed_seconds": round(float(result.elapsed_seconds), 3),
        "worker_label": result.worker_label,
        "device": result.device,
        "metadata": {
            "in_channels": int(result.meta.in_channels),
            "image_size": int(result.meta.image_size),
            "base_channels": int(result.meta.base_channels),
            "noise_schedule": result.meta.noise_schedule,
            "timesteps": int(result.meta.timesteps),
            "epoch": int(result.meta.epoch),
            "dataset": result.meta.dataset,
            "loss": None if result.meta.loss is None else round(float(result.meta.loss), 6),
            "name": result.meta.name,
        },
    }


def _require_strict_int(raw_meta: Mapping[str, Any], key: str) -> int:
    val = raw_meta.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        raise DdpmError(f"Worker DDPM metadata '{key}' must be an integer, got {val!r}.")
    return val


def parse_ddpm_sample_result(
    payload: Mapping[str, Any],
    *,
    fallback_worker_label: str,
) -> DdpmWorkerSampleResult:
    """Decode and strictly validate a Worker `/v1/ddpm/sample` JSON response."""
    if not isinstance(payload, Mapping):
        raise DdpmError("Worker DDPM response must be a JSON object.")

    ckpt_id = payload.get("checkpoint_id")
    if not isinstance(ckpt_id, str) or not ckpt_id.strip():
        raise DdpmError("Worker DDPM response missing checkpoint_id.")

    label = payload.get("label")
    label_str = label.strip() if isinstance(label, str) and label.strip() else ckpt_id.strip()

    grid_b64 = payload.get("grid_png_b64")
    if not isinstance(grid_b64, str) or not grid_b64.strip():
        raise DdpmError("Worker DDPM response missing grid_png_b64.")
    try:
        grid_image = decode_image_base64_png(grid_b64)
    except ValueError as exc:
        raise DdpmError(str(exc)) from exc

    strip_b64 = payload.get("strip_png_b64")
    strip_image: Image.Image | None = None
    if strip_b64 is not None:
        if not isinstance(strip_b64, str):
            raise DdpmError("Worker DDPM response 'strip_png_b64' must be a string or null.")
        if strip_b64.strip():
            try:
                strip_image = decode_image_base64_png(strip_b64)
            except ValueError as exc:
                raise DdpmError(str(exc)) from exc

    raw_meta = payload.get("metadata")
    if not isinstance(raw_meta, Mapping):
        raise DdpmError("Worker DDPM response missing metadata object.")

    in_ch_raw = _require_strict_int(raw_meta, "in_channels")
    if in_ch_raw not in (1, 3):
        raise DdpmError(f"Worker DDPM metadata 'in_channels' must be 1 or 3, got {in_ch_raw}.")
    image_size = _require_strict_int(raw_meta, "image_size")
    if image_size < 8:
        raise DdpmError(f"Worker DDPM metadata 'image_size' must be >= 8, got {image_size}.")
    base_channels = _require_strict_int(raw_meta, "base_channels")
    if base_channels < 4:
        raise DdpmError(
            f"Worker DDPM metadata 'base_channels' must be >= 4, got {base_channels}."
        )
    timesteps = _require_strict_int(raw_meta, "timesteps")
    if timesteps < 2:
        raise DdpmError(f"Worker DDPM metadata 'timesteps' must be >= 2, got {timesteps}.")
    epoch = _require_strict_int(raw_meta, "epoch")
    if epoch < 0:
        raise DdpmError(f"Worker DDPM metadata 'epoch' must be >= 0, got {epoch}.")

    schedule_raw = raw_meta.get("noise_schedule")
    if not isinstance(schedule_raw, str) or schedule_raw not in _VALID_SCHEDULES:
        raise DdpmError(
            f"Worker DDPM metadata 'noise_schedule' must be 'linear' or 'cosine', "
            f"got {schedule_raw!r}."
        )

    dataset_raw = raw_meta.get("dataset")
    if not isinstance(dataset_raw, str) or not dataset_raw.strip():
        raise DdpmError("Worker DDPM metadata 'dataset' must be a non-empty string.")

    loss_raw = raw_meta.get("loss")
    loss_val: float | None = None
    if loss_raw is not None:
        if (
            isinstance(loss_raw, bool)
            or not isinstance(loss_raw, (int, float))
            or not math.isfinite(float(loss_raw))
        ):
            raise DdpmError(
                f"Worker DDPM metadata 'loss' must be a finite number or null, got {loss_raw!r}."
            )
        loss_val = float(loss_raw)

    name_raw = raw_meta.get("name", label_str)
    name_str = name_raw.strip() if isinstance(name_raw, str) and name_raw.strip() else label_str

    meta = ScratchCheckpointMeta(
        in_channels=cast(ChannelCount, in_ch_raw),
        image_size=image_size,
        base_channels=base_channels,
        noise_schedule=cast(NoiseScheduleKind, schedule_raw),
        timesteps=timesteps,
        epoch=epoch,
        dataset=dataset_raw.strip(),
        loss=loss_val,
        name=name_str,
    )

    elapsed_raw = payload.get("elapsed_seconds", 0.0)
    if (
        isinstance(elapsed_raw, bool)
        or not isinstance(elapsed_raw, (int, float))
        or not math.isfinite(float(elapsed_raw))
    ):
        raise DdpmError(f"Worker DDPM response 'elapsed_seconds' invalid: {elapsed_raw!r}.")
    elapsed = float(elapsed_raw)

    worker_label_raw = payload.get("worker_label")
    worker_label = (
        worker_label_raw.strip()
        if isinstance(worker_label_raw, str) and worker_label_raw.strip()
        else fallback_worker_label
    )
    device_raw = payload.get("device")
    device = device_raw.strip() if isinstance(device_raw, str) and device_raw.strip() else "remote"

    return DdpmWorkerSampleResult(
        checkpoint_id=ckpt_id.strip(),
        label=label_str,
        meta=meta,
        grid_image=grid_image,
        strip_image=strip_image,
        elapsed_seconds=round(max(0.0, elapsed), 3),
        worker_label=worker_label,
        device=device,
    )


def create_ddpm_worker_router(
    *,
    registry: Registry,
    mock: bool = False,
    worker_label: str = "worker",
    base_dir: Path | None = None,
) -> APIRouter:
    """Build the FastAPI router mounted at `/v1` on the authenticated remote GPU Worker."""
    router = APIRouter(tags=["worker-ddpm"])

    @router.post("/ddpm/sample")
    def worker_ddpm_sample(
        payload: Annotated[dict[str, Any], Body()],
    ) -> dict[str, object]:
        try:
            req, entry = parse_ddpm_sample_request(payload, registry)
        except DdpmError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if mock:
            result = sample_checkpoint_mock(
                entry,
                ddim_steps=req.ddim_steps,
                seed=req.seed,
                grid_size=req.grid_size,
                capture_strip=req.capture_strip,
                worker_label=worker_label,
            )
            return serialize_ddpm_sample_result(result)

        try:
            ckpt_path = resolve_worker_checkpoint_path(entry, base_dir=base_dir)
            rows, cols = parse_grid_spec(req.grid_size)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            sampled = sample_checkpoint(
                ckpt_path,
                ddim_steps=req.ddim_steps,
                seed=req.seed,
                grid_rows=rows,
                grid_cols=cols,
                capture_strip=req.capture_strip,
                device=device,
            )
        except DdpmError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Worker DDPM sampling failed for '{entry.id}': {exc}",
            ) from exc

        result = DdpmWorkerSampleResult(
            checkpoint_id=entry.id,
            label=entry.name,
            meta=sampled.checkpoint_meta,
            grid_image=sampled.grid_image,
            strip_image=sampled.strip_image,
            elapsed_seconds=sampled.elapsed_seconds,
            worker_label=worker_label,
            device=device,
        )
        return serialize_ddpm_sample_result(result)

    return router
