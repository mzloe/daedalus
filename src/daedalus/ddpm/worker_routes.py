"""Authenticated Worker HTTP endpoint (`POST /v1/ddpm/sample`) for remote Scratch DDPM sampling.

Follows ADR-0001 and ADR-0003:
- Discrete short-lived HTTP POST per Scratch Checkpoint (no SSE, safe under Cloudflare tunnels).
- Downloads Hugging Face Hub `.pt` checkpoints on demand (cached by `huggingface_hub`) or reads
  local/Google Drive paths on the Worker host, then samples on CUDA GPU when available (else CPU).
- Deterministic `--mock` path allows full remote HTTP + failover testing without GPU or `.pt` files.
"""

from __future__ import annotations

import hashlib
import importlib
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, cast

import torch
from fastapi import APIRouter, Body, HTTPException
from PIL import Image

from daedalus.ddpm.records import DdpmError, ScratchCheckpointMeta
from daedalus.ddpm.sampler import (
    parse_grid_spec,
    render_denoising_strip,
    sample_checkpoint,
    tensor_to_pil_grid,
)
from daedalus.inference.worker import decode_image_base64_png, encode_image_base64_png
from daedalus.registry import (
    ChannelCount,
    NoiseScheduleKind,
    Registry,
    ScratchCheckpoint,
    find_scratch_checkpoint,
)


@dataclass(frozen=True)
class DdpmWorkerSampleRequest:
    """Validated discrete request for sampling one registered Scratch Checkpoint on a Worker."""

    checkpoint_id: str
    ddim_steps: int = 50
    seed: int = 42
    grid_size: str = "2x2"
    capture_strip: bool = True


@dataclass(frozen=True)
class DdpmWorkerSampleResult:
    """Immutable decoded output returned by a Worker `/v1/ddpm/sample` call."""

    checkpoint_id: str
    label: str
    meta: ScratchCheckpointMeta
    grid_image: Image.Image
    strip_image: Image.Image | None
    elapsed_seconds: float
    worker_label: str
    device: str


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
            "loss": round(float(result.meta.loss), 6),
            "name": result.meta.name,
        },
    }


def parse_ddpm_sample_result(
    payload: Mapping[str, Any],
    *,
    fallback_worker_label: str,
) -> DdpmWorkerSampleResult:
    """Decode and validate a Worker `/v1/ddpm/sample` JSON response into immutable domain types."""
    if not isinstance(payload, Mapping):
        raise DdpmError("Worker DDPM response must be a JSON object.")

    ckpt_id = payload.get("checkpoint_id")
    if not isinstance(ckpt_id, str) or not ckpt_id.strip():
        raise DdpmError("Worker DDPM response missing checkpoint_id.")

    label = payload.get("label")
    label_str = label.strip() if isinstance(label, str) and label.strip() else ckpt_id

    grid_b64 = payload.get("grid_png_b64")
    if not isinstance(grid_b64, str) or not grid_b64.strip():
        raise DdpmError("Worker DDPM response missing grid_png_b64.")
    grid_image = decode_image_base64_png(grid_b64)

    strip_b64 = payload.get("strip_png_b64")
    strip_image: Image.Image | None = None
    if isinstance(strip_b64, str) and strip_b64.strip():
        strip_image = decode_image_base64_png(strip_b64)

    raw_meta = payload.get("metadata")
    if not isinstance(raw_meta, Mapping):
        raise DdpmError("Worker DDPM response missing metadata object.")

    in_ch_raw = int(raw_meta.get("in_channels", 3))
    in_channels: ChannelCount = 1 if in_ch_raw == 1 else 3
    schedule_raw = str(raw_meta.get("noise_schedule", "cosine"))
    noise_schedule: NoiseScheduleKind = (
        cast(NoiseScheduleKind, schedule_raw)
        if schedule_raw in {"linear", "cosine"}
        else "cosine"
    )
    meta = ScratchCheckpointMeta(
        in_channels=in_channels,
        image_size=max(8, int(raw_meta.get("image_size", 32))),
        base_channels=max(4, int(raw_meta.get("base_channels", 64))),
        noise_schedule=noise_schedule,
        timesteps=max(2, int(raw_meta.get("timesteps", 1000))),
        epoch=max(0, int(raw_meta.get("epoch", 0))),
        dataset=str(raw_meta.get("dataset", "pixel_sprites")),
        loss=float(raw_meta.get("loss", 0.0)),
        name=str(raw_meta.get("name", label_str)),
    )

    elapsed_raw = payload.get("elapsed_seconds", 0.0)
    elapsed = float(elapsed_raw) if isinstance(elapsed_raw, (int, float)) else 0.0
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


def resolve_worker_checkpoint_path(
    entry: ScratchCheckpoint,
    *,
    base_dir: Path | None = None,
) -> Path:
    """Resolve a registered ScratchCheckpoint to a readable `.pt` path on the Worker host."""
    src = entry.source
    if src.kind in {"local", "gdrive"}:
        candidate = Path(src.location)
        if candidate.is_file():
            return candidate.resolve()
        if not candidate.is_absolute() and base_dir is not None:
            anchored = base_dir / candidate
            if anchored.is_file():
                return anchored.resolve()
        raise DdpmError(
            f"Scratch Checkpoint '{entry.id}' not found on Worker disk at '{src.location}'."
        )

    if src.kind == "huggingface":
        if not src.weight_name:
            raise DdpmError(
                f"Hugging Face Scratch Checkpoint '{entry.id}' is missing required 'weight_name'."
            )
        # Prefer local cached copy under checkpoints/<weight_name> if present on host
        if base_dir is not None:
            local_match = base_dir / "checkpoints" / src.weight_name
            if local_match.is_file():
                return local_match.resolve()
        try:
            hf_hub = importlib.import_module("huggingface_hub")
        except ImportError as exc:
            raise DdpmError(
                f"Cannot download Hugging Face Scratch Checkpoint '{entry.id}': "
                "install 'huggingface_hub' (included in `pip install -e '.[gpu]'`)."
            ) from exc
        try:
            downloaded = hf_hub.hf_hub_download(
                repo_id=src.location,
                filename=src.weight_name,
                revision=src.revision,
                subfolder=src.subfolder,
            )
        except Exception as exc:
            raise DdpmError(
                f"Failed to download Scratch Checkpoint '{entry.id}' "
                f"from Hugging Face '{src.location}/{src.weight_name}': {exc}"
            ) from exc
        return Path(downloaded).resolve()

    raise DdpmError(f"Unsupported Scratch Checkpoint source kind '{src.kind}'.")


def sample_checkpoint_mock(
    entry: ScratchCheckpoint,
    *,
    ddim_steps: int,
    seed: int,
    grid_size: str,
    capture_strip: bool,
    worker_label: str,
) -> DdpmWorkerSampleResult:
    """Produce deterministic mock DDPM grid and strip PNGs for `--mock` Workers and tests."""
    t0 = time.perf_counter()
    rows, cols = parse_grid_spec(grid_size)
    num_samples = rows * cols
    digest = hashlib.sha256(f"{entry.id}:{seed}:{ddim_steps}".encode()).digest()
    seed_int = int.from_bytes(digest[:4], "big")
    gen = torch.Generator().manual_seed(seed_int)

    # Generate structured deterministic pixel pattern that varies cleanly by epoch & seed
    size = entry.image_size
    ch = entry.in_channels
    samples = torch.full((num_samples, ch, size, size), -0.85, dtype=torch.float32)
    ys = torch.linspace(-1.0, 1.0, size).view(size, 1).expand(size, size)
    xs = torch.linspace(-1.0, 1.0, size).view(1, size).expand(size, size)
    sharpness = min(1.0, 0.25 + (entry.epoch / 50.0) * 0.75)

    for idx in range(num_samples):
        cx = float(torch.empty(()).uniform_(-0.25, 0.25, generator=gen))
        cy = float(torch.empty(()).uniform_(-0.25, 0.25, generator=gen))
        radius = float(torch.empty(()).uniform_(0.32, 0.58, generator=gen))
        mask = ((xs - cx) ** 2 + (ys - cy) ** 2) <= (radius**2)
        if ch == 1:
            samples[idx, 0][mask] = 0.75
        else:
            r = 0.3 + 0.6 * ((seed_int + idx * 37) % 10) / 10.0
            g = 0.3 + 0.6 * ((seed_int + idx * 71 + entry.epoch) % 10) / 10.0
            b = 0.3 + 0.6 * ((seed_int + idx * 113) % 10) / 10.0
            samples[idx, 0][mask] = r * 2.0 - 1.0
            samples[idx, 1][mask] = g * 2.0 - 1.0
            samples[idx, 2][mask] = b * 2.0 - 1.0
        noise = torch.randn((ch, size, size), generator=gen) * (1.0 - sharpness) * 0.45
        samples[idx] = (samples[idx] + noise).clamp(-1.0, 1.0)

    tile_size = 128 if max(rows, cols) <= 2 else 80
    grid_img = tensor_to_pil_grid(samples, rows=rows, cols=cols, tile_size=tile_size)

    strip_img: Image.Image | None = None
    if capture_strip:
        frames: list[tuple[int, torch.Tensor]] = []
        base_noise = torch.randn_like(samples)
        for frac, t_val in ((0.0, 999), (0.25, 749), (0.5, 499), (0.75, 249), (1.0, 0)):
            blended = (1.0 - frac) * base_noise + frac * samples
            frames.append((t_val, blended.clamp(-1.0, 1.0)))
        strip_img = render_denoising_strip(frames, panel_size=128, sample_index=0)

    meta = ScratchCheckpointMeta(
        in_channels=entry.in_channels,
        image_size=entry.image_size,
        base_channels=64,
        noise_schedule=entry.noise_schedule,
        timesteps=entry.timesteps,
        epoch=entry.epoch,
        dataset=entry.dataset,
        loss=round(max(0.015, 0.25 / max(1, entry.epoch)), 5),
        name=entry.name,
    )
    elapsed = time.perf_counter() - t0
    return DdpmWorkerSampleResult(
        checkpoint_id=entry.id,
        label=entry.name,
        meta=meta,
        grid_image=grid_img,
        strip_image=strip_img,
        elapsed_seconds=round(elapsed, 3),
        worker_label=worker_label,
        device="mock",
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
