"""Worker-side Scratch Checkpoint path resolution, HF Hub download IO, and mock DDPM sampler."""

from __future__ import annotations

import hashlib
import importlib
import time
from pathlib import Path

import torch
from PIL import Image

from daedalus.ddpm.records import (
    DdpmError,
    DdpmWorkerSampleResult,
    ScratchCheckpointMeta,
)
from daedalus.ddpm.sampler import (
    parse_grid_spec,
    render_denoising_strip,
    tensor_to_pil_grid,
)
from daedalus.registry import ScratchCheckpoint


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
    """Produce strictly deterministic mock DDPM grid and strip PNGs for `--mock` Workers."""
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
        base_noise = torch.randn(samples.shape, generator=gen, dtype=samples.dtype)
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
        loss=None,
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
