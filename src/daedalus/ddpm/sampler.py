"""Deterministic DDIM CPU sampler, crisp pixel-grid rendering, and denoising strip capture."""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from daedalus.ddpm.checkpoint import format_dataset_label, load_scratch_checkpoint
from daedalus.ddpm.records import DdimSampleResult, DdpmError, NoiseSchedule
from daedalus.ddpm.schedule import (
    build_ddim_timesteps,
    build_noise_schedule,
    ddim_reverse_step,
    select_strip_step_indices,
)
from daedalus.ddpm.unet import DdpmUNet
from daedalus.runs import (
    RunManifest,
    RunParameters,
    RunRecord,
    RunSlotConfig,
    RunSlotOutput,
    generate_run_id,
    save_run,
)


def _tensor_to_pil_rgb(sample: torch.Tensor) -> Image.Image:
    """Convert a single (C, H, W) tensor in [-1, 1] into an RGB PIL image."""
    clamped = ((sample.detach().cpu().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
    if clamped.shape[0] == 1:
        clamped = clamped.repeat(3, 1, 1)
    hwc = clamped.permute(1, 2, 0).contiguous()
    h, w, _ = hwc.shape
    return Image.frombytes("RGB", (w, h), bytes(hwc.numpy().tobytes()))


def tensor_to_pil_grid(
    samples: torch.Tensor,
    *,
    rows: int,
    cols: int,
    tile_size: int = 128,
    pad: int = 4,
    bg_rgb: tuple[int, int, int] = (17, 19, 24),
) -> Image.Image:
    """Arrange a batch of (N, C, H, W) tensors into a crisp nearest-neighbor upscaled PNG grid."""
    if rows < 1 or cols < 1:
        raise DdpmError(f"Grid dimensions must be >= 1, got {rows}x{cols}")
    needed = rows * cols
    if samples.shape[0] < needed:
        raise DdpmError(
            f"Need at least {needed} samples for {rows}x{cols} grid, got {samples.shape[0]}"
        )

    canvas_w = cols * tile_size + (cols + 1) * pad
    canvas_h = rows * tile_size + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), bg_rgb)

    for idx in range(needed):
        r = idx // cols
        c = idx % cols
        tile = _tensor_to_pil_rgb(samples[idx]).resize(
            (tile_size, tile_size), Image.Resampling.NEAREST
        )
        x0 = pad + c * (tile_size + pad)
        y0 = pad + r * (tile_size + pad)
        canvas.paste(tile, (x0, y0))

    return canvas


def render_denoising_strip(
    frames: Sequence[tuple[int, torch.Tensor]],
    *,
    panel_size: int = 96,
    sample_index: int = 0,
    gap: int = 8,
    caption_height: int = 24,
) -> Image.Image:
    """Render intermediate denoising timesteps as a wide, legible horizontal PNG strip."""
    if not frames:
        raise DdpmError("Cannot render denoising strip with zero captured frames")

    count = len(frames)
    pad = 10
    width = pad * 2 + count * panel_size + (count - 1) * gap
    height = pad * 2 + panel_size + caption_height
    strip = Image.new("RGB", (width, height), (12, 13, 16))
    draw = ImageDraw.Draw(strip)

    for idx, (timestep, tensor_batch) in enumerate(frames):
        x0 = pad + idx * (panel_size + gap)
        y0 = pad
        sample = tensor_batch[sample_index] if tensor_batch.ndim == 4 else tensor_batch
        panel = _tensor_to_pil_rgb(sample).resize(
            (panel_size, panel_size), Image.Resampling.NEAREST
        )
        # Subtle frame around each denoising step
        draw.rectangle(
            [x0 - 1, y0 - 1, x0 + panel_size, y0 + panel_size],
            outline=(45, 50, 62),
            width=1,
        )
        strip.paste(panel, (x0, y0))

        # Timestep caption beneath panel (accent highlight on final t=0 frame)
        label = f"t={timestep}" if timestep > 0 else "t=0 (final)"
        text_color = (226, 120, 120) if idx == count - 1 else (161, 168, 184)
        draw.text((x0 + 4, y0 + panel_size + 6), label, fill=text_color)

    return strip


def sample_ddim(
    model: DdpmUNet,
    schedule: NoiseSchedule,
    *,
    image_size: int = 32,
    num_samples: int = 4,
    ddim_steps: int = 50,
    seed: int = 42,
    eta: float = 0.0,
    device: str | torch.device = "cpu",
    capture_strip: bool = True,
    strip_frames: int = 7,
) -> tuple[torch.Tensor, tuple[tuple[int, torch.Tensor], ...]]:
    """Run deterministic DDIM reverse sampling (eta=0.0) and capture optional strip frames."""
    if num_samples < 1:
        raise DdpmError(f"num_samples must be >= 1, got {num_samples}")
    if strip_frames < 2:
        raise DdpmError(f"strip_frames must be >= 2, got {strip_frames}")

    dev = torch.device(device)
    model.eval()
    timesteps = build_ddim_timesteps(schedule.timesteps, ddim_steps)

    # Generate initial Gaussian noise on CPU with explicit Generator for deterministic sampling
    cpu_gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(
        (num_samples, model.in_channels, image_size, image_size),
        generator=cpu_gen,
        dtype=torch.float32,
    ).to(dev)

    captured: list[tuple[int, torch.Tensor]] = []
    capture_indices = (
        select_strip_step_indices(len(timesteps), num_intermediate=strip_frames - 1)
        if capture_strip
        else frozenset()
    )
    if capture_strip:
        captured.append((timesteps[0], x.detach().cpu().clone()))

    with torch.no_grad():
        for step_idx, t_cur in enumerate(timesteps):
            t_prev = timesteps[step_idx + 1] if step_idx + 1 < len(timesteps) else -1
            t_batch = torch.full((num_samples,), t_cur, device=dev, dtype=torch.long)
            eps_pred = model(x, t_batch)
            step_noise: torch.Tensor | None = None
            if eta > 0.0 and t_prev >= 0:
                step_noise = torch.randn(
                    x.shape, generator=cpu_gen, dtype=torch.float32
                ).to(dev)
            x = ddim_reverse_step(
                schedule,
                x,
                eps_pred,
                t_cur=t_cur,
                t_prev=t_prev,
                eta=eta,
                noise=step_noise,
            )
            if capture_strip and step_idx in capture_indices:
                captured_t = max(t_prev, 0)
                captured.append((captured_t, x.detach().cpu().clone()))

    return x.detach().cpu().clamp(-1.0, 1.0), tuple(captured)


def parse_grid_spec(grid_size: str) -> tuple[int, int]:
    """Parse UI/CLI grid preset strings ('2x2', '4x4', or 'RxC') into (rows, cols)."""
    cleaned = grid_size.strip().lower()
    if "x" not in cleaned:
        raise DdpmError(f"Invalid grid size '{grid_size}': expected format like '2x2' or '4x4'")
    parts = cleaned.split("x", 1)
    try:
        rows = int(parts[0])
        cols = int(parts[1])
    except ValueError as exc:
        raise DdpmError(f"Invalid grid size '{grid_size}': expected integer dimensions") from exc
    if not (1 <= rows <= 6 and 1 <= cols <= 6):
        raise DdpmError(f"Grid size '{grid_size}' out of supported range (1x1 to 6x6)")
    return rows, cols


def sample_checkpoint(
    checkpoint_path: Path | str,
    *,
    ddim_steps: int = 50,
    seed: int = 42,
    grid_rows: int = 2,
    grid_cols: int = 2,
    capture_strip: bool = True,
    strip_frames: int = 7,
    device: str | torch.device = "cpu",
) -> DdimSampleResult:
    """Load a Scratch Checkpoint, run deterministic DDIM sampling, and render PNG outputs."""
    t0 = time.perf_counter()
    resolved_path = Path(checkpoint_path).resolve()
    model, meta = load_scratch_checkpoint(resolved_path, device=device)
    schedule = build_noise_schedule(meta.noise_schedule, timesteps=meta.timesteps)

    num_samples = grid_rows * grid_cols
    samples, captured_frames = sample_ddim(
        model,
        schedule,
        image_size=meta.image_size,
        num_samples=num_samples,
        ddim_steps=ddim_steps,
        seed=seed,
        eta=0.0,
        device=device,
        capture_strip=capture_strip,
        strip_frames=strip_frames,
    )

    tile_size = 128 if max(grid_rows, grid_cols) <= 2 else 80
    grid_image = tensor_to_pil_grid(samples, rows=grid_rows, cols=grid_cols, tile_size=tile_size)
    strip_image = (
        render_denoising_strip(captured_frames, panel_size=128, sample_index=0)
        if capture_strip and captured_frames
        else None
    )
    strip_timesteps = tuple(t for t, _ in captured_frames)
    elapsed = time.perf_counter() - t0

    return DdimSampleResult(
        checkpoint_meta=meta,
        checkpoint_path=resolved_path,
        seed=seed,
        ddim_steps=ddim_steps,
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        grid_image=grid_image,
        strip_image=strip_image,
        strip_timesteps=strip_timesteps,
        elapsed_seconds=elapsed,
    )


def compare_checkpoints_and_save_run(
    checkpoint_specs: Sequence[tuple[str, str, Path | str]],
    *,
    runs_dir: Path | str,
    ddim_steps: int = 50,
    seed: int = 42,
    grid_size: str = "2x2",
    capture_strip: bool = True,
    strip_frames: int = 7,
    device: str | torch.device = "cpu",
    title: str | None = None,
) -> tuple[RunRecord, tuple[DdimSampleResult, ...]]:
    """Sample 1+ Scratch Checkpoints from a shared seed and persist as a canonical DDPM Run.

    Each item in `checkpoint_specs` is `(checkpoint_id, display_label, checkpoint_path)`.
    """
    if not checkpoint_specs:
        raise DdpmError("At least one Scratch Checkpoint is required for DDIM sampling.")

    rows, cols = parse_grid_spec(grid_size)
    results: list[DdimSampleResult] = []
    slot_outputs: list[RunSlotOutput] = []
    slot_images: dict[int, Image.Image] = {}
    slot_strips: dict[int, Image.Image] = {}

    for slot_idx, (ckpt_id, label, ckpt_path) in enumerate(checkpoint_specs):
        res = sample_checkpoint(
            ckpt_path,
            ddim_steps=ddim_steps,
            seed=seed,
            grid_rows=rows,
            grid_cols=cols,
            capture_strip=capture_strip,
            strip_frames=strip_frames,
            device=device,
        )
        results.append(res)
        image_rel = f"slots/slot_{slot_idx:02d}.png"
        strip_rel = f"strips/slot_{slot_idx:02d}_strip.png" if res.strip_image is not None else None
        slot_images[slot_idx] = res.grid_image
        if res.strip_image is not None:
            slot_strips[slot_idx] = res.strip_image

        effective_label = label.strip() or (
            res.checkpoint_meta.name
            or f"Epoch {res.checkpoint_meta.epoch} ({res.checkpoint_meta.noise_schedule})"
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
                worker_label="local-cpu" if str(device) == "cpu" else str(device),
            )
        )

    first_meta = results[0].checkpoint_meta
    now = datetime.now(UTC)
    epochs_label = " vs ".join(f"E{r.checkpoint_meta.epoch}" for r in results)
    resolved_title = (
        title.strip()
        if title and title.strip()
        else f"Scratch DDPM {format_dataset_label(first_meta.dataset)} ({epochs_label})"
    )
    run_id = generate_run_id("ddpm", created_at=now, slug=f"{first_meta.dataset}-{epochs_label}")

    # Guarantee unique run_id if two comparisons finish within the same second
    base_runs_dir = Path(runs_dir)
    if (base_runs_dir / run_id).exists():
        suffix = 2
        while (base_runs_dir / f"{run_id}-{suffix}").exists():
            suffix += 1
        run_id = f"{run_id}-{suffix}"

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
            execution_mode="local",
            extra=(
                ("dataset", first_meta.dataset),
                ("noise_schedule", first_meta.noise_schedule),
                ("grid_size", f"{rows}x{cols}"),
                ("in_channels", str(first_meta.in_channels)),
            ),
        ),
        slots=tuple(slot_outputs),
        notes=f"Deterministic CPU DDIM comparison across {len(results)} Scratch Checkpoint(s).",
    )

    record = save_run(
        manifest,
        runs_dir=base_runs_dir,
        slot_images=slot_images,
        slot_strips=slot_strips if slot_strips else None,
        origin="local",
    )
    return record, tuple(results)
