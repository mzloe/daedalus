"""DDIM sampling, routing policy, and Local/Mock/Remote DdpmSampler adapters (ADR-0001)."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import httpx
import torch
from PIL import Image, ImageDraw

from daedalus.ddpm.checkpoint import (
    format_dataset_label,
    load_scratch_checkpoint,
    resolve_worker_checkpoint_path,
)
from daedalus.ddpm.records import (
    DEFAULT_DDPM_WORKER_TIMEOUT_SECONDS,
    DdimSampleResult,
    DdpmError,
    DdpmExecutionTarget,
    DdpmRouteDecision,
    DdpmSampleOptions,
    DdpmSampler,
    DdpmSlotRunInput,
    DdpmWorkerSampleRequest,
    DdpmWorkerSampleResult,
    DiscoveredCheckpoint,
    NoiseSchedule,
    ScratchCheckpointMeta,
)
from daedalus.ddpm.schedule import (
    build_ddim_timesteps,
    build_noise_schedule,
    ddim_reverse_step,
    select_strip_step_indices,
)
from daedalus.ddpm.unet import DdpmUNet
from daedalus.registry import Registry, ScratchCheckpoint, find_scratch_checkpoint
from daedalus.runs import (
    RunManifest,
    RunParameters,
    RunRecord,
    RunSlotConfig,
    RunSlotOutput,
    allocate_unique_run_id,
    save_run,
)
from daedalus.workers import (
    WorkerEndpoint,
    WorkerFailoverEvent,
    WorkerPoolExhaustedError,
    WorkerPoolState,
    WorkerPoolStore,
    post_worker_json_with_failover,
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


def save_ddpm_run(
    slot_inputs: Sequence[DdpmSlotRunInput],
    *,
    runs_dir: Path | str,
    options: DdpmSampleOptions,
    execution_mode: Literal["local", "remote"] = "local",
    title: str | None = None,
    extra_fields: Sequence[tuple[str, str]] = (),
) -> RunRecord:
    """Persist 1+ normalized Scratch DDPM Slot outputs as a canonical DDPM Run on disk."""
    if not slot_inputs:
        raise DdpmError("At least one Scratch Checkpoint is required to save a DDPM Run.")

    rows, cols = parse_grid_spec(options.grid_size)
    slot_outputs: list[RunSlotOutput] = []
    slot_images: dict[int, Image.Image] = {}
    slot_strips: dict[int, Image.Image] = {}

    for slot_idx, item in enumerate(slot_inputs):
        image_rel = f"slots/slot_{slot_idx:02d}.png"
        strip_rel = (
            f"strips/slot_{slot_idx:02d}_strip.png" if item.strip_image is not None else None
        )
        slot_images[slot_idx] = item.grid_image
        if item.strip_image is not None:
            slot_strips[slot_idx] = item.strip_image

        effective_label = item.label.strip() or (
            item.meta.name or f"Epoch {item.meta.epoch} ({item.meta.noise_schedule})"
        )
        slot_outputs.append(
            RunSlotOutput(
                slot=RunSlotConfig(
                    slot_index=slot_idx,
                    label=effective_label,
                    scratch_checkpoint_id=item.checkpoint_id,
                ),
                image_relpath=image_rel,
                strip_relpath=strip_rel,
                elapsed_seconds=round(item.elapsed_seconds, 3),
                worker_label=item.worker_label,
            )
        )

    first_meta = slot_inputs[0].meta
    now = datetime.now(UTC)
    epochs_label = " vs ".join(f"E{item.meta.epoch}" for item in slot_inputs)
    unique_datasets = list(dict.fromkeys(item.meta.dataset for item in slot_inputs))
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
        f"({options.ddim_steps} steps, {rows}x{cols})"
    )
    base_extra: list[tuple[str, str]] = [
        ("dataset", first_meta.dataset),
        ("noise_schedule", first_meta.noise_schedule),
        ("grid_size", f"{rows}x{cols}"),
        ("in_channels", str(first_meta.in_channels)),
        *extra_fields,
    ]
    resolved_notes = (
        f"Deterministic {'remote Worker' if execution_mode == 'remote' else 'CPU'} DDIM "
        f"{'comparison' if len(slot_inputs) > 1 else 'sampling'} across {len(slot_inputs)} "
        "Scratch Checkpoint(s)."
    )
    manifest = RunManifest(
        run_id=run_id,
        kind="ddpm",
        title=resolved_title,
        created_at=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        parameters=RunParameters(
            prompt=prompt_desc,
            negative_prompt="",
            seed=options.seed,
            steps=options.ddim_steps,
            guidance_scale=1.0,
            resolution=first_meta.image_size,
            capture_strip=options.capture_strip,
            execution_mode=execution_mode,
            extra=tuple(base_extra),
        ),
        slots=tuple(slot_outputs),
        notes=resolved_notes,
    )

    return save_run(
        manifest,
        runs_dir=base_runs_dir,
        slot_images=slot_images,
        slot_strips=slot_strips if slot_strips else None,
        origin="local",
    )


def compare_checkpoints_and_save_run(
    checkpoint_specs: Sequence[tuple[str, str, Path | str]],
    *,
    runs_dir: Path | str,
    options: DdpmSampleOptions | None = None,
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

    opts = options or DdpmSampleOptions(
        ddim_steps=ddim_steps,
        seed=seed,
        grid_size=grid_size,
        capture_strip=capture_strip,
        strip_frames=strip_frames,
    )
    rows, cols = parse_grid_spec(opts.grid_size)
    results: list[DdimSampleResult] = []
    slot_inputs: list[DdpmSlotRunInput] = []
    worker_label = "local-cpu" if str(device) == "cpu" else str(device)

    for ckpt_id, label, ckpt_path in checkpoint_specs:
        res = sample_checkpoint(
            ckpt_path,
            ddim_steps=opts.ddim_steps,
            seed=opts.seed,
            grid_rows=rows,
            grid_cols=cols,
            capture_strip=opts.capture_strip,
            strip_frames=opts.strip_frames,
            device=device,
        )
        results.append(res)
        slot_inputs.append(
            DdpmSlotRunInput(
                checkpoint_id=ckpt_id,
                label=label,
                meta=res.checkpoint_meta,
                grid_image=res.grid_image,
                strip_image=res.strip_image,
                elapsed_seconds=res.elapsed_seconds,
                worker_label=worker_label,
            )
        )

    record = save_ddpm_run(
        slot_inputs,
        runs_dir=runs_dir,
        options=opts,
        execution_mode="local",
        title=title,
    )
    return record, tuple(results)


def resolve_ddpm_execution_target(
    entries: Sequence[DiscoveredCheckpoint],
    requested_target: DdpmExecutionTarget,
    *,
    total_workers: int,
    healthy_workers: int,
) -> DdpmRouteDecision:
    """Decide whether to execute Scratch DDPM sampling on Local CPU or Remote Worker Pool."""
    has_worker = total_workers > 0
    all_local_ready = all(e.available and e.resolved_path is not None for e in entries)
    all_remote_ready = all(e.remote_available for e in entries)

    if requested_target == "remote":
        if not has_worker:
            return DdpmRouteDecision(
                use_remote=False,
                error_kind="no_worker",
                error_detail=(
                    "No remote GPU Worker is connected in Worker Pool. "
                    "Add a Worker or switch Compute to Local CPU."
                ),
            )
        if not all_remote_ready:
            non_remote = next(e for e in entries if not e.remote_available)
            return DdpmRouteDecision(
                use_remote=False,
                error_kind="local_only",
                error_detail=(
                    f"Scratch Checkpoint '{non_remote.id}' is local-only "
                    f"(source: {non_remote.source_kind}) and not hosted remotely; "
                    "switch Compute to Local CPU to sample it."
                ),
            )
        return DdpmRouteDecision(use_remote=True)

    if requested_target == "auto" and (
        (healthy_workers > 0 and all_remote_ready)
        or (not all_local_ready and has_worker and all_remote_ready)
    ):
        return DdpmRouteDecision(use_remote=True)

    if not all_local_ready:
        missing = next(e for e in entries if not (e.available and e.resolved_path is not None))
        return DdpmRouteDecision(
            use_remote=False,
            error_kind="missing_local",
            error_detail=(
                f"Scratch Checkpoint '{missing.id}' is not available on local disk "
                f"({missing.source_kind}: {missing.source_location}). "
                "Connect a remote GPU Worker or download the .pt file locally."
            ),
        )
    return DdpmRouteDecision(use_remote=False)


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


class LocalDdpmSampler:
    """DdpmSampler running local PyTorch DDIM sampling from resolved paths or Registry entries."""

    def __init__(
        self,
        *,
        checkpoint_paths: Mapping[str, Path | str] | None = None,
        labels: Mapping[str, str] | None = None,
        registry: Registry | None = None,
        base_dir: Path | None = None,
        device: str | torch.device = "cpu",
        worker_label: str | None = None,
    ) -> None:
        self._checkpoint_paths: dict[str, Path] = {
            ckpt_id: Path(path) for ckpt_id, path in (checkpoint_paths or {}).items()
        }
        self._labels: dict[str, str] = dict(labels or {})
        self._registry = registry
        self._base_dir = base_dir
        self._device = device
        self._worker_label = worker_label

    @classmethod
    def from_discovered(
        cls,
        entries: Sequence[DiscoveredCheckpoint],
        *,
        device: str | torch.device = "cpu",
        worker_label: str | None = None,
    ) -> LocalDdpmSampler:
        """Build a LocalDdpmSampler from locally available DiscoveredCheckpoint entries."""
        paths: dict[str, Path] = {}
        labels: dict[str, str] = {}
        for entry in entries:
            if entry.resolved_path is not None:
                paths[entry.id] = entry.resolved_path
                labels[entry.id] = entry.name
        return cls(
            checkpoint_paths=paths,
            labels=labels,
            device=device,
            worker_label=worker_label,
        )

    @property
    def execution_mode(self) -> Literal["local", "remote"]:
        return "local"

    def _resolve_device(self) -> str:
        if isinstance(self._device, str) and self._device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return str(self._device)

    def sample(
        self,
        checkpoint_id: str,
        options: DdpmSampleOptions,
    ) -> DdpmWorkerSampleResult:
        """Load one local/HF Scratch Checkpoint and run deterministic DDIM sampling."""
        rows, cols = parse_grid_spec(options.grid_size)
        ckpt_path = self._checkpoint_paths.get(checkpoint_id)
        label = self._labels.get(checkpoint_id, "")
        if ckpt_path is None:
            if self._registry is None:
                raise DdpmError(f"Scratch Checkpoint '{checkpoint_id}' is not available locally.")
            entry = find_scratch_checkpoint(self._registry, checkpoint_id)
            if entry is None:
                raise DdpmError(f"Unknown Scratch Checkpoint '{checkpoint_id}' in Registry.")
            ckpt_path = resolve_worker_checkpoint_path(entry, base_dir=self._base_dir)
            label = label or entry.name

        resolved_device = self._resolve_device()
        sampled = sample_checkpoint(
            ckpt_path,
            ddim_steps=options.ddim_steps,
            seed=options.seed,
            grid_rows=rows,
            grid_cols=cols,
            capture_strip=options.capture_strip,
            strip_frames=options.strip_frames,
            device=resolved_device,
        )
        effective_worker_label = (
            self._worker_label
            if self._worker_label is not None
            else ("local-cpu" if resolved_device == "cpu" else resolved_device)
        )
        return DdpmWorkerSampleResult(
            checkpoint_id=checkpoint_id,
            label=label or sampled.checkpoint_meta.name,
            meta=sampled.checkpoint_meta,
            grid_image=sampled.grid_image,
            strip_image=sampled.strip_image,
            elapsed_seconds=round(sampled.elapsed_seconds, 3),
            worker_label=effective_worker_label,
            device=resolved_device,
        )


class MockDdpmSampler:
    """DdpmSampler producing deterministic mock DDPM grids and strips without weights."""

    def __init__(
        self,
        registry: Registry,
        *,
        worker_label: str = "mock",
    ) -> None:
        self._registry = registry
        self._worker_label = worker_label

    @property
    def execution_mode(self) -> Literal["local", "remote"]:
        return "local"

    def sample(
        self,
        checkpoint_id: str,
        options: DdpmSampleOptions,
    ) -> DdpmWorkerSampleResult:
        """Render deterministic mock grid and strip PNGs for one registered Scratch Checkpoint."""
        entry = find_scratch_checkpoint(self._registry, checkpoint_id)
        if entry is None:
            raise DdpmError(f"Unknown Scratch Checkpoint '{checkpoint_id}' in Registry.")
        return sample_checkpoint_mock(
            entry,
            ddim_steps=options.ddim_steps,
            seed=options.seed,
            grid_size=options.grid_size,
            capture_strip=options.capture_strip,
            worker_label=self._worker_label,
        )


class RemoteDdpmSampler:
    """DdpmSampler dispatching authenticated `POST /v1/ddpm/sample` via WorkerPoolStore."""

    def __init__(
        self,
        pool: WorkerPoolStore | WorkerPoolState | Sequence[WorkerEndpoint],
        *,
        client: httpx.Client | None = None,
        on_failover: Callable[[WorkerFailoverEvent], None] | None = None,
    ) -> None:
        self._pool_store = (
            pool if isinstance(pool, WorkerPoolStore) else WorkerPoolStore(pool, client=client)
        )
        self._client = client
        self._on_failover = on_failover

    @property
    def execution_mode(self) -> Literal["local", "remote"]:
        return "remote"

    @property
    def pool_store(self) -> WorkerPoolStore:
        """Return the shared WorkerPoolStore backing this sampler."""
        return self._pool_store

    @property
    def pool_state(self) -> WorkerPoolState:
        """Return the current immutable WorkerPoolState snapshot."""
        return self._pool_store.state

    def _handle_failover(self, event: WorkerFailoverEvent) -> None:
        self._pool_store.record_failover(event)
        if self._on_failover is not None:
            self._on_failover(event)

    def sample(
        self,
        checkpoint_id: str,
        options: DdpmSampleOptions,
    ) -> DdpmWorkerSampleResult:
        """Sample one registered Scratch Checkpoint on the remote Worker Pool with failover."""
        from daedalus.ddpm.worker_routes import (
            parse_ddpm_sample_result,
            serialize_ddpm_sample_request,
        )

        rows, cols = parse_grid_spec(options.grid_size)
        req = DdpmWorkerSampleRequest(
            checkpoint_id=checkpoint_id,
            ddim_steps=options.ddim_steps,
            seed=options.seed,
            grid_size=f"{rows}x{cols}",
            capture_strip=options.capture_strip,
        )
        payload = serialize_ddpm_sample_request(req)
        resolved_client = self._client if self._client is not None else self._pool_store.client

        try:
            resp = post_worker_json_with_failover(
                self._pool_store.state,
                path="/v1/ddpm/sample",
                payload=payload,
                timeout_seconds=options.timeout_seconds,
                operation_label="DDPM sampling",
                client=resolved_client,
                on_failover=self._handle_failover,
                on_health_update=self._pool_store.apply_worker_health,
                non_retriable_error=lambda ep, status, detail: DdpmError(
                    f"Worker '{ep.label}' rejected DDPM sampling (HTTP {status}): {detail}"
                ),
            )
        except WorkerPoolExhaustedError as exc:
            raise DdpmError(str(exc)) from exc

        return parse_ddpm_sample_result(
            resp.data,
            fallback_worker_label=resp.endpoint.label,
        )


def sample_checkpoint_remote(
    pool_state: WorkerPoolStore | WorkerPoolState,
    *,
    checkpoint_id: str,
    options: DdpmSampleOptions | None = None,
    ddim_steps: int = 50,
    seed: int = 42,
    grid_size: str = "2x2",
    capture_strip: bool = True,
    timeout_seconds: float = DEFAULT_DDPM_WORKER_TIMEOUT_SECONDS,
    client: httpx.Client | None = None,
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
    sampler = RemoteDdpmSampler(pool_state, client=client, on_failover=on_failover)
    result = sampler.sample(checkpoint_id, opts)
    return result, sampler.pool_state


def sample_checkpoints_and_save_run(
    checkpoint_ids: Sequence[str],
    sampler: DdpmSampler,
    *,
    runs_dir: Path | str,
    options: DdpmSampleOptions | None = None,
    title: str | None = None,
) -> tuple[RunRecord, tuple[DdpmWorkerSampleResult, ...]]:
    """Sample 1+ Scratch Checkpoints through a DdpmSampler seam and persist a canonical DDPM Run."""
    if not checkpoint_ids:
        raise DdpmError("At least one Scratch Checkpoint is required for DDIM sampling.")

    opts = options or DdpmSampleOptions()
    rows, cols = parse_grid_spec(opts.grid_size)
    normalized_opts = DdpmSampleOptions(
        ddim_steps=opts.ddim_steps,
        seed=opts.seed,
        grid_size=f"{rows}x{cols}",
        capture_strip=opts.capture_strip,
        strip_frames=opts.strip_frames,
        timeout_seconds=opts.timeout_seconds,
    )

    results: list[DdpmWorkerSampleResult] = []
    slot_inputs: list[DdpmSlotRunInput] = []
    for ckpt_id in checkpoint_ids:
        res = sampler.sample(ckpt_id, normalized_opts)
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

    execution_mode = sampler.execution_mode
    extra_fields: tuple[tuple[str, str], ...] = (
        (("compute_target", "remote"),) if execution_mode == "remote" else ()
    )
    record = save_ddpm_run(
        slot_inputs,
        runs_dir=runs_dir,
        options=normalized_opts,
        execution_mode=execution_mode,
        title=title,
        extra_fields=extra_fields,
    )
    return record, tuple(results)
