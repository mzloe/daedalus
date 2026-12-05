"""Stage 1 from-scratch DDPM training loop with epoch milestone Scratch Checkpoints."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sized
from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from daedalus.ddpm.checkpoint import (
    checkpoint_filename,
    format_dataset_label,
    save_scratch_checkpoint,
)
from daedalus.ddpm.datasets import load_ddpm_dataset
from daedalus.ddpm.records import (
    DdpmError,
    NoiseSchedule,
    ScratchCheckpointMeta,
    TrainingEpochSummary,
    TrainingSummary,
)
from daedalus.ddpm.schedule import build_noise_schedule, q_sample
from daedalus.ddpm.unet import DdpmUNet, count_parameters
from daedalus.registry import DdpmConfig


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve CLI/training device selection cleanly at the boundary."""
    cleaned = requested.strip().lower()
    if cleaned == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if cleaned in {"cpu", "cuda", "mps"}:
        if cleaned == "cuda" and not torch.cuda.is_available():
            raise DdpmError("Requested --device cuda, but CUDA is not available on this host.")
        return torch.device(cleaned)
    raise DdpmError(f"Unsupported device '{requested}': expected 'auto', 'cpu', 'cuda', or 'mps'")


def train_ddpm_step(
    model: DdpmUNet,
    optimizer: torch.optim.Optimizer,
    schedule: NoiseSchedule,
    batch: torch.Tensor,
    *,
    device: torch.device,
    generator: torch.Generator | None = None,
    max_grad_norm: float = 1.0,
) -> float:
    """Execute one DDPM noise-prediction MSE training step and return the scalar loss."""
    model.train()
    x0 = batch.to(device=device, dtype=torch.float32)
    batch_size = x0.shape[0]

    t = torch.randint(
        0,
        schedule.timesteps,
        (batch_size,),
        generator=generator,
        dtype=torch.long,
    ).to(device)
    noise = torch.randn(x0.shape, generator=generator, dtype=torch.float32).to(device)
    x_t, target_noise = q_sample(schedule, x0, t, noise=noise)

    optimizer.zero_grad(set_to_none=True)
    predicted_noise = model(x_t, t)
    loss = F.mse_loss(predicted_noise, target_noise)
    loss.backward()  # type: ignore[no-untyped-call]
    if max_grad_norm > 0.0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()

    loss_val = float(loss.detach().item())
    if not math.isfinite(loss_val):
        raise DdpmError(f"Non-finite training loss encountered: {loss_val}")
    return loss_val


def train_ddpm(
    config: DdpmConfig,
    *,
    device: str = "auto",
    output_dir_override: Path | str | None = None,
    epochs_override: int | None = None,
    base_channels_override: int | None = None,
    max_batches_per_epoch: int | None = None,
    synthetic: bool = False,
    synthetic_samples: int = 128,
    data_dir: Path | str = "data",
    dataset_dir: Path | str | None = None,
    on_dataset_progress: Callable[[int, int], None] | None = None,
    on_epoch_complete: Callable[[TrainingEpochSummary, int, float], None] | None = None,
) -> TrainingSummary:
    """Train a from-scratch DDPM U-Net and save Scratch Checkpoints at milestone epochs."""
    total_epochs = config.epochs if epochs_override is None else epochs_override
    if total_epochs < 1:
        raise DdpmError(f"epochs must be >= 1, got {total_epochs}")
    effective_max_batches = (
        config.max_batches_per_epoch
        if max_batches_per_epoch is None
        else max_batches_per_epoch
    )
    if effective_max_batches is not None and effective_max_batches < 1:
        raise DdpmError(f"max_batches_per_epoch must be >= 1, got {effective_max_batches}")

    base_channels = (
        config.base_channels if base_channels_override is None else base_channels_override
    )
    resolved_device = resolve_device(device)
    output_dir = (
        Path(output_dir_override) if output_dir_override is not None else Path(config.output_dir)
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(config.seed)
    step_gen = torch.Generator().manual_seed(config.seed)
    loader_gen = torch.Generator().manual_seed(config.seed)

    schedule = build_noise_schedule(config.noise_schedule, timesteps=config.timesteps)
    dataset = load_ddpm_dataset(
        config.dataset,
        in_channels=config.in_channels,
        image_size=config.image_size,
        data_dir=data_dir,
        dataset_dir=dataset_dir,
        synthetic=synthetic,
        synthetic_samples=synthetic_samples,
        seed=config.seed,
        on_progress=on_dataset_progress,
    )
    dataset_len = len(cast(Sized, dataset))
    loader: DataLoader[torch.Tensor] = DataLoader(
        dataset,
        batch_size=min(config.batch_size, max(dataset_len, 1)),
        shuffle=True,
        drop_last=False,
        generator=loader_gen,
    )

    model = DdpmUNet(
        in_channels=config.in_channels,
        base_channels=base_channels,
    ).to(resolved_device)
    param_count = count_parameters(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    # Determine milestone epochs within total_epochs (always saving at least final epoch)
    milestones = {ep for ep in config.milestone_epochs if 1 <= ep <= total_epochs}
    if not milestones:
        milestones.add(total_epochs)

    epoch_history: list[TrainingEpochSummary] = []
    milestone_paths: list[Path] = []
    final_loss = 0.0

    for epoch in range(1, total_epochs + 1):
        epoch_t0 = time.monotonic()
        running_loss = 0.0
        batches_done = 0
        for batch_idx, batch in enumerate(loader):
            if effective_max_batches is not None and batch_idx >= effective_max_batches:
                break
            batch_loss = train_ddpm_step(
                model,
                optimizer,
                schedule,
                batch,
                device=resolved_device,
                generator=step_gen,
            )
            running_loss += batch_loss
            batches_done += 1

        if batches_done == 0:
            raise DdpmError(f"Training epoch {epoch} processed 0 batches (empty dataset)")
        mean_loss = running_loss / batches_done
        final_loss = mean_loss

        saved_path: Path | None = None
        if epoch in milestones:
            dataset_label = format_dataset_label(config.dataset)
            meta = ScratchCheckpointMeta(
                in_channels=config.in_channels,
                image_size=config.image_size,
                base_channels=base_channels,
                noise_schedule=config.noise_schedule,
                timesteps=config.timesteps,
                epoch=epoch,
                dataset=config.dataset,
                loss=mean_loss,
                name=f"{dataset_label} {config.noise_schedule.title()} (Epoch {epoch})",
            )
            ckpt_path = output_dir / checkpoint_filename(epoch)
            saved_path = save_scratch_checkpoint(ckpt_path, model, meta)
            milestone_paths.append(saved_path)

        epoch_elapsed = time.monotonic() - epoch_t0
        epoch_summary = TrainingEpochSummary(
            epoch=epoch,
            mean_loss=mean_loss,
            batches=batches_done,
            checkpoint_path=saved_path,
        )
        epoch_history.append(epoch_summary)
        if on_epoch_complete is not None:
            on_epoch_complete(epoch_summary, total_epochs, epoch_elapsed)

    return TrainingSummary(
        config_name=config.name,
        dataset=config.dataset,
        device=str(resolved_device),
        epochs_completed=total_epochs,
        final_loss=final_loss,
        parameter_count=param_count,
        milestone_paths=tuple(milestone_paths),
        epoch_history=tuple(epoch_history),
    )
