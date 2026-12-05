"""Immutable domain records for Stage 1 from-scratch DDPM training and sampling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from daedalus.registry import ChannelCount, NoiseScheduleKind


class DdpmError(ValueError):
    """Raised when DDPM configuration, checkpoint, dataset, or sampling fails validation."""


@dataclass(frozen=True)
class NoiseSchedule:
    """Immutable precomputed variance schedule for forward diffusion and DDIM reverse steps."""

    kind: NoiseScheduleKind
    timesteps: int
    betas: tuple[float, ...]
    alphas: tuple[float, ...]
    alpha_bars: tuple[float, ...]
    sqrt_alpha_bars: tuple[float, ...]
    sqrt_one_minus_alpha_bars: tuple[float, ...]


@dataclass(frozen=True)
class ScratchCheckpointMeta:
    """Immutable metadata stored alongside a saved Scratch Checkpoint."""

    in_channels: ChannelCount
    image_size: int
    base_channels: int
    noise_schedule: NoiseScheduleKind
    timesteps: int
    epoch: int
    dataset: str
    loss: float
    name: str = ""
    schema_version: int = 1


@dataclass(frozen=True)
class DiscoveredCheckpoint:
    """Catalog entry combining Registry Scratch Checkpoints and locally discovered .pt files."""

    id: str
    name: str
    dataset: str
    epoch: int
    in_channels: ChannelCount
    image_size: int
    base_channels: int
    noise_schedule: NoiseScheduleKind
    timesteps: int
    source_kind: str
    source_location: str
    resolved_path: Path | None
    available: bool
    remote_available: bool = False
    loss: float | None = None
    description: str = ""


@dataclass(frozen=True)
class TrainingEpochSummary:
    """Per-epoch training loss and optional milestone Scratch Checkpoint path."""

    epoch: int
    mean_loss: float
    batches: int
    checkpoint_path: Path | None = None


@dataclass(frozen=True)
class TrainingSummary:
    """Immutable summary returned after Stage 1 DDPM training finishes."""

    config_name: str
    dataset: str
    device: str
    epochs_completed: int
    final_loss: float
    parameter_count: int
    milestone_paths: tuple[Path, ...]
    epoch_history: tuple[TrainingEpochSummary, ...]


@dataclass(frozen=True)
class DdimSampleResult:
    """Immutable visual output bundle from deterministic CPU DDIM sampling."""

    checkpoint_meta: ScratchCheckpointMeta
    checkpoint_path: Path
    seed: int
    ddim_steps: int
    grid_rows: int
    grid_cols: int
    grid_image: Image.Image
    strip_image: Image.Image | None
    strip_timesteps: tuple[int, ...]
    elapsed_seconds: float
