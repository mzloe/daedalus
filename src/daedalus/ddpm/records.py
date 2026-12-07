"""Immutable domain records for Stage 1 from-scratch DDPM training and sampling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from PIL import Image

from daedalus.registry import ChannelCount, NoiseScheduleKind

DdpmExecutionTarget = Literal["auto", "cpu", "remote"]
DdpmRouteErrorKind = Literal["no_worker", "local_only", "missing_local"]

DEFAULT_DDPM_WORKER_TIMEOUT_SECONDS = 100.0


class DdpmError(ValueError):
    """Raised when DDPM configuration, checkpoint, dataset, or sampling fails validation."""


@dataclass(frozen=True)
class DdpmSampleOptions:
    """Immutable DDIM sampling options shared across Local CPU and Remote Worker execution."""

    ddim_steps: int = 50
    seed: int = 42
    grid_size: str = "2x2"
    capture_strip: bool = True
    strip_frames: int = 7
    timeout_seconds: float = DEFAULT_DDPM_WORKER_TIMEOUT_SECONDS


@dataclass(frozen=True)
class DdpmRouteDecision:
    """Pure compute-target routing decision for Scratch DDPM sampling (no HTTP codes)."""

    use_remote: bool
    error_kind: DdpmRouteErrorKind | None = None
    error_detail: str | None = None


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
    loss: float | None = None
    name: str = ""
    schema_version: int = 1


@dataclass(frozen=True)
class DdpmSlotRunInput:
    """Normalized per-Slot visual output consumed by the shared DDPM Run persistence helper."""

    checkpoint_id: str
    label: str
    meta: ScratchCheckpointMeta
    grid_image: Image.Image
    strip_image: Image.Image | None
    elapsed_seconds: float
    worker_label: str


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


@runtime_checkable
class DdpmSampler(Protocol):
    """Replaceable single-checkpoint DDIM sampler seam (Local, Mock, or Remote Worker)."""

    @property
    def execution_mode(self) -> Literal["local", "remote"]:
        """Execution mode recorded in persisted DDPM Run manifests."""
        ...

    def sample(
        self,
        checkpoint_id: str,
        options: DdpmSampleOptions,
    ) -> DdpmWorkerSampleResult:
        """Sample one Scratch Checkpoint and return its decoded grid, strip, and metadata."""
        ...
