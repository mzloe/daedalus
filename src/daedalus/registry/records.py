"""Immutable domain records for the Daedalus registry and YAML configs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SourceKind = Literal["local", "gdrive", "huggingface"]
NoiseScheduleKind = Literal["linear", "cosine"]
ChannelCount = Literal[1, 3]
DdpmDatasetKind = Literal["fashion_mnist", "pixel_sprites"]
LoraDatasetKind = Literal["huggingface", "lol_ddragon", "local_folder"]
MixedPrecisionKind = Literal["fp16", "bf16", "no"]


@dataclass(frozen=True)
class ValidationIssue:
    """Single structured validation error tied to a config field path."""

    path: str
    message: str


class ConfigValidationError(ValueError):
    """Raised when a registry or configuration YAML payload fails validation."""

    def __init__(
        self,
        issues: tuple[ValidationIssue, ...],
        *,
        source: str | None = None,
    ) -> None:
        self.issues = issues
        self.source = source
        header = f"Invalid configuration ({source}):" if source else "Invalid configuration:"
        lines = [header, *(f"  - {issue.path}: {issue.message}" for issue in issues)]
        super().__init__("\n".join(lines))


@dataclass(frozen=True)
class ArtifactSource:
    """Location metadata for a Base Model, Style Adapter, or Scratch Checkpoint."""

    kind: SourceKind
    location: str
    revision: str | None = None
    subfolder: str | None = None
    weight_name: str | None = None


@dataclass(frozen=True)
class BaseModel:
    """Pretrained diffusion foundation model definition."""

    id: str
    name: str
    source: ArtifactSource
    architecture: str = "sdxl"
    vae_source: ArtifactSource | None = None
    default_resolution: int = 1024
    description: str = ""


@dataclass(frozen=True)
class StyleAdapter:
    """Fine-tuned LoRA weight artifact applied onto a Base Model."""

    id: str
    name: str
    base_model_id: str
    source: ArtifactSource
    trigger_word: str | None = None
    default_strength: float = 0.8
    centroid_path: str | None = None
    description: str = ""


@dataclass(frozen=True)
class ScratchCheckpoint:
    """Saved state of a from-scratch diffusion model at a training epoch."""

    id: str
    name: str
    dataset: str
    epoch: int
    in_channels: ChannelCount
    image_size: int
    noise_schedule: NoiseScheduleKind
    timesteps: int
    source: ArtifactSource
    description: str = ""


@dataclass(frozen=True)
class Registry:
    """Validated declarative catalog of Base Models, Style Adapters, and Scratch Checkpoints."""

    base_models: tuple[BaseModel, ...]
    style_adapters: tuple[StyleAdapter, ...]
    scratch_checkpoints: tuple[ScratchCheckpoint, ...]


@dataclass(frozen=True)
class DdpmConfig:
    """Validated Stage 1 from-scratch DDPM training and sampling configuration."""

    name: str
    dataset: DdpmDatasetKind
    in_channels: ChannelCount
    image_size: int
    noise_schedule: NoiseScheduleKind
    timesteps: int
    ddim_steps: int
    epochs: int
    batch_size: int
    learning_rate: float
    milestone_epochs: tuple[int, ...]
    output_dir: str
    base_channels: int = 64
    max_batches_per_epoch: int | None = None
    seed: int = 42


@dataclass(frozen=True)
class LoraConfig:
    """Validated Stage 2 SDXL Style Adapter LoRA training configuration."""

    name: str
    adapter_id: str
    base_model_id: str
    dataset_kind: LoraDatasetKind
    dataset_source: str
    trigger_word: str
    train_steps: int
    batch_size: int
    learning_rate: float
    output_dir: str
    resolution: int = 768
    rank: int = 16
    alpha: int = 16
    gradient_accumulation_steps: int = 4
    mixed_precision: MixedPrecisionKind = "fp16"
    use_8bit_adam: bool = True
    gradient_checkpointing: bool = True
    unet_only: bool = True
    centroid_sample_count: int = 24
    seed: int = 42


@dataclass(frozen=True)
class BenchmarkPrompt:
    """Single prompt entry inside a quantitative Benchmark prompt suite."""

    id: str
    prompt: str
    negative_prompt: str = ""
    category: str = "general"


@dataclass(frozen=True)
class BenchmarkAdapterRef:
    """Weighted Style Adapter reference inside a Benchmark Slot."""

    adapter_id: str
    strength: float


@dataclass(frozen=True)
class BenchmarkSlotSpec:
    """Candidate Slot configuration evaluated in a Benchmark."""

    label: str
    base_model_id: str
    adapters: tuple[BenchmarkAdapterRef, ...] = ()


@dataclass(frozen=True)
class BenchmarkConfig:
    """Validated quantitative CLIP Benchmark suite configuration."""

    name: str
    seed: int
    steps: int
    guidance_scale: float
    resolution: int
    prompts: tuple[BenchmarkPrompt, ...]
    slots: tuple[BenchmarkSlotSpec, ...]
