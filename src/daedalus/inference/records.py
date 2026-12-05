"""Immutable domain records and errors for N-way Comparison inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from PIL import Image

from daedalus.registry import BaseModel, StyleAdapter

ResolutionPreset = Literal[768, 1024]
ALLOWED_RESOLUTIONS: tuple[int, ...] = (768, 1024)
MAX_ADAPTERS_PER_SLOT = 2


class InferenceError(RuntimeError):
    """Raised when an inference adapter fails while generating a Slot."""


class ComparisonValidationError(ValueError):
    """Raised when a Comparison request or Blind Mode update fails validation."""

    def __init__(self, issues: tuple[str, ...] | str) -> None:
        if isinstance(issues, str):
            self.issues: tuple[str, ...] = (issues,)
        else:
            self.issues = tuple(issues)
        if len(self.issues) == 1:
            message = self.issues[0]
        else:
            joined = "\n".join(f"  - {item}" for item in self.issues)
            message = f"Invalid Comparison request:\n{joined}"
        super().__init__(message)


@dataclass(frozen=True)
class AdapterWeight:
    """Weighted Style Adapter reference inside a SlotSpec."""

    adapter_id: str
    strength: float


@dataclass(frozen=True)
class SlotSpec:
    """Unvalidated candidate Slot specification for a Comparison."""

    base_model_id: str
    adapters: tuple[AdapterWeight, ...] = ()
    label: str | None = None


@dataclass(frozen=True)
class ResolvedAdapter:
    """Validated Style Adapter resolved against the Registry with bounded strength."""

    adapter: StyleAdapter
    strength: float


@dataclass(frozen=True)
class ResolvedSlot:
    """Validated Comparison Slot resolved against the Registry."""

    slot_index: int
    label: str
    base_model: BaseModel
    adapters: tuple[ResolvedAdapter, ...] = ()


@dataclass(frozen=True)
class ComparisonRequest:
    """Boundary input describing an N-way Comparison across 2..N Slots."""

    prompt: str
    slots: tuple[SlotSpec, ...]
    negative_prompt: str = ""
    seed: int = 42
    steps: int = 25
    guidance_scale: float = 7.5
    resolution: int = 768
    capture_strip: bool = False
    blind_mode: bool = False
    blind_seed: int | None = None
    title: str | None = None


@dataclass(frozen=True)
class BlindAssignment:
    """Immutable Blind Mode mapping, optional winner pick, and reveal status (ADR-0004)."""

    enabled: bool
    display_order: tuple[int, ...]
    anonymous_labels: tuple[str, ...] = ()
    winner_anonymous_label: str | None = None
    winner_slot_index: int | None = None
    tie: bool = False
    revealed: bool = False


@dataclass(frozen=True)
class ComparisonPlan:
    """Validated, immutable N-way Comparison plan ready for sequential Slot execution."""

    prompt: str
    negative_prompt: str
    seed: int
    steps: int
    guidance_scale: float
    resolution: int
    capture_strip: bool
    slots: tuple[ResolvedSlot, ...]
    blind: BlindAssignment
    title: str


@dataclass(frozen=True)
class SlotGenerationRequest:
    """Single-Slot generation payload dispatched to a replaceable InferenceAdapter."""

    slot: ResolvedSlot
    prompt: str
    negative_prompt: str
    seed: int
    steps: int
    guidance_scale: float
    resolution: int
    capture_strip: bool


@dataclass(frozen=True)
class SlotGenerationResult:
    """Output produced by an InferenceAdapter for one Comparison Slot."""

    slot: ResolvedSlot
    image: Image.Image
    strip_image: Image.Image | None = None
    elapsed_seconds: float = 0.0
    worker_label: str = "mock"
    error: str | None = None


@dataclass(frozen=True)
class ComparisonOutcome:
    """Completed N-way Comparison combining its validated plan and sequential Slot outputs."""

    plan: ComparisonPlan
    results: tuple[SlotGenerationResult, ...]
    execution_mode: str = "mock"
    created_at: str = ""


@runtime_checkable
class InferenceAdapter(Protocol):
    """Replaceable single-Slot generation seam (Mock, local CUDA SDXL, or Remote Worker)."""

    @property
    def label(self) -> str:
        """Human-readable label identifying the executing backend or Worker."""
        ...

    def generate_slot(self, request: SlotGenerationRequest) -> SlotGenerationResult:
        """Generate one Slot's image (and optional denoising strip) deterministically."""
        ...
