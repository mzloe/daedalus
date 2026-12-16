"""Immutable domain records and errors for N-way Comparison inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from PIL import Image

from daedalus.registry import BaseModel, StyleAdapter
from daedalus.runs.records import RunBlindState, RunRecord
from daedalus.workers.records import WorkerFailoverEvent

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
    apply_trigger_words: bool | None = None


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
    apply_trigger_words: bool = True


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
    apply_trigger_words: bool = True
    blind_mode: bool = False
    blind_seed: int | None = None
    title: str | None = None


@dataclass(frozen=True)
class GenerationParameters:
    """Validated shared generation parameters for Comparison and Worker Slot requests."""

    prompt: str
    negative_prompt: str
    seed: int
    steps: int
    guidance_scale: float
    resolution: int
    capture_strip: bool
    apply_trigger_words: bool = True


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
    blind: RunBlindState
    title: str
    apply_trigger_words: bool = True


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
    apply_trigger_words: bool = True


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


@dataclass(frozen=True)
class ComparisonStartedEvent:
    """Lifecycle event emitted once before sequential Slot execution begins."""

    plan: ComparisonPlan
    execution_mode: str
    total_slots: int


@dataclass(frozen=True)
class ComparisonSlotStartedEvent:
    """Lifecycle event emitted immediately before dispatching one Slot to the adapter."""

    slot: ResolvedSlot
    slot_index: int
    total_slots: int


@dataclass(frozen=True)
class ComparisonFailoverEvent:
    """Lifecycle event emitted when remote Worker dispatch fails over to a backup Worker."""

    failover: WorkerFailoverEvent


@dataclass(frozen=True)
class ComparisonSlotCompletedEvent:
    """Lifecycle event emitted immediately after one Slot finishes generating."""

    result: SlotGenerationResult
    completed_slots: int
    total_slots: int


@dataclass(frozen=True)
class ComparisonRunSavedEvent:
    """Lifecycle event emitted after a complete or partial Comparison Run is saved to disk."""

    record: RunRecord
    outcome: ComparisonOutcome
    partial: bool
    completed_slots: int
    total_slots: int


@dataclass(frozen=True)
class ComparisonFailedEvent:
    """Lifecycle event emitted when Slot execution or Run persistence fails."""

    detail: str
    completed_slots: int
    total_slots: int
    failed_slot_index: int | None = None
    saved_record: RunRecord | None = None
    partial_save_error: str | None = None

    @property
    def partial_saved(self) -> bool:
        return self.saved_record is not None

    @property
    def saved_run_id(self) -> str | None:
        return self.saved_record.manifest.run_id if self.saved_record is not None else None


ComparisonStreamEvent = (
    ComparisonStartedEvent
    | ComparisonSlotStartedEvent
    | ComparisonFailoverEvent
    | ComparisonSlotCompletedEvent
    | ComparisonRunSavedEvent
    | ComparisonFailedEvent
)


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
