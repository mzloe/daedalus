"""Immutable domain records and scorer protocol for CLIP Benchmarks (ADR-0001, ADR-0002)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from PIL import Image

from daedalus.inference.records import ResolvedSlot
from daedalus.registry import BenchmarkConfig
from daedalus.runs.records import RunRecord
from daedalus.workers.records import WorkerFailoverEvent


class EvaluationError(RuntimeError):
    """Raised when CLIP scoring, cosine math, or Benchmark execution fails validation or IO."""


@dataclass(frozen=True)
class ClipScoreRequest:
    """Single-image CLIP alignment and optional style-centroid scoring request."""

    image: Image.Image
    prompt: str
    style_centroid: tuple[float, ...] | None = None
    style_adapter_id: str | None = None
    slot_label: str = ""
    adapter_ids: tuple[str, ...] = ()
    adapter_strengths: tuple[float, ...] = ()


@dataclass(frozen=True)
class ClipScoreResult:
    """Quantitative CLIP text-alignment and optional style-centroid similarity scores."""

    clip_text_score: float
    clip_style_score: float | None = None
    scorer_model: str = "mock-clip-ViT-B-32"
    elapsed_seconds: float = 0.0
    worker_label: str | None = None


@dataclass(frozen=True)
class BenchmarkCellResult:
    """Completed generation + CLIP scoring result for one (prompt, Slot) cell."""

    prompt_index: int
    prompt_id: str
    prompt: str
    category: str
    slot_index: int
    slot: ResolvedSlot
    image: Image.Image
    clip_text_score: float
    clip_style_score: float | None = None
    generation_seconds: float = 0.0
    scoring_seconds: float = 0.0
    worker_label: str = "mock"
    scorer_model: str = "mock-clip-ViT-B-32"


@dataclass(frozen=True)
class BenchmarkSlotAggregate:
    """Aggregate per-Slot CLIP stats (mean, std, min, max, sample count n, deterministic rank)."""

    rank: int
    slot_index: int
    slot_label: str
    sample_count: int
    mean_clip_text: float
    std_clip_text: float
    min_clip_text: float
    max_clip_text: float
    mean_clip_style: float | None = None
    std_clip_style: float | None = None
    min_clip_style: float | None = None
    max_clip_style: float | None = None
    composite_score: float = 0.0


@dataclass(frozen=True)
class BenchmarkPlan:
    """Validated, immutable CLIP Benchmark plan ready for sequential cell execution."""

    config: BenchmarkConfig
    slots: tuple[ResolvedSlot, ...]
    centroids: tuple[tuple[str, tuple[float, ...]], ...] = ()
    missing_centroid_adapters: tuple[str, ...] = ()
    apply_trigger_words: bool = True

    @property
    def centroids_map(self) -> dict[str, tuple[float, ...]]:
        """Return loaded Style Adapter centroids as an adapter_id -> vector mapping."""
        return dict(self.centroids)

    @property
    def total_prompts(self) -> int:
        return len(self.config.prompts)

    @property
    def total_slots(self) -> int:
        return len(self.slots)

    @property
    def total_cells(self) -> int:
        return len(self.config.prompts) * len(self.slots)


@dataclass(frozen=True)
class BenchmarkProgressEvent:
    """Streaming progress event yielded after each (prompt, Slot) cell finishes."""

    cell: BenchmarkCellResult
    completed_cells: int
    total_cells: int
    total_prompts: int
    total_slots: int


@dataclass(frozen=True)
class BenchmarkRunOutcome:
    """Completed quantitative CLIP Benchmark outcome combining cells and ranked Slot aggregates."""

    config: BenchmarkConfig
    slots: tuple[ResolvedSlot, ...]
    cells: tuple[BenchmarkCellResult, ...]
    aggregates: tuple[BenchmarkSlotAggregate, ...]
    execution_mode: str = "mock"
    scorer_model: str = "mock-clip-ViT-B-32"
    created_at: str = ""
    missing_centroid_adapters: tuple[str, ...] = ()
    apply_trigger_words: bool = True


@dataclass(frozen=True)
class BenchmarkStartedEvent:
    """Lifecycle event emitted once before Benchmark cell execution begins."""

    config: BenchmarkConfig
    slots: tuple[ResolvedSlot, ...]
    execution_mode: str
    scorer_model: str
    total_prompts: int
    total_slots: int
    total_cells: int
    missing_centroid_adapters: tuple[str, ...] = ()
    apply_trigger_words: bool = True


@dataclass(frozen=True)
class BenchmarkFailoverEvent:
    """Lifecycle event emitted when remote Worker dispatch fails over during a Benchmark."""

    failover: WorkerFailoverEvent


@dataclass(frozen=True)
class BenchmarkCellCompletedEvent:
    """Lifecycle event emitted after one (prompt, Slot) cell finishes generation and scoring."""

    cell: BenchmarkCellResult
    completed_cells: int
    total_cells: int
    total_prompts: int
    total_slots: int
    partial_aggregates: tuple[BenchmarkSlotAggregate, ...] = ()


@dataclass(frozen=True)
class BenchmarkRunSavedEvent:
    """Lifecycle event emitted after a complete or partial Benchmark Run is saved to disk."""

    record: RunRecord
    outcome: BenchmarkRunOutcome
    partial: bool
    completed_cells: int
    total_cells: int


@dataclass(frozen=True)
class BenchmarkFailedEvent:
    """Lifecycle event emitted when Benchmark execution or Run persistence fails."""

    detail: str
    completed_cells: int
    total_cells: int
    saved_record: RunRecord | None = None
    partial_save_error: str | None = None

    @property
    def partial_saved(self) -> bool:
        return self.saved_record is not None

    @property
    def saved_run_id(self) -> str | None:
        return self.saved_record.manifest.run_id if self.saved_record is not None else None


BenchmarkStreamEvent = (
    BenchmarkStartedEvent
    | BenchmarkFailoverEvent
    | BenchmarkCellCompletedEvent
    | BenchmarkRunSavedEvent
    | BenchmarkFailedEvent
)


@runtime_checkable
class ClipScorer(Protocol):
    """Replaceable single-item CLIP scorer seam (Mock, local OpenCLIP GPU, or Remote Worker)."""

    @property
    def model_name(self) -> str:
        """Human-readable identifier of the CLIP scoring backbone."""
        ...

    def score(self, request: ClipScoreRequest) -> ClipScoreResult:
        """Compute CLIP text-image alignment and optional style-centroid cosine similarity."""
        ...
