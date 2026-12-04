"""Immutable domain records and scorer protocol for CLIP Benchmarks (ADR-0001, ADR-0002)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from PIL import Image

from daedalus.inference.records import ResolvedSlot
from daedalus.inference.remote import WorkerFailure
from daedalus.registry import BenchmarkConfig


class EvaluationError(RuntimeError):
    """Raised when CLIP scoring, cosine math, or Benchmark execution fails validation or IO."""


class ScoreWorkerPoolExhaustedError(EvaluationError):
    """Raised when every configured remote Worker fails to execute a CLIP `/v1/score` request."""

    def __init__(self, failures: Sequence[WorkerFailure]) -> None:
        self.failures: tuple[WorkerFailure, ...] = tuple(failures)
        if not self.failures:
            message = "No remote GPU Workers are configured in the Worker Pool for CLIP scoring."
        else:
            lines = [
                f"  - {f.worker_label} ({f.url}): {f.reason}"
                for f in self.failures
            ]
            message = (
                f"All {len(self.failures)} configured Worker(s) failed CLIP scoring:\n"
                + "\n".join(lines)
            )
        super().__init__(message)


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
