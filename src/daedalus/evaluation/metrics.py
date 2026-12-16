"""Pure mathematical CLIP similarity, Benchmark aggregation, and formatting functions (ADR-0001)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import numpy.typing as npt

from daedalus.evaluation.records import (
    BenchmarkCellResult,
    BenchmarkRunOutcome,
    BenchmarkSlotAggregate,
    EvaluationError,
)
from daedalus.inference.records import ResolvedAdapter, ResolvedSlot
from daedalus.registry import (
    BenchmarkConfig,
    Registry,
    find_base_model,
    find_style_adapter,
    validate_benchmark_against_registry,
)

VectorLike = Sequence[float] | npt.NDArray[np.float32] | npt.NDArray[np.float64]


def _as_valid_1d_vector(raw: VectorLike, *, name: str) -> npt.NDArray[np.float64]:
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise EvaluationError(f"{name} must be a 1D numeric vector: {exc}") from exc

    if arr.ndim != 1:
        raise EvaluationError(f"{name} must be a 1D vector, got shape {arr.shape}")
    if arr.size == 0:
        raise EvaluationError(f"{name} must be a non-empty 1D vector")
    if not np.all(np.isfinite(arr)):
        raise EvaluationError(f"{name} must contain only finite numeric values")
    return arr


def cosine_similarity(vec_a: VectorLike, vec_b: VectorLike) -> float:
    """Compute bounded cosine similarity in [-1.0, 1.0] between two non-zero 1D vectors."""
    a = _as_valid_1d_vector(vec_a, name="vec_a")
    b = _as_valid_1d_vector(vec_b, name="vec_b")

    if a.shape != b.shape:
        raise EvaluationError(
            f"Vector dimensions must match for cosine similarity: {a.shape[0]} vs {b.shape[0]}"
        )

    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a <= 0.0 or not math.isfinite(norm_a):
        raise EvaluationError("Cannot compute cosine similarity for zero-norm vector vec_a")
    if norm_b <= 0.0 or not math.isfinite(norm_b):
        raise EvaluationError("Cannot compute cosine similarity for zero-norm vector vec_b")

    raw_cos = float(np.dot(a, b) / (norm_a * norm_b))
    if not math.isfinite(raw_cos):
        raise EvaluationError("Cosine similarity produced a non-finite result")
    return max(-1.0, min(1.0, raw_cos))


def combine_weighted_centroids(
    weighted_vectors: Sequence[tuple[Sequence[float], float]],
) -> tuple[float, ...] | None:
    """Blend one or more weighted style centroids into a single L2-normalized target vector."""
    active = [(vec, float(weight)) for vec, weight in weighted_vectors if weight > 0.0]
    if not active:
        return None

    first = _as_valid_1d_vector(active[0][0], name="centroid[0]")
    dim = first.shape[0]
    acc = np.zeros(dim, dtype=np.float64)

    for idx, (vec, weight) in enumerate(active):
        arr = _as_valid_1d_vector(vec, name=f"centroid[{idx}]")
        if arr.shape[0] != dim:
            raise EvaluationError(
                f"Centroid dimension mismatch when blending: expected {dim}, got {arr.shape[0]}"
            )
        norm = float(np.linalg.norm(arr))
        if norm <= 0.0:
            raise EvaluationError(f"Centroid[{idx}] has zero norm and cannot be blended")
        acc += (arr / norm) * weight

    acc_norm = float(np.linalg.norm(acc))
    if acc_norm <= 0.0 or not math.isfinite(acc_norm):
        raise EvaluationError("Blended style centroid collapsed to zero norm")

    unit = acc / acc_norm
    return tuple(float(x) for x in unit.tolist())


def select_benchmark_slots(
    config: BenchmarkConfig,
    *,
    slot_indices: Sequence[int] | None = None,
    slot_selectors: Sequence[str] | None = None,
) -> BenchmarkConfig:
    """Return a BenchmarkConfig filtered to the selected subset of Slots in suite order."""
    if slot_indices is None and slot_selectors is None:
        return config
    if slot_indices is not None and slot_selectors is not None:
        raise EvaluationError("Provide either slot_indices or slot_selectors, not both.")

    total = len(config.slots)
    chosen: set[int] = set()

    if slot_indices is not None:
        if not slot_indices:
            raise EvaluationError("Select at least one Benchmark Slot to evaluate.")
        for raw_idx in slot_indices:
            if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
                raise EvaluationError(
                    f"Benchmark Slot index must be an integer, got {raw_idx!r}."
                )
            if raw_idx < 0 or raw_idx >= total:
                raise EvaluationError(
                    f"Benchmark Slot index {raw_idx} is out of range [0, {total - 1}]."
                )
            chosen.add(raw_idx)
    elif slot_selectors is not None:
        if not slot_selectors:
            raise EvaluationError("Select at least one Benchmark Slot to evaluate.")
        available = ", ".join(f"{idx}:{slot.label}" for idx, slot in enumerate(config.slots))
        for raw_sel in slot_selectors:
            needle = raw_sel.strip()
            if not needle:
                raise EvaluationError("Benchmark Slot selector must be a non-empty label or index.")
            exact_matches = [
                idx for idx, slot in enumerate(config.slots) if slot.label == needle
            ]
            if exact_matches:
                chosen.add(exact_matches[0])
                continue
            ci_matches = [
                idx
                for idx, slot in enumerate(config.slots)
                if slot.label.lower() == needle.lower()
            ]
            if len(ci_matches) == 1:
                chosen.add(ci_matches[0])
                continue
            if needle.isdigit():
                parsed_idx = int(needle)
                if 0 <= parsed_idx < total:
                    chosen.add(parsed_idx)
                    continue
            raise EvaluationError(
                f"Unknown Benchmark Slot '{needle}' in suite '{config.name}'. "
                f"Available slots: {available}"
            )

    filtered_slots = tuple(config.slots[idx] for idx in sorted(chosen))
    return replace(config, slots=filtered_slots)


def resolve_benchmark_slots(
    config: BenchmarkConfig,
    registry: Registry,
    *,
    apply_trigger_words: bool = True,
) -> tuple[ResolvedSlot, ...]:
    """Validate BenchmarkConfig against the Registry and resolve immutable Slot records."""
    validate_benchmark_against_registry(config, registry)
    resolved: list[ResolvedSlot] = []
    for slot_idx, spec in enumerate(config.slots):
        base_model = find_base_model(registry, spec.base_model_id)
        if base_model is None:
            raise EvaluationError(
                f"Slot '{spec.label}' references unknown Base Model '{spec.base_model_id}'"
            )
        adapters: list[ResolvedAdapter] = []
        for ref in spec.adapters:
            adapter = find_style_adapter(registry, ref.adapter_id)
            if adapter is None:
                raise EvaluationError(
                    f"Slot '{spec.label}' references unknown Style Adapter '{ref.adapter_id}'"
                )
            adapters.append(
                ResolvedAdapter(adapter=adapter, strength=round(float(ref.strength), 4))
            )
        resolved.append(
            ResolvedSlot(
                slot_index=slot_idx,
                label=spec.label,
                base_model=base_model,
                adapters=tuple(adapters),
                apply_trigger_words=apply_trigger_words,
            )
        )
    return tuple(resolved)


def aggregate_benchmark_scores(
    cells: Sequence[BenchmarkCellResult],
) -> tuple[BenchmarkSlotAggregate, ...]:
    """Aggregate per-cell CLIP scores into ranked per-Slot summaries with sample count n and std."""
    if not cells:
        return ()

    grouped: dict[tuple[int, str], list[BenchmarkCellResult]] = {}
    for cell in cells:
        key = (cell.slot_index, cell.slot.label)
        grouped.setdefault(key, []).append(cell)

    unranked: list[BenchmarkSlotAggregate] = []
    for (slot_index, slot_label), group in grouped.items():
        text_arr = np.asarray([c.clip_text_score for c in group], dtype=np.float64)
        mean_text = float(np.mean(text_arr))
        std_text = float(np.std(text_arr, ddof=0))
        min_text = float(np.min(text_arr))
        max_text = float(np.max(text_arr))

        style_vals = [c.clip_style_score for c in group if c.clip_style_score is not None]
        mean_style: float | None = None
        std_style: float | None = None
        min_style: float | None = None
        max_style: float | None = None
        if style_vals:
            style_arr = np.asarray(style_vals, dtype=np.float64)
            mean_style = float(np.mean(style_arr))
            std_style = float(np.std(style_arr, ddof=0))
            min_style = float(np.min(style_arr))
            max_style = float(np.max(style_arr))
            composite = 0.5 * mean_text + 0.5 * mean_style
        else:
            composite = mean_text

        unranked.append(
            BenchmarkSlotAggregate(
                rank=0,
                slot_index=slot_index,
                slot_label=slot_label,
                sample_count=len(group),
                mean_clip_text=mean_text,
                std_clip_text=std_text,
                min_clip_text=min_text,
                max_clip_text=max_text,
                mean_clip_style=mean_style,
                std_clip_style=std_style,
                min_clip_style=min_style,
                max_clip_style=max_style,
                composite_score=composite,
            )
        )

    ordered = sorted(
        unranked,
        key=lambda agg: (
            -round(agg.composite_score, 10),
            -round(agg.mean_clip_text, 10),
            -(round(agg.mean_clip_style, 10) if agg.mean_clip_style is not None else -2.0),
            agg.slot_index,
            agg.slot_label,
        ),
    )

    return tuple(
        BenchmarkSlotAggregate(
            rank=idx,
            slot_index=agg.slot_index,
            slot_label=agg.slot_label,
            sample_count=agg.sample_count,
            mean_clip_text=agg.mean_clip_text,
            std_clip_text=agg.std_clip_text,
            min_clip_text=agg.min_clip_text,
            max_clip_text=agg.max_clip_text,
            mean_clip_style=agg.mean_clip_style,
            std_clip_style=agg.std_clip_style,
            min_clip_style=agg.min_clip_style,
            max_clip_style=agg.max_clip_style,
            composite_score=agg.composite_score,
        )
        for idx, agg in enumerate(ordered, start=1)
    )


def format_benchmark_ranking_table(outcome: BenchmarkRunOutcome) -> str:
    """Format a deterministic, readable CLI ranking table with n and mean ± std spread."""
    headers = (
        "Rank",
        "Slot",
        "n",
        "CLIP Text (mean ± std)",
        "CLIP Style (mean ± std)",
        "Composite",
    )
    rows: list[tuple[str, ...]] = []
    for agg in outcome.aggregates:
        text_cell = f"{agg.mean_clip_text:.4f} ± {agg.std_clip_text:.4f}"
        style_cell = (
            f"{agg.mean_clip_style:.4f} ± {agg.std_clip_style:.4f}"
            if agg.mean_clip_style is not None and agg.std_clip_style is not None
            else "—"
        )
        rows.append(
            (
                f"#{agg.rank}",
                agg.slot_label,
                str(agg.sample_count),
                text_cell,
                style_cell,
                f"{agg.composite_score:.4f}",
            )
        )

    widths = [
        max(len(headers[col]), *(len(r[col]) for r in rows)) if rows else len(headers[col])
        for col in range(len(headers))
    ]

    def _fmt_row(values: Sequence[str]) -> str:
        parts = [
            values[i].rjust(widths[i]) if i in {0, 2, 5} else values[i].ljust(widths[i])
            for i in range(len(values))
        ]
        return " | ".join(parts)

    sep = "-+-".join("-" * w for w in widths)
    lines = [
        f"Benchmark Suite: {outcome.config.name} "
        f"(mode={outcome.execution_mode}, scorer={outcome.scorer_model}, "
        f"prompts={len(outcome.config.prompts)}, slots={len(outcome.slots)})",
        _fmt_row(headers),
        sep,
        *(_fmt_row(r) for r in rows),
    ]
    return "\n".join(lines)
