"""Streaming N-way Comparison execution seam and Run persistence helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image

from daedalus.inference.planner import (
    blind_assignment_from_run_state,
    blind_assignment_to_run_state,
    build_slot_requests,
    record_blind_vote,
    reveal_blind_assignment,
)
from daedalus.inference.records import (
    ComparisonOutcome,
    ComparisonPlan,
    ComparisonValidationError,
    InferenceAdapter,
    InferenceError,
    SlotGenerationRequest,
    SlotGenerationResult,
)
from daedalus.runs import (
    RunAdapterRef,
    RunManifest,
    RunOrigin,
    RunParameters,
    RunRecord,
    RunSlotConfig,
    RunSlotOutput,
    generate_run_id,
    save_run,
    update_run_blind_state,
)

SlotGenerator = Callable[[SlotGenerationRequest], SlotGenerationResult]


def _invoke_adapter(
    adapter: InferenceAdapter | SlotGenerator,
    request: SlotGenerationRequest,
) -> SlotGenerationResult:
    try:
        if isinstance(adapter, InferenceAdapter):
            return adapter.generate_slot(request)
        return adapter(request)
    except InferenceError:
        raise
    except Exception as exc:
        raise InferenceError(
            f"Slot {request.slot.slot_index} ({request.slot.label}) failed: {exc}"
        ) from exc


def run_comparison_stream(
    plan: ComparisonPlan,
    adapter: InferenceAdapter | SlotGenerator,
) -> Iterator[SlotGenerationResult]:
    """Execute each Slot sequentially via a replaceable adapter, yielding results as they finish."""
    for slot_request in build_slot_requests(plan):
        yield _invoke_adapter(adapter, slot_request)


def run_comparison(
    plan: ComparisonPlan,
    adapter: InferenceAdapter | SlotGenerator,
    *,
    execution_mode: str = "mock",
    created_at: str | None = None,
) -> ComparisonOutcome:
    """Execute all Slots sequentially and return an immutable ComparisonOutcome."""
    results = tuple(run_comparison_stream(plan, adapter))
    timestamp = created_at or datetime.now(UTC).isoformat().replace("+00:00", "Z")
    return ComparisonOutcome(
        plan=plan,
        results=results,
        execution_mode=execution_mode,
        created_at=timestamp,
    )


def _allocate_unique_run_id(
    runs_dir: Path,
    *,
    created_dt: datetime,
    slug: str,
) -> str:
    base_id = generate_run_id("comparison", created_at=created_dt, slug=slug)
    if not (runs_dir / base_id).exists():
        return base_id
    for suffix in range(2, 1000):
        candidate = f"{base_id}-{suffix}"
        if not (runs_dir / candidate).exists():
            return candidate
    raise InferenceError(f"Could not allocate a unique run_id in {runs_dir}")


def comparison_outcome_to_manifest(
    outcome: ComparisonOutcome,
    *,
    run_id: str,
    notes: str = "",
) -> RunManifest:
    """Convert a completed ComparisonOutcome into a canonical RunManifest."""
    plan = outcome.plan
    created_at = outcome.created_at or datetime.now(UTC).isoformat().replace("+00:00", "Z")
    slot_outputs: list[RunSlotOutput] = []

    for result in outcome.results:
        slot = result.slot
        idx = slot.slot_index
        image_relpath = f"slots/slot_{idx:02d}.png"
        strip_relpath = (
            f"strips/slot_{idx:02d}_strip.png" if result.strip_image is not None else None
        )
        slot_outputs.append(
            RunSlotOutput(
                slot=RunSlotConfig(
                    slot_index=idx,
                    label=slot.label,
                    base_model_id=slot.base_model.id,
                    adapters=tuple(
                        RunAdapterRef(adapter_id=a.adapter.id, strength=a.strength)
                        for a in slot.adapters
                    ),
                ),
                image_relpath=image_relpath,
                strip_relpath=strip_relpath,
                elapsed_seconds=result.elapsed_seconds,
                worker_label=result.worker_label,
                error=result.error,
            )
        )

    blind_state = blind_assignment_to_run_state(plan.blind) if plan.blind.enabled else None
    preset_tag = "fast-768" if plan.resolution <= 768 else "hd-1024"

    return RunManifest(
        run_id=run_id,
        kind="comparison",
        title=plan.title,
        created_at=created_at,
        parameters=RunParameters(
            prompt=plan.prompt,
            negative_prompt=plan.negative_prompt,
            seed=plan.seed,
            steps=plan.steps,
            guidance_scale=plan.guidance_scale,
            resolution=plan.resolution,
            capture_strip=plan.capture_strip,
            execution_mode=outcome.execution_mode,
            extra=(("preset", preset_tag),),
        ),
        slots=tuple(slot_outputs),
        blind_state=blind_state,
        notes=notes,
    )


def save_comparison_outcome(
    outcome: ComparisonOutcome,
    *,
    runs_dir: Path | str,
    run_id: str | None = None,
    notes: str = "",
    origin: RunOrigin = "local",
) -> RunRecord:
    """Persist a completed ComparisonOutcome (manifest, PNGs, optional strips, Blind Mode state)."""
    runs_path = Path(runs_dir)
    created_dt = datetime.now(UTC)
    if outcome.created_at:
        try:
            created_dt = datetime.fromisoformat(outcome.created_at.replace("Z", "+00:00"))
        except ValueError:
            created_dt = datetime.now(UTC)

    resolved_run_id = run_id or _allocate_unique_run_id(
        runs_path,
        created_dt=created_dt,
        slug=outcome.plan.title,
    )
    manifest = comparison_outcome_to_manifest(outcome, run_id=resolved_run_id, notes=notes)

    slot_images: dict[int, Image.Image] = {}
    slot_strips: dict[int, Image.Image] = {}
    for result in outcome.results:
        idx = result.slot.slot_index
        slot_images[idx] = result.image
        if result.strip_image is not None:
            slot_strips[idx] = result.strip_image

    return save_run(
        manifest,
        runs_dir=runs_path,
        slot_images=slot_images,
        slot_strips=slot_strips if slot_strips else None,
        origin=origin,
    )


def persist_blind_decision(
    record: RunRecord,
    *,
    winner_anonymous_label: str | None = None,
    winner_slot_index: int | None = None,
    tie: bool = False,
    reveal: bool | None = None,
) -> RunRecord:
    """Apply a Blind Mode vote/tie and/or Reveal action and persist it to manifest.json."""
    existing = record.manifest.blind_state
    if existing is None or not existing.enabled:
        raise ComparisonValidationError(
            f"Run '{record.manifest.run_id}' does not have Blind Mode enabled."
        )

    assignment = blind_assignment_from_run_state(existing)

    if tie or winner_anonymous_label is not None or winner_slot_index is not None:
        assignment = record_blind_vote(
            assignment,
            anonymous_label=winner_anonymous_label,
            slot_index=winner_slot_index,
            tie=tie,
        )

    if reveal is True:
        assignment = reveal_blind_assignment(assignment)

    return update_run_blind_state(record, blind_assignment_to_run_state(assignment))
