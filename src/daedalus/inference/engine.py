"""Streaming N-way Comparison execution seam and Run persistence helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image

from daedalus.inference.planner import (
    build_slot_requests,
    record_blind_vote,
    reveal_blind_assignment,
)
from daedalus.inference.records import (
    ComparisonFailedEvent,
    ComparisonFailoverEvent,
    ComparisonOutcome,
    ComparisonPlan,
    ComparisonRunSavedEvent,
    ComparisonSlotCompletedEvent,
    ComparisonSlotStartedEvent,
    ComparisonStartedEvent,
    ComparisonStreamEvent,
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
    RunPersistenceError,
    RunRecord,
    RunSlotConfig,
    RunSlotOutput,
    allocate_unique_run_id,
    save_run,
    update_run_blind_state,
)
from daedalus.workers import (
    GpuBackendCache,
    WorkerFailoverEvent,
    WorkerPoolExhaustedError,
    WorkerPoolStore,
    utc_now_iso,
)

SlotGenerator = Callable[[SlotGenerationRequest], SlotGenerationResult]
FailoverDrainer = Callable[[], Sequence[WorkerFailoverEvent]]


def _invoke_adapter(
    adapter: InferenceAdapter | SlotGenerator,
    request: SlotGenerationRequest,
) -> SlotGenerationResult:
    try:
        if isinstance(adapter, InferenceAdapter):
            return adapter.generate_slot(request)
        return adapter(request)
    except (InferenceError, WorkerPoolExhaustedError):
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
                    apply_trigger_words=slot.apply_trigger_words,
                ),
                image_relpath=image_relpath,
                strip_relpath=strip_relpath,
                elapsed_seconds=result.elapsed_seconds,
                worker_label=result.worker_label,
                error=result.error,
            )
        )

    blind_state = plan.blind if plan.blind.enabled else None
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
            apply_trigger_words=plan.apply_trigger_words,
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

    resolved_run_id = run_id or allocate_unique_run_id(
        runs_path,
        "comparison",
        created_at=created_dt,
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

    updated_blind = existing

    if tie or winner_anonymous_label is not None or winner_slot_index is not None:
        updated_blind = record_blind_vote(
            updated_blind,
            anonymous_label=winner_anonymous_label,
            slot_index=winner_slot_index,
            tie=tie,
        )

    if reveal is True:
        updated_blind = reveal_blind_assignment(updated_blind)

    return update_run_blind_state(record, updated_blind)


def build_partial_comparison_plan(
    plan: ComparisonPlan,
    completed: Sequence[SlotGenerationResult],
) -> ComparisonPlan:
    """Create a partial ComparisonPlan restricted to completed Slots (preserving Blind Mode)."""
    partial_title = (
        plan.title if plan.title.startswith("[Partial]") else f"[Partial] {plan.title}"
    )
    completed_indices = {r.slot.slot_index for r in completed}
    partial_blind = plan.blind
    if plan.blind.enabled:
        filtered_order = tuple(i for i in plan.blind.display_order if i in completed_indices)
        filtered_labels = tuple(
            lbl
            for i, lbl in zip(plan.blind.display_order, plan.blind.anonymous_labels, strict=True)
            if i in completed_indices
        )
        partial_blind = replace(
            plan.blind,
            display_order=filtered_order,
            anonymous_labels=filtered_labels,
        )
    return replace(
        plan,
        title=partial_title,
        slots=tuple(r.slot for r in completed),
        blind=partial_blind,
    )


def _resolve_failover_drainer(
    *,
    worker_pool: WorkerPoolStore | None,
    drain_failovers: FailoverDrainer | None,
    adapter: InferenceAdapter | SlotGenerator,
) -> tuple[FailoverDrainer | None, bool]:
    """Return `(drainer, clear_before_start)` for draining failover events cleanly."""
    if drain_failovers is not None:
        return drain_failovers, False
    if worker_pool is not None:
        return worker_pool.drain_failovers, True
    adapter_store = getattr(adapter, "pool_store", None)
    if isinstance(adapter_store, WorkerPoolStore):
        return adapter_store.drain_failovers, True
    return None, False


def stream_comparison_and_save_run(
    plan: ComparisonPlan,
    adapter: InferenceAdapter | SlotGenerator,
    *,
    runs_dir: Path | str,
    execution_mode: str = "mock",
    origin: RunOrigin = "local",
    notes: str = "",
    worker_pool: WorkerPoolStore | None = None,
    drain_failovers: FailoverDrainer | None = None,
    gpu_cache: GpuBackendCache | None = None,
) -> Iterator[ComparisonStreamEvent]:
    """Execute a Comparison sequentially, emit lifecycle events, and save full or partial Run."""
    total_slots = len(plan.slots)
    failover_drainer, clear_before_start = _resolve_failover_drainer(
        worker_pool=worker_pool,
        drain_failovers=drain_failovers,
        adapter=adapter,
    )
    if clear_before_start and failover_drainer is not None:
        failover_drainer()

    yield ComparisonStartedEvent(
        plan=plan,
        execution_mode=execution_mode,
        total_slots=total_slots,
    )

    collected: list[SlotGenerationResult] = []
    stream = run_comparison_stream(plan, adapter)
    current_slot_index: int | None = None
    try:
        for slot in plan.slots:
            current_slot_index = slot.slot_index
            yield ComparisonSlotStartedEvent(
                slot=slot,
                slot_index=slot.slot_index,
                total_slots=total_slots,
            )
            if gpu_cache is not None:
                gpu_cache.evict_clip_scorer()
                gpu_cache.evict_sdxl_pipelines(keep_base_model_id=slot.base_model.id)
            result = next(stream)
            if failover_drainer is not None:
                for fo in failover_drainer():
                    yield ComparisonFailoverEvent(failover=fo)
            collected.append(result)
            yield ComparisonSlotCompletedEvent(
                result=result,
                completed_slots=len(collected),
                total_slots=total_slots,
            )
    except (InferenceError, WorkerPoolExhaustedError) as exc:
        if failover_drainer is not None:
            for fo in failover_drainer():
                yield ComparisonFailoverEvent(failover=fo)

        saved_partial: RunRecord | None = None
        partial_save_error: str | None = None
        if collected:
            try:
                partial_plan = build_partial_comparison_plan(plan, collected)
                slot_desc = (
                    f"Slot {current_slot_index + 1}"
                    if current_slot_index is not None
                    else "a later Slot"
                )
                partial_notes = (
                    f"Partial Comparison ({len(collected)}/{total_slots} Slots completed; "
                    f"{slot_desc} failed): {exc}"
                )
                partial_outcome = ComparisonOutcome(
                    plan=partial_plan,
                    results=tuple(collected),
                    execution_mode=execution_mode,
                    created_at=utc_now_iso(),
                )
                saved_partial = save_comparison_outcome(
                    partial_outcome,
                    runs_dir=runs_dir,
                    notes=partial_notes,
                    origin=origin,
                )
                yield ComparisonRunSavedEvent(
                    record=saved_partial,
                    outcome=partial_outcome,
                    partial=True,
                    completed_slots=len(collected),
                    total_slots=total_slots,
                )
            except (RunPersistenceError, OSError) as save_exc:
                saved_partial = None
                partial_save_error = str(save_exc)

        yield ComparisonFailedEvent(
            detail=str(exc),
            completed_slots=len(collected),
            total_slots=total_slots,
            failed_slot_index=current_slot_index,
            saved_record=saved_partial,
            partial_save_error=partial_save_error,
        )
        return

    outcome = ComparisonOutcome(
        plan=plan,
        results=tuple(collected),
        execution_mode=execution_mode,
        created_at=utc_now_iso(),
    )
    try:
        saved_record = save_comparison_outcome(
            outcome,
            runs_dir=runs_dir,
            notes=notes,
            origin=origin,
        )
    except (RunPersistenceError, OSError) as save_exc:
        yield ComparisonFailedEvent(
            detail=f"All {total_slots} Slots completed, but saving Run failed: {save_exc}",
            completed_slots=len(collected),
            total_slots=total_slots,
            failed_slot_index=None,
            saved_record=None,
            partial_save_error=None,
        )
        return

    yield ComparisonRunSavedEvent(
        record=saved_record,
        outcome=outcome,
        partial=False,
        completed_slots=len(collected),
        total_slots=total_slots,
    )
