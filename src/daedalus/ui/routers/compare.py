"""Thin FastAPI router for live N-way Comparisons, NDJSON streaming, and Blind Mode updates."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import replace
from typing import Annotated, Any

from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import StreamingResponse

from daedalus.inference import (
    ComparisonOutcome,
    ComparisonPlan,
    ComparisonValidationError,
    InferenceAdapter,
    InferenceError,
    SlotGenerationResult,
    SlotGenerator,
    persist_blind_decision,
    plan_comparison,
    run_comparison_stream,
    save_comparison_outcome,
)
from daedalus.inference.planner import parse_comparison_request
from daedalus.registry import Registry
from daedalus.runs import (
    RunPersistenceError,
    list_runs,
    validate_run_id,
)
from daedalus.ui.presenter import (
    find_run_by_id,
    serialize_run_detail,
    serialize_run_summary,
)
from daedalus.ui.records import StudioConfig
from daedalus.ui.routers.common import (
    ndjson_line,
    resolve_compare_adapter,
    serialize_failover_event,
)
from daedalus.workers import (
    GpuBackendCache,
    WorkerFailoverEvent,
    WorkerPoolExhaustedError,
    WorkerPoolStore,
    image_to_png_data_url,
    utc_now_iso,
)


def _serialize_plan(
    plan: ComparisonPlan,
    *,
    mode: str,
    execution_available: bool,
    unavailable_reason: str | None,
) -> dict[str, object]:
    return {
        "title": plan.title,
        "prompt": plan.prompt,
        "negative_prompt": plan.negative_prompt,
        "seed": plan.seed,
        "steps": plan.steps,
        "guidance_scale": plan.guidance_scale,
        "resolution": plan.resolution,
        "capture_strip": plan.capture_strip,
        "mode": mode,
        "execution_available": execution_available,
        "unavailable_reason": unavailable_reason,
        "slots": [
            {
                "slot_index": slot.slot_index,
                "label": slot.label,
                "base_model_id": slot.base_model.id,
                "adapters": [
                    {"adapter_id": a.adapter.id, "strength": a.strength} for a in slot.adapters
                ],
            }
            for slot in plan.slots
        ],
        "blind_state": {
            "enabled": plan.blind.enabled,
            "display_order": list(plan.blind.display_order),
            "anonymous_labels": list(plan.blind.anonymous_labels),
            "winner_anonymous_label": plan.blind.winner_anonymous_label,
            "winner_slot_index": plan.blind.winner_slot_index,
            "revealed": plan.blind.revealed,
        },
    }


def _build_partial_comparison_plan(
    plan: ComparisonPlan,
    completed: Sequence[SlotGenerationResult],
) -> ComparisonPlan:
    """Create a partial ComparisonPlan restricted to completed Slots for ADR-0003 persistence."""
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


def create_compare_router(
    config: StudioConfig,
    registry: Registry,
    *,
    adapter: InferenceAdapter | SlotGenerator | None = None,
    worker_pool: WorkerPoolStore | None = None,
    gpu_cache: GpuBackendCache | None = None,
) -> APIRouter:
    """Create the FastAPI router mounted at `/api/compare`."""
    router = APIRouter(tags=["compare"])
    backend_cache = gpu_cache if gpu_cache is not None else GpuBackendCache()

    @router.post("/plan")
    def api_compare_plan(
        payload: Annotated[dict[str, Any], Body()],
    ) -> dict[str, object]:
        try:
            req = parse_comparison_request(payload)
            plan = plan_comparison(req, registry)
        except (ComparisonValidationError, ValueError, InferenceError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        resolved_adapter, effective_mode, unavailable_reason = resolve_compare_adapter(
            config,
            registry,
            slots=plan.slots,
            override_adapter=adapter,
            worker_pool=worker_pool,
            gpu_cache=backend_cache,
        )
        return _serialize_plan(
            plan,
            mode=effective_mode,
            execution_available=resolved_adapter is not None,
            unavailable_reason=unavailable_reason,
        )

    @router.post("/run")
    def api_compare_run(
        payload: Annotated[dict[str, Any], Body()],
    ) -> StreamingResponse:
        try:
            req = parse_comparison_request(payload)
            plan = plan_comparison(req, registry)
        except (ComparisonValidationError, ValueError, InferenceError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        failover_events: list[WorkerFailoverEvent] = []
        resolved_adapter, effective_mode, unavailable_reason = resolve_compare_adapter(
            config,
            registry,
            slots=plan.slots,
            override_adapter=adapter,
            worker_pool=worker_pool,
            gpu_cache=backend_cache,
            failover_sink=failover_events,
        )
        if resolved_adapter is None:
            raise HTTPException(
                status_code=503,
                detail=unavailable_reason
                or "No inference adapter is available for live Comparison execution.",
            )

        total_slots = len(plan.slots)

        def _event_stream() -> Iterator[str]:
            yield ndjson_line(
                {
                    "event": "plan",
                    "plan": _serialize_plan(
                        plan,
                        mode=effective_mode,
                        execution_available=True,
                        unavailable_reason=None,
                    ),
                }
            )

            collected: list[SlotGenerationResult] = []
            stream = run_comparison_stream(plan, resolved_adapter)
            emitted_failovers = 0
            current_slot_index: int | None = None
            try:
                for slot in plan.slots:
                    current_slot_index = slot.slot_index
                    yield ndjson_line(
                        {
                            "event": "slot_started",
                            "slot_index": slot.slot_index,
                            "total_slots": total_slots,
                        }
                    )
                    result = next(stream)
                    while emitted_failovers < len(failover_events):
                        fo = failover_events[emitted_failovers]
                        emitted_failovers += 1
                        yield ndjson_line(serialize_failover_event(fo, include_slot_index=True))
                    collected.append(result)
                    yield ndjson_line(
                        {
                            "event": "slot_completed",
                            "slot_index": result.slot.slot_index,
                            "total_slots": total_slots,
                            "elapsed_seconds": result.elapsed_seconds,
                            "worker_label": result.worker_label,
                            "image_data_url": image_to_png_data_url(result.image),
                            "strip_data_url": (
                                image_to_png_data_url(result.strip_image)
                                if result.strip_image is not None
                                else None
                            ),
                            "error": result.error,
                        }
                    )

                outcome = ComparisonOutcome(
                    plan=plan,
                    results=tuple(collected),
                    execution_mode=effective_mode,
                    created_at=utc_now_iso(),
                )
            except (InferenceError, WorkerPoolExhaustedError) as exc:
                while emitted_failovers < len(failover_events):
                    fo = failover_events[emitted_failovers]
                    emitted_failovers += 1
                    yield ndjson_line(serialize_failover_event(fo, include_slot_index=True))

                saved_partial_run_id: str | None = None
                partial_save_error: str | None = None
                if collected:
                    try:
                        partial_plan = _build_partial_comparison_plan(plan, collected)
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
                            execution_mode=effective_mode,
                            created_at=utc_now_iso(),
                        )
                        saved_partial = save_comparison_outcome(
                            partial_outcome,
                            runs_dir=config.runs_dir,
                            notes=partial_notes,
                            origin="local",
                        )
                        saved_partial_run_id = saved_partial.manifest.run_id
                        yield ndjson_line(
                            {
                                "event": "run_saved",
                                "run_id": saved_partial_run_id,
                                "partial": True,
                                "completed_slots": len(collected),
                                "total_slots": total_slots,
                                "run": serialize_run_detail(saved_partial),
                                "summary": serialize_run_summary(saved_partial),
                            }
                        )
                    except (RunPersistenceError, OSError) as save_exc:
                        saved_partial_run_id = None
                        partial_save_error = str(save_exc)

                yield ndjson_line(
                    {
                        "event": "error",
                        "detail": str(exc),
                        "completed_slots": len(collected),
                        "total_slots": total_slots,
                        "failed_slot_index": current_slot_index,
                        "saved_run_id": saved_partial_run_id,
                        "partial_saved": saved_partial_run_id is not None,
                        "partial_save_error": partial_save_error,
                    }
                )
                return

            try:
                saved_record = save_comparison_outcome(
                    outcome,
                    runs_dir=config.runs_dir,
                    origin="local",
                )
            except (RunPersistenceError, OSError) as save_exc:
                yield ndjson_line(
                    {
                        "event": "error",
                        "detail": f"All {total_slots} Slots completed, but saving Run failed: "
                        f"{save_exc}",
                        "completed_slots": len(collected),
                        "total_slots": total_slots,
                        "failed_slot_index": None,
                        "saved_run_id": None,
                        "partial_saved": False,
                    }
                )
                return

            yield ndjson_line(
                {
                    "event": "run_saved",
                    "run_id": saved_record.manifest.run_id,
                    "partial": False,
                    "completed_slots": len(collected),
                    "total_slots": total_slots,
                    "run": serialize_run_detail(saved_record),
                    "summary": serialize_run_summary(saved_record),
                }
            )

        return StreamingResponse(
            _event_stream(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.post("/{run_id}/blind")
    def api_compare_blind_update(
        run_id: str,
        payload: Annotated[dict[str, Any], Body()],
    ) -> dict[str, object]:
        try:
            safe_run_id = validate_run_id(run_id)
        except RunPersistenceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        local_runs = list_runs(runs_dir=config.runs_dir, showcase_dir=None)
        record = find_run_by_id(local_runs, safe_run_id, origin="local")
        if record is None:
            # Check if user targeted a read-only showcase Run
            showcase_runs = list_runs(runs_dir=config.showcase_dir, showcase_dir=None)
            if find_run_by_id(showcase_runs, safe_run_id) is not None:
                raise HTTPException(
                    status_code=400,
                    detail=f"Showcase Run '{safe_run_id}' is read-only.",
                )
            raise HTTPException(status_code=404, detail=f"Run '{safe_run_id}' not found.")

        winner_label = payload.get("winner_anonymous_label")
        winner_slot = payload.get("winner_slot_index")
        tie = payload.get("tie", False)
        reveal = payload.get("reveal")

        if winner_label is not None and not isinstance(winner_label, str):
            raise HTTPException(
                status_code=400,
                detail="winner_anonymous_label must be a string or null.",
            )
        if winner_slot is not None and (
            isinstance(winner_slot, bool) or not isinstance(winner_slot, int)
        ):
            raise HTTPException(
                status_code=400,
                detail="winner_slot_index must be an integer or null.",
            )
        if not isinstance(tie, bool):
            raise HTTPException(status_code=400, detail="tie must be a boolean.")
        if reveal is not None and not isinstance(reveal, bool):
            raise HTTPException(status_code=400, detail="reveal must be a boolean or null.")

        try:
            updated = persist_blind_decision(
                record,
                winner_anonymous_label=winner_label,
                winner_slot_index=winner_slot,
                tie=tie,
                reveal=reveal,
            )
        except (ComparisonValidationError, RunPersistenceError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return serialize_run_detail(updated)

    return router
