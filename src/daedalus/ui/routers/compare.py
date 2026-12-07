"""Thin FastAPI router for live N-way Comparisons, NDJSON streaming, and Blind Mode updates."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Annotated, Any

from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import StreamingResponse

from daedalus.inference import (
    ComparisonFailoverEvent,
    ComparisonPlan,
    ComparisonRunSavedEvent,
    ComparisonSlotCompletedEvent,
    ComparisonSlotStartedEvent,
    ComparisonStartedEvent,
    ComparisonStreamEvent,
    ComparisonValidationError,
    InferenceAdapter,
    InferenceError,
    SlotGenerator,
    persist_blind_decision,
    plan_comparison,
    stream_comparison_and_save_run,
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
    probe_compare_availability,
    resolve_compare_adapter,
    serialize_failover_event,
)
from daedalus.workers import (
    GpuBackendCache,
    WorkerFailoverEvent,
    WorkerPoolStore,
    image_to_png_data_url,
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


def _serialize_comparison_event(event: ComparisonStreamEvent) -> dict[str, object]:
    """Serialize a domain ComparisonStreamEvent into the Studio NDJSON wire format."""
    if isinstance(event, ComparisonStartedEvent):
        return {
            "event": "plan",
            "plan": _serialize_plan(
                event.plan,
                mode=event.execution_mode,
                execution_available=True,
                unavailable_reason=None,
            ),
        }
    if isinstance(event, ComparisonSlotStartedEvent):
        return {
            "event": "slot_started",
            "slot_index": event.slot_index,
            "total_slots": event.total_slots,
        }
    if isinstance(event, ComparisonFailoverEvent):
        return serialize_failover_event(event.failover, include_slot_index=True)
    if isinstance(event, ComparisonSlotCompletedEvent):
        result = event.result
        return {
            "event": "slot_completed",
            "slot_index": result.slot.slot_index,
            "total_slots": event.total_slots,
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
    if isinstance(event, ComparisonRunSavedEvent):
        return {
            "event": "run_saved",
            "run_id": event.record.manifest.run_id,
            "partial": event.partial,
            "completed_slots": event.completed_slots,
            "total_slots": event.total_slots,
            "run": serialize_run_detail(event.record),
            "summary": serialize_run_summary(event.record),
        }
    return {
        "event": "error",
        "detail": event.detail,
        "completed_slots": event.completed_slots,
        "total_slots": event.total_slots,
        "failed_slot_index": event.failed_slot_index,
        "saved_run_id": event.saved_run_id,
        "partial_saved": event.partial_saved,
        "partial_save_error": event.partial_save_error,
    }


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

        execution_available, effective_mode, unavailable_reason = probe_compare_availability(
            config,
            registry,
            override_adapter=adapter,
            worker_pool=worker_pool,
        )
        return _serialize_plan(
            plan,
            mode=effective_mode,
            execution_available=execution_available,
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

        request_failovers: list[WorkerFailoverEvent] = []
        resolved_adapter, effective_mode, unavailable_reason = resolve_compare_adapter(
            config,
            registry,
            slots=plan.slots,
            override_adapter=adapter,
            worker_pool=worker_pool,
            gpu_cache=backend_cache,
            failover_sink=request_failovers,
        )
        if resolved_adapter is None:
            raise HTTPException(
                status_code=503,
                detail=unavailable_reason
                or "No inference adapter is available for live Comparison execution.",
            )

        def _drain_request_failovers() -> tuple[WorkerFailoverEvent, ...]:
            if not request_failovers:
                return ()
            drained = tuple(request_failovers)
            request_failovers.clear()
            return drained

        use_request_sink = adapter is None and effective_mode == "remote"

        def _event_stream() -> Iterator[str]:
            for event in stream_comparison_and_save_run(
                plan,
                resolved_adapter,
                runs_dir=config.runs_dir,
                execution_mode=effective_mode,
                origin="local",
                worker_pool=None if use_request_sink else worker_pool,
                drain_failovers=_drain_request_failovers if use_request_sink else None,
                gpu_cache=backend_cache if effective_mode == "gpu" else None,
            ):
                yield ndjson_line(_serialize_comparison_event(event))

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
