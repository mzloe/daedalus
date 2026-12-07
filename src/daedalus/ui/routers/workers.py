"""Thin FastAPI router and serializers for the interactive Studio Worker Pool."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any

from fastapi import APIRouter, Body, HTTPException

from daedalus.ui.presenter import resolve_worker_status
from daedalus.ui.records import ExecutionMode, StudioConfig, WorkerPoolStatus
from daedalus.workers import (
    WorkerHealth,
    WorkerPoolEntry,
    WorkerPoolState,
    WorkerPoolStore,
    WorkerValidationError,
    active_worker_entry,
    healthy_worker_count,
    mask_worker_token,
    validate_worker_endpoint,
)


def resolve_live_worker_status(
    mode: ExecutionMode,
    pool: WorkerPoolState,
) -> WorkerPoolStatus:
    """Compute the live Worker Pool status pill from CLI mode and configured remote Workers."""
    total = len(pool.entries)
    if total > 0:
        healthy = healthy_worker_count(pool)
        active = active_worker_entry(pool)
        if healthy > 0:
            active_desc = (
                f"{active.endpoint.label} ({active.endpoint.url})"
                if active is not None
                else "Remote Worker"
            )
            return WorkerPoolStatus(
                kind="connected",
                label=f"Connected ({healthy})",
                detail=f"Primary: {active_desc} · {healthy}/{total} healthy",
                active_workers=healthy,
            )
        return WorkerPoolStatus(
            kind="degraded",
            label="Workers Offline",
            detail=(
                f"{total} remote Worker(s) configured, 0 healthy — "
                "re-test or attach a fresh Remote Worker URL."
            ),
            active_workers=0,
        )

    if mode == "remote":
        return WorkerPoolStatus(
            kind="local_cpu",
            label="Local CPU",
            detail=(
                "No remote GPU Worker attached yet — "
                "open Worker Pool to add a Remote Worker URL."
            ),
            active_workers=0,
        )
    return resolve_worker_status(mode)


def serialize_worker_health(health: WorkerHealth | None) -> dict[str, object] | None:
    """Serialize WorkerHealth into JSON-safe fields."""
    if health is None:
        return None
    return {
        "healthy": health.healthy,
        "status_code": health.status_code,
        "latency_ms": health.latency_ms,
        "mode": health.mode,
        "version": health.version,
        "loaded_base_model": health.loaded_base_model,
        "capabilities": list(health.capabilities),
        "worker_label": health.worker_label,
        "error": health.error,
        "checked_at": health.checked_at,
    }


def serialize_worker_entry(
    entry: WorkerPoolEntry,
    *,
    active_worker_id: str | None,
) -> dict[str, object]:
    """Serialize one WorkerPoolEntry without ever exposing its raw bearer token."""
    return {
        "worker_id": entry.endpoint.worker_id,
        "label": entry.endpoint.label,
        "url": entry.endpoint.url,
        "token_preview": mask_worker_token(entry.endpoint.token),
        "is_active": entry.endpoint.worker_id == active_worker_id,
        "health": serialize_worker_health(entry.health),
    }


def serialize_worker_pool(
    mode: ExecutionMode,
    pool: WorkerPoolState,
) -> dict[str, object]:
    """Serialize the complete live Worker Pool status and endpoints list."""
    status = resolve_live_worker_status(mode, pool)
    return {
        "mode": mode,
        "worker_status": {
            "kind": status.kind,
            "label": status.label,
            "detail": status.detail,
            "active_workers": status.active_workers,
        },
        "active_worker_id": pool.active_worker_id,
        "total_workers": len(pool.entries),
        "healthy_workers": healthy_worker_count(pool),
        "workers": [
            serialize_worker_entry(entry, active_worker_id=pool.active_worker_id)
            for entry in pool.entries
        ],
    }


def create_workers_router(
    config: StudioConfig,
    store: WorkerPoolStore,
) -> APIRouter:
    """Create the FastAPI router mounted at `/api/workers`."""
    router = APIRouter(tags=["workers"])

    @router.get("")
    def api_list_workers() -> dict[str, object]:
        return serialize_worker_pool(config.mode, store.state)

    @router.post("")
    def api_add_worker(
        payload: Annotated[dict[str, Any], Body()],
    ) -> dict[str, object]:
        if not isinstance(payload, Mapping):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object.")

        url = payload.get("url", "")
        token = payload.get("token", "")
        label = payload.get("label")
        activate = payload.get("activate", False)

        if not isinstance(activate, bool):
            raise HTTPException(status_code=400, detail="activate must be a boolean.")

        try:
            endpoint = validate_worker_endpoint(
                url if isinstance(url, str) else "",
                token if isinstance(token, str) else "",
                label=label if isinstance(label, str) or label is None else str(label),
            )
        except WorkerValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        updated_pool, added_entry = store.add_and_probe(endpoint, activate=activate)
        body = serialize_worker_pool(config.mode, updated_pool)
        body["worker"] = serialize_worker_entry(
            added_entry,
            active_worker_id=updated_pool.active_worker_id,
        )
        return body

    @router.post("/{worker_id}/test")
    def api_test_worker(worker_id: str) -> dict[str, object]:
        try:
            updated_pool, refreshed = store.test_worker(worker_id)
        except WorkerValidationError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        body = serialize_worker_pool(config.mode, updated_pool)
        body["worker"] = serialize_worker_entry(
            refreshed,
            active_worker_id=updated_pool.active_worker_id,
        )
        return body

    @router.post("/{worker_id}/activate")
    def api_activate_worker(worker_id: str) -> dict[str, object]:
        try:
            updated_pool, active_entry = store.activate_worker(worker_id)
        except WorkerValidationError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        body = serialize_worker_pool(config.mode, updated_pool)
        body["worker"] = serialize_worker_entry(
            active_entry,
            active_worker_id=updated_pool.active_worker_id,
        )
        return body

    @router.delete("/{worker_id}")
    def api_delete_worker(worker_id: str) -> dict[str, object]:
        try:
            updated_pool = store.remove_worker(worker_id)
        except WorkerValidationError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        body = serialize_worker_pool(config.mode, updated_pool)
        body["deleted_worker_id"] = worker_id
        return body

    return router
