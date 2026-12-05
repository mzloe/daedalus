"""Thin FastAPI router for `/api/ddpm` Scratch Checkpoint discovery and CPU / Worker sampling."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel as PydanticModel
from pydantic import Field

from daedalus.ddpm import (
    DdpmError,
    DdpmExecutionTarget,
    DdpmSampleOptions,
    DiscoveredCheckpoint,
    compare_checkpoints_and_save_run,
    compare_remote_checkpoints_and_save_run,
    discover_checkpoints,
    resolve_ddpm_execution_target,
)
from daedalus.evaluation import resolve_centroid_base_dir
from daedalus.inference import healthy_worker_count
from daedalus.registry import Registry
from daedalus.ui.presenter import serialize_run_detail
from daedalus.ui.records import StudioConfig
from daedalus.ui.routers.workers import WorkerPoolStore


class DdpmCompareRequest(PydanticModel):
    """Boundary payload for sampling 1-4 Scratch Checkpoints from a shared seed."""

    checkpoint_ids: list[str] = Field(min_length=1, max_length=4)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    ddim_steps: int = Field(default=50, ge=1, le=1000)
    grid_size: Literal["2x2", "4x4"] = "2x2"
    capture_strip: bool = True
    execution_target: DdpmExecutionTarget = "auto"


def _serialize_discovered_checkpoint(
    ckpt: DiscoveredCheckpoint,
    *,
    worker_connected: bool,
) -> dict[str, object]:
    return {
        "id": ckpt.id,
        "name": ckpt.name,
        "dataset": ckpt.dataset,
        "epoch": ckpt.epoch,
        "in_channels": ckpt.in_channels,
        "image_size": ckpt.image_size,
        "base_channels": ckpt.base_channels,
        "noise_schedule": ckpt.noise_schedule,
        "timesteps": ckpt.timesteps,
        "source_kind": ckpt.source_kind,
        "source_location": ckpt.source_location,
        "available": ckpt.available,
        "remote_available": ckpt.remote_available,
        "selectable_on_worker": ckpt.remote_available and worker_connected,
        "loss": None if ckpt.loss is None else round(ckpt.loss, 5),
        "description": ckpt.description,
    }


def create_ddpm_router(
    config: StudioConfig,
    registry: Registry,
    *,
    worker_pool: WorkerPoolStore | None = None,
) -> APIRouter:
    """Build the `/api/ddpm` router for Stage 1 Scratch Checkpoint discovery and sampling."""
    router = APIRouter(tags=["ddpm"])
    base_dir = resolve_centroid_base_dir(config.registry_path)

    def _current_checkpoints() -> tuple[DiscoveredCheckpoint, ...]:
        return discover_checkpoints(
            registry,
            checkpoints_dirs=config.checkpoints_dirs,
            base_dir=base_dir,
        )

    def _pool_worker_counts() -> tuple[int, int]:
        if worker_pool is None:
            return 0, 0
        state = worker_pool.state
        return len(state.entries), healthy_worker_count(state)

    @router.get("/checkpoints")
    def api_list_checkpoints() -> dict[str, object]:
        checkpoints = _current_checkpoints()
        total_workers, healthy_workers = _pool_worker_counts()
        worker_connected = healthy_workers > 0
        available_count = sum(1 for c in checkpoints if c.available)
        remote_count = sum(1 for c in checkpoints if c.remote_available)
        return {
            "checkpoints": [
                _serialize_discovered_checkpoint(c, worker_connected=worker_connected)
                for c in checkpoints
            ],
            "available_count": available_count,
            "remote_available_count": remote_count,
            "total_count": len(checkpoints),
            "worker_connected": worker_connected,
            "worker_count": total_workers,
            "healthy_workers": healthy_workers,
        }

    @router.post("/compare")
    def api_compare_checkpoints(req: DdpmCompareRequest) -> dict[str, object]:
        if len(set(req.checkpoint_ids)) != len(req.checkpoint_ids):
            raise HTTPException(
                status_code=400,
                detail="Duplicate checkpoint_ids are not allowed; choose distinct checkpoints.",
            )

        catalog = {c.id: c for c in _current_checkpoints()}
        entries: list[DiscoveredCheckpoint] = []
        for ckpt_id in req.checkpoint_ids:
            entry = catalog.get(ckpt_id)
            if entry is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unknown Scratch Checkpoint '{ckpt_id}'.",
                )
            entries.append(entry)

        total_workers, healthy_workers = _pool_worker_counts()
        decision = resolve_ddpm_execution_target(
            entries,
            req.execution_target,
            total_workers=total_workers,
            healthy_workers=healthy_workers,
        )
        if decision.error_kind is not None:
            status_code = 503 if decision.error_kind == "no_worker" else 400
            raise HTTPException(
                status_code=status_code,
                detail=decision.error_detail or "DDPM execution target rejected.",
            )

        options = DdpmSampleOptions(
            ddim_steps=req.ddim_steps,
            seed=req.seed,
            grid_size=req.grid_size,
            capture_strip=req.capture_strip,
        )

        if decision.use_remote and worker_pool is not None:
            try:
                record, _, updated_state = compare_remote_checkpoints_and_save_run(
                    [e.id for e in entries],
                    pool_state=worker_pool.state,
                    runs_dir=config.runs_dir,
                    options=options,
                    client_factory=worker_pool.client_factory,
                )
                worker_pool.set_state(updated_state)
            except DdpmError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            return serialize_run_detail(record)

        specs: list[tuple[str, str, Path]] = [
            (entry.id, entry.name, entry.resolved_path)
            for entry in entries
            if entry.resolved_path is not None
        ]
        try:
            record, _ = compare_checkpoints_and_save_run(
                specs,
                runs_dir=config.runs_dir,
                options=options,
                device="cpu",
            )
        except DdpmError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return serialize_run_detail(record)

    return router
