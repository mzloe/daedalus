"""FastAPI router for `/api/ddpm` Scratch Checkpoint discovery and CPU / Remote Worker sampling."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel as PydanticModel
from pydantic import Field

from daedalus.ddpm import (
    DdpmError,
    DiscoveredCheckpoint,
    compare_checkpoints_and_save_run,
    compare_remote_checkpoints_and_save_run,
    discover_checkpoints,
)
from daedalus.evaluation import resolve_centroid_base_dir
from daedalus.registry import Registry
from daedalus.ui.presenter import serialize_run_detail
from daedalus.ui.records import StudioConfig
from daedalus.ui.routers.workers import WorkerPoolStore

DdpmExecutionTarget = Literal["auto", "cpu", "remote"]


class DdpmCompareRequest(PydanticModel):
    """Boundary payload for comparing 2-4 Scratch Checkpoints from a shared seed."""

    checkpoint_ids: list[str] = Field(min_length=2, max_length=4)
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

    def _worker_counts() -> tuple[int, int]:
        if worker_pool is None:
            return 0, 0
        entries = worker_pool.state.entries
        total = len(entries)
        healthy = sum(1 for e in entries if e.health is None or e.health.healthy)
        return total, healthy

    @router.get("/checkpoints")
    def api_list_checkpoints() -> dict[str, object]:
        checkpoints = _current_checkpoints()
        total_workers, healthy_workers = _worker_counts()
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
                detail="Duplicate checkpoint_ids are not allowed; choose 2-4 distinct checkpoints.",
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

        total_workers, healthy_workers = _worker_counts()
        has_worker = worker_pool is not None and total_workers > 0
        all_local_ready = all(e.available and e.resolved_path is not None for e in entries)
        all_remote_ready = all(e.remote_available for e in entries)

        use_remote = False
        if req.execution_target == "remote":
            if not has_worker or worker_pool is None:
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "No remote GPU Worker is connected in Worker Pool. "
                        "Add a Worker or switch Compute to Local CPU."
                    ),
                )
            if not all_remote_ready:
                non_reg = next(e for e in entries if not e.remote_available)
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Scratch Checkpoint '{non_reg.id}' is local-only and not registered "
                        "in configs/registry.yaml; switch Compute to Local CPU to sample it."
                    ),
                )
            use_remote = True
        elif req.execution_target == "cpu":
            use_remote = False
        else:
            # "auto": prefer Remote Worker when a healthy Worker is connected and all selected
            # checkpoints are registered, or when any selected checkpoint is remote-only.
            if (healthy_workers > 0 and all_remote_ready) or (
                not all_local_ready and has_worker and all_remote_ready
            ):
                use_remote = True

        if use_remote and worker_pool is not None:
            try:
                record, _, updated_state = compare_remote_checkpoints_and_save_run(
                    [e.id for e in entries],
                    pool_state=worker_pool.state,
                    runs_dir=config.runs_dir,
                    ddim_steps=req.ddim_steps,
                    seed=req.seed,
                    grid_size=req.grid_size,
                    capture_strip=req.capture_strip,
                    client_factory=worker_pool.client_factory,
                )
                worker_pool.set_state(updated_state)
            except DdpmError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            return serialize_run_detail(record)

        specs: list[tuple[str, str, Path]] = []
        for entry in entries:
            if not entry.available or entry.resolved_path is None:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Scratch Checkpoint '{entry.id}' is not available on local disk "
                        f"({entry.source_kind}: {entry.source_location}). "
                        "Connect a remote GPU Worker or download the .pt file locally."
                    ),
                )
            specs.append((entry.id, entry.name, entry.resolved_path))

        try:
            record, _ = compare_checkpoints_and_save_run(
                specs,
                runs_dir=config.runs_dir,
                ddim_steps=req.ddim_steps,
                seed=req.seed,
                grid_size=req.grid_size,
                capture_strip=req.capture_strip,
                device="cpu",
            )
        except DdpmError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return serialize_run_detail(record)

    return router
