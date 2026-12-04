"""FastAPI router for `/api/ddpm` Scratch Checkpoint discovery and live CPU DDIM sampling."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from daedalus.ddpm import (
    DdpmError,
    DiscoveredCheckpoint,
    compare_checkpoints_and_save_run,
    discover_checkpoints,
)
from daedalus.registry import Registry
from daedalus.ui.presenter import serialize_run_detail
from daedalus.ui.records import StudioConfig


class DdpmCompareRequest(BaseModel):
    """Boundary payload for comparing 2-4 Scratch Checkpoints from a shared seed."""

    checkpoint_ids: list[str] = Field(min_length=2, max_length=4)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    ddim_steps: int = Field(default=50, ge=1, le=1000)
    grid_size: Literal["2x2", "4x4"] = "2x2"
    capture_strip: bool = True


def _serialize_discovered_checkpoint(ckpt: DiscoveredCheckpoint) -> dict[str, object]:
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
        "loss": None if ckpt.loss is None else round(ckpt.loss, 5),
        "description": ckpt.description,
    }


def _resolve_base_dir(config: StudioConfig) -> Path:
    reg_parent = config.registry_path.resolve().parent
    if reg_parent.name == "configs":
        return reg_parent.parent
    return reg_parent


def create_ddpm_router(config: StudioConfig, registry: Registry) -> APIRouter:
    """Build the `/api/ddpm` router for Stage 1 Scratch Checkpoint discovery and CPU sampling."""
    router = APIRouter(tags=["ddpm"])
    base_dir = _resolve_base_dir(config)

    def _current_checkpoints() -> tuple[DiscoveredCheckpoint, ...]:
        return discover_checkpoints(
            registry,
            checkpoints_dirs=config.checkpoints_dirs,
            base_dir=base_dir,
        )

    @router.get("/checkpoints")
    def api_list_checkpoints() -> dict[str, object]:
        checkpoints = _current_checkpoints()
        available_count = sum(1 for c in checkpoints if c.available)
        return {
            "checkpoints": [_serialize_discovered_checkpoint(c) for c in checkpoints],
            "available_count": available_count,
            "total_count": len(checkpoints),
        }

    @router.post("/compare")
    def api_compare_checkpoints(req: DdpmCompareRequest) -> dict[str, object]:
        if len(set(req.checkpoint_ids)) != len(req.checkpoint_ids):
            raise HTTPException(
                status_code=400,
                detail="Duplicate checkpoint_ids are not allowed; choose 2-4 distinct checkpoints.",
            )

        catalog = {c.id: c for c in _current_checkpoints()}
        specs: list[tuple[str, str, Path]] = []
        for ckpt_id in req.checkpoint_ids:
            entry = catalog.get(ckpt_id)
            if entry is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unknown Scratch Checkpoint '{ckpt_id}'.",
                )
            if not entry.available or entry.resolved_path is None:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Scratch Checkpoint '{ckpt_id}' is not available on local disk "
                        f"({entry.source_kind}: {entry.source_location})."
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
