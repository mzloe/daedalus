"""Pure compute-target routing policy for Scratch DDPM sampling (ADR-0001)."""

from __future__ import annotations

from collections.abc import Sequence

from daedalus.ddpm.records import (
    DdpmExecutionTarget,
    DdpmRouteDecision,
    DiscoveredCheckpoint,
)


def resolve_ddpm_execution_target(
    entries: Sequence[DiscoveredCheckpoint],
    requested_target: DdpmExecutionTarget,
    *,
    total_workers: int,
    healthy_workers: int,
) -> DdpmRouteDecision:
    """Decide whether to execute Scratch DDPM sampling on Local CPU or Remote Worker Pool."""
    has_worker = total_workers > 0
    all_local_ready = all(e.available and e.resolved_path is not None for e in entries)
    all_remote_ready = all(e.remote_available for e in entries)

    if requested_target == "remote":
        if not has_worker:
            return DdpmRouteDecision(
                use_remote=False,
                error_kind="no_worker",
                error_detail=(
                    "No remote GPU Worker is connected in Worker Pool. "
                    "Add a Worker or switch Compute to Local CPU."
                ),
            )
        if not all_remote_ready:
            non_remote = next(e for e in entries if not e.remote_available)
            return DdpmRouteDecision(
                use_remote=False,
                error_kind="local_only",
                error_detail=(
                    f"Scratch Checkpoint '{non_remote.id}' is local-only "
                    f"(source: {non_remote.source_kind}) and not hosted remotely; "
                    "switch Compute to Local CPU to sample it."
                ),
            )
        return DdpmRouteDecision(use_remote=True)

    if requested_target == "auto" and (
        (healthy_workers > 0 and all_remote_ready)
        or (not all_local_ready and has_worker and all_remote_ready)
    ):
        return DdpmRouteDecision(use_remote=True)

    if not all_local_ready:
        missing = next(e for e in entries if not (e.available and e.resolved_path is not None))
        return DdpmRouteDecision(
            use_remote=False,
            error_kind="missing_local",
            error_detail=(
                f"Scratch Checkpoint '{missing.id}' is not available on local disk "
                f"({missing.source_kind}: {missing.source_location}). "
                "Connect a remote GPU Worker or download the .pt file locally."
            ),
        )
    return DdpmRouteDecision(use_remote=False)
