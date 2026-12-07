"""Immutable domain records and unified exceptions for the remote Worker pool (ADR-0001/0003)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_WORKER_TIMEOUT_SECONDS = 95.0
MAX_WORKER_TIMEOUT_SECONDS = 120.0
DEFAULT_HEALTH_TIMEOUT_SECONDS = 8.0
MAX_HTTP_ERROR_DETAIL_CHARS = 320


class WorkerValidationError(ValueError):
    """Raised when a Worker endpoint URL, bearer token, timeout, or pool lookup is invalid."""


@dataclass(frozen=True)
class WorkerEndpoint:
    """Immutable connection record for one remote GPU Worker."""

    worker_id: str
    url: str
    token: str
    label: str


@dataclass(frozen=True)
class WorkerHealth:
    """Immutable result of probing a Worker's authenticated `GET /health` endpoint."""

    healthy: bool
    status_code: int | None
    latency_ms: float | None
    mode: str | None = None
    version: str | None = None
    loaded_base_model: str | None = None
    capabilities: tuple[str, ...] = ()
    worker_label: str | None = None
    error: str | None = None
    checked_at: str = ""


@dataclass(frozen=True)
class WorkerFailure:
    """Immutable diagnostic summary of one failed Worker attempt during request execution."""

    worker_id: str
    worker_label: str
    url: str
    reason: str
    status_code: int | None = None


@dataclass(frozen=True)
class WorkerPoolEntry:
    """Immutable pairing of a configured WorkerEndpoint and its latest observed health."""

    endpoint: WorkerEndpoint
    health: WorkerHealth | None = None


@dataclass(frozen=True)
class WorkerPoolState:
    """Immutable snapshot of configured Workers and the active primary Worker ID."""

    entries: tuple[WorkerPoolEntry, ...] = ()
    active_worker_id: str | None = None


@dataclass(frozen=True)
class WorkerFailoverEvent:
    """Immutable notice emitted whenever Worker dispatch fails over to a backup Worker."""

    from_worker_id: str
    from_worker_label: str
    to_worker_id: str
    to_worker_label: str
    reason: str
    slot_index: int | None = None


@dataclass(frozen=True)
class WorkerJsonResponse:
    """Immutable result of a successful authenticated JSON POST to a remote Worker."""

    endpoint: WorkerEndpoint
    data: Any
    elapsed_ms: float
    pool_state: WorkerPoolState
    failovers: tuple[WorkerFailoverEvent, ...] = ()


class WorkerPoolExhaustedError(RuntimeError):
    """Raised when every configured Worker in the pool failed to execute a request."""

    def __init__(
        self,
        failures: Sequence[WorkerFailure],
        *,
        operation_label: str | None = None,
    ) -> None:
        self.failures: tuple[WorkerFailure, ...] = tuple(failures)
        self.operation_label: str | None = operation_label
        op_suffix = f" ({operation_label})" if operation_label else ""
        if not self.failures:
            message = f"No remote GPU Workers are configured in the Worker Pool{op_suffix}."
        else:
            lines = [
                f"  - {f.worker_label} ({f.url}): {f.reason}"
                for f in self.failures
            ]
            message = (
                f"All {len(self.failures)} configured Worker(s) failed{op_suffix}:\n"
                + "\n".join(lines)
            )
        super().__init__(message)
