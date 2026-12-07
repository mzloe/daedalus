"""RemoteWorkerAdapter dispatching discrete per-Slot HTTP POSTs via daedalus.workers (ADR-0003)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

import httpx

from daedalus.inference.records import (
    InferenceError,
    SlotGenerationRequest,
    SlotGenerationResult,
)
from daedalus.inference.worker import (
    parse_slot_result_payload,
    serialize_slot_request,
)
from daedalus.workers import (
    DEFAULT_WORKER_TIMEOUT_SECONDS,
    WorkerEndpoint,
    WorkerFailoverEvent,
    WorkerPoolState,
    WorkerPoolStore,
    active_worker_entry,
    post_worker_json_with_failover,
    validate_worker_timeout,
)


class RemoteWorkerAdapter:
    """InferenceAdapter dispatching one short HTTP POST per Slot across a shared WorkerPoolStore."""

    def __init__(
        self,
        pool: WorkerPoolStore | WorkerPoolState | Sequence[WorkerEndpoint],
        *,
        timeout_seconds: float = DEFAULT_WORKER_TIMEOUT_SECONDS,
        client: httpx.Client | None = None,
        on_failover: Callable[[WorkerFailoverEvent], None] | None = None,
    ) -> None:
        self._timeout_seconds = validate_worker_timeout(timeout_seconds)
        self._pool_store = (
            pool if isinstance(pool, WorkerPoolStore) else WorkerPoolStore(pool, client=client)
        )
        self._client = client
        self._on_failover = on_failover

    @property
    def pool_store(self) -> WorkerPoolStore:
        """Return the shared WorkerPoolStore backing this adapter."""
        return self._pool_store

    @property
    def pool_state(self) -> WorkerPoolState:
        """Return the current immutable WorkerPoolState snapshot from the shared store."""
        return self._pool_store.state

    @property
    def label(self) -> str:
        active = active_worker_entry(self._pool_store.state)
        if active is not None:
            return active.endpoint.label
        return "remote-worker-pool"

    def _handle_failover(self, event: WorkerFailoverEvent) -> None:
        self._pool_store.record_failover(event)
        if self._on_failover is not None:
            self._on_failover(event)

    def generate_slot(self, request: SlotGenerationRequest) -> SlotGenerationResult:
        """Execute ONE Slot via HTTP POST, failing over automatically on Worker failure."""
        payload = serialize_slot_request(request)
        resolved_client = self._client if self._client is not None else self._pool_store.client
        resp = post_worker_json_with_failover(
            self._pool_store.state,
            path="/v1/generate",
            payload=payload,
            timeout_seconds=self._timeout_seconds,
            client=resolved_client,
            on_failover=self._handle_failover,
            on_health_update=self._pool_store.apply_worker_health,
            slot_index=request.slot.slot_index,
            operation_label="Slot generation",
            non_retriable_error=lambda ep, status, detail: InferenceError(
                f"Worker '{ep.label}' rejected Slot {request.slot.slot_index} "
                f"(HTTP {status}): {detail}"
            ),
        )
        result = parse_slot_result_payload(
            resp.data,
            request.slot,
            fallback_worker_label=resp.endpoint.label,
        )
        if resp.endpoint.label and result.worker_label != resp.endpoint.label:
            result = replace(result, worker_label=resp.endpoint.label)
        return result
