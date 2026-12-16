"""Minimal lock-wrapped process state holder for WorkerPoolState (strict state -> logic)."""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Mapping, Sequence

import httpx

from daedalus.workers.pool import (
    activate_worker_in_pool,
    add_worker_to_pool,
    coerce_worker_pool_state,
    find_worker_entry,
    post_worker_json_with_failover,
    probe_worker_health,
    remove_worker_from_pool,
    update_worker_health,
)
from daedalus.workers.records import (
    DEFAULT_HEALTH_TIMEOUT_SECONDS,
    DEFAULT_WORKER_TIMEOUT_SECONDS,
    WorkerEndpoint,
    WorkerFailoverEvent,
    WorkerHealth,
    WorkerJsonResponse,
    WorkerPoolEntry,
    WorkerPoolState,
    WorkerValidationError,
)

_MAX_BUFFERED_FAILOVERS = 256


class WorkerPoolStore:
    """Thin thread-safe holder for immutable WorkerPoolState and recent failover events."""

    def __init__(
        self,
        initial_state: WorkerPoolState | Sequence[WorkerEndpoint] | None = None,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self._state: WorkerPoolState = (
            WorkerPoolState()
            if initial_state is None
            else coerce_worker_pool_state(initial_state)
        )
        self._lock = threading.Lock()
        self._client = client
        self._failovers: deque[WorkerFailoverEvent] = deque(maxlen=_MAX_BUFFERED_FAILOVERS)

    @property
    def state(self) -> WorkerPoolState:
        """Return the current immutable WorkerPoolState snapshot."""
        with self._lock:
            return self._state

    @property
    def client(self) -> httpx.Client | None:
        """Return the optional explicit httpx.Client shared across Worker HTTP calls."""
        return self._client

    def snapshot(self) -> WorkerPoolState:
        """Return the current immutable WorkerPoolState snapshot."""
        with self._lock:
            return self._state

    def set_state(self, new_state: WorkerPoolState) -> None:
        """Atomically replace the stored WorkerPoolState."""
        with self._lock:
            self._state = new_state

    def mutate(
        self,
        updater: Callable[[WorkerPoolState], WorkerPoolState],
    ) -> WorkerPoolState:
        """Atomically transform the stored WorkerPoolState using a pure logic function."""
        with self._lock:
            updated = updater(self._state)
            self._state = updated
            return updated

    def apply_worker_health(
        self,
        worker_id: str,
        health: WorkerHealth,
        activate_worker_id: str | None = None,
    ) -> WorkerPoolState:
        """Apply a targeted health/active-Worker delta against the latest live state under lock."""
        with self._lock:
            updated = self._state
            if find_worker_entry(updated, worker_id) is not None:
                updated = update_worker_health(updated, worker_id, health)
            if (
                activate_worker_id is not None
                and find_worker_entry(updated, activate_worker_id) is not None
            ):
                updated = activate_worker_in_pool(updated, activate_worker_id)
            self._state = updated
            return updated

    def record_failover(self, event: WorkerFailoverEvent) -> None:
        """Append a failover notice to the thread-safe failover buffer."""
        with self._lock:
            self._failovers.append(event)

    def drain_failovers(self) -> tuple[WorkerFailoverEvent, ...]:
        """Atomically drain and return all buffered WorkerFailoverEvents in FIFO order."""
        with self._lock:
            if not self._failovers:
                return ()
            drained = tuple(self._failovers)
            self._failovers.clear()
            return drained

    def probe(
        self,
        endpoint: WorkerEndpoint,
        *,
        timeout_seconds: float = DEFAULT_HEALTH_TIMEOUT_SECONDS,
        client: httpx.Client | None = None,
    ) -> WorkerHealth:
        """Probe one Worker's `/health` using an explicit or store-provided httpx.Client."""
        resolved_client = client if client is not None else self._client
        return probe_worker_health(
            endpoint,
            timeout_seconds=timeout_seconds,
            client=resolved_client,
        )

    def add_and_probe(
        self,
        endpoint: WorkerEndpoint,
        *,
        activate: bool = False,
        client: httpx.Client | None = None,
    ) -> tuple[WorkerPoolState, WorkerPoolEntry]:
        """Probe `endpoint` outside the lock, then atomically upsert it into the pool."""
        health = self.probe(endpoint, client=client)
        with self._lock:
            updated = add_worker_to_pool(
                self._state,
                endpoint,
                health=health,
                activate_if_healthy=True,
            )
            matched = next(
                (e for e in updated.entries if e.endpoint.url == endpoint.url),
                updated.entries[-1],
            )
            if activate and health.healthy:
                updated = activate_worker_in_pool(updated, matched.endpoint.worker_id)
            self._state = updated
            return updated, matched

    def test_worker(
        self,
        worker_id: str,
        *,
        client: httpx.Client | None = None,
    ) -> tuple[WorkerPoolState, WorkerPoolEntry]:
        """Re-probe an existing Worker by ID and commit its refreshed WorkerHealth."""
        with self._lock:
            entry = find_worker_entry(self._state, worker_id)
        if entry is None:
            raise WorkerValidationError(f"Worker '{worker_id}' not found.")
        health = self.probe(entry.endpoint, client=client)
        with self._lock:
            if find_worker_entry(self._state, worker_id) is None:
                raise WorkerValidationError(f"Worker '{worker_id}' not found.")
            updated = update_worker_health(self._state, worker_id, health)
            self._state = updated
            refreshed = find_worker_entry(updated, worker_id)
            assert refreshed is not None
            return updated, refreshed

    def activate_worker(self, worker_id: str) -> tuple[WorkerPoolState, WorkerPoolEntry]:
        """Pin `worker_id` as the active primary Worker under lock."""
        with self._lock:
            updated = activate_worker_in_pool(self._state, worker_id)
            self._state = updated
            entry = find_worker_entry(updated, worker_id)
            assert entry is not None
            return updated, entry

    def remove_worker(self, worker_id: str) -> WorkerPoolState:
        """Remove `worker_id` from the pool under lock."""
        with self._lock:
            updated = remove_worker_from_pool(self._state, worker_id)
            self._state = updated
            return updated

    def post_json(
        self,
        *,
        path: str,
        payload: Mapping[str, object],
        timeout_seconds: float = DEFAULT_WORKER_TIMEOUT_SECONDS,
        client: httpx.Client | None = None,
        on_failover: Callable[[WorkerFailoverEvent], None] | None = None,
        slot_index: int | None = None,
        operation_label: str = "Request",
        non_retriable_error: Callable[[WorkerEndpoint, int, str], Exception] | None = None,
    ) -> WorkerJsonResponse:
        """Dispatch an authenticated JSON POST with automatic Worker failover and health commits."""
        resolved_client = client if client is not None else self._client

        def _record_and_forward(event: WorkerFailoverEvent) -> None:
            self.record_failover(event)
            if on_failover is not None:
                on_failover(event)

        return post_worker_json_with_failover(
            self.state,
            path=path,
            payload=payload,
            timeout_seconds=timeout_seconds,
            client=resolved_client,
            on_failover=_record_and_forward,
            on_health_update=self.apply_worker_health,
            slot_index=slot_index,
            operation_label=operation_label,
            non_retriable_error=non_retriable_error,
        )
