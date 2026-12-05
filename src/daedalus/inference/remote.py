"""Multi-Worker failover pool, health probing, and RemoteWorkerAdapter (ADR-0001, ADR-0003).

Sends ONE short discrete HTTP `POST /v1/generate` per Slot (never SSE) with a bounded
timeout safely below Cloudflare Quick Tunnel's 125-second Error 524 limit. When a Worker
times out, drops the connection, returns HTTP `5xx`, or fails auth, `RemoteWorkerAdapter`
automatically fails over to the next healthy Worker in the pool while preserving all
already-completed Slots.
"""

from __future__ import annotations

import secrets
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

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

DEFAULT_WORKER_TIMEOUT_SECONDS = 95.0
MAX_WORKER_TIMEOUT_SECONDS = 120.0
DEFAULT_HEALTH_TIMEOUT_SECONDS = 8.0
MAX_HTTP_ERROR_DETAIL_CHARS = 320


class WorkerValidationError(ValueError):
    """Raised when a Worker endpoint URL, bearer token, or pool parameter is invalid."""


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
    """Immutable diagnostic summary of one failed Worker attempt during Slot execution."""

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


class WorkerPoolExhaustedError(InferenceError):
    """Raised when every configured Worker in the pool failed to execute a Slot."""

    def __init__(self, failures: Sequence[WorkerFailure]) -> None:
        self.failures: tuple[WorkerFailure, ...] = tuple(failures)
        if not self.failures:
            message = "No remote GPU Workers are configured in the Worker Pool."
        else:
            lines = [
                f"  - {f.worker_label} ({f.url}): {f.reason}"
                for f in self.failures
            ]
            message = (
                f"All {len(self.failures)} configured Worker(s) failed:\n" + "\n".join(lines)
            )
        super().__init__(message)


def utc_now_iso() -> str:
    """Return the current UTC timestamp formatted as ISO-8601 with a trailing 'Z'."""
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def normalize_worker_url(raw_url: str) -> str:
    """Validate and normalize a Worker base URL (must be http:// or https:// with host)."""
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise WorkerValidationError("Worker URL must be a non-empty http:// or https:// URL.")
    cleaned = raw_url.strip().rstrip("/")
    if any(ch.isspace() for ch in cleaned):
        raise WorkerValidationError("Worker URL must not contain whitespace.")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise WorkerValidationError(
            f"Invalid Worker URL scheme '{parsed.scheme or '(none)'}': expected http or https."
        )
    if not parsed.netloc or not parsed.hostname:
        raise WorkerValidationError(f"Invalid Worker URL '{raw_url}': missing host.")
    if parsed.query or parsed.fragment:
        raise WorkerValidationError(
            "Worker base URL must not contain query parameters or fragments."
        )
    scheme = parsed.scheme.lower()
    path = parsed.path.rstrip("/")
    return f"{scheme}://{parsed.netloc}{path}"


def mask_worker_token(token: str) -> str:
    """Return a safe masked preview of a bearer token for UI display (never raw secret)."""
    cleaned = token.strip()
    if len(cleaned) >= 8:
        return f"••••{cleaned[-4:]}"
    if cleaned:
        return "••••"
    return ""


def _default_label_for_url(normalized_url: str) -> str:
    parsed = urlparse(normalized_url)
    host = parsed.hostname or normalized_url
    if parsed.port is not None:
        return f"{host}:{parsed.port}"
    return host


def validate_worker_endpoint(
    url: str,
    token: str,
    *,
    label: str | None = None,
    worker_id: str | None = None,
) -> WorkerEndpoint:
    """Parse and validate a Worker endpoint at the system boundary."""
    normalized_url = normalize_worker_url(url)
    if not isinstance(token, str) or not token.strip():
        raise WorkerValidationError("Worker bearer token must be a non-empty string.")
    cleaned_token = token.strip()
    if any(ch in {"\r", "\n"} for ch in cleaned_token):
        raise WorkerValidationError("Worker bearer token must not contain newline characters.")

    if label is not None and not isinstance(label, str):
        raise WorkerValidationError("Worker label must be a string or null.")
    cleaned_label = (label or "").strip() or _default_label_for_url(normalized_url)

    cleaned_id = (worker_id or "").strip() or f"wrk-{secrets.token_hex(4)}"
    return WorkerEndpoint(
        worker_id=cleaned_id,
        url=normalized_url,
        token=cleaned_token,
        label=cleaned_label,
    )


def find_worker_entry(pool: WorkerPoolState, worker_id: str) -> WorkerPoolEntry | None:
    """Locate a WorkerPoolEntry by its `worker_id`."""
    for entry in pool.entries:
        if entry.endpoint.worker_id == worker_id:
            return entry
    return None


def healthy_worker_count(pool: WorkerPoolState) -> int:
    """Count Workers in the pool whose latest health check reported healthy."""
    return sum(1 for entry in pool.entries if entry.health is not None and entry.health.healthy)


def active_worker_entry(pool: WorkerPoolState) -> WorkerPoolEntry | None:
    """Return the active primary WorkerPoolEntry, or the first entry if none pinned."""
    if not pool.entries:
        return None
    if pool.active_worker_id is not None:
        found = find_worker_entry(pool, pool.active_worker_id)
        if found is not None:
            return found
    return pool.entries[0]


def add_worker_to_pool(
    pool: WorkerPoolState,
    endpoint: WorkerEndpoint,
    health: WorkerHealth | None = None,
    *,
    activate_if_healthy: bool = True,
) -> WorkerPoolState:
    """Add (or update by matching normalized URL) a Worker in an immutable WorkerPoolState."""
    entries = list(pool.entries)
    replaced_id: str | None = None

    for idx, existing in enumerate(entries):
        if (
            existing.endpoint.url == endpoint.url
            or existing.endpoint.worker_id == endpoint.worker_id
        ):
            kept_endpoint = replace(endpoint, worker_id=existing.endpoint.worker_id)
            entries[idx] = WorkerPoolEntry(endpoint=kept_endpoint, health=health)
            replaced_id = kept_endpoint.worker_id
            break

    if replaced_id is None:
        entries.append(WorkerPoolEntry(endpoint=endpoint, health=health))
        target_id = endpoint.worker_id
    else:
        target_id = replaced_id

    active_id = pool.active_worker_id
    is_healthy = health is None or health.healthy
    if active_id is None:
        active_id = target_id
    elif activate_if_healthy and is_healthy:
        current_active = next((e for e in entries if e.endpoint.worker_id == active_id), None)
        if current_active is None or (
            current_active.health is not None and not current_active.health.healthy
        ):
            active_id = target_id

    return WorkerPoolState(entries=tuple(entries), active_worker_id=active_id)


def update_worker_health(
    pool: WorkerPoolState,
    worker_id: str,
    health: WorkerHealth,
) -> WorkerPoolState:
    """Return a new WorkerPoolState with updated health for `worker_id`."""
    found = False
    updated: list[WorkerPoolEntry] = []
    for entry in pool.entries:
        if entry.endpoint.worker_id == worker_id:
            updated.append(WorkerPoolEntry(endpoint=entry.endpoint, health=health))
            found = True
        else:
            updated.append(entry)
    if not found:
        raise WorkerValidationError(f"Unknown Worker '{worker_id}'.")

    active_id = pool.active_worker_id
    if active_id == worker_id and not health.healthy:
        # Promote another known-healthy Worker if the active one became unhealthy
        healthy_backup = next(
            (
                e.endpoint.worker_id
                for e in updated
                if e.endpoint.worker_id != worker_id
                and e.health is not None
                and e.health.healthy
            ),
            None,
        )
        if healthy_backup is not None:
            active_id = healthy_backup
    elif active_id is None and health.healthy:
        active_id = worker_id

    return WorkerPoolState(entries=tuple(updated), active_worker_id=active_id)


def activate_worker_in_pool(pool: WorkerPoolState, worker_id: str) -> WorkerPoolState:
    """Pin `worker_id` as the active primary Worker in the pool."""
    if find_worker_entry(pool, worker_id) is None:
        raise WorkerValidationError(f"Unknown Worker '{worker_id}'.")
    return WorkerPoolState(entries=pool.entries, active_worker_id=worker_id)


def remove_worker_from_pool(pool: WorkerPoolState, worker_id: str) -> WorkerPoolState:
    """Remove `worker_id` from the pool, selecting a clean replacement primary if needed."""
    remaining = tuple(e for e in pool.entries if e.endpoint.worker_id != worker_id)
    if len(remaining) == len(pool.entries):
        raise WorkerValidationError(f"Unknown Worker '{worker_id}'.")

    if not remaining:
        return WorkerPoolState(entries=(), active_worker_id=None)

    active_id = pool.active_worker_id
    if active_id == worker_id or not any(e.endpoint.worker_id == active_id for e in remaining):
        healthy_next = next(
            (e.endpoint.worker_id for e in remaining if e.health is None or e.health.healthy),
            remaining[0].endpoint.worker_id,
        )
        active_id = healthy_next

    return WorkerPoolState(entries=remaining, active_worker_id=active_id)


def order_workers_for_attempt(pool: WorkerPoolState) -> tuple[WorkerEndpoint, ...]:
    """Order Workers for Slot execution: active healthy first, other healthy, unhealthy last."""
    if not pool.entries:
        return ()

    active_healthy: list[WorkerEndpoint] = []
    other_healthy: list[WorkerEndpoint] = []
    unhealthy: list[WorkerEndpoint] = []

    for entry in pool.entries:
        is_unhealthy = entry.health is not None and not entry.health.healthy
        is_active = entry.endpoint.worker_id == pool.active_worker_id
        if is_unhealthy:
            unhealthy.append(entry.endpoint)
        elif is_active:
            active_healthy.append(entry.endpoint)
        else:
            other_healthy.append(entry.endpoint)

    return tuple([*active_healthy, *other_healthy, *unhealthy])


def should_failover_http_status(status_code: int) -> bool:
    """Return True when an HTTP status code indicates a Worker failure eligible for failover."""
    return status_code >= 500 or status_code in {401, 403, 408, 429}


def clamp_error_detail(
    message: str,
    *,
    max_chars: int = MAX_HTTP_ERROR_DETAIL_CHARS,
) -> str:
    """Collapse excessive whitespace and bound error detail strings for UI/log safety."""
    normalized = " ".join(message.split())
    if len(normalized) <= max_chars:
        return normalized
    budget = max(1, max_chars - 1)
    return normalized[:budget].rstrip() + "…"


def extract_http_error_detail(response: httpx.Response) -> str:
    """Extract a concise, bounded error detail string from an HTTP error response."""
    try:
        data = response.json()
        if (
            isinstance(data, dict)
            and isinstance(data.get("detail"), str)
            and data["detail"].strip()
        ):
            return clamp_error_detail(str(data["detail"]).strip())
    except Exception:
        pass
    text = response.text.strip()
    if text:
        return clamp_error_detail(text)
    return f"HTTP {response.status_code}"


def coerce_worker_pool_state(
    pool: WorkerPoolState | Sequence[WorkerEndpoint],
) -> WorkerPoolState:
    """Normalize a WorkerPoolState or sequence of WorkerEndpoints into a WorkerPoolState."""
    if isinstance(pool, WorkerPoolState):
        return pool
    entries = tuple(WorkerPoolEntry(endpoint=ep) for ep in pool)
    active_id = entries[0].endpoint.worker_id if entries else None
    return WorkerPoolState(entries=entries, active_worker_id=active_id)


def validate_worker_timeout(timeout_seconds: float) -> float:
    """Validate a Worker request timeout stays safely below the 125s tunnel ceiling."""
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not (0.0 < float(timeout_seconds) <= MAX_WORKER_TIMEOUT_SECONDS)
    ):
        raise WorkerValidationError(
            f"timeout_seconds must be within (0, {MAX_WORKER_TIMEOUT_SECONDS}] "
            "(safely below Cloudflare Quick Tunnel's 125s Error 524 limit)."
        )
    return float(timeout_seconds)


@dataclass(frozen=True)
class WorkerJsonResponse:
    """Immutable result of a successful authenticated JSON POST to a remote Worker."""

    endpoint: WorkerEndpoint
    data: Any
    elapsed_ms: float
    pool_state: WorkerPoolState


def _post_json_to_endpoint(
    endpoint: WorkerEndpoint,
    *,
    path: str,
    payload: Mapping[str, object],
    timeout_seconds: float,
    client: httpx.Client | None = None,
    client_factory: Callable[[float], httpx.Client] | None = None,
) -> httpx.Response:
    headers = {
        "Authorization": f"Bearer {endpoint.token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    url = f"{endpoint.url}/{path.lstrip('/')}"
    if client is not None:
        return client.post(url, json=payload, headers=headers, timeout=timeout_seconds)
    if client_factory is not None:
        with client_factory(timeout_seconds) as custom_client:
            return custom_client.post(url, json=payload, headers=headers, timeout=timeout_seconds)
    with httpx.Client(timeout=timeout_seconds) as owned_client:
        return owned_client.post(url, json=payload, headers=headers, timeout=timeout_seconds)


def post_worker_json_with_failover(
    pool_state: WorkerPoolState,
    *,
    path: str,
    payload: Mapping[str, object],
    timeout_seconds: float,
    client: httpx.Client | None = None,
    client_factory: Callable[[float], httpx.Client] | None = None,
    on_failover: Callable[[WorkerFailoverEvent], None] | None = None,
    on_state_change: Callable[[WorkerPoolState], None] | None = None,
    slot_index: int | None = None,
    operation_label: str = "Request",
    non_retriable_error: Callable[[WorkerEndpoint, int, str], Exception] | None = None,
    exhausted_error: Callable[[Sequence[WorkerFailure]], Exception] = WorkerPoolExhaustedError,
) -> WorkerJsonResponse:
    """Send ONE authenticated JSON POST across a Worker pool with automatic failover."""
    endpoints = order_workers_for_attempt(pool_state)
    if not endpoints:
        raise exhausted_error(())

    current_state = pool_state
    failures: list[WorkerFailure] = []

    def _commit_state(new_state: WorkerPoolState) -> None:
        nonlocal current_state
        current_state = new_state
        if on_state_change is not None:
            on_state_change(new_state)

    def _record_failure(
        *,
        endpoint: WorkerEndpoint,
        next_endpoint: WorkerEndpoint | None,
        reason: str,
        status_code: int | None,
        elapsed_ms: float,
    ) -> None:
        existing = find_worker_entry(current_state, endpoint.worker_id)
        prev_health = existing.health if existing is not None else None
        unhealthy = WorkerHealth(
            healthy=False,
            status_code=status_code,
            latency_ms=round(elapsed_ms, 1),
            mode=prev_health.mode if prev_health is not None else None,
            version=prev_health.version if prev_health is not None else None,
            loaded_base_model=prev_health.loaded_base_model if prev_health is not None else None,
            capabilities=prev_health.capabilities if prev_health is not None else (),
            worker_label=prev_health.worker_label if prev_health is not None else endpoint.label,
            error=reason,
            checked_at=utc_now_iso(),
        )
        next_state = update_worker_health(current_state, endpoint.worker_id, unhealthy)
        if next_endpoint is not None:
            next_state = activate_worker_in_pool(next_state, next_endpoint.worker_id)
        _commit_state(next_state)

        if next_endpoint is not None and on_failover is not None:
            on_failover(
                WorkerFailoverEvent(
                    slot_index=slot_index,
                    from_worker_id=endpoint.worker_id,
                    from_worker_label=endpoint.label,
                    to_worker_id=next_endpoint.worker_id,
                    to_worker_label=next_endpoint.label,
                    reason=reason,
                )
            )

    for idx, endpoint in enumerate(endpoints):
        started = time.perf_counter()
        next_endpoint = endpoints[idx + 1] if idx + 1 < len(endpoints) else None
        try:
            response = _post_json_to_endpoint(
                endpoint,
                path=path,
                payload=payload,
                timeout_seconds=timeout_seconds,
                client=client,
                client_factory=client_factory,
            )
        except httpx.TimeoutException:
            reason = f"{operation_label} timed out after {timeout_seconds:.1f}s"
            failures.append(
                WorkerFailure(
                    worker_id=endpoint.worker_id,
                    worker_label=endpoint.label,
                    url=endpoint.url,
                    reason=reason,
                    status_code=None,
                )
            )
            _record_failure(
                endpoint=endpoint,
                next_endpoint=next_endpoint,
                reason=reason,
                status_code=None,
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )
            continue
        except httpx.RequestError as exc:
            reason = f"Connection error: {exc}"
            failures.append(
                WorkerFailure(
                    worker_id=endpoint.worker_id,
                    worker_label=endpoint.label,
                    url=endpoint.url,
                    reason=reason,
                    status_code=None,
                )
            )
            _record_failure(
                endpoint=endpoint,
                next_endpoint=next_endpoint,
                reason=reason,
                status_code=None,
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )
            continue

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)

        if response.status_code == 200:
            try:
                data = response.json()
            except ValueError as exc:
                reason = f"Malformed JSON response from {path}: {exc}"
                failures.append(
                    WorkerFailure(
                        worker_id=endpoint.worker_id,
                        worker_label=endpoint.label,
                        url=endpoint.url,
                        reason=reason,
                        status_code=200,
                    )
                )
                _record_failure(
                    endpoint=endpoint,
                    next_endpoint=next_endpoint,
                    reason=reason,
                    status_code=200,
                    elapsed_ms=elapsed_ms,
                )
                continue

            raw_worker_label = data.get("worker_label") if isinstance(data, dict) else None
            resp_worker_label = (
                raw_worker_label.strip()
                if isinstance(raw_worker_label, str) and raw_worker_label.strip()
                else endpoint.label
            )
            existing = find_worker_entry(current_state, endpoint.worker_id)
            prev_health = existing.health if existing is not None else None
            updated_health = WorkerHealth(
                healthy=True,
                status_code=200,
                latency_ms=elapsed_ms,
                mode=prev_health.mode if prev_health is not None else None,
                version=prev_health.version if prev_health is not None else None,
                loaded_base_model=(
                    prev_health.loaded_base_model if prev_health is not None else None
                ),
                capabilities=prev_health.capabilities if prev_health is not None else (),
                worker_label=resp_worker_label,
                error=None,
                checked_at=utc_now_iso(),
            )
            next_state = update_worker_health(current_state, endpoint.worker_id, updated_health)
            next_state = activate_worker_in_pool(next_state, endpoint.worker_id)
            _commit_state(next_state)
            return WorkerJsonResponse(
                endpoint=endpoint,
                data=data,
                elapsed_ms=elapsed_ms,
                pool_state=current_state,
            )

        detail = extract_http_error_detail(response)
        if should_failover_http_status(response.status_code):
            reason = f"HTTP {response.status_code}: {detail}"
            failures.append(
                WorkerFailure(
                    worker_id=endpoint.worker_id,
                    worker_label=endpoint.label,
                    url=endpoint.url,
                    reason=reason,
                    status_code=response.status_code,
                )
            )
            _record_failure(
                endpoint=endpoint,
                next_endpoint=next_endpoint,
                reason=reason,
                status_code=response.status_code,
                elapsed_ms=elapsed_ms,
            )
            continue

        if non_retriable_error is not None:
            raise non_retriable_error(endpoint, response.status_code, detail)
        raise InferenceError(
            f"Worker '{endpoint.label}' rejected {operation_label} "
            f"(HTTP {response.status_code}): {detail}"
        )

    raise exhausted_error(failures)


def probe_worker_health(
    endpoint: WorkerEndpoint,
    *,
    timeout_seconds: float = DEFAULT_HEALTH_TIMEOUT_SECONDS,
    client: httpx.Client | None = None,
) -> WorkerHealth:
    """Probe a remote Worker's authenticated `GET /health` endpoint and return WorkerHealth."""
    headers = {
        "Authorization": f"Bearer {endpoint.token}",
        "Accept": "application/json",
    }
    started = time.perf_counter()
    checked_at = utc_now_iso()

    def _do_request(http_client: httpx.Client) -> httpx.Response:
        return http_client.get(
            f"{endpoint.url}/health",
            headers=headers,
            timeout=timeout_seconds,
        )

    try:
        if client is not None:
            response = _do_request(client)
        else:
            with httpx.Client(timeout=timeout_seconds) as owned_client:
                response = _do_request(owned_client)
    except httpx.TimeoutException:
        latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
        return WorkerHealth(
            healthy=False,
            status_code=None,
            latency_ms=latency_ms,
            error=f"Health check timed out after {timeout_seconds:.1f}s.",
            checked_at=checked_at,
        )
    except httpx.RequestError as exc:
        latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
        return WorkerHealth(
            healthy=False,
            status_code=None,
            latency_ms=latency_ms,
            error=f"Connection failed: {exc}",
            checked_at=checked_at,
        )

    latency_ms = round((time.perf_counter() - started) * 1000.0, 1)

    if response.status_code == 401:
        return WorkerHealth(
            healthy=False,
            status_code=401,
            latency_ms=latency_ms,
            error="Unauthorized (HTTP 401): check bearer token.",
            checked_at=checked_at,
        )

    if response.status_code != 200:
        detail = extract_http_error_detail(response)
        return WorkerHealth(
            healthy=False,
            status_code=response.status_code,
            latency_ms=latency_ms,
            error=f"HTTP {response.status_code}: {detail}",
            checked_at=checked_at,
        )

    try:
        payload = response.json()
    except ValueError as exc:
        return WorkerHealth(
            healthy=False,
            status_code=response.status_code,
            latency_ms=latency_ms,
            error=f"Invalid JSON from /health: {exc}",
            checked_at=checked_at,
        )

    if not isinstance(payload, dict) or payload.get("status") != "ok":
        return WorkerHealth(
            healthy=False,
            status_code=response.status_code,
            latency_ms=latency_ms,
            error="Unexpected /health payload (expected status='ok').",
            checked_at=checked_at,
        )

    raw_caps = payload.get("capabilities", ())
    caps = (
        tuple(str(item) for item in raw_caps)
        if isinstance(raw_caps, list)
        else ()
    )
    return WorkerHealth(
        healthy=True,
        status_code=200,
        latency_ms=latency_ms,
        mode=str(payload.get("mode")) if payload.get("mode") is not None else None,
        version=str(payload.get("version")) if payload.get("version") is not None else None,
        loaded_base_model=(
            str(payload.get("loaded_base_model"))
            if payload.get("loaded_base_model") is not None
            else None
        ),
        capabilities=caps,
        worker_label=(
            str(payload.get("worker_label"))
            if payload.get("worker_label") is not None
            else None
        ),
        error=None,
        checked_at=checked_at,
    )


class RemoteWorkerAdapter:
    """InferenceAdapter dispatching one short HTTP POST per Slot across a failover Worker pool."""

    def __init__(
        self,
        pool: WorkerPoolState | Sequence[WorkerEndpoint],
        *,
        timeout_seconds: float = DEFAULT_WORKER_TIMEOUT_SECONDS,
        client: httpx.Client | None = None,
        client_factory: Callable[[float], httpx.Client] | None = None,
        on_failover: Callable[[WorkerFailoverEvent], None] | None = None,
        on_state_change: Callable[[WorkerPoolState], None] | None = None,
    ) -> None:
        self._timeout_seconds = validate_worker_timeout(timeout_seconds)
        self._pool_state = coerce_worker_pool_state(pool)
        self._client = client
        self._client_factory = client_factory
        self._on_failover = on_failover
        self._on_state_change = on_state_change

    @property
    def pool_state(self) -> WorkerPoolState:
        return self._pool_state

    def set_pool_state(self, new_state: WorkerPoolState) -> None:
        """Synchronize the adapter's pool snapshot from a shared coordinator or peer client."""
        self._pool_state = new_state

    @property
    def label(self) -> str:
        active = active_worker_entry(self._pool_state)
        if active is not None:
            return active.endpoint.label
        return "remote-worker-pool"

    def _update_state(self, new_state: WorkerPoolState) -> None:
        self._pool_state = new_state
        if self._on_state_change is not None:
            self._on_state_change(new_state)

    def generate_slot(self, request: SlotGenerationRequest) -> SlotGenerationResult:
        """Execute ONE Slot via HTTP POST, failing over automatically on Worker failure."""
        payload = serialize_slot_request(request)
        resp = post_worker_json_with_failover(
            self._pool_state,
            path="/v1/generate",
            payload=payload,
            timeout_seconds=self._timeout_seconds,
            client=self._client,
            client_factory=self._client_factory,
            on_failover=self._on_failover,
            on_state_change=self._update_state,
            slot_index=request.slot.slot_index,
            operation_label="Request",
            non_retriable_error=lambda ep, status, detail: InferenceError(
                f"Worker '{ep.label}' rejected Slot {request.slot.slot_index} "
                f"(HTTP {status}): {detail}"
            ),
            exhausted_error=WorkerPoolExhaustedError,
        )
        result = parse_slot_result_payload(
            resp.data,
            request.slot,
            fallback_worker_label=resp.endpoint.label,
        )
        # Label the Slot result with the pool's friendly endpoint label when distinct
        if resp.endpoint.label and result.worker_label != resp.endpoint.label:
            result = replace(result, worker_label=resp.endpoint.label)
        return result
