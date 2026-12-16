"""Pure stateless Worker pool logic, health probing, and failover dispatch (ADR-0001, ADR-0003).

Contains zero internal mutable state. All network functions accept an explicit `httpx.Client`
handle (or open a short-lived context-managed `httpx.Client` when omitted) so callers and tests
inject `httpx.MockTransport` directly without speculative transport abstractions.
"""

from __future__ import annotations

import secrets
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from urllib.parse import urlparse

import httpx

from daedalus.workers.records import (
    DEFAULT_HEALTH_TIMEOUT_SECONDS,
    MAX_HTTP_ERROR_DETAIL_CHARS,
    MAX_WORKER_TIMEOUT_SECONDS,
    WorkerEndpoint,
    WorkerFailoverEvent,
    WorkerFailure,
    WorkerHealth,
    WorkerJsonResponse,
    WorkerPoolEntry,
    WorkerPoolExhaustedError,
    WorkerPoolState,
    WorkerValidationError,
)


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


def coerce_worker_pool_state(
    pool: WorkerPoolState | Sequence[WorkerEndpoint],
) -> WorkerPoolState:
    """Normalize a WorkerPoolState or sequence of WorkerEndpoints into a WorkerPoolState."""
    if isinstance(pool, WorkerPoolState):
        return pool
    entries = tuple(WorkerPoolEntry(endpoint=ep) for ep in pool)
    active_id = entries[0].endpoint.worker_id if entries else None
    return WorkerPoolState(entries=entries, active_worker_id=active_id)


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
    """Order Workers for dispatch: active healthy first, other healthy, unhealthy last."""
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


def _post_json_to_endpoint(
    http_client: httpx.Client,
    endpoint: WorkerEndpoint,
    *,
    path: str,
    payload: Mapping[str, object],
    timeout_seconds: float,
) -> httpx.Response:
    headers = {
        "Authorization": f"Bearer {endpoint.token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    url = f"{endpoint.url}/{path.lstrip('/')}"
    return http_client.post(url, json=payload, headers=headers, timeout=timeout_seconds)


def _post_with_open_client(
    http_client: httpx.Client,
    pool_state: WorkerPoolState,
    *,
    path: str,
    payload: Mapping[str, object],
    timeout_seconds: float,
    on_failover: Callable[[WorkerFailoverEvent], None] | None,
    on_state_change: Callable[[WorkerPoolState], None] | None,
    on_health_update: Callable[[str, WorkerHealth, str | None], object] | None,
    slot_index: int | None,
    operation_label: str,
    non_retriable_error: Callable[[WorkerEndpoint, int, str], Exception] | None,
) -> WorkerJsonResponse:
    endpoints = order_workers_for_attempt(pool_state)
    if not endpoints:
        raise WorkerPoolExhaustedError((), operation_label=operation_label)

    current_state = pool_state
    failures: list[WorkerFailure] = []
    failovers: list[WorkerFailoverEvent] = []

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
        next_active_id = next_endpoint.worker_id if next_endpoint is not None else None
        if next_active_id is not None:
            next_state = activate_worker_in_pool(next_state, next_active_id)
        _commit_state(next_state)
        if on_health_update is not None:
            on_health_update(endpoint.worker_id, unhealthy, next_active_id)

        if next_endpoint is not None:
            event = WorkerFailoverEvent(
                slot_index=slot_index,
                from_worker_id=endpoint.worker_id,
                from_worker_label=endpoint.label,
                to_worker_id=next_endpoint.worker_id,
                to_worker_label=next_endpoint.label,
                reason=reason,
            )
            failovers.append(event)
            if on_failover is not None:
                on_failover(event)

    for idx, endpoint in enumerate(endpoints):
        started = time.perf_counter()
        next_endpoint = endpoints[idx + 1] if idx + 1 < len(endpoints) else None
        try:
            response = _post_json_to_endpoint(
                http_client,
                endpoint,
                path=path,
                payload=payload,
                timeout_seconds=timeout_seconds,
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
            if on_health_update is not None:
                on_health_update(endpoint.worker_id, updated_health, endpoint.worker_id)
            return WorkerJsonResponse(
                endpoint=endpoint,
                data=data,
                elapsed_ms=elapsed_ms,
                pool_state=current_state,
                failovers=tuple(failovers),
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
        raise RuntimeError(
            f"Worker '{endpoint.label}' rejected {operation_label} "
            f"(HTTP {response.status_code}): {detail}"
        )

    raise WorkerPoolExhaustedError(failures, operation_label=operation_label)


def post_worker_json_with_failover(
    pool_state: WorkerPoolState,
    *,
    path: str,
    payload: Mapping[str, object],
    timeout_seconds: float,
    client: httpx.Client | None = None,
    on_failover: Callable[[WorkerFailoverEvent], None] | None = None,
    on_state_change: Callable[[WorkerPoolState], None] | None = None,
    on_health_update: Callable[[str, WorkerHealth, str | None], object] | None = None,
    slot_index: int | None = None,
    operation_label: str = "Request",
    non_retriable_error: Callable[[WorkerEndpoint, int, str], Exception] | None = None,
) -> WorkerJsonResponse:
    """Send ONE authenticated JSON POST across a Worker pool with automatic failover."""
    validated_timeout = validate_worker_timeout(timeout_seconds)
    if client is not None:
        return _post_with_open_client(
            client,
            pool_state,
            path=path,
            payload=payload,
            timeout_seconds=validated_timeout,
            on_failover=on_failover,
            on_state_change=on_state_change,
            on_health_update=on_health_update,
            slot_index=slot_index,
            operation_label=operation_label,
            non_retriable_error=non_retriable_error,
        )
    with httpx.Client(timeout=validated_timeout) as owned_client:
        return _post_with_open_client(
            owned_client,
            pool_state,
            path=path,
            payload=payload,
            timeout_seconds=validated_timeout,
            on_failover=on_failover,
            on_state_change=on_state_change,
            on_health_update=on_health_update,
            slot_index=slot_index,
            operation_label=operation_label,
            non_retriable_error=non_retriable_error,
        )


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
