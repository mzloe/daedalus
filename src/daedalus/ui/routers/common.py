"""Shared NDJSON streaming and Worker failover wire helpers for Studio routers."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping

from fastapi.responses import StreamingResponse

from daedalus.workers import WorkerFailoverEvent, image_to_png_data_url

__all__ = [
    "image_to_png_data_url",
    "ndjson_line",
    "ndjson_streaming_response",
    "serialize_failover_event",
]


def ndjson_line(payload: Mapping[str, object]) -> str:
    """Serialize a streaming event dictionary as a single newline-delimited JSON line."""
    return json.dumps(payload, separators=(",", ":")) + "\n"


def ndjson_streaming_response(stream: Iterator[str]) -> StreamingResponse:
    """Wrap an NDJSON line iterator in a non-buffered StreamingResponse."""
    return StreamingResponse(
        stream,
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def serialize_failover_event(
    event: WorkerFailoverEvent,
    *,
    include_slot_index: bool = True,
) -> dict[str, object]:
    """Serialize a WorkerFailoverEvent for NDJSON Studio progress streams."""
    payload: dict[str, object] = {
        "event": "worker_failover",
        "from_worker_id": event.from_worker_id,
        "from_worker_label": event.from_worker_label,
        "to_worker_id": event.to_worker_id,
        "to_worker_label": event.to_worker_label,
        "reason": event.reason,
    }
    if include_slot_index:
        payload["slot_index"] = event.slot_index
    return payload
