"""Pure presentation, serialization, and filtering functions for Daedalus Studio."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Literal
from urllib.parse import quote

from daedalus.inference.planner import format_slot_label
from daedalus.inference.records import ResolvedAdapter
from daedalus.registry import Registry
from daedalus.runs import (
    RunOrigin,
    RunRecord,
    RunSlotOutput,
    manifest_to_dict,
    resolve_run_asset,
)
from daedalus.ui.records import (
    DefaultSlotSpec,
    ExecutionMode,
    ReloadedRunParams,
    SlotAdapterDraft,
    StudioConfig,
    WorkerPoolStatus,
)

OriginFilter = Literal["all", "local", "showcase"]
KindFilter = Literal["all", "comparison", "benchmark", "ddpm"]

_VALID_ORIGINS: frozenset[str] = frozenset({"all", "local", "showcase"})
_VALID_KINDS: frozenset[str] = frozenset({"all", "comparison", "benchmark", "ddpm"})

DEFAULT_STARTER_PROMPTS: tuple[dict[str, str], ...] = (
    {
        "label": "Flame-tailed fox",
        "prompt": (
            "a mystical flame-tailed fox crouching on a mossy cliff at twilight, "
            "volumetric rim light"
        ),
    },
    {
        "label": "Armored storm knight",
        "prompt": (
            "an armored storm knight wielding a glowing halberd in driving rain, "
            "painterly splash lighting"
        ),
    },
    {
        "label": "Botanical glasshouse",
        "prompt": (
            "a floating Victorian botanical glasshouse suspended above misty alpine "
            "peaks at dawn"
        ),
    },
    {
        "label": "Obsidian lantern forge",
        "prompt": (
            "a lantern-lit obsidian forge carved into volcanic basalt overlooking "
            "calm moonlit water"
        ),
    },
)


def resolve_worker_status(mode: ExecutionMode) -> WorkerPoolStatus:
    """Map the active CLI execution mode to its compact status pill."""
    if mode == "mock":
        return WorkerPoolStatus(
            kind="mock",
            label="Mock",
            detail="Deterministic zero-GPU mode active — instant local feedback",
            active_workers=0,
        )
    if mode == "remote":
        return WorkerPoolStatus(
            kind="connected",
            label="Connected",
            detail="Remote GPU Worker Pool configured for per-Slot HTTP dispatch",
            active_workers=1,
        )
    if mode == "gpu":
        return WorkerPoolStatus(
            kind="local_gpu",
            label="Local GPU",
            detail="Local CUDA execution selected",
            active_workers=1,
        )
    return WorkerPoolStatus(
        kind="local_cpu",
        label="Local CPU",
        detail=(
            "Offline-ready — Scratch DDPM & Runs Gallery active; "
            "connect a remote Worker for SDXL inference"
        ),
        active_workers=0,
    )


def normalize_origin_filter(raw: str | None) -> OriginFilter:
    """Validate and normalize a query-string Run origin filter."""
    if raw is None or not raw.strip():
        return "all"
    cleaned = raw.strip().lower()
    if cleaned not in _VALID_ORIGINS:
        allowed = ", ".join(sorted(_VALID_ORIGINS))
        raise ValueError(f"Invalid origin filter '{raw}': expected one of {allowed}")
    return cleaned  # type: ignore[return-value]


def normalize_kind_filter(raw: str | None) -> KindFilter:
    """Validate and normalize a query-string Run kind filter."""
    if raw is None or not raw.strip():
        return "all"
    cleaned = raw.strip().lower()
    if cleaned not in _VALID_KINDS:
        allowed = ", ".join(sorted(_VALID_KINDS))
        raise ValueError(f"Invalid kind filter '{raw}': expected one of {allowed}")
    return cleaned  # type: ignore[return-value]


def run_record_key(record: RunRecord) -> str:
    """Return a unique, stable key identifying a Run across local and showcase directories."""
    return f"{record.origin}:{record.manifest.run_id}"


def format_run_choice_label(record: RunRecord) -> str:
    """Format a RunRecord into a concise, scannable selector label."""
    origin_tag = "Showcase" if record.origin == "showcase" else "Local"
    kind_tag = record.manifest.kind.upper()
    return f"[{origin_tag}] {record.manifest.title} ({kind_tag})"


def find_run_by_key(records: Sequence[RunRecord], key: str | None) -> RunRecord | None:
    """Find the matching RunRecord by its stable run_record_key."""
    if not key:
        return None
    for rec in records:
        if run_record_key(rec) == key:
            return rec
    return None


def find_run_by_id(
    records: Sequence[RunRecord],
    run_id: str,
    *,
    origin: RunOrigin | None = None,
) -> RunRecord | None:
    """Find a persisted RunRecord by run_id (optionally disambiguated by origin)."""
    for rec in records:
        if rec.manifest.run_id != run_id:
            continue
        if origin is not None and rec.origin != origin:
            continue
        return rec
    return None


def build_run_asset_url(
    run_id: str,
    relpath: str,
    *,
    origin: RunOrigin | None = None,
) -> str:
    """Build the FastAPI URL path serving a verified asset inside a Run directory."""
    safe_id = quote(run_id, safe="")
    safe_rel = quote(relpath.lstrip("/"), safe="/")
    base = f"/api/runs/{safe_id}/assets/{safe_rel}"
    if origin is not None:
        return f"{base}?origin={origin}"
    return base


def build_default_slots(registry: Registry) -> tuple[DefaultSlotSpec, ...]:
    """Derive clean default Comparison Slots from the loaded Registry."""
    if not registry.base_models:
        return ()
    primary_base = registry.base_models[0]
    slots: list[DefaultSlotSpec] = [
        DefaultSlotSpec(
            slot_index=0,
            label=format_slot_label(primary_base, ()),
            base_model_id=primary_base.id,
            adapters=(),
        )
    ]
    matching_adapters = [
        adapter for adapter in registry.style_adapters if adapter.base_model_id == primary_base.id
    ]
    for idx, adapter in enumerate(matching_adapters[:2], start=1):
        slots.append(
            DefaultSlotSpec(
                slot_index=idx,
                label=format_slot_label(
                    primary_base,
                    (ResolvedAdapter(adapter=adapter, strength=adapter.default_strength),),
                ),
                base_model_id=primary_base.id,
                adapters=(
                    SlotAdapterDraft(
                        adapter_id=adapter.id,
                        strength=adapter.default_strength,
                    ),
                ),
            )
        )
    return tuple(slots)


def format_slot_caption(slot_output: RunSlotOutput) -> str:
    """Format concise Slot metadata caption for visual output cards."""
    slot = slot_output.slot
    parts: list[str] = [slot.label]
    if slot.scratch_checkpoint_id:
        parts.append(f"Scratch: {slot.scratch_checkpoint_id}")
    elif slot.adapters:
        adapter_str = ", ".join(f"{a.adapter_id}@{a.strength:g}" for a in slot.adapters)
        parts.append(adapter_str)
    elif slot.base_model_id:
        parts.append(slot.base_model_id)

    if slot_output.elapsed_seconds is not None:
        parts.append(f"{slot_output.elapsed_seconds:.1f}s")
    if slot_output.error:
        parts.append(f"ERROR: {slot_output.error}")
    return " · ".join(parts)


def extract_reloaded_params(record: RunRecord) -> ReloadedRunParams:
    """Extract immutable reloaded parameter payload from a persisted RunRecord."""
    m = record.manifest
    p = m.parameters
    return ReloadedRunParams(
        source_run_id=m.run_id,
        source_title=m.title,
        source_kind=m.kind,
        prompt=p.prompt,
        negative_prompt=p.negative_prompt,
        seed=p.seed,
        steps=p.steps,
        guidance_scale=p.guidance_scale,
        resolution=p.resolution,
        capture_strip=p.capture_strip,
        slot_labels=tuple(s.slot.label for s in m.slots),
        apply_trigger_words=p.apply_trigger_words,
    )


def resolution_to_preset_label(resolution: int) -> str:
    """Map an integer pixel resolution to the UI preset label."""
    if resolution <= 768:
        return "768px Fast"
    return "1024px HD"


def serialize_registry(registry: Registry) -> dict[str, object]:
    """Serialize validated Registry artifacts into JSON-ready dictionaries."""
    return {
        "base_models": [
            {
                "id": bm.id,
                "name": bm.name,
                "architecture": bm.architecture,
                "default_resolution": bm.default_resolution,
                "description": bm.description,
                "source_kind": bm.source.kind,
                "source_location": bm.source.location,
            }
            for bm in registry.base_models
        ],
        "style_adapters": [
            {
                "id": sa.id,
                "name": sa.name,
                "base_model_id": sa.base_model_id,
                "trigger_word": sa.trigger_word,
                "default_strength": sa.default_strength,
                "centroid_path": sa.centroid_path,
                "description": sa.description,
                "source_kind": sa.source.kind,
                "source_location": sa.source.location,
            }
            for sa in registry.style_adapters
        ],
        "scratch_checkpoints": [
            {
                "id": sc.id,
                "name": sc.name,
                "dataset": sc.dataset,
                "epoch": sc.epoch,
                "in_channels": sc.in_channels,
                "image_size": sc.image_size,
                "noise_schedule": sc.noise_schedule,
                "timesteps": sc.timesteps,
                "description": sc.description,
                "source_kind": sc.source.kind,
                "source_location": sc.source.location,
            }
            for sc in registry.scratch_checkpoints
        ],
    }


def serialize_run_summary(record: RunRecord) -> dict[str, object]:
    """Serialize a persisted RunRecord into a lightweight summary for sidebar & gallery grid."""
    m = record.manifest
    p = m.parameters

    preview_urls: list[str] = []
    has_strips = False
    for slot_out in m.slots:
        img_path = resolve_run_asset(record, slot_out.image_relpath)
        if img_path.is_file():
            preview_urls.append(
                build_run_asset_url(m.run_id, slot_out.image_relpath, origin=record.origin)
            )
        if slot_out.strip_relpath is not None:
            strip_path = resolve_run_asset(record, slot_out.strip_relpath)
            if strip_path.is_file():
                has_strips = True

    blind = m.blind_state
    return {
        "key": run_record_key(record),
        "run_id": m.run_id,
        "origin": record.origin,
        "kind": m.kind,
        "title": m.title,
        "created_at": m.created_at,
        "prompt": p.prompt,
        "execution_mode": p.execution_mode,
        "parameters": {
            "seed": p.seed,
            "steps": p.steps,
            "guidance_scale": p.guidance_scale,
            "resolution": p.resolution,
            "capture_strip": p.capture_strip,
            "apply_trigger_words": p.apply_trigger_words,
        },
        "slots_count": len(m.slots),
        "slot_labels": [s.slot.label for s in m.slots],
        "thumbnail_url": preview_urls[0] if preview_urls else None,
        "preview_urls": preview_urls[:2],
        "has_strips": has_strips,
        "has_benchmark": m.benchmark is not None,
        "blind_enabled": bool(blind and blind.enabled),
        "blind_revealed": bool(blind and blind.revealed),
        "blind_winner": blind.winner_anonymous_label if blind else None,
    }


def serialize_run_detail(record: RunRecord) -> dict[str, object]:
    """Serialize a full persisted RunRecord for the Run Inspector view."""
    m = record.manifest
    p = m.parameters

    slots_payload: list[dict[str, object]] = []
    strips_payload: list[dict[str, object]] = []
    for slot_out in m.slots:
        img_path = resolve_run_asset(record, slot_out.image_relpath)
        img_url = (
            build_run_asset_url(m.run_id, slot_out.image_relpath, origin=record.origin)
            if img_path.is_file()
            else None
        )
        strip_url: str | None = None
        if slot_out.strip_relpath is not None:
            strip_path = resolve_run_asset(record, slot_out.strip_relpath)
            if strip_path.is_file():
                strip_url = build_run_asset_url(
                    m.run_id,
                    slot_out.strip_relpath,
                    origin=record.origin,
                )
                strips_payload.append(
                    {
                        "slot_index": slot_out.slot.slot_index,
                        "label": slot_out.slot.label,
                        "caption": f"{slot_out.slot.label} · Denoising progression",
                        "strip_url": strip_url,
                    }
                )

        slots_payload.append(
            {
                "slot_index": slot_out.slot.slot_index,
                "label": slot_out.slot.label,
                "base_model_id": slot_out.slot.base_model_id,
                "scratch_checkpoint_id": slot_out.slot.scratch_checkpoint_id,
                "adapters": [
                    {"adapter_id": a.adapter_id, "strength": a.strength}
                    for a in slot_out.slot.adapters
                ],
                "apply_trigger_words": slot_out.slot.apply_trigger_words,
                "caption": format_slot_caption(slot_out),
                "image_url": img_url,
                "strip_url": strip_url,
                "elapsed_seconds": slot_out.elapsed_seconds,
                "worker_label": slot_out.worker_label,
                "error": slot_out.error,
            }
        )

    benchmark_payload: dict[str, object] | None = None
    if m.benchmark is not None:
        bench = m.benchmark
        csv_url: str | None = None
        if bench.table_csv_relpath is not None:
            csv_path = resolve_run_asset(record, bench.table_csv_relpath)
            if csv_path.is_file():
                csv_url = build_run_asset_url(
                    m.run_id, bench.table_csv_relpath, origin=record.origin
                )
        json_url: str | None = None
        if bench.table_json_relpath is not None:
            json_path = resolve_run_asset(record, bench.table_json_relpath)
            if json_path.is_file():
                json_url = build_run_asset_url(
                    m.run_id, bench.table_json_relpath, origin=record.origin
                )
        benchmark_payload = {
            "suite_name": bench.suite_name,
            "table_csv_url": csv_url,
            "table_json_url": json_url,
            "slot_summaries": [
                {
                    "slot_label": s.slot_label,
                    "mean_clip_text": s.mean_clip_text,
                    "std_clip_text": s.std_clip_text,
                    "mean_clip_style": s.mean_clip_style,
                    "std_clip_style": s.std_clip_style,
                    "sample_count": s.sample_count,
                    "clip_text_display": f"{s.mean_clip_text:.4f} ± {s.std_clip_text:.4f}",
                    "clip_style_display": (
                        f"{s.mean_clip_style:.4f} ± {s.std_clip_style:.4f}"
                        if s.mean_clip_style is not None and s.std_clip_style is not None
                        else "—"
                    ),
                }
                for s in bench.slot_summaries
            ],
            "rows": [
                {
                    "prompt_id": row.prompt_id,
                    "prompt": row.prompt,
                    "slot_label": row.slot_label,
                    "clip_text_score": round(row.clip_text_score, 4),
                    "clip_style_score": (
                        None if row.clip_style_score is None else round(row.clip_style_score, 4)
                    ),
                    "image_url": (
                        build_run_asset_url(m.run_id, row.image_relpath, origin=record.origin)
                        if row.image_relpath is not None
                        and resolve_run_asset(record, row.image_relpath).is_file()
                        else None
                    ),
                }
                for row in bench.rows
            ],
        }

    blind_payload: dict[str, object] | None = None
    if m.blind_state is not None:
        bs = m.blind_state
        blind_payload = {
            "enabled": bs.enabled,
            "display_order": list(bs.display_order),
            "anonymous_labels": list(bs.anonymous_labels),
            "winner_anonymous_label": bs.winner_anonymous_label,
            "winner_slot_index": bs.winner_slot_index,
            "tie": bs.tie,
            "revealed": bs.revealed,
        }

    reloaded = extract_reloaded_params(record)
    manifest_dict = manifest_to_dict(m)

    return {
        "key": run_record_key(record),
        "run_id": m.run_id,
        "origin": record.origin,
        "kind": m.kind,
        "title": m.title,
        "created_at": m.created_at,
        "notes": m.notes,
        "parameters": {
            "prompt": p.prompt,
            "negative_prompt": p.negative_prompt,
            "seed": p.seed,
            "steps": p.steps,
            "guidance_scale": p.guidance_scale,
            "resolution": p.resolution,
            "resolution_label": resolution_to_preset_label(p.resolution),
            "capture_strip": p.capture_strip,
            "apply_trigger_words": p.apply_trigger_words,
            "execution_mode": p.execution_mode,
            "extra": {k: v for k, v in p.extra},
        },
        "slots": slots_payload,
        "strips": strips_payload,
        "has_strips": bool(strips_payload),
        "benchmark": benchmark_payload,
        "has_benchmark": benchmark_payload is not None,
        "blind_state": blind_payload,
        "reloaded_params": {
            "source_run_id": reloaded.source_run_id,
            "source_title": reloaded.source_title,
            "source_kind": reloaded.source_kind,
            "prompt": reloaded.prompt,
            "negative_prompt": reloaded.negative_prompt,
            "seed": reloaded.seed,
            "steps": reloaded.steps,
            "guidance_scale": reloaded.guidance_scale,
            "resolution": reloaded.resolution,
            "capture_strip": reloaded.capture_strip,
            "apply_trigger_words": reloaded.apply_trigger_words,
            "slot_labels": list(reloaded.slot_labels),
            "slots": [
                {
                    "slot_index": s.slot.slot_index,
                    "label": s.slot.label,
                    "base_model_id": s.slot.base_model_id,
                    "adapters": [
                        {"adapter_id": a.adapter_id, "strength": a.strength}
                        for a in s.slot.adapters
                    ],
                    "apply_trigger_words": s.slot.apply_trigger_words,
                }
                for s in m.slots
                if s.slot.base_model_id is not None
            ],
        },
        "manifest": manifest_dict,
        "manifest_json": json.dumps(manifest_dict, indent=2),
    }


def build_health_payload(
    config: StudioConfig,
    *,
    version: str,
    runs_count: int,
    worker_status: WorkerPoolStatus | None = None,
) -> dict[str, object]:
    """Build the `/api/health` status payload."""
    worker = worker_status if worker_status is not None else resolve_worker_status(config.mode)
    return {
        "status": "ok",
        "title": "Daedalus Studio",
        "mode": config.mode,
        "worker_status": {
            "kind": worker.kind,
            "label": worker.label,
            "detail": worker.detail,
            "active_workers": worker.active_workers,
        },
        "version": version,
        "runs_count": runs_count,
    }


def build_bootstrap_payload(
    config: StudioConfig,
    registry: Registry,
    runs: Sequence[RunRecord],
    *,
    version: str,
    worker_status: WorkerPoolStatus | None = None,
    worker_pool: dict[str, object] | None = None,
) -> dict[str, object]:
    """Build the `/api/bootstrap` initial payload for the Studio SPA."""
    worker = worker_status if worker_status is not None else resolve_worker_status(config.mode)
    default_slots = build_default_slots(registry)
    local_count = sum(1 for r in runs if r.origin == "local")
    showcase_count = sum(1 for r in runs if r.origin == "showcase")

    payload: dict[str, object] = {
        "title": "Daedalus Studio",
        "version": version,
        "mode": config.mode,
        "worker_status": {
            "kind": worker.kind,
            "label": worker.label,
            "detail": worker.detail,
            "active_workers": worker.active_workers,
        },
        "registry": serialize_registry(registry),
        "default_slots": [
            {
                "slot_index": slot.slot_index,
                "label": slot.label,
                "base_model_id": slot.base_model_id,
                "adapters": [
                    {"adapter_id": a.adapter_id, "strength": a.strength} for a in slot.adapters
                ],
            }
            for slot in default_slots
        ],
        "default_parameters": {
            "prompt": "",
            "negative_prompt": "blurry, low quality, deformed, watermark",
            "seed": 42,
            "steps": 25,
            "guidance_scale": 7.5,
            "resolution": 768,
            "capture_strip": False,
            "blind_mode": False,
        },
        "starter_prompts": list(DEFAULT_STARTER_PROMPTS),
        "counts": {
            "total_runs": len(runs),
            "local_runs": local_count,
            "showcase_runs": showcase_count,
            "base_models": len(registry.base_models),
            "style_adapters": len(registry.style_adapters),
            "scratch_checkpoints": len(registry.scratch_checkpoints),
        },
        "runs": [serialize_run_summary(rec) for rec in runs],
    }
    if worker_pool is not None:
        payload["worker_pool"] = worker_pool
    return payload
