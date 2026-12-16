"""Pure boundary codecs, ordering, and filtering for persisted Runs."""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Literal, cast

from daedalus.runs.records import (
    RunAdapterRef,
    RunBenchmarkRow,
    RunBenchmarkSlotSummary,
    RunBenchmarkSummary,
    RunBlindState,
    RunKind,
    RunManifest,
    RunOrigin,
    RunParameters,
    RunPersistenceError,
    RunRecord,
    RunSlotConfig,
    RunSlotOutput,
)

_VALID_RUN_KINDS: frozenset[str] = frozenset({"comparison", "benchmark", "ddpm"})
_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_CSV_COLUMNS = (
    "prompt_id",
    "prompt",
    "slot_label",
    "clip_text_score",
    "clip_style_score",
    "image_relpath",
)


def validate_run_id(run_id: str) -> str:
    """Validate that a run_id is a safe single path segment."""
    if not isinstance(run_id, str) or not _SAFE_RUN_ID_RE.match(run_id):
        raise RunPersistenceError(
            f"Invalid run_id '{run_id}': must match {_SAFE_RUN_ID_RE.pattern}"
        )
    if run_id in {".", ".."}:
        raise RunPersistenceError(f"Invalid run_id '{run_id}': reserved path segment")
    return run_id


def validate_relpath(relpath: str, *, field_name: str) -> str:
    """Validate that an asset path is relative and stays inside the Run root."""
    if not isinstance(relpath, str) or not relpath.strip():
        raise RunPersistenceError(f"{field_name}: must be a non-empty relative path")
    normalized = relpath.replace("\\", "/").strip()
    posix = PurePosixPath(normalized)
    if posix.is_absolute() or ".." in posix.parts or normalized.startswith("/"):
        raise RunPersistenceError(
            f"{field_name}: unsafe asset path '{relpath}' (must stay inside run directory)"
        )
    return posix.as_posix()


def generate_run_id(
    kind: RunKind,
    *,
    created_at: datetime | None = None,
    slug: str | None = None,
) -> str:
    """Generate a deterministic filesystem-safe Run ID with UTC timestamp prefix."""
    ts = (created_at or datetime.now(UTC)).astimezone(UTC).strftime("%Y%m%d_%H%M%S")
    base = f"{ts}_{kind}"
    if slug:
        cleaned = re.sub(r"[^A-Za-z0-9]+", "-", slug.strip().lower()).strip("-")
        if cleaned:
            base = f"{base}_{cleaned[:40]}"
    return validate_run_id(base)


def manifest_to_dict(manifest: RunManifest) -> dict[str, object]:
    """Serialize an immutable RunManifest into a JSON-compatible dictionary."""
    data: dict[str, object] = {
        "schema_version": manifest.schema_version,
        "run_id": manifest.run_id,
        "kind": manifest.kind,
        "title": manifest.title,
        "created_at": manifest.created_at,
        "parameters": {
            "prompt": manifest.parameters.prompt,
            "negative_prompt": manifest.parameters.negative_prompt,
            "seed": manifest.parameters.seed,
            "steps": manifest.parameters.steps,
            "guidance_scale": manifest.parameters.guidance_scale,
            "resolution": manifest.parameters.resolution,
            "capture_strip": manifest.parameters.capture_strip,
            "apply_trigger_words": manifest.parameters.apply_trigger_words,
            "execution_mode": manifest.parameters.execution_mode,
            "extra": {k: v for k, v in manifest.parameters.extra},
        },
        "slots": [
            {
                "slot": {
                    "slot_index": output.slot.slot_index,
                    "label": output.slot.label,
                    "base_model_id": output.slot.base_model_id,
                    "adapters": [
                        {"adapter_id": ref.adapter_id, "strength": ref.strength}
                        for ref in output.slot.adapters
                    ],
                    "scratch_checkpoint_id": output.slot.scratch_checkpoint_id,
                    "apply_trigger_words": output.slot.apply_trigger_words,
                },
                "image_relpath": output.image_relpath,
                "strip_relpath": output.strip_relpath,
                "elapsed_seconds": output.elapsed_seconds,
                "worker_label": output.worker_label,
                "error": output.error,
            }
            for output in manifest.slots
        ],
        "blind_state": (
            None
            if manifest.blind_state is None
            else {
                "enabled": manifest.blind_state.enabled,
                "display_order": list(manifest.blind_state.display_order),
                "anonymous_labels": list(manifest.blind_state.anonymous_labels),
                "winner_anonymous_label": manifest.blind_state.winner_anonymous_label,
                "winner_slot_index": manifest.blind_state.winner_slot_index,
                "tie": manifest.blind_state.tie,
                "revealed": manifest.blind_state.revealed,
            }
        ),
        "benchmark": (
            None
            if manifest.benchmark is None
            else {
                "suite_name": manifest.benchmark.suite_name,
                "rows": [
                    {
                        "prompt_id": row.prompt_id,
                        "prompt": row.prompt,
                        "slot_label": row.slot_label,
                        "clip_text_score": row.clip_text_score,
                        "clip_style_score": row.clip_style_score,
                        "image_relpath": row.image_relpath,
                    }
                    for row in manifest.benchmark.rows
                ],
                "slot_summaries": [
                    {
                        "slot_label": summary.slot_label,
                        "mean_clip_text": summary.mean_clip_text,
                        "std_clip_text": summary.std_clip_text,
                        "sample_count": summary.sample_count,
                        "mean_clip_style": summary.mean_clip_style,
                        "std_clip_style": summary.std_clip_style,
                    }
                    for summary in manifest.benchmark.slot_summaries
                ],
                "table_csv_relpath": manifest.benchmark.table_csv_relpath,
                "table_json_relpath": manifest.benchmark.table_json_relpath,
            }
        ),
        "notes": manifest.notes,
    }
    return data


def _require_mapping(raw: object, path: str) -> Mapping[str, object]:
    if not isinstance(raw, Mapping) or not all(isinstance(k, str) for k in raw):
        raise RunPersistenceError(f"{path}: expected a JSON object")
    return cast(Mapping[str, object], raw)


def _require_str(mapping: Mapping[str, object], key: str, path: str) -> str:
    val = mapping.get(key)
    if not isinstance(val, str) or not val.strip():
        raise RunPersistenceError(f"{path}.{key}: must be a non-empty string")
    return val.strip()


def _opt_str(mapping: Mapping[str, object], key: str, path: str) -> str | None:
    val = mapping.get(key)
    if val is None:
        return None
    if not isinstance(val, str):
        raise RunPersistenceError(f"{path}.{key}: must be a string or null")
    return val


def _opt_text(mapping: Mapping[str, object], key: str, path: str, default: str = "") -> str:
    val = mapping.get(key)
    if val is None:
        return default
    if not isinstance(val, str):
        raise RunPersistenceError(f"{path}.{key}: must be a string")
    return val


def _require_int(mapping: Mapping[str, object], key: str, path: str) -> int:
    val = mapping.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        raise RunPersistenceError(f"{path}.{key}: must be an integer")
    return val


def _opt_int(mapping: Mapping[str, object], key: str, path: str, default: int) -> int:
    val = mapping.get(key)
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, int):
        raise RunPersistenceError(f"{path}.{key}: must be an integer")
    return val


def _require_float(mapping: Mapping[str, object], key: str, path: str) -> float:
    val = mapping.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise RunPersistenceError(f"{path}.{key}: must be a number")
    return float(val)


def _opt_float(mapping: Mapping[str, object], key: str, path: str) -> float | None:
    val = mapping.get(key)
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise RunPersistenceError(f"{path}.{key}: must be a number or null")
    return float(val)


def _opt_bool(mapping: Mapping[str, object], key: str, path: str, default: bool = False) -> bool:
    val = mapping.get(key)
    if val is None:
        return default
    if not isinstance(val, bool):
        raise RunPersistenceError(f"{path}.{key}: must be a boolean")
    return val


def _parse_parameters(raw: object) -> RunParameters:
    mapping = _require_mapping(raw, "parameters")
    raw_extra = mapping.get("extra", {})
    extra_pairs: list[tuple[str, str]] = []
    if raw_extra is not None:
        extra_map = _require_mapping(raw_extra, "parameters.extra")
        for key, value in extra_map.items():
            if not isinstance(value, str):
                raise RunPersistenceError(f"parameters.extra.{key}: must be a string")
            extra_pairs.append((key, value))

    guidance_raw = _opt_float(mapping, "guidance_scale", "parameters")
    return RunParameters(
        prompt=_opt_text(mapping, "prompt", "parameters", ""),
        negative_prompt=_opt_text(mapping, "negative_prompt", "parameters", ""),
        seed=_opt_int(mapping, "seed", "parameters", 42),
        steps=_opt_int(mapping, "steps", "parameters", 25),
        guidance_scale=7.5 if guidance_raw is None else guidance_raw,
        resolution=_opt_int(mapping, "resolution", "parameters", 1024),
        capture_strip=_opt_bool(mapping, "capture_strip", "parameters", False),
        apply_trigger_words=_opt_bool(mapping, "apply_trigger_words", "parameters", True),
        execution_mode=_opt_text(mapping, "execution_mode", "parameters", "local"),
        extra=tuple(extra_pairs),
    )


def _parse_slot_output(raw: object, index: int) -> RunSlotOutput:
    prefix = f"slots[{index}]"
    mapping = _require_mapping(raw, prefix)
    slot_map = _require_mapping(mapping.get("slot"), f"{prefix}.slot")
    adapters_raw = slot_map.get("adapters", [])
    if not isinstance(adapters_raw, list):
        raise RunPersistenceError(f"{prefix}.slot.adapters: expected a list")
    adapters: list[RunAdapterRef] = []
    for a_idx, item in enumerate(adapters_raw):
        a_path = f"{prefix}.slot.adapters[{a_idx}]"
        a_map = _require_mapping(item, a_path)
        adapters.append(
            RunAdapterRef(
                adapter_id=_require_str(a_map, "adapter_id", a_path),
                strength=_require_float(a_map, "strength", a_path),
            )
        )

    slot_cfg = RunSlotConfig(
        slot_index=_require_int(slot_map, "slot_index", f"{prefix}.slot"),
        label=_require_str(slot_map, "label", f"{prefix}.slot"),
        base_model_id=_opt_str(slot_map, "base_model_id", f"{prefix}.slot"),
        adapters=tuple(adapters),
        scratch_checkpoint_id=_opt_str(slot_map, "scratch_checkpoint_id", f"{prefix}.slot"),
        apply_trigger_words=_opt_bool(
            slot_map,
            "apply_trigger_words",
            f"{prefix}.slot",
            True,
        ),
    )

    image_relpath = validate_relpath(
        _require_str(mapping, "image_relpath", prefix),
        field_name=f"{prefix}.image_relpath",
    )
    strip_raw = _opt_str(mapping, "strip_relpath", prefix)
    strip_relpath = (
        None
        if strip_raw is None
        else validate_relpath(strip_raw, field_name=f"{prefix}.strip_relpath")
    )

    return RunSlotOutput(
        slot=slot_cfg,
        image_relpath=image_relpath,
        strip_relpath=strip_relpath,
        elapsed_seconds=_opt_float(mapping, "elapsed_seconds", prefix),
        worker_label=_opt_str(mapping, "worker_label", prefix),
        error=_opt_str(mapping, "error", prefix),
    )


def _parse_blind_state(raw: object) -> RunBlindState | None:
    if raw is None:
        return None
    mapping = _require_mapping(raw, "blind_state")
    raw_order = mapping.get("display_order", [])
    if not isinstance(raw_order, list) or not all(
        isinstance(i, int) and not isinstance(i, bool) for i in raw_order
    ):
        raise RunPersistenceError("blind_state.display_order: expected a list of integers")
    raw_labels = mapping.get("anonymous_labels", [])
    if not isinstance(raw_labels, list) or not all(isinstance(s, str) for s in raw_labels):
        raise RunPersistenceError("blind_state.anonymous_labels: expected a list of strings")

    winner_idx_raw = mapping.get("winner_slot_index")
    winner_slot_index: int | None
    if winner_idx_raw is None:
        winner_slot_index = None
    elif isinstance(winner_idx_raw, bool) or not isinstance(winner_idx_raw, int):
        raise RunPersistenceError("blind_state.winner_slot_index: must be an integer or null")
    else:
        winner_slot_index = winner_idx_raw

    return RunBlindState(
        enabled=_opt_bool(mapping, "enabled", "blind_state", False),
        display_order=tuple(raw_order),
        anonymous_labels=tuple(raw_labels),
        winner_anonymous_label=_opt_str(mapping, "winner_anonymous_label", "blind_state"),
        winner_slot_index=winner_slot_index,
        tie=_opt_bool(mapping, "tie", "blind_state", False),
        revealed=_opt_bool(mapping, "revealed", "blind_state", False),
    )


def _parse_benchmark(raw: object) -> RunBenchmarkSummary | None:
    if raw is None:
        return None
    mapping = _require_mapping(raw, "benchmark")
    suite_name = _require_str(mapping, "suite_name", "benchmark")

    rows_raw = mapping.get("rows", [])
    if not isinstance(rows_raw, list):
        raise RunPersistenceError("benchmark.rows: expected a list")
    rows: list[RunBenchmarkRow] = []
    for idx, item in enumerate(rows_raw):
        r_path = f"benchmark.rows[{idx}]"
        r_map = _require_mapping(item, r_path)
        img_raw = _opt_str(r_map, "image_relpath", r_path)
        img_rel = (
            None if img_raw is None else validate_relpath(img_raw, field_name=f"{r_path}.image")
        )
        rows.append(
            RunBenchmarkRow(
                prompt_id=_require_str(r_map, "prompt_id", r_path),
                prompt=_require_str(r_map, "prompt", r_path),
                slot_label=_require_str(r_map, "slot_label", r_path),
                clip_text_score=_require_float(r_map, "clip_text_score", r_path),
                clip_style_score=_opt_float(r_map, "clip_style_score", r_path),
                image_relpath=img_rel,
            )
        )

    summaries_raw = mapping.get("slot_summaries", [])
    if not isinstance(summaries_raw, list):
        raise RunPersistenceError("benchmark.slot_summaries: expected a list")
    summaries: list[RunBenchmarkSlotSummary] = []
    for idx, item in enumerate(summaries_raw):
        s_path = f"benchmark.slot_summaries[{idx}]"
        s_map = _require_mapping(item, s_path)
        summaries.append(
            RunBenchmarkSlotSummary(
                slot_label=_require_str(s_map, "slot_label", s_path),
                mean_clip_text=_require_float(s_map, "mean_clip_text", s_path),
                std_clip_text=_require_float(s_map, "std_clip_text", s_path),
                sample_count=_require_int(s_map, "sample_count", s_path),
                mean_clip_style=_opt_float(s_map, "mean_clip_style", s_path),
                std_clip_style=_opt_float(s_map, "std_clip_style", s_path),
            )
        )

    csv_raw = _opt_str(mapping, "table_csv_relpath", "benchmark")
    json_raw = _opt_str(mapping, "table_json_relpath", "benchmark")
    return RunBenchmarkSummary(
        suite_name=suite_name,
        rows=tuple(rows),
        slot_summaries=tuple(summaries),
        table_csv_relpath=(
            None
            if csv_raw is None
            else validate_relpath(csv_raw, field_name="benchmark.table_csv_relpath")
        ),
        table_json_relpath=(
            None
            if json_raw is None
            else validate_relpath(json_raw, field_name="benchmark.table_json_relpath")
        ),
    )


def parse_manifest(data: object, *, source: str | None = None) -> RunManifest:
    """Parse and validate raw JSON data into an immutable RunManifest."""
    try:
        root = _require_mapping(data, "$")
        schema_version = _opt_int(root, "schema_version", "$", 1)
        if schema_version != 1:
            raise RunPersistenceError(
                f"schema_version: unsupported Run manifest version {schema_version}"
            )
        run_id = validate_run_id(_require_str(root, "run_id", "$"))
        kind_raw = _require_str(root, "kind", "$")
        if kind_raw not in _VALID_RUN_KINDS:
            allowed = ", ".join(sorted(_VALID_RUN_KINDS))
            raise RunPersistenceError(
                f"kind: unsupported Run kind '{kind_raw}'; expected one of: {allowed}"
            )
        kind = cast(RunKind, kind_raw)
        title = _require_str(root, "title", "$")
        created_at = _require_str(root, "created_at", "$")
        _parse_iso_timestamp(created_at)

        parameters = _parse_parameters(root.get("parameters"))

        slots_raw = root.get("slots", [])
        if not isinstance(slots_raw, list):
            raise RunPersistenceError("slots: expected a list")
        slots = tuple(_parse_slot_output(item, idx) for idx, item in enumerate(slots_raw))

        blind_state = _parse_blind_state(root.get("blind_state"))
        benchmark = _parse_benchmark(root.get("benchmark"))
        notes = _opt_text(root, "notes", "$", "")

        return RunManifest(
            schema_version=schema_version,
            run_id=run_id,
            kind=kind,
            title=title,
            created_at=created_at,
            parameters=parameters,
            slots=slots,
            blind_state=blind_state,
            benchmark=benchmark,
            notes=notes,
        )
    except RunPersistenceError as exc:
        if source:
            raise RunPersistenceError(f"Invalid Run manifest ({source}): {exc}") from exc
        raise


def _parse_iso_timestamp(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise RunPersistenceError(
            f"created_at: invalid ISO-8601 timestamp '{value}'"
        ) from exc
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def benchmark_rows_to_csv(rows: Sequence[RunBenchmarkRow]) -> str:
    """Render Benchmark score rows to RFC 4180 CSV text."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(_CSV_COLUMNS), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                "prompt_id": row.prompt_id,
                "prompt": row.prompt,
                "slot_label": row.slot_label,
                "clip_text_score": f"{row.clip_text_score:.6f}",
                "clip_style_score": (
                    "" if row.clip_style_score is None else f"{row.clip_style_score:.6f}"
                ),
                "image_relpath": "" if row.image_relpath is None else row.image_relpath,
            }
        )
    return buf.getvalue()


def parse_benchmark_csv(csv_text: str) -> tuple[RunBenchmarkRow, ...]:
    """Parse a persisted Benchmark CSV table back into immutable RunBenchmarkRow records."""
    reader = csv.DictReader(io.StringIO(csv_text))
    if reader.fieldnames is None:
        raise RunPersistenceError("Benchmark CSV is empty or missing header row")
    missing = [col for col in _CSV_COLUMNS if col not in reader.fieldnames]
    if missing:
        raise RunPersistenceError(
            f"Benchmark CSV missing required column(s): {', '.join(missing)}"
        )

    rows: list[RunBenchmarkRow] = []
    for idx, raw_row in enumerate(reader):
        try:
            clip_text = float(raw_row["clip_text_score"])
            raw_style = (raw_row["clip_style_score"] or "").strip()
            clip_style = float(raw_style) if raw_style else None
        except (TypeError, ValueError) as exc:
            raise RunPersistenceError(f"Benchmark CSV row {idx + 1}: invalid score value") from exc

        raw_img = (raw_row["image_relpath"] or "").strip()
        image_relpath = (
            validate_relpath(raw_img, field_name=f"csv.row[{idx}].image_relpath")
            if raw_img
            else None
        )
        rows.append(
            RunBenchmarkRow(
                prompt_id=(raw_row["prompt_id"] or "").strip(),
                prompt=(raw_row["prompt"] or "").strip(),
                slot_label=(raw_row["slot_label"] or "").strip(),
                clip_text_score=clip_text,
                clip_style_score=clip_style,
                image_relpath=image_relpath,
            )
        )
    return tuple(rows)


def sort_runs_newest_first(runs: Sequence[RunRecord]) -> tuple[RunRecord, ...]:
    """Return RunRecords ordered newest-first by ISO-8601 created_at, then run_id."""

    def _sort_key(record: RunRecord) -> tuple[datetime, str, str]:
        ts = _parse_iso_timestamp(record.manifest.created_at)
        return (ts, record.manifest.run_id, record.origin)

    return tuple(sorted(runs, key=_sort_key, reverse=True))


def filter_runs(
    runs: Sequence[RunRecord],
    *,
    origin: Literal["all", "local", "showcase"] | RunOrigin = "all",
    kind: Literal["all", "comparison", "benchmark", "ddpm"] | RunKind = "all",
    query: str = "",
) -> tuple[RunRecord, ...]:
    """Filter Runs by origin, kind, and case-insensitive substring query over title/prompt/id."""
    needle = query.strip().lower()
    matched: list[RunRecord] = []
    for record in runs:
        if origin != "all" and record.origin != origin:
            continue
        if kind != "all" and record.manifest.kind != kind:
            continue
        if needle:
            haystack = " ".join(
                (
                    record.manifest.run_id,
                    record.manifest.title,
                    record.manifest.parameters.prompt,
                    record.manifest.notes,
                    *(slot.slot.label for slot in record.manifest.slots),
                )
            ).lower()
            if needle not in haystack:
                continue
        matched.append(record)
    return tuple(matched)
