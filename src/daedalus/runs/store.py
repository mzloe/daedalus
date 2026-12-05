"""Thin filesystem persistence adapter for saving, loading, and listing Runs."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from PIL import Image

from daedalus.runs.codec import (
    benchmark_rows_to_csv,
    generate_run_id,
    manifest_to_dict,
    parse_manifest,
    sort_runs_newest_first,
    validate_relpath,
    validate_run_id,
)
from daedalus.runs.records import (
    RunBlindState,
    RunKind,
    RunManifest,
    RunOrigin,
    RunPersistenceError,
    RunRecord,
)

MANIFEST_FILENAME = "manifest.json"
DEFAULT_BENCHMARK_CSV_RELPATH = "benchmark/scores.csv"
DEFAULT_BENCHMARK_JSON_RELPATH = "benchmark/scores.json"


def allocate_unique_run_id(
    runs_dir: Path | str,
    kind: RunKind,
    *,
    created_at: datetime | None = None,
    slug: str | None = None,
) -> str:
    """Allocate a filesystem-unique Run ID under `runs_dir`, suffixing on same-second collisions."""
    base_dir = Path(runs_dir)
    base_id = generate_run_id(kind, created_at=created_at, slug=slug)
    if not (base_dir / base_id).exists():
        return base_id
    for suffix in range(2, 1000):
        candidate = f"{base_id}-{suffix}"
        if not (base_dir / candidate).exists():
            return candidate
    raise RunPersistenceError(f"Could not allocate a unique {kind} run_id in {base_dir}")


def resolve_run_asset(record: RunRecord, relpath: str) -> Path:
    """Resolve a relative asset path inside a Run directory, blocking path traversal."""
    safe_rel = validate_relpath(relpath, field_name="asset_relpath")
    root_resolved = record.root_dir.resolve()
    target = (root_resolved / safe_rel).resolve()
    try:
        target.relative_to(root_resolved)
    except ValueError as exc:
        raise RunPersistenceError(
            f"Asset path '{relpath}' escapes Run directory '{root_resolved}'"
        ) from exc
    return target


def _write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def save_run(
    manifest: RunManifest,
    *,
    runs_dir: Path | str,
    slot_images: Mapping[int, Image.Image] | None = None,
    slot_strips: Mapping[int, Image.Image] | None = None,
    origin: RunOrigin = "local",
) -> RunRecord:
    """Persist a Run manifest, PNG images, optional denoising strips, and Benchmark tables."""
    run_id = validate_run_id(manifest.run_id)
    base_dir = Path(runs_dir)
    run_dir = base_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Validate manifest structure and relpaths via round-trip check before writing assets.
    effective_manifest = manifest
    if manifest.benchmark is not None:
        csv_rel = manifest.benchmark.table_csv_relpath or DEFAULT_BENCHMARK_CSV_RELPATH
        json_rel = manifest.benchmark.table_json_relpath or DEFAULT_BENCHMARK_JSON_RELPATH
        validate_relpath(csv_rel, field_name="benchmark.table_csv_relpath")
        validate_relpath(json_rel, field_name="benchmark.table_json_relpath")
        effective_manifest = replace(
            manifest,
            benchmark=replace(
                manifest.benchmark,
                table_csv_relpath=csv_rel,
                table_json_relpath=json_rel,
            ),
        )

    # Validate all relpaths and schema fields at the boundary.
    effective_manifest = parse_manifest(manifest_to_dict(effective_manifest))
    record = RunRecord(manifest=effective_manifest, origin=origin, root_dir=run_dir)

    images_map = slot_images or {}
    strips_map = slot_strips or {}
    for slot_output in effective_manifest.slots:
        slot_idx = slot_output.slot.slot_index
        if slot_idx in images_map:
            img_path = resolve_run_asset(record, slot_output.image_relpath)
            img_path.parent.mkdir(parents=True, exist_ok=True)
            images_map[slot_idx].save(img_path, format="PNG")
        if slot_output.strip_relpath is not None and slot_idx in strips_map:
            strip_path = resolve_run_asset(record, slot_output.strip_relpath)
            strip_path.parent.mkdir(parents=True, exist_ok=True)
            strips_map[slot_idx].save(strip_path, format="PNG")

    if effective_manifest.benchmark is not None:
        bench = effective_manifest.benchmark
        if bench.table_csv_relpath is not None:
            csv_path = resolve_run_asset(record, bench.table_csv_relpath)
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            csv_path.write_text(benchmark_rows_to_csv(bench.rows), encoding="utf-8")
        if bench.table_json_relpath is not None:
            json_path = resolve_run_asset(record, bench.table_json_relpath)
            bench_payload = manifest_to_dict(effective_manifest)["benchmark"]
            _write_json_atomic(json_path, bench_payload)

    _write_json_atomic(run_dir / MANIFEST_FILENAME, manifest_to_dict(effective_manifest))
    return record


def load_run(run_dir: Path | str, *, origin: RunOrigin = "local") -> RunRecord:
    """Load and validate a persisted Run from its directory on disk."""
    root = Path(run_dir)
    manifest_path = root / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise RunPersistenceError(f"Run manifest not found: {manifest_path}")
    try:
        raw_text = manifest_path.read_text(encoding="utf-8")
        raw_data = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        raise RunPersistenceError(
            f"Cannot read Run manifest ({manifest_path}): {exc}"
        ) from exc

    manifest = parse_manifest(raw_data, source=str(manifest_path))
    return RunRecord(manifest=manifest, origin=origin, root_dir=root)


def load_run_image(record: RunRecord, relpath: str) -> Image.Image:
    """Load a persisted PNG image asset from a Run directory."""
    asset_path = resolve_run_asset(record, relpath)
    if not asset_path.is_file():
        raise RunPersistenceError(f"Run image asset not found: {asset_path}")
    with Image.open(asset_path) as img:
        return img.copy()


def update_run_blind_state(record: RunRecord, blind_state: RunBlindState) -> RunRecord:
    """Update Blind Mode state (e.g., winner pick / reveal) and re-persist manifest.json."""
    updated_manifest = replace(record.manifest, blind_state=blind_state)
    _write_json_atomic(record.root_dir / MANIFEST_FILENAME, manifest_to_dict(updated_manifest))
    return RunRecord(manifest=updated_manifest, origin=record.origin, root_dir=record.root_dir)


def _scan_runs_dir(
    directory: Path,
    *,
    origin: RunOrigin,
    skip_dirs: frozenset[Path],
) -> list[RunRecord]:
    if not directory.is_dir():
        return []
    found: list[RunRecord] = []
    for child in sorted(directory.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        if child.resolve() in skip_dirs:
            continue
        if not (child / MANIFEST_FILENAME).is_file():
            continue
        found.append(load_run(child, origin=origin))
    return found


def list_runs(
    *,
    runs_dir: Path | str,
    showcase_dir: Path | str | None = None,
) -> tuple[RunRecord, ...]:
    """List Runs across both local working and committed showcase directories, newest-first."""
    local_root = Path(runs_dir)
    skip_local: set[Path] = set()
    showcase_root: Path | None = None
    if showcase_dir is not None:
        showcase_root = Path(showcase_dir)
        skip_local.add(showcase_root.resolve())

    records: list[RunRecord] = []
    seen_roots: set[Path] = set()

    for rec in _scan_runs_dir(local_root, origin="local", skip_dirs=frozenset(skip_local)):
        resolved = rec.root_dir.resolve()
        if resolved not in seen_roots:
            seen_roots.add(resolved)
            records.append(rec)

    if showcase_root is not None:
        for rec in _scan_runs_dir(showcase_root, origin="showcase", skip_dirs=frozenset()):
            resolved = rec.root_dir.resolve()
            if resolved not in seen_roots:
                seen_roots.add(resolved)
                records.append(rec)

    return sort_runs_newest_first(records)
