"""Scratch Checkpoint serialization, boundary validation, and local/HF resolution."""

from __future__ import annotations

import importlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import torch

from daedalus.ddpm.records import DdpmError, DiscoveredCheckpoint, ScratchCheckpointMeta
from daedalus.ddpm.unet import DdpmUNet
from daedalus.registry import ChannelCount, NoiseScheduleKind, Registry, ScratchCheckpoint

_VALID_SCHEDULES: frozenset[str] = frozenset({"linear", "cosine"})


def checkpoint_filename(epoch: int) -> str:
    """Return canonical milestone filename for a Scratch Checkpoint epoch."""
    if epoch < 0:
        raise DdpmError(f"epoch must be >= 0, got {epoch}")
    return f"epoch_{epoch:03d}.pt"


def _parse_checkpoint_meta(raw: object, *, source: str) -> ScratchCheckpointMeta:
    if not isinstance(raw, Mapping):
        raise DdpmError(f"Invalid Scratch Checkpoint ({source}): missing metadata dictionary")

    def _int_field(key: str) -> int:
        val = raw.get(key)
        if isinstance(val, bool) or not isinstance(val, int):
            raise DdpmError(f"Invalid Scratch Checkpoint ({source}): '{key}' must be an integer")
        return val

    in_channels_raw = _int_field("in_channels")
    if in_channels_raw not in (1, 3):
        raise DdpmError(
            f"Invalid Scratch Checkpoint ({source}): "
            f"in_channels must be 1 or 3, got {in_channels_raw}"
        )
    image_size = _int_field("image_size")
    base_channels = _int_field("base_channels")
    timesteps = _int_field("timesteps")
    epoch = _int_field("epoch")
    if image_size < 8 or base_channels < 4 or timesteps < 2 or epoch < 0:
        raise DdpmError(f"Invalid Scratch Checkpoint ({source}): out-of-range architecture fields")

    schedule_raw = raw.get("noise_schedule")
    if not isinstance(schedule_raw, str) or schedule_raw not in _VALID_SCHEDULES:
        raise DdpmError(
            f"Invalid Scratch Checkpoint ({source}): unsupported noise_schedule '{schedule_raw}'"
        )

    dataset_raw = raw.get("dataset")
    if not isinstance(dataset_raw, str) or not dataset_raw.strip():
        raise DdpmError(
            f"Invalid Scratch Checkpoint ({source}): 'dataset' must be a non-empty string"
        )

    loss_raw = raw.get("loss")
    loss_val: float | None = None
    if loss_raw is not None:
        if isinstance(loss_raw, bool) or not isinstance(loss_raw, (int, float)):
            raise DdpmError(f"Invalid Scratch Checkpoint ({source}): 'loss' must be numeric")
        loss_val = float(loss_raw)

    name_raw = raw.get("name", "")
    name = name_raw if isinstance(name_raw, str) else ""
    schema_raw = raw.get("schema_version", 1)
    schema_version = (
        schema_raw
        if isinstance(schema_raw, int) and not isinstance(schema_raw, bool)
        else 1
    )

    return ScratchCheckpointMeta(
        in_channels=cast(ChannelCount, in_channels_raw),
        image_size=image_size,
        base_channels=base_channels,
        noise_schedule=cast(NoiseScheduleKind, schedule_raw),
        timesteps=timesteps,
        epoch=epoch,
        dataset=dataset_raw.strip(),
        loss=loss_val,
        name=name.strip(),
        schema_version=schema_version,
    )


def save_scratch_checkpoint(
    path: Path | str,
    model: DdpmUNet,
    meta: ScratchCheckpointMeta,
) -> Path:
    """Atomically save a Scratch Checkpoint containing immutable metadata and U-Net weights."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": meta.schema_version,
        "metadata": asdict(meta),
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(target)
    return target


def _load_raw_payload(path: Path, *, device: str | torch.device) -> Mapping[str, Any]:
    if not path.is_file():
        raise DdpmError(f"Scratch Checkpoint not found: {path}")
    try:
        raw = torch.load(path, map_location=device, weights_only=True)
    except Exception as exc:
        raise DdpmError(f"Cannot load Scratch Checkpoint '{path}': {exc}") from exc
    if not isinstance(raw, Mapping):
        raise DdpmError(f"Invalid Scratch Checkpoint ({path}): expected serialized mapping")
    return cast(Mapping[str, Any], raw)


def inspect_scratch_checkpoint(path: Path | str) -> ScratchCheckpointMeta:
    """Read and validate Scratch Checkpoint metadata from disk without keeping weights."""
    target = Path(path)
    raw = _load_raw_payload(target, device="cpu")
    return _parse_checkpoint_meta(raw.get("metadata"), source=str(target))


def load_scratch_checkpoint(
    path: Path | str,
    *,
    device: str | torch.device = "cpu",
) -> tuple[DdpmUNet, ScratchCheckpointMeta]:
    """Load a Scratch Checkpoint from disk into an eval-mode DdpmUNet + immutable metadata."""
    target = Path(path)
    raw = _load_raw_payload(target, device=device)
    meta = _parse_checkpoint_meta(raw.get("metadata"), source=str(target))
    state_dict = raw.get("model_state_dict")
    if not isinstance(state_dict, Mapping):
        raise DdpmError(f"Invalid Scratch Checkpoint ({target}): missing model_state_dict")

    model = DdpmUNet(in_channels=meta.in_channels, base_channels=meta.base_channels)
    try:
        model.load_state_dict(cast(Mapping[str, Any], state_dict))
    except Exception as exc:
        raise DdpmError(f"Incompatible weights in Scratch Checkpoint '{target}': {exc}") from exc
    model.to(device)
    model.eval()
    return model, meta


def format_dataset_label(dataset: str) -> str:
    """Format canonical dataset keys cleanly for display titles and UI cards."""
    mapping = {
        "fashion_mnist": "Fashion-MNIST",
        "pixel_sprites": "Pixel Sprites",
    }
    return mapping.get(dataset, dataset.replace("_", " ").title())


def _slugify_id(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", text.strip().lower()).strip("-")
    return cleaned or "scratch-checkpoint"


def _resolve_local_location(location: str, base_dir: Path | None) -> Path:
    candidate = Path(location)
    if candidate.is_absolute():
        return candidate
    if candidate.is_file():
        return candidate.resolve()
    if base_dir is not None:
        anchored = base_dir / candidate
        if anchored.is_file():
            return anchored.resolve()
    return candidate.resolve()


def discover_checkpoints(
    registry: Registry,
    *,
    checkpoints_dirs: Sequence[Path | str] = (),
    base_dir: Path | str | None = None,
) -> tuple[DiscoveredCheckpoint, ...]:
    """Merge Registry Scratch Checkpoints with any valid .pt checkpoints found on local disk."""
    anchor = Path(base_dir).resolve() if base_dir is not None else None
    discovered: list[DiscoveredCheckpoint] = []
    seen_ids: set[str] = set()
    seen_paths: set[Path] = set()

    # 1. Registry entries (preserve order; enrich with on-disk metadata when locally present)
    for sc in registry.scratch_checkpoints:
        resolved: Path | None = None
        available = False
        base_channels = 64
        loss: float | None = None
        epoch = sc.epoch
        dataset = sc.dataset
        in_channels = sc.in_channels
        image_size = sc.image_size
        noise_schedule = sc.noise_schedule
        timesteps = sc.timesteps

        candidate: Path | None = None
        if sc.source.kind == "local":
            candidate = _resolve_local_location(sc.source.location, anchor)
        elif sc.source.kind == "huggingface" and sc.source.weight_name:
            # Reuse matching local checkpoints/<weight_name> when present so there are no duplicates
            search_roots: list[Path] = [Path(d) for d in checkpoints_dirs]
            if anchor is not None:
                search_roots.append(anchor / "checkpoints")
            search_roots.append(Path("checkpoints"))
            for root in search_roots:
                maybe = root / sc.source.weight_name
                if maybe.is_file():
                    candidate = maybe.resolve()
                    break

        if candidate is not None and candidate.is_file():
            try:
                meta = inspect_scratch_checkpoint(candidate)
            except DdpmError:
                available = False
            else:
                resolved = candidate.resolve()
                available = True
                base_channels = meta.base_channels
                loss = meta.loss
                epoch = meta.epoch
                dataset = meta.dataset
                in_channels = meta.in_channels
                image_size = meta.image_size
                noise_schedule = meta.noise_schedule
                timesteps = meta.timesteps
                seen_paths.add(resolved)

        seen_ids.add(sc.id)
        discovered.append(
            DiscoveredCheckpoint(
                id=sc.id,
                name=sc.name,
                dataset=dataset,
                epoch=epoch,
                in_channels=in_channels,
                image_size=image_size,
                base_channels=base_channels,
                noise_schedule=noise_schedule,
                timesteps=timesteps,
                source_kind=sc.source.kind,
                source_location=(
                    f"{sc.source.location}/{sc.source.weight_name}"
                    if sc.source.kind == "huggingface" and sc.source.weight_name
                    else sc.source.location
                ),
                resolved_path=resolved,
                available=available,
                remote_available=sc.source.kind == "huggingface",
                loss=loss,
                description=sc.description,
            )
        )

    # 2. Local directory discovery for *.pt Scratch Checkpoints
    extra_entries: list[DiscoveredCheckpoint] = []
    for raw_dir in checkpoints_dirs:
        root = Path(raw_dir)
        if not root.is_dir():
            continue
        for pt_file in sorted(root.rglob("*.pt")):
            resolved_pt = pt_file.resolve()
            if resolved_pt in seen_paths:
                continue
            try:
                meta = inspect_scratch_checkpoint(resolved_pt)
            except DdpmError:
                continue

            seen_paths.add(resolved_pt)
            parent_tag = resolved_pt.parent.name
            base_id = _slugify_id(f"{parent_tag}-{resolved_pt.stem}")
            ckpt_id = base_id
            suffix = 2
            while ckpt_id in seen_ids:
                ckpt_id = f"{base_id}-{suffix}"
                suffix += 1
            seen_ids.add(ckpt_id)

            dataset_label = format_dataset_label(meta.dataset)
            display_name = (
                meta.name
                if meta.name
                else f"{dataset_label} {meta.noise_schedule.title()} (Epoch {meta.epoch})"
            )
            extra_entries.append(
                DiscoveredCheckpoint(
                    id=ckpt_id,
                    name=display_name,
                    dataset=meta.dataset,
                    epoch=meta.epoch,
                    in_channels=meta.in_channels,
                    image_size=meta.image_size,
                    base_channels=meta.base_channels,
                    noise_schedule=meta.noise_schedule,
                    timesteps=meta.timesteps,
                    source_kind="discovered",
                    source_location=str(resolved_pt),
                    resolved_path=resolved_pt,
                    available=True,
                    loss=meta.loss,
                    description=(
                        f"Discovered {meta.in_channels}x{meta.image_size}x{meta.image_size} "
                        f"Scratch Checkpoint (base_ch={meta.base_channels}"
                        + (f", loss={meta.loss:.4f})." if meta.loss is not None else ").")
                    ),
                )
            )

    extra_entries.sort(key=lambda c: (c.dataset, c.epoch, c.id))
    # Present ready-to-sample checkpoints first while preserving all registered entries
    available_first = [c for c in discovered if c.available] + extra_entries
    unavailable = [c for c in discovered if not c.available]
    return tuple(available_first + unavailable)


def resolve_checkpoint_base_dir(registry_path: Path | str) -> Path:
    """Resolve the project root directory used for relative Scratch Checkpoint paths."""
    parent = Path(registry_path).resolve().parent
    if parent.name == "configs" and parent.parent.is_dir():
        return parent.parent
    return parent


def resolve_worker_checkpoint_path(
    entry: ScratchCheckpoint,
    *,
    base_dir: Path | None = None,
) -> Path:
    """Resolve a registered ScratchCheckpoint to a readable `.pt` path on the Worker host."""
    src = entry.source
    if src.kind in {"local", "gdrive"}:
        candidate = Path(src.location)
        if candidate.is_file():
            return candidate.resolve()
        if not candidate.is_absolute() and base_dir is not None:
            anchored = base_dir / candidate
            if anchored.is_file():
                return anchored.resolve()
        raise DdpmError(
            f"Scratch Checkpoint '{entry.id}' not found on Worker disk at '{src.location}'."
        )

    if src.kind == "huggingface":
        if not src.weight_name:
            raise DdpmError(
                f"Hugging Face Scratch Checkpoint '{entry.id}' is missing required 'weight_name'."
            )
        # Prefer local cached copy under checkpoints/<weight_name> if present on host
        if base_dir is not None:
            local_match = base_dir / "checkpoints" / src.weight_name
            if local_match.is_file():
                return local_match.resolve()
        try:
            hf_hub = importlib.import_module("huggingface_hub")
        except ImportError as exc:
            raise DdpmError(
                f"Cannot download Hugging Face Scratch Checkpoint '{entry.id}': "
                "install 'huggingface_hub' (included in `pip install -e '.[gpu]'`)."
            ) from exc
        try:
            downloaded = hf_hub.hf_hub_download(
                repo_id=src.location,
                filename=src.weight_name,
                revision=src.revision,
                subfolder=src.subfolder,
            )
        except Exception as exc:
            raise DdpmError(
                f"Failed to download Scratch Checkpoint '{entry.id}' "
                f"from Hugging Face '{src.location}/{src.weight_name}': {exc}"
            ) from exc
        return Path(downloaded).resolve()

    raise DdpmError(f"Unsupported Scratch Checkpoint source kind '{src.kind}'.")
