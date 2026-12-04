"""Dataset specifications and loaders for Stage 2 SDXL Style Adapter training.

Supports:
- Captioned Hugging Face datasets (Pokémon, optional Anime stretch goal)
- Prepared Riot Data Dragon League of Legends splash-art folders (`lol_ddragon`)
- Generic local image folders with a diffusers-compatible `metadata.jsonl` manifest
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image

from daedalus.lora.ddragon import parse_metadata_jsonl
from daedalus.lora.errors import LoraPipelineError, MissingGpuDependenciesError
from daedalus.registry.records import LoraConfig, LoraDatasetKind

DatasetPreset = Literal["pokemon", "lol_ddragon", "anime", "huggingface", "local_folder"]


@dataclass(frozen=True)
class LoraDatasetSpec:
    """Resolved dataset specification derived from a validated LoraConfig."""

    preset: DatasetPreset
    dataset_kind: LoraDatasetKind
    source: str
    trigger_word: str
    split: str = "train"
    image_column: str = "image"
    caption_column: str = "text"


@dataclass(frozen=True)
class TrainingSampleRef:
    """Immutable reference to one local image and its trigger-enriched training caption."""

    image_path: Path
    caption: str


def apply_trigger_word(caption: str, trigger_word: str) -> str:
    """Ensure a training caption includes the Style Adapter trigger word cleanly."""
    clean_caption = caption.strip()
    clean_trigger = trigger_word.strip()
    if not clean_trigger:
        return clean_caption
    if not clean_caption:
        return clean_trigger
    if clean_trigger.lower() in clean_caption.lower():
        return clean_caption
    return f"{clean_trigger}, {clean_caption}"


def resolve_dataset_spec(config: LoraConfig) -> LoraDatasetSpec:
    """Map a validated LoraConfig onto a concrete dataset preset and column schema."""
    if config.dataset_kind == "lol_ddragon":
        return LoraDatasetSpec(
            preset="lol_ddragon",
            dataset_kind=config.dataset_kind,
            source=config.dataset_source,
            trigger_word=config.trigger_word,
        )

    if config.dataset_kind == "local_folder":
        return LoraDatasetSpec(
            preset="local_folder",
            dataset_kind=config.dataset_kind,
            source=config.dataset_source,
            trigger_word=config.trigger_word,
        )

    source_lower = config.dataset_source.lower()
    adapter_lower = config.adapter_id.lower()
    if "pokemon" in source_lower or "pokemon" in adapter_lower:
        preset: DatasetPreset = "pokemon"
    elif (
        "anime" in source_lower
        or "anime" in adapter_lower
        or "naruto" in source_lower
        or "danbooru" in source_lower
    ):
        preset = "anime"
    else:
        preset = "huggingface"

    return LoraDatasetSpec(
        preset=preset,
        dataset_kind=config.dataset_kind,
        source=config.dataset_source,
        trigger_word=config.trigger_word,
        split="train",
        image_column="image",
        caption_column="text",
    )


def inspect_local_dataset_dir(
    dataset_dir: Path | str,
    *,
    trigger_word: str,
) -> tuple[TrainingSampleRef, ...]:
    """Validate a local folder + `metadata.jsonl` manifest and return image/caption refs."""
    root = Path(dataset_dir)
    if not root.is_dir():
        raise LoraPipelineError(f"Dataset directory does not exist: {root}")

    manifest_path = root / "metadata.jsonl"
    if not manifest_path.is_file():
        raise LoraPipelineError(
            f"Missing diffusers caption manifest '{manifest_path}'. "
            "Run `daedalus lora prepare-lol` or provide a valid metadata.jsonl file."
        )

    entries = parse_metadata_jsonl(
        manifest_path.read_text(encoding="utf-8"),
        source=str(manifest_path),
    )
    if not entries:
        raise LoraPipelineError(f"Caption manifest '{manifest_path}' contains zero entries")

    refs: list[TrainingSampleRef] = []
    for entry in entries:
        image_path = root / entry.file_name
        if not image_path.is_file():
            raise LoraPipelineError(
                f"Caption manifest '{manifest_path}' references missing image '{entry.file_name}'"
            )
        refs.append(
            TrainingSampleRef(
                image_path=image_path,
                caption=apply_trigger_word(entry.text, trigger_word),
            )
        )
    return tuple(refs)


def iter_training_samples(config: LoraConfig) -> Iterator[tuple[Image.Image, str]]:
    """Yield `(RGB PIL Image, caption)` pairs for local or Hugging Face LoRA datasets."""
    spec = resolve_dataset_spec(config)
    if spec.dataset_kind in ("lol_ddragon", "local_folder"):
        refs = inspect_local_dataset_dir(spec.source, trigger_word=spec.trigger_word)
        for ref in refs:
            with Image.open(ref.image_path) as img:
                yield img.convert("RGB"), ref.caption
        return

    try:
        datasets_mod = importlib.import_module("datasets")
    except ImportError as exc:
        raise MissingGpuDependenciesError(
            ("datasets",),
            action=f"load Hugging Face dataset '{spec.source}'",
        ) from exc

    hf_dataset = datasets_mod.load_dataset(spec.source, split=spec.split)
    for row in hf_dataset:
        raw_image = row.get(spec.image_column)
        raw_caption = row.get(spec.caption_column) or row.get("caption") or ""
        if not isinstance(raw_image, Image.Image):
            raise LoraPipelineError(
                f"Dataset '{spec.source}' column '{spec.image_column}' did not yield a PIL Image"
            )
        caption = apply_trigger_word(str(raw_caption), spec.trigger_word)
        yield raw_image.convert("RGB"), caption
