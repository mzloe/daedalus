"""Riot Data Dragon League of Legends splash-art dataset builder and manifest writer.

Follows ADR-0001: pure JSON parsing, URL construction, caption formatting, and
JSONL manifest serialization are kept strictly separate from thin HTTP, disk,
and lazy VLM adapters.
"""

from __future__ import annotations

import importlib
import io
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import httpx
from PIL import Image, UnidentifiedImageError

from daedalus.lora.errors import (
    DataDragonParseError,
    LoraPipelineError,
    MissingGpuDependenciesError,
    SplashImageNotFoundError,
)

DEFAULT_DDRAGON_CDN = "https://ddragon.leagueoflegends.com/cdn"
DEFAULT_DDRAGON_VERSIONS_URL = "https://ddragon.leagueoflegends.com/api/versions.json"
DEFAULT_LOL_TRIGGER_WORD = "league champion splash art"

CaptionerKind = Literal["template", "vlm"]
ImageFetcher = Callable[[str], bytes]
SplashCaptioner = Callable[["SplashArtSpec", bytes], str]


@dataclass(frozen=True)
class SplashArtSpec:
    """Immutable metadata and splash-art location for one League of Legends champion skin."""

    champion_id: str
    champion_name: str
    title: str
    tags: tuple[str, ...]
    skin_num: int
    skin_name: str
    splash_url: str
    file_name: str


@dataclass(frozen=True)
class CaptionManifestEntry:
    """Single row of a diffusers-compatible `metadata.jsonl` caption manifest."""

    file_name: str
    text: str


@dataclass(frozen=True)
class PreparedDatasetSummary:
    """Summary of a completed Riot Data Dragon LoL splash-art dataset build."""

    output_dir: Path
    manifest_path: Path
    sample_count: int
    ddragon_version: str | None
    captioner: str
    image_files: tuple[str, ...]


def build_splash_url(
    champion_id: str,
    skin_num: int,
    *,
    cdn_base_url: str = DEFAULT_DDRAGON_CDN,
) -> str:
    """Construct the canonical Riot Data Dragon splash-art URL for a champion skin."""
    base = cdn_base_url.rstrip("/")
    return f"{base}/img/champion/splash/{champion_id}_{skin_num}.jpg"


def _require_non_empty_str(mapping: Mapping[str, object], key: str, context: str) -> str:
    val = mapping.get(key)
    if not isinstance(val, str) or not val.strip():
        raise DataDragonParseError(f"{context}.{key} must be a non-empty string")
    return val.strip()


def _parse_tags(raw_tags: object, context: str) -> tuple[str, ...]:
    if not isinstance(raw_tags, list):
        raise DataDragonParseError(f"{context}.tags must be a list of non-empty strings")
    parsed: list[str] = []
    for idx, item in enumerate(raw_tags):
        if not isinstance(item, str) or not item.strip():
            raise DataDragonParseError(f"{context}.tags[{idx}] must be a non-empty string")
        parsed.append(item.strip())
    return tuple(parsed)


def _parse_skins(
    raw_skins: object,
    champion_id: str,
    context: str,
    *,
    include_skins: bool,
) -> tuple[tuple[int, str], ...]:
    if raw_skins is None:
        return ((0, "default"),)
    if not isinstance(raw_skins, list) or not raw_skins:
        raise DataDragonParseError(f"{context}.skins must be a non-empty list of skin objects")

    skins: list[tuple[int, str]] = []
    seen_nums: set[int] = set()
    for idx, item in enumerate(raw_skins):
        skin_ctx = f"{context}.skins[{idx}]"
        if not isinstance(item, Mapping) or not all(isinstance(k, str) for k in item):
            raise DataDragonParseError(f"{skin_ctx} must be a JSON object")
        skin_map = cast(Mapping[str, object], item)

        raw_num = skin_map.get("num")
        if isinstance(raw_num, bool) or not isinstance(raw_num, int) or raw_num < 0:
            raise DataDragonParseError(f"{skin_ctx}.num must be a non-negative integer")
        if raw_num in seen_nums:
            raise DataDragonParseError(
                f"{skin_ctx}.num duplicates skin number {raw_num} for champion '{champion_id}'"
            )
        skin_name = _require_non_empty_str(skin_map, "name", skin_ctx)
        seen_nums.add(raw_num)
        # Skip Riot Data Dragon chroma entries (they set parentSkin and lack splash art on S3).
        if skin_map.get("parentSkin") is not None:
            continue
        skins.append((raw_num, skin_name))

    if not skins:
        raise DataDragonParseError(
            f"{context}.skins must contain at least one non-chroma skin for '{champion_id}'"
        )

    skins.sort(key=lambda pair: pair[0])
    if not include_skins:
        default_skins = [pair for pair in skins if pair[0] == 0]
        return (default_skins[0],) if default_skins else (skins[0],)
    return tuple(skins)


def parse_ddragon_champions(
    payload: object,
    *,
    include_skins: bool = True,
    cdn_base_url: str = DEFAULT_DDRAGON_CDN,
) -> tuple[SplashArtSpec, ...]:
    """Parse Riot Data Dragon champion JSON into deterministically ordered SplashArtSpecs."""
    if not isinstance(payload, Mapping) or not all(isinstance(k, str) for k in payload):
        raise DataDragonParseError("Data Dragon payload must be a JSON mapping/object")
    root = cast(Mapping[str, object], payload)

    raw_data = root.get("data")
    if not isinstance(raw_data, Mapping) or not all(isinstance(k, str) for k in raw_data):
        raise DataDragonParseError("Data Dragon payload must contain a 'data' mapping of champions")
    data_map = cast(Mapping[str, object], raw_data)
    if not data_map:
        raise DataDragonParseError("Data Dragon 'data' mapping must contain at least one champion")

    specs: list[SplashArtSpec] = []
    for champ_key in sorted(data_map.keys()):
        raw_champ = data_map[champ_key]
        ctx = f"data.{champ_key}"
        if not isinstance(raw_champ, Mapping) or not all(isinstance(k, str) for k in raw_champ):
            raise DataDragonParseError(f"{ctx} must be a JSON object")
        champ_map = cast(Mapping[str, object], raw_champ)

        champion_id = _require_non_empty_str(champ_map, "id", ctx)
        champion_name = _require_non_empty_str(champ_map, "name", ctx)
        title = _require_non_empty_str(champ_map, "title", ctx)
        tags = _parse_tags(champ_map.get("tags"), ctx)
        skins = _parse_skins(
            champ_map.get("skins"),
            champion_id,
            ctx,
            include_skins=include_skins,
        )

        for skin_num, skin_name in skins:
            file_name = f"{champion_id}_{skin_num}.jpg"
            splash_url = build_splash_url(champion_id, skin_num, cdn_base_url=cdn_base_url)
            specs.append(
                SplashArtSpec(
                    champion_id=champion_id,
                    champion_name=champion_name,
                    title=title,
                    tags=tags,
                    skin_num=skin_num,
                    skin_name=skin_name,
                    splash_url=splash_url,
                    file_name=file_name,
                )
            )

    specs.sort(key=lambda s: (s.champion_id, s.skin_num))
    return tuple(specs)


def format_lol_caption(
    spec: SplashArtSpec,
    *,
    trigger_word: str = DEFAULT_LOL_TRIGGER_WORD,
) -> str:
    """Build a deterministic, SDXL-friendly structured caption for a LoL champion splash."""
    parts: list[str] = []
    clean_trigger = trigger_word.strip()
    if clean_trigger:
        parts.append(clean_trigger)

    parts.append(f"{spec.champion_name}, {spec.title}")

    if spec.skin_name.lower() != "default":
        parts.append(f"{spec.skin_name} skin")

    if spec.tags:
        role_text = " and ".join(tag.lower() for tag in spec.tags)
        parts.append(f"{role_text} character")

    parts.append("painterly fantasy illustration, dramatic lighting, rich detail")
    return ", ".join(parts)


def build_metadata_jsonl(entries: Sequence[CaptionManifestEntry]) -> str:
    """Serialize caption manifest entries into diffusers-compatible `metadata.jsonl` text."""
    if not entries:
        return ""
    lines = [
        json.dumps({"file_name": entry.file_name, "text": entry.text}, ensure_ascii=False)
        for entry in entries
    ]
    return "\n".join(lines) + "\n"


def parse_metadata_jsonl(
    content: str,
    *,
    source: str | None = None,
) -> tuple[CaptionManifestEntry, ...]:
    """Parse and validate a diffusers-compatible `metadata.jsonl` manifest string."""
    entries: list[CaptionManifestEntry] = []
    origin = source or "metadata.jsonl"
    for line_no, raw_line in enumerate(content.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LoraPipelineError(
                f"Malformed JSON in {origin} at line {line_no}: {exc}"
            ) from exc
        if not isinstance(row, Mapping):
            raise LoraPipelineError(f"Expected JSON object in {origin} at line {line_no}")
        file_name = row.get("file_name")
        text = row.get("text")
        if not isinstance(file_name, str) or not file_name.strip():
            raise LoraPipelineError(
                f"Missing non-empty 'file_name' in {origin} at line {line_no}"
            )
        if not isinstance(text, str) or not text.strip():
            raise LoraPipelineError(f"Missing non-empty 'text' in {origin} at line {line_no}")
        entries.append(CaptionManifestEntry(file_name=file_name.strip(), text=text.strip()))
    return tuple(entries)


def fetch_latest_ddragon_version(
    *,
    versions_url: str = DEFAULT_DDRAGON_VERSIONS_URL,
    timeout: float = 30.0,
) -> str:
    """Fetch the latest Riot Data Dragon patch version string."""
    try:
        response = httpx.get(versions_url, timeout=timeout, follow_redirects=True)
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise LoraPipelineError(
            f"Failed to fetch Riot Data Dragon versions from {versions_url}: {exc}"
        ) from exc

    if not isinstance(payload, list) or not payload or not isinstance(payload[0], str):
        raise DataDragonParseError(
            f"Riot Data Dragon versions payload from {versions_url} must be a non-empty string list"
        )
    return payload[0]


def fetch_ddragon_champions_json(
    *,
    version: str | None = None,
    locale: str = "en_US",
    cdn_base_url: str = DEFAULT_DDRAGON_CDN,
    timeout: float = 30.0,
) -> tuple[str, object]:
    """Fetch Riot Data Dragon `championFull.json` payload for the given or latest version."""
    resolved_version = version or fetch_latest_ddragon_version(timeout=timeout)
    url = f"{cdn_base_url.rstrip('/')}/{resolved_version}/data/{locale}/championFull.json"
    try:
        response = httpx.get(url, timeout=timeout, follow_redirects=True)
        response.raise_for_status()
        payload: object = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise LoraPipelineError(
            f"Failed to fetch Riot Data Dragon champion metadata from {url}: {exc}"
        ) from exc
    return resolved_version, payload


def fetch_image_bytes(
    url: str,
    *,
    timeout: float = 30.0,
    client: httpx.Client | None = None,
) -> bytes:
    """Download raw image bytes from a remote HTTP URL."""
    try:
        response = (
            client.get(url, timeout=timeout, follow_redirects=True)
            if client is not None
            else httpx.get(url, timeout=timeout, follow_redirects=True)
        )
        response.raise_for_status()
        return response.content
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in {403, 404}:
            raise SplashImageNotFoundError(
                f"Splash image unavailable ({exc.response.status_code}) at {url}"
            ) from exc
        raise LoraPipelineError(f"Failed to download splash image from {url}: {exc}") from exc
    except httpx.HTTPError as exc:
        raise LoraPipelineError(f"Failed to download splash image from {url}: {exc}") from exc


def make_vlm_captioner(
    *,
    model_id: str = "Salesforce/blip-image-captioning-base",
    trigger_word: str = DEFAULT_LOL_TRIGGER_WORD,
    device: str | None = None,
) -> SplashCaptioner:
    """Build a lazy VLM image captioner backed by transformers BLIP (requires `[gpu]`)."""
    try:
        import torch

        transformers_mod = importlib.import_module("transformers")
    except ImportError as exc:
        raise MissingGpuDependenciesError(
            ("transformers",),
            action="run VLM auto-captioning",
        ) from exc

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = transformers_mod.BlipProcessor.from_pretrained(model_id)
    model = transformers_mod.BlipForConditionalGeneration.from_pretrained(model_id).to(
        resolved_device
    )
    model.eval()

    def _caption(spec: SplashArtSpec, image_bytes: bytes) -> str:
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb = img.convert("RGB")
            inputs = processor(images=rgb, return_tensors="pt").to(resolved_device)
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=48)
        generated = str(processor.decode(output_ids[0], skip_special_tokens=True)).strip()
        prefix = format_lol_caption(spec, trigger_word=trigger_word)
        return f"{prefix}, {generated}" if generated else prefix

    return _caption


def _validate_image_bytes(image_bytes: bytes, *, label: str) -> None:
    if not image_bytes:
        raise LoraPipelineError(f"Fetched empty image payload for {label}")
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img.verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise LoraPipelineError(f"Fetched invalid image bytes for {label}: {exc}") from exc


def _resolve_captioner(
    captioner: CaptionerKind | SplashCaptioner,
    *,
    trigger_word: str,
) -> tuple[SplashCaptioner, str]:
    if callable(captioner):
        return captioner, "custom"
    if captioner == "template":
        return (
            lambda spec, _bytes: format_lol_caption(spec, trigger_word=trigger_word),
            "template",
        )
    if captioner == "vlm":
        return make_vlm_captioner(trigger_word=trigger_word), "vlm"
    raise LoraPipelineError(
        f"Unsupported captioner '{captioner}'; expected 'template', 'vlm', or a callable"
    )


def prepare_lol_dataset(
    output_dir: Path | str,
    *,
    payload: object | None = None,
    metadata_json_path: Path | str | None = None,
    version: str | None = None,
    include_skins: bool = True,
    limit: int | None = None,
    trigger_word: str = DEFAULT_LOL_TRIGGER_WORD,
    captioner: CaptionerKind | SplashCaptioner = "template",
    fetcher: ImageFetcher | None = None,
    cdn_base_url: str = DEFAULT_DDRAGON_CDN,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> PreparedDatasetSummary:
    """Fetch Riot Data Dragon splash arts, caption them, and write `metadata.jsonl`."""
    if limit is not None and limit < 1:
        raise LoraPipelineError(f"limit must be >= 1, got {limit}")

    resolved_version: str | None = version
    if payload is not None and metadata_json_path is not None:
        raise LoraPipelineError("Specify at most one of 'payload' or 'metadata_json_path'")

    if metadata_json_path is not None:
        meta_path = Path(metadata_json_path)
        try:
            raw_text = meta_path.read_text(encoding="utf-8")
            payload = json.loads(raw_text)
        except (OSError, json.JSONDecodeError) as exc:
            raise DataDragonParseError(
                f"Cannot read Riot Data Dragon metadata JSON '{meta_path}': {exc}"
            ) from exc
    elif payload is None:
        resolved_version, payload = fetch_ddragon_champions_json(
            version=version,
            cdn_base_url=cdn_base_url,
        )

    if (
        resolved_version is None
        and isinstance(payload, Mapping)
        and isinstance(payload.get("version"), str)
    ):
        resolved_version = str(payload["version"])

    specs = parse_ddragon_champions(
        payload,
        include_skins=include_skins,
        cdn_base_url=cdn_base_url,
    )

    caption_fn, captioner_label = _resolve_captioner(captioner, trigger_word=trigger_word)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    manifest_entries: list[CaptionManifestEntry] = []
    written_files: list[str] = []

    target_total = min(len(specs), limit) if limit is not None else len(specs)
    http_client: httpx.Client | None = (
        httpx.Client(follow_redirects=True) if fetcher is None else None
    )
    try:
        fetch_fn: ImageFetcher = (
            fetcher
            if fetcher is not None
            else lambda url: fetch_image_bytes(url, client=http_client)
        )
        for spec in specs:
            if limit is not None and len(manifest_entries) >= limit:
                break
            try:
                img_bytes = fetch_fn(spec.splash_url)
            except SplashImageNotFoundError:
                continue
            _validate_image_bytes(img_bytes, label=spec.file_name)

            dest_file = out_path / spec.file_name
            dest_file.write_bytes(img_bytes)
            written_files.append(spec.file_name)

            caption_text = caption_fn(spec, img_bytes).strip()
            if not caption_text:
                raise LoraPipelineError(f"Captioner returned empty caption for {spec.file_name}")
            manifest_entries.append(
                CaptionManifestEntry(file_name=spec.file_name, text=caption_text)
            )
            if on_progress is not None:
                on_progress(len(manifest_entries), target_total, spec.file_name)
    finally:
        if http_client is not None:
            http_client.close()

    if not manifest_entries:
        raise LoraPipelineError(
            "No valid splash images could be downloaded from Riot Data Dragon."
        )

    manifest_path = out_path / "metadata.jsonl"
    manifest_path.write_text(build_metadata_jsonl(manifest_entries), encoding="utf-8")

    return PreparedDatasetSummary(
        output_dir=out_path,
        manifest_path=manifest_path,
        sample_count=len(manifest_entries),
        ddragon_version=resolved_version,
        captioner=captioner_label,
        image_files=tuple(written_files),
    )
