"""Pure boundary parsers and thin YAML file loaders for Daedalus configs."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Literal, cast

import yaml

from daedalus.registry.records import (
    ArtifactSource,
    BaseModel,
    BenchmarkAdapterRef,
    BenchmarkConfig,
    BenchmarkPrompt,
    BenchmarkSlotSpec,
    ChannelCount,
    ConfigValidationError,
    DdpmConfig,
    DdpmDatasetKind,
    LoraConfig,
    LoraDatasetKind,
    MixedPrecisionKind,
    NoiseScheduleKind,
    Registry,
    ScratchCheckpoint,
    SourceKind,
    StyleAdapter,
    ValidationIssue,
)

_VALID_SOURCE_KINDS: frozenset[str] = frozenset({"local", "gdrive", "huggingface"})
_VALID_NOISE_SCHEDULES: frozenset[str] = frozenset({"linear", "cosine"})
_VALID_DDPM_DATASETS: dict[str, ChannelCount] = {
    "fashion_mnist": 1,
    "pixel_sprites": 3,
}
_VALID_LORA_DATASETS: frozenset[str] = frozenset({"huggingface", "lol_ddragon", "local_folder"})
_VALID_MIXED_PRECISION: frozenset[str] = frozenset({"fp16", "bf16", "no"})
_REGISTRY_KEYS: frozenset[str] = frozenset(
    {"base_models", "style_adapters", "scratch_checkpoints"}
)
_DDPM_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "dataset",
        "in_channels",
        "image_size",
        "noise_schedule",
        "timesteps",
        "ddim_steps",
        "epochs",
        "batch_size",
        "learning_rate",
        "milestone_epochs",
        "base_channels",
        "max_batches_per_epoch",
        "seed",
        "output_dir",
    }
)
_LORA_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "adapter_id",
        "base_model_id",
        "dataset_kind",
        "dataset_source",
        "trigger_word",
        "resolution",
        "rank",
        "alpha",
        "train_steps",
        "batch_size",
        "gradient_accumulation_steps",
        "learning_rate",
        "mixed_precision",
        "use_8bit_adam",
        "gradient_checkpointing",
        "unet_only",
        "centroid_sample_count",
        "seed",
        "output_dir",
    }
)
_BENCHMARK_CONFIG_KEYS: frozenset[str] = frozenset(
    {"name", "seed", "steps", "guidance_scale", "resolution", "prompts", "slots"}
)


def _check_unknown_keys(
    mapping: Mapping[str, object],
    allowed: frozenset[str],
    prefix: str,
    issues: list[ValidationIssue],
) -> None:
    for key in sorted(set(mapping.keys()) - allowed):
        field_path = f"{prefix}.{key}" if prefix != "$" else key
        allowed_str = ", ".join(sorted(allowed))
        issues.append(
            ValidationIssue(
                path=field_path,
                message=f"Unknown key '{key}'; allowed keys: {allowed_str}",
            )
        )


def resolve_registry_project_root(registry_path: Path | str) -> Path:
    """Resolve the project root directory from a Registry YAML path."""
    parent = Path(registry_path).resolve().parent
    if parent.name == "configs" and parent.parent.is_dir():
        return parent.parent
    return parent


def _load_yaml_file(path: Path | str) -> tuple[object, str]:
    file_path = Path(path)
    source = str(file_path)
    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigValidationError(
            (ValidationIssue(path="$", message=f"Cannot read file: {exc}"),),
            source=source,
        ) from exc

    try:
        data = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ConfigValidationError(
            (ValidationIssue(path="$", message=f"Malformed YAML: {exc}"),),
            source=source,
        ) from exc

    return data, source


def _as_mapping(
    value: object,
    path: str,
    issues: list[ValidationIssue],
) -> Mapping[str, object] | None:
    if not isinstance(value, Mapping):
        issues.append(ValidationIssue(path=path, message="Expected a YAML mapping/object"))
        return None
    if not all(isinstance(k, str) for k in value):
        issues.append(ValidationIssue(path=path, message="All mapping keys must be strings"))
        return None
    return cast(Mapping[str, object], value)


def _as_list(
    value: object,
    path: str,
    issues: list[ValidationIssue],
) -> list[object] | None:
    if not isinstance(value, list):
        issues.append(ValidationIssue(path=path, message="Expected a list"))
        return None
    return value


def _req_str(
    mapping: Mapping[str, object],
    key: str,
    prefix: str,
    issues: list[ValidationIssue],
) -> str | None:
    field_path = f"{prefix}.{key}" if prefix != "$" else key
    if key not in mapping or mapping[key] is None:
        issues.append(ValidationIssue(path=field_path, message="Missing required string field"))
        return None
    val = mapping[key]
    if not isinstance(val, str) or not val.strip():
        issues.append(ValidationIssue(path=field_path, message="Must be a non-empty string"))
        return None
    return val.strip()


def _opt_str(
    mapping: Mapping[str, object],
    key: str,
    prefix: str,
    issues: list[ValidationIssue],
    *,
    default: str | None = None,
) -> str | None:
    if key not in mapping or mapping[key] is None:
        return default
    field_path = f"{prefix}.{key}" if prefix != "$" else key
    val = mapping[key]
    if not isinstance(val, str) or not val.strip():
        issues.append(ValidationIssue(path=field_path, message="Must be a non-empty string"))
        return default
    return val.strip()


def _opt_text(
    mapping: Mapping[str, object],
    key: str,
    prefix: str,
    issues: list[ValidationIssue],
    *,
    default: str = "",
) -> str:
    if key not in mapping or mapping[key] is None:
        return default
    field_path = f"{prefix}.{key}" if prefix != "$" else key
    val = mapping[key]
    if not isinstance(val, str):
        issues.append(ValidationIssue(path=field_path, message="Must be a string"))
        return default
    return val


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _req_int(
    mapping: Mapping[str, object],
    key: str,
    prefix: str,
    issues: list[ValidationIssue],
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int | None:
    field_path = f"{prefix}.{key}" if prefix != "$" else key
    if key not in mapping or mapping[key] is None:
        issues.append(ValidationIssue(path=field_path, message="Missing required integer field"))
        return None
    val = mapping[key]
    if not _is_strict_int(val):
        issues.append(ValidationIssue(path=field_path, message="Must be an integer"))
        return None
    assert isinstance(val, int)
    if minimum is not None and val < minimum:
        issues.append(ValidationIssue(path=field_path, message=f"Must be >= {minimum}"))
        return None
    if maximum is not None and val > maximum:
        issues.append(ValidationIssue(path=field_path, message=f"Must be <= {maximum}"))
        return None
    return val


def _opt_int(
    mapping: Mapping[str, object],
    key: str,
    prefix: str,
    issues: list[ValidationIssue],
    *,
    default: int,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if key not in mapping or mapping[key] is None:
        return default
    parsed = _req_int(mapping, key, prefix, issues, minimum=minimum, maximum=maximum)
    return default if parsed is None else parsed


def _opt_float(
    mapping: Mapping[str, object],
    key: str,
    prefix: str,
    issues: list[ValidationIssue],
    *,
    default: float,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if key not in mapping or mapping[key] is None:
        return default
    field_path = f"{prefix}.{key}" if prefix != "$" else key
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        issues.append(ValidationIssue(path=field_path, message="Must be a number"))
        return default
    fval = float(val)
    if minimum is not None and fval < minimum:
        issues.append(ValidationIssue(path=field_path, message=f"Must be >= {minimum}"))
        return default
    if maximum is not None and fval > maximum:
        issues.append(ValidationIssue(path=field_path, message=f"Must be <= {maximum}"))
        return default
    return fval


def _parse_artifact_source(
    raw: object,
    path: str,
    issues: list[ValidationIssue],
) -> ArtifactSource | None:
    mapping = _as_mapping(raw, path, issues)
    if mapping is None:
        return None
    kind_raw = _req_str(mapping, "kind", path, issues)
    location = _req_str(mapping, "location", path, issues)
    revision = _opt_str(mapping, "revision", path, issues)
    subfolder = _opt_str(mapping, "subfolder", path, issues)
    weight_name = _opt_str(mapping, "weight_name", path, issues)

    kind: SourceKind | None = None
    if kind_raw is not None:
        if kind_raw not in _VALID_SOURCE_KINDS:
            allowed = ", ".join(sorted(_VALID_SOURCE_KINDS))
            issues.append(
                ValidationIssue(
                    path=f"{path}.kind",
                    message=f"Unsupported source kind '{kind_raw}'; expected one of: {allowed}",
                )
            )
        else:
            kind = cast(SourceKind, kind_raw)

    if kind is None or location is None:
        return None

    return ArtifactSource(
        kind=kind,
        location=location,
        revision=revision,
        subfolder=subfolder,
        weight_name=weight_name,
    )


def _parse_base_model(
    raw: object,
    path: str,
    issues: list[ValidationIssue],
) -> BaseModel | None:
    mapping = _as_mapping(raw, path, issues)
    if mapping is None:
        return None
    model_id = _req_str(mapping, "id", path, issues)
    name = _req_str(mapping, "name", path, issues)
    architecture = _opt_str(mapping, "architecture", path, issues, default="sdxl") or "sdxl"
    default_resolution = _opt_int(
        mapping, "default_resolution", path, issues, default=1024, minimum=64
    )
    if default_resolution % 8 != 0:
        issues.append(
            ValidationIssue(
                path=f"{path}.default_resolution",
                message="Must be a multiple of 8",
            )
        )
    description = _opt_text(mapping, "description", path, issues, default="")

    if "source" not in mapping or mapping["source"] is None:
        issues.append(ValidationIssue(path=f"{path}.source", message="Missing required source"))
        source = None
    else:
        source = _parse_artifact_source(mapping["source"], f"{path}.source", issues)

    vae_source: ArtifactSource | None = None
    if "vae_source" in mapping and mapping["vae_source"] is not None:
        vae_source = _parse_artifact_source(mapping["vae_source"], f"{path}.vae_source", issues)

    if model_id is None or name is None or source is None:
        return None

    return BaseModel(
        id=model_id,
        name=name,
        source=source,
        architecture=architecture,
        vae_source=vae_source,
        default_resolution=default_resolution,
        description=description,
    )


def _parse_style_adapter(
    raw: object,
    path: str,
    issues: list[ValidationIssue],
) -> StyleAdapter | None:
    mapping = _as_mapping(raw, path, issues)
    if mapping is None:
        return None
    adapter_id = _req_str(mapping, "id", path, issues)
    name = _req_str(mapping, "name", path, issues)
    base_model_id = _req_str(mapping, "base_model_id", path, issues)
    trigger_word = _opt_str(mapping, "trigger_word", path, issues)
    default_strength = _opt_float(
        mapping, "default_strength", path, issues, default=0.8, minimum=0.0, maximum=1.0
    )
    centroid_path = _opt_str(mapping, "centroid_path", path, issues)
    description = _opt_text(mapping, "description", path, issues, default="")

    if "source" not in mapping or mapping["source"] is None:
        issues.append(ValidationIssue(path=f"{path}.source", message="Missing required source"))
        source = None
    else:
        source = _parse_artifact_source(mapping["source"], f"{path}.source", issues)

    if adapter_id is None or name is None or base_model_id is None or source is None:
        return None

    return StyleAdapter(
        id=adapter_id,
        name=name,
        base_model_id=base_model_id,
        source=source,
        trigger_word=trigger_word,
        default_strength=default_strength,
        centroid_path=centroid_path,
        description=description,
    )


def _parse_scratch_checkpoint(
    raw: object,
    path: str,
    issues: list[ValidationIssue],
) -> ScratchCheckpoint | None:
    mapping = _as_mapping(raw, path, issues)
    if mapping is None:
        return None
    ckpt_id = _req_str(mapping, "id", path, issues)
    name = _req_str(mapping, "name", path, issues)
    dataset = _req_str(mapping, "dataset", path, issues)
    epoch = _req_int(mapping, "epoch", path, issues, minimum=1)
    channels_raw = _req_int(mapping, "in_channels", path, issues)
    image_size = _req_int(mapping, "image_size", path, issues, minimum=8)
    schedule_raw = _req_str(mapping, "noise_schedule", path, issues)
    timesteps = _req_int(mapping, "timesteps", path, issues, minimum=1)
    description = _opt_text(mapping, "description", path, issues, default="")

    in_channels: ChannelCount | None = None
    if channels_raw is not None:
        if channels_raw not in (1, 3):
            issues.append(
                ValidationIssue(
                    path=f"{path}.in_channels",
                    message=f"Unsupported channel count {channels_raw}; expected 1 or 3",
                )
            )
        else:
            in_channels = cast(Literal[1, 3], channels_raw)

    noise_schedule: NoiseScheduleKind | None = None
    if schedule_raw is not None:
        if schedule_raw not in _VALID_NOISE_SCHEDULES:
            allowed = ", ".join(sorted(_VALID_NOISE_SCHEDULES))
            issues.append(
                ValidationIssue(
                    path=f"{path}.noise_schedule",
                    message=(
                        f"Unsupported noise schedule '{schedule_raw}'; expected one of: {allowed}"
                    ),
                )
            )
        else:
            noise_schedule = cast(NoiseScheduleKind, schedule_raw)

    if "source" not in mapping or mapping["source"] is None:
        issues.append(ValidationIssue(path=f"{path}.source", message="Missing required source"))
        source = None
    else:
        source = _parse_artifact_source(mapping["source"], f"{path}.source", issues)

    if (
        ckpt_id is None
        or name is None
        or dataset is None
        or epoch is None
        or in_channels is None
        or image_size is None
        or noise_schedule is None
        or timesteps is None
        or source is None
    ):
        return None

    return ScratchCheckpoint(
        id=ckpt_id,
        name=name,
        dataset=dataset,
        epoch=epoch,
        in_channels=in_channels,
        image_size=image_size,
        noise_schedule=noise_schedule,
        timesteps=timesteps,
        source=source,
        description=description,
    )


def parse_registry(data: object, *, source: str | None = None) -> Registry:
    """Parse and validate a raw YAML payload into an immutable Registry."""
    issues: list[ValidationIssue] = []
    root = _as_mapping(data, "$", issues)
    if root is None:
        raise ConfigValidationError(tuple(issues), source=source)

    _check_unknown_keys(root, _REGISTRY_KEYS, "$", issues)

    base_models: list[BaseModel] = []
    style_adapters: list[StyleAdapter] = []
    scratch_checkpoints: list[ScratchCheckpoint] = []

    seen_ids: dict[str, str] = {}
    base_model_ids: set[str] = set()

    raw_bases = root.get("base_models", [])
    if raw_bases is None:
        raw_bases = []
    bases_list = _as_list(raw_bases, "base_models", issues)
    if bases_list is not None:
        for idx, item in enumerate(bases_list):
            item_path = f"base_models[{idx}]"
            parsed_base = _parse_base_model(item, item_path, issues)
            if parsed_base is not None:
                if parsed_base.id in seen_ids:
                    issues.append(
                        ValidationIssue(
                            path=f"{item_path}.id",
                            message=(
                                f"Duplicate artifact id '{parsed_base.id}' "
                                f"(already defined at {seen_ids[parsed_base.id]})"
                            ),
                        )
                    )
                else:
                    seen_ids[parsed_base.id] = item_path
                    base_model_ids.add(parsed_base.id)
                    base_models.append(parsed_base)

    raw_adapters = root.get("style_adapters", [])
    if raw_adapters is None:
        raw_adapters = []
    adapters_list = _as_list(raw_adapters, "style_adapters", issues)
    if adapters_list is not None:
        for idx, item in enumerate(adapters_list):
            item_path = f"style_adapters[{idx}]"
            parsed_adapter = _parse_style_adapter(item, item_path, issues)
            if parsed_adapter is not None:
                if parsed_adapter.id in seen_ids:
                    issues.append(
                        ValidationIssue(
                            path=f"{item_path}.id",
                            message=(
                                f"Duplicate artifact id '{parsed_adapter.id}' "
                                f"(already defined at {seen_ids[parsed_adapter.id]})"
                            ),
                        )
                    )
                else:
                    seen_ids[parsed_adapter.id] = item_path
                if parsed_adapter.base_model_id not in base_model_ids:
                    issues.append(
                        ValidationIssue(
                            path=f"{item_path}.base_model_id",
                            message=(
                                f"Style Adapter '{parsed_adapter.id}' references unknown "
                                f"Base Model '{parsed_adapter.base_model_id}'"
                            ),
                        )
                    )
                style_adapters.append(parsed_adapter)

    raw_checkpoints = root.get("scratch_checkpoints", [])
    if raw_checkpoints is None:
        raw_checkpoints = []
    checkpoints_list = _as_list(raw_checkpoints, "scratch_checkpoints", issues)
    if checkpoints_list is not None:
        for idx, item in enumerate(checkpoints_list):
            item_path = f"scratch_checkpoints[{idx}]"
            parsed_ckpt = _parse_scratch_checkpoint(item, item_path, issues)
            if parsed_ckpt is not None:
                if parsed_ckpt.id in seen_ids:
                    issues.append(
                        ValidationIssue(
                            path=f"{item_path}.id",
                            message=(
                                f"Duplicate artifact id '{parsed_ckpt.id}' "
                                f"(already defined at {seen_ids[parsed_ckpt.id]})"
                            ),
                        )
                    )
                else:
                    seen_ids[parsed_ckpt.id] = item_path
                scratch_checkpoints.append(parsed_ckpt)

    if issues:
        raise ConfigValidationError(tuple(issues), source=source)

    return Registry(
        base_models=tuple(base_models),
        style_adapters=tuple(style_adapters),
        scratch_checkpoints=tuple(scratch_checkpoints),
    )


def load_registry(path: Path | str) -> Registry:
    """Load and validate a Registry YAML file from disk."""
    data, source = _load_yaml_file(path)
    return parse_registry(data, source=source)


def find_base_model(registry: Registry, base_model_id: str) -> BaseModel | None:
    """Return the matching BaseModel by ID, or None if absent."""
    return next((m for m in registry.base_models if m.id == base_model_id), None)


def find_style_adapter(registry: Registry, style_adapter_id: str) -> StyleAdapter | None:
    """Return the matching StyleAdapter by ID, or None if absent."""
    return next((a for a in registry.style_adapters if a.id == style_adapter_id), None)


def find_scratch_checkpoint(
    registry: Registry,
    scratch_checkpoint_id: str,
) -> ScratchCheckpoint | None:
    """Return the matching ScratchCheckpoint by ID, or None if absent."""
    return next((c for c in registry.scratch_checkpoints if c.id == scratch_checkpoint_id), None)


def _req_float(
    mapping: Mapping[str, object],
    key: str,
    prefix: str,
    issues: list[ValidationIssue],
    *,
    minimum: float | None = None,
    exclusive_minimum: float | None = None,
    maximum: float | None = None,
) -> float | None:
    field_path = f"{prefix}.{key}" if prefix != "$" else key
    if key not in mapping or mapping[key] is None:
        issues.append(ValidationIssue(path=field_path, message="Missing required numeric field"))
        return None
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        issues.append(ValidationIssue(path=field_path, message="Must be a number"))
        return None
    fval = float(val)
    if minimum is not None and fval < minimum:
        issues.append(ValidationIssue(path=field_path, message=f"Must be >= {minimum}"))
        return None
    if exclusive_minimum is not None and fval <= exclusive_minimum:
        issues.append(ValidationIssue(path=field_path, message=f"Must be > {exclusive_minimum}"))
        return None
    if maximum is not None and fval > maximum:
        issues.append(ValidationIssue(path=field_path, message=f"Must be <= {maximum}"))
        return None
    return fval


def parse_ddpm_config(data: object, *, source: str | None = None) -> DdpmConfig:
    """Parse and validate a raw YAML payload into an immutable DdpmConfig."""
    issues: list[ValidationIssue] = []
    root = _as_mapping(data, "$", issues)
    if root is None:
        raise ConfigValidationError(tuple(issues), source=source)

    _check_unknown_keys(root, _DDPM_CONFIG_KEYS, "$", issues)

    name = _req_str(root, "name", "$", issues)
    dataset_raw = _req_str(root, "dataset", "$", issues)
    channels_raw = _req_int(root, "in_channels", "$", issues)
    image_size = _req_int(root, "image_size", "$", issues, minimum=8)
    schedule_raw = _req_str(root, "noise_schedule", "$", issues)
    timesteps = _req_int(root, "timesteps", "$", issues, minimum=1)
    ddim_steps = _opt_int(root, "ddim_steps", "$", issues, default=50, minimum=1)
    epochs = _req_int(root, "epochs", "$", issues, minimum=1)
    batch_size = _req_int(root, "batch_size", "$", issues, minimum=1)
    learning_rate = _req_float(root, "learning_rate", "$", issues, exclusive_minimum=0.0)
    base_channels = _opt_int(root, "base_channels", "$", issues, default=64, minimum=8)
    max_batches_per_epoch: int | None = None
    raw_max_batches = root.get("max_batches_per_epoch")
    if raw_max_batches is not None:
        if not _is_strict_int(raw_max_batches):
            issues.append(
                ValidationIssue(
                    path="max_batches_per_epoch",
                    message="Must be an integer >= 1 or null",
                )
            )
        elif isinstance(raw_max_batches, int) and raw_max_batches < 1:
            issues.append(
                ValidationIssue(
                    path="max_batches_per_epoch",
                    message="Must be >= 1",
                )
            )
        elif isinstance(raw_max_batches, int):
            max_batches_per_epoch = raw_max_batches
    seed = _opt_int(root, "seed", "$", issues, default=42)
    output_dir = _req_str(root, "output_dir", "$", issues)

    dataset: DdpmDatasetKind | None = None
    if dataset_raw is not None:
        if dataset_raw not in _VALID_DDPM_DATASETS:
            allowed = ", ".join(sorted(_VALID_DDPM_DATASETS))
            issues.append(
                ValidationIssue(
                    path="dataset",
                    message=f"Unsupported dataset '{dataset_raw}'; expected one of: {allowed}",
                )
            )
        else:
            dataset = cast(DdpmDatasetKind, dataset_raw)

    in_channels: ChannelCount | None = None
    if channels_raw is not None:
        if channels_raw not in (1, 3):
            issues.append(
                ValidationIssue(
                    path="in_channels",
                    message=f"Unsupported channel count {channels_raw}; expected 1 or 3",
                )
            )
        else:
            in_channels = cast(ChannelCount, channels_raw)
            if dataset is not None and _VALID_DDPM_DATASETS[dataset] != in_channels:
                issues.append(
                    ValidationIssue(
                        path="in_channels",
                        message=(
                            f"Dataset '{dataset}' requires in_channels="
                            f"{_VALID_DDPM_DATASETS[dataset]}, got {in_channels}"
                        ),
                    )
                )

    noise_schedule: NoiseScheduleKind | None = None
    if schedule_raw is not None:
        if schedule_raw not in _VALID_NOISE_SCHEDULES:
            allowed = ", ".join(sorted(_VALID_NOISE_SCHEDULES))
            issues.append(
                ValidationIssue(
                    path="noise_schedule",
                    message=(
                        f"Unsupported noise schedule '{schedule_raw}'; expected one of: {allowed}"
                    ),
                )
            )
        else:
            noise_schedule = cast(NoiseScheduleKind, schedule_raw)

    if timesteps is not None and ddim_steps > timesteps:
        issues.append(
            ValidationIssue(
                path="ddim_steps",
                message=f"ddim_steps ({ddim_steps}) cannot exceed timesteps ({timesteps})",
            )
        )

    milestones: list[int] = []
    raw_milestones = root.get("milestone_epochs")
    if raw_milestones is None:
        if epochs is not None:
            milestones.append(epochs)
    else:
        ms_list = _as_list(raw_milestones, "milestone_epochs", issues)
        if ms_list is not None:
            seen_ms: set[int] = set()
            for idx, item in enumerate(ms_list):
                item_path = f"milestone_epochs[{idx}]"
                if not _is_strict_int(item):
                    issues.append(ValidationIssue(path=item_path, message="Must be an integer"))
                    continue
                assert isinstance(item, int)
                if item < 1:
                    issues.append(ValidationIssue(path=item_path, message="Must be >= 1"))
                    continue
                if epochs is not None and item > epochs:
                    issues.append(
                        ValidationIssue(
                            path=item_path,
                            message=f"Milestone epoch {item} exceeds total epochs ({epochs})",
                        )
                    )
                    continue
                if item in seen_ms:
                    issues.append(
                        ValidationIssue(
                            path=item_path,
                            message=f"Duplicate milestone epoch {item}",
                        )
                    )
                    continue
                seen_ms.add(item)
                milestones.append(item)

    if (
        issues
        or name is None
        or dataset is None
        or in_channels is None
        or image_size is None
        or noise_schedule is None
        or timesteps is None
        or epochs is None
        or batch_size is None
        or learning_rate is None
        or output_dir is None
    ):
        raise ConfigValidationError(tuple(issues), source=source)

    return DdpmConfig(
        name=name,
        dataset=dataset,
        in_channels=in_channels,
        image_size=image_size,
        noise_schedule=noise_schedule,
        timesteps=timesteps,
        ddim_steps=ddim_steps,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        milestone_epochs=tuple(sorted(milestones)),
        base_channels=base_channels,
        max_batches_per_epoch=max_batches_per_epoch,
        seed=seed,
        output_dir=output_dir,
    )


def load_ddpm_config(path: Path | str) -> DdpmConfig:
    """Load and validate a Stage 1 DDPM YAML configuration file."""
    data, source = _load_yaml_file(path)
    return parse_ddpm_config(data, source=source)


def _opt_bool(
    mapping: Mapping[str, object],
    key: str,
    prefix: str,
    issues: list[ValidationIssue],
    *,
    default: bool,
) -> bool:
    if key not in mapping or mapping[key] is None:
        return default
    field_path = f"{prefix}.{key}" if prefix != "$" else key
    val = mapping[key]
    if not isinstance(val, bool):
        issues.append(ValidationIssue(path=field_path, message="Must be a boolean"))
        return default
    return val


def parse_lora_config(data: object, *, source: str | None = None) -> LoraConfig:
    """Parse and validate a raw YAML payload into an immutable LoraConfig."""
    issues: list[ValidationIssue] = []
    root = _as_mapping(data, "$", issues)
    if root is None:
        raise ConfigValidationError(tuple(issues), source=source)

    _check_unknown_keys(root, _LORA_CONFIG_KEYS, "$", issues)

    name = _req_str(root, "name", "$", issues)
    adapter_id = _req_str(root, "adapter_id", "$", issues)
    base_model_id = _req_str(root, "base_model_id", "$", issues)
    dataset_kind_raw = _req_str(root, "dataset_kind", "$", issues)
    dataset_source = _req_str(root, "dataset_source", "$", issues)
    trigger_word = _req_str(root, "trigger_word", "$", issues)
    resolution = _opt_int(root, "resolution", "$", issues, default=768, minimum=64)
    rank = _opt_int(root, "rank", "$", issues, default=16, minimum=1)
    alpha = _opt_int(root, "alpha", "$", issues, default=16, minimum=1)
    train_steps = _req_int(root, "train_steps", "$", issues, minimum=1)
    batch_size = _req_int(root, "batch_size", "$", issues, minimum=1)
    gradient_accumulation_steps = _opt_int(
        root, "gradient_accumulation_steps", "$", issues, default=4, minimum=1
    )
    learning_rate = _req_float(root, "learning_rate", "$", issues, exclusive_minimum=0.0)
    mixed_precision_raw = (
        _opt_str(root, "mixed_precision", "$", issues, default="fp16") or "fp16"
    )
    use_8bit_adam = _opt_bool(root, "use_8bit_adam", "$", issues, default=True)
    gradient_checkpointing = _opt_bool(root, "gradient_checkpointing", "$", issues, default=True)
    unet_only = _opt_bool(root, "unet_only", "$", issues, default=True)
    centroid_sample_count = _opt_int(
        root, "centroid_sample_count", "$", issues, default=24, minimum=1
    )
    seed = _opt_int(root, "seed", "$", issues, default=42)
    output_dir = _req_str(root, "output_dir", "$", issues)

    if resolution % 8 != 0:
        issues.append(ValidationIssue(path="resolution", message="Must be a multiple of 8"))

    dataset_kind: LoraDatasetKind | None = None
    if dataset_kind_raw is not None:
        if dataset_kind_raw not in _VALID_LORA_DATASETS:
            allowed = ", ".join(sorted(_VALID_LORA_DATASETS))
            issues.append(
                ValidationIssue(
                    path="dataset_kind",
                    message=(
                        f"Unsupported dataset_kind '{dataset_kind_raw}'; "
                        f"expected one of: {allowed}"
                    ),
                )
            )
        else:
            dataset_kind = cast(LoraDatasetKind, dataset_kind_raw)

    mixed_precision: MixedPrecisionKind | None = None
    if mixed_precision_raw not in _VALID_MIXED_PRECISION:
        allowed = ", ".join(sorted(_VALID_MIXED_PRECISION))
        issues.append(
            ValidationIssue(
                path="mixed_precision",
                message=(
                    f"Unsupported mixed_precision '{mixed_precision_raw}'; "
                    f"expected one of: {allowed}"
                ),
            )
        )
    else:
        mixed_precision = cast(MixedPrecisionKind, mixed_precision_raw)

    if (
        issues
        or name is None
        or adapter_id is None
        or base_model_id is None
        or dataset_kind is None
        or dataset_source is None
        or trigger_word is None
        or train_steps is None
        or batch_size is None
        or learning_rate is None
        or mixed_precision is None
        or output_dir is None
    ):
        raise ConfigValidationError(tuple(issues), source=source)

    return LoraConfig(
        name=name,
        adapter_id=adapter_id,
        base_model_id=base_model_id,
        dataset_kind=dataset_kind,
        dataset_source=dataset_source,
        trigger_word=trigger_word,
        resolution=resolution,
        rank=rank,
        alpha=alpha,
        train_steps=train_steps,
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        mixed_precision=mixed_precision,
        use_8bit_adam=use_8bit_adam,
        gradient_checkpointing=gradient_checkpointing,
        unet_only=unet_only,
        centroid_sample_count=centroid_sample_count,
        seed=seed,
        output_dir=output_dir,
    )


def load_lora_config(path: Path | str) -> LoraConfig:
    """Load and validate a Stage 2 LoRA YAML configuration file."""
    data, source = _load_yaml_file(path)
    return parse_lora_config(data, source=source)


def validate_lora_against_registry(
    config: LoraConfig,
    registry: Registry,
    *,
    source: str | None = None,
) -> None:
    """Ensure a LoRA config references a Base Model defined in the Registry."""
    if find_base_model(registry, config.base_model_id) is None:
        raise ConfigValidationError(
            (
                ValidationIssue(
                    path="base_model_id",
                    message=(
                        f"LoRA config '{config.name}' references unknown "
                        f"Base Model '{config.base_model_id}'"
                    ),
                ),
            ),
            source=source,
        )


def _parse_benchmark_prompt(
    raw: object,
    path: str,
    issues: list[ValidationIssue],
) -> BenchmarkPrompt | None:
    mapping = _as_mapping(raw, path, issues)
    if mapping is None:
        return None
    prompt_id = _req_str(mapping, "id", path, issues)
    prompt_text = _req_str(mapping, "prompt", path, issues)
    negative_prompt = _opt_text(mapping, "negative_prompt", path, issues, default="")
    category = _opt_str(mapping, "category", path, issues, default="general") or "general"
    if prompt_id is None or prompt_text is None:
        return None
    return BenchmarkPrompt(
        id=prompt_id,
        prompt=prompt_text,
        negative_prompt=negative_prompt,
        category=category,
    )


def _parse_benchmark_adapter_ref(
    raw: object,
    path: str,
    issues: list[ValidationIssue],
) -> BenchmarkAdapterRef | None:
    mapping = _as_mapping(raw, path, issues)
    if mapping is None:
        return None
    adapter_id = _req_str(mapping, "adapter_id", path, issues)
    strength = _req_float(mapping, "strength", path, issues, minimum=0.0, maximum=1.0)
    if adapter_id is None or strength is None:
        return None
    return BenchmarkAdapterRef(adapter_id=adapter_id, strength=strength)


def _parse_benchmark_slot(
    raw: object,
    path: str,
    issues: list[ValidationIssue],
) -> BenchmarkSlotSpec | None:
    mapping = _as_mapping(raw, path, issues)
    if mapping is None:
        return None
    label = _req_str(mapping, "label", path, issues)
    base_model_id = _req_str(mapping, "base_model_id", path, issues)

    adapters: list[BenchmarkAdapterRef] = []
    raw_adapters = mapping.get("adapters", [])
    if raw_adapters is None:
        raw_adapters = []
    adapters_list = _as_list(raw_adapters, f"{path}.adapters", issues)
    if adapters_list is not None:
        seen_adapters: set[str] = set()
        for idx, item in enumerate(adapters_list):
            item_path = f"{path}.adapters[{idx}]"
            parsed = _parse_benchmark_adapter_ref(item, item_path, issues)
            if parsed is not None:
                if parsed.adapter_id in seen_adapters:
                    issues.append(
                        ValidationIssue(
                            path=f"{item_path}.adapter_id",
                            message=f"Duplicate Style Adapter '{parsed.adapter_id}' in Slot",
                        )
                    )
                else:
                    seen_adapters.add(parsed.adapter_id)
                    adapters.append(parsed)

    if label is None or base_model_id is None:
        return None
    return BenchmarkSlotSpec(
        label=label,
        base_model_id=base_model_id,
        adapters=tuple(adapters),
    )


def parse_benchmark_config(data: object, *, source: str | None = None) -> BenchmarkConfig:
    """Parse and validate a raw YAML payload into an immutable BenchmarkConfig."""
    issues: list[ValidationIssue] = []
    root = _as_mapping(data, "$", issues)
    if root is None:
        raise ConfigValidationError(tuple(issues), source=source)

    _check_unknown_keys(root, _BENCHMARK_CONFIG_KEYS, "$", issues)

    name = _req_str(root, "name", "$", issues)
    seed = _opt_int(root, "seed", "$", issues, default=42)
    steps = _opt_int(root, "steps", "$", issues, default=25, minimum=1)
    guidance_scale = _opt_float(
        root, "guidance_scale", "$", issues, default=7.5, minimum=0.0
    )
    resolution = _opt_int(root, "resolution", "$", issues, default=1024, minimum=64)
    if resolution % 8 != 0:
        issues.append(ValidationIssue(path="resolution", message="Must be a multiple of 8"))

    prompts: list[BenchmarkPrompt] = []
    raw_prompts = root.get("prompts")
    if raw_prompts is None:
        issues.append(ValidationIssue(path="prompts", message="Missing required prompts list"))
    else:
        prompts_list = _as_list(raw_prompts, "prompts", issues)
        if prompts_list is not None:
            if not prompts_list:
                issues.append(
                    ValidationIssue(path="prompts", message="Must contain at least one prompt")
                )
            seen_prompt_ids: set[str] = set()
            for idx, item in enumerate(prompts_list):
                item_path = f"prompts[{idx}]"
                parsed_prompt = _parse_benchmark_prompt(item, item_path, issues)
                if parsed_prompt is not None:
                    if parsed_prompt.id in seen_prompt_ids:
                        issues.append(
                            ValidationIssue(
                                path=f"{item_path}.id",
                                message=f"Duplicate prompt id '{parsed_prompt.id}'",
                            )
                        )
                    else:
                        seen_prompt_ids.add(parsed_prompt.id)
                        prompts.append(parsed_prompt)

    slots: list[BenchmarkSlotSpec] = []
    raw_slots = root.get("slots")
    if raw_slots is None:
        issues.append(ValidationIssue(path="slots", message="Missing required slots list"))
    else:
        slots_list = _as_list(raw_slots, "slots", issues)
        if slots_list is not None:
            if not slots_list:
                issues.append(
                    ValidationIssue(path="slots", message="Must contain at least one Slot")
                )
            seen_labels: set[str] = set()
            for idx, item in enumerate(slots_list):
                item_path = f"slots[{idx}]"
                parsed_slot = _parse_benchmark_slot(item, item_path, issues)
                if parsed_slot is not None:
                    if parsed_slot.label in seen_labels:
                        issues.append(
                            ValidationIssue(
                                path=f"{item_path}.label",
                                message=f"Duplicate Slot label '{parsed_slot.label}'",
                            )
                        )
                    else:
                        seen_labels.add(parsed_slot.label)
                        slots.append(parsed_slot)

    if issues or name is None:
        raise ConfigValidationError(tuple(issues), source=source)

    return BenchmarkConfig(
        name=name,
        seed=seed,
        steps=steps,
        guidance_scale=guidance_scale,
        resolution=resolution,
        prompts=tuple(prompts),
        slots=tuple(slots),
    )


def load_benchmark_config(path: Path | str) -> BenchmarkConfig:
    """Load and validate a Benchmark suite YAML configuration file."""
    data, source = _load_yaml_file(path)
    return parse_benchmark_config(data, source=source)


def validate_benchmark_against_registry(
    config: BenchmarkConfig,
    registry: Registry,
    *,
    source: str | None = None,
) -> None:
    """Verify all Benchmark Slots reference valid Base Models and compatible Style Adapters."""
    issues: list[ValidationIssue] = []
    for slot_idx, slot in enumerate(config.slots):
        slot_path = f"slots[{slot_idx}]"
        if find_base_model(registry, slot.base_model_id) is None:
            issues.append(
                ValidationIssue(
                    path=f"{slot_path}.base_model_id",
                    message=(
                        f"Slot '{slot.label}' references unknown Base Model '{slot.base_model_id}'"
                    ),
                )
            )
        for adapter_idx, ref in enumerate(slot.adapters):
            adapter_path = f"{slot_path}.adapters[{adapter_idx}].adapter_id"
            adapter = find_style_adapter(registry, ref.adapter_id)
            if adapter is None:
                issues.append(
                    ValidationIssue(
                        path=adapter_path,
                        message=(
                            f"Slot '{slot.label}' references unknown Style Adapter "
                            f"'{ref.adapter_id}'"
                        ),
                    )
                )
            elif adapter.base_model_id != slot.base_model_id:
                issues.append(
                    ValidationIssue(
                        path=adapter_path,
                        message=(
                            f"Style Adapter '{ref.adapter_id}' targets Base Model "
                            f"'{adapter.base_model_id}', not '{slot.base_model_id}'"
                        ),
                    )
                )
    if issues:
        raise ConfigValidationError(tuple(issues), source=source)
