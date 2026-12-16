"""Pure N-way Comparison planning and ADR-0004 Blind Mode contract."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from daedalus.inference.records import (
    ALLOWED_RESOLUTIONS,
    MAX_ADAPTERS_PER_SLOT,
    AdapterWeight,
    ComparisonPlan,
    ComparisonRequest,
    ComparisonValidationError,
    GenerationParameters,
    ResolvedAdapter,
    ResolvedSlot,
    SlotGenerationRequest,
    SlotSpec,
)
from daedalus.registry import BaseModel, Registry, StyleAdapter
from daedalus.runs.records import RunBlindState

MIN_STEPS = 1
MAX_STEPS = 150
MAX_GUIDANCE_SCALE = 30.0


def make_anonymous_label(display_index: int) -> str:
    """Return Odysseus-style anonymous label ('Model A', 'Model B', ..., 'Model Z', 'Model 27')."""
    if display_index < 0:
        raise ComparisonValidationError(f"display_index must be >= 0, got {display_index}")
    if display_index < 26:
        return f"Model {chr(ord('A') + display_index)}"
    return f"Model {display_index + 1}"


def create_blind_assignment(
    slot_count: int,
    *,
    enabled: bool,
    blind_seed: int | None = None,
) -> RunBlindState:
    """Create an immutable RunBlindState with optional seeded or fresh shuffle."""
    if slot_count < 1:
        raise ComparisonValidationError("At least 1 Slot is required.")
    if enabled and slot_count < 2:
        raise ComparisonValidationError("Blind Mode requires at least 2 Slots.")

    if not enabled:
        return RunBlindState(
            enabled=False,
            display_order=tuple(range(slot_count)),
            anonymous_labels=(),
            winner_anonymous_label=None,
            winner_slot_index=None,
            revealed=True,
        )

    order = list(range(slot_count))
    rng: random.Random = (
        random.Random(blind_seed) if blind_seed is not None else random.SystemRandom()
    )
    rng.shuffle(order)
    labels = tuple(make_anonymous_label(i) for i in range(slot_count))
    return RunBlindState(
        enabled=True,
        display_order=tuple(order),
        anonymous_labels=labels,
        winner_anonymous_label=None,
        winner_slot_index=None,
        revealed=False,
    )


def record_blind_vote(
    blind: RunBlindState,
    *,
    anonymous_label: str | None = None,
    slot_index: int | None = None,
    tie: bool = False,
) -> RunBlindState:
    """Record an optional blind winner pick (or clear it on tie) without mutating reveal status."""
    if not blind.enabled:
        raise ComparisonValidationError("Cannot record a Blind Mode vote when Blind Mode is off.")

    if tie or (anonymous_label is None and slot_index is None):
        return replace(
            blind,
            winner_anonymous_label=None,
            winner_slot_index=None,
            tie=bool(tie),
        )

    resolved_label: str | None = None
    resolved_slot: int | None = None

    if anonymous_label is not None:
        cleaned_label = anonymous_label.strip()
        if cleaned_label not in blind.anonymous_labels:
            allowed = ", ".join(blind.anonymous_labels)
            raise ComparisonValidationError(
                f"Unknown anonymous label '{anonymous_label}'; expected one of: {allowed}"
            )
        pos = blind.anonymous_labels.index(cleaned_label)
        resolved_label = cleaned_label
        resolved_slot = blind.display_order[pos]

    if slot_index is not None:
        if isinstance(slot_index, bool) or slot_index not in blind.display_order:
            raise ComparisonValidationError(
                f"Invalid winner_slot_index '{slot_index}' for display_order {blind.display_order}"
            )
        pos = blind.display_order.index(slot_index)
        label_for_slot = blind.anonymous_labels[pos]
        if resolved_slot is not None and resolved_slot != slot_index:
            raise ComparisonValidationError(
                f"Mismatch between anonymous_label '{resolved_label}' (slot {resolved_slot}) "
                f"and winner_slot_index {slot_index}."
            )
        resolved_slot = slot_index
        resolved_label = label_for_slot

    return replace(
        blind,
        winner_anonymous_label=resolved_label,
        winner_slot_index=resolved_slot,
        tie=False,
    )


def reveal_blind_assignment(blind: RunBlindState) -> RunBlindState:
    """Reveal the true Slot identities for a Blind Mode Comparison."""
    return replace(blind, revealed=True)


def _format_strength(strength: float) -> str:
    return f"{strength:.2f}".rstrip("0").rstrip(".")


def _short_adapter_name(adapter: StyleAdapter) -> str:
    lower = adapter.name.lower()
    if "pokemon" in lower:
        return "Pokemon"
    if "league" in lower or "lol" in lower:
        return "LoL Splash"
    if "anime" in lower:
        return "Anime"
    return adapter.name.split(" ")[0]


def format_slot_label(
    base_model: BaseModel,
    adapters: tuple[ResolvedAdapter, ...],
    *,
    apply_trigger_words: bool = True,
) -> str:
    """Format a concise human-readable label for a Comparison Slot."""
    if not adapters:
        return "SDXL Base" if base_model.architecture == "sdxl" else base_model.name
    parts = [
        f"{_short_adapter_name(item.adapter)} · {_format_strength(item.strength)}"
        for item in adapters
    ]
    base_label = " + ".join(parts)
    has_trigger = any(
        item.strength > 0.0 and item.adapter.trigger_word and item.adapter.trigger_word.strip()
        for item in adapters
    )
    if not apply_trigger_words and has_trigger:
        return f"{base_label} (no trigger)"
    return base_label


def derive_comparison_title(prompt: str, slots: tuple[ResolvedSlot, ...]) -> str:
    """Build a concise Run title from the prompt (or fallback to Slot count)."""
    collapsed = " ".join(prompt.split())
    if not collapsed:
        return f"{len(slots)}-Slot Comparison"
    if len(collapsed) <= 58:
        return collapsed
    clipped = collapsed[:55].rsplit(" ", 1)[0].strip()
    return f"{clipped}…" if clipped else f"{collapsed[:55]}…"


def _validate_generation_parameters_into(
    *,
    prompt: object,
    negative_prompt: object,
    seed: object,
    steps: object,
    guidance_scale: object,
    resolution: object,
    capture_strip: object,
    apply_trigger_words: object = True,
    issues: list[str],
) -> GenerationParameters | None:
    start_count = len(issues)

    clean_prompt = ""
    if not isinstance(prompt, str) or not prompt.strip():
        issues.append("prompt must be a non-empty string.")
    else:
        clean_prompt = prompt.strip()

    clean_negative = ""
    if not isinstance(negative_prompt, str):
        issues.append("negative_prompt must be a string.")
    else:
        clean_negative = negative_prompt.strip()

    clean_seed = 0
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        issues.append("seed must be an integer >= 0.")
    else:
        clean_seed = seed

    clean_steps = MIN_STEPS
    if (
        isinstance(steps, bool)
        or not isinstance(steps, int)
        or not (MIN_STEPS <= steps <= MAX_STEPS)
    ):
        issues.append(f"steps must be an integer between {MIN_STEPS} and {MAX_STEPS}.")
    else:
        clean_steps = steps

    clean_guidance = 0.0
    if (
        isinstance(guidance_scale, bool)
        or not isinstance(guidance_scale, (int, float))
        or not math.isfinite(float(guidance_scale))
        or not (0.0 <= float(guidance_scale) <= MAX_GUIDANCE_SCALE)
    ):
        issues.append(
            f"guidance_scale must be a finite number between 0.0 and {MAX_GUIDANCE_SCALE}."
        )
    else:
        clean_guidance = float(guidance_scale)

    clean_resolution = ALLOWED_RESOLUTIONS[0]
    if (
        isinstance(resolution, bool)
        or not isinstance(resolution, int)
        or resolution not in ALLOWED_RESOLUTIONS
    ):
        issues.append("resolution must be 768 or 1024 (Fast 768px or HD 1024px preset).")
    else:
        clean_resolution = resolution

    clean_capture_strip = False
    if not isinstance(capture_strip, bool):
        issues.append("capture_strip must be a boolean.")
    else:
        clean_capture_strip = capture_strip

    clean_apply_trigger_words = True
    if not isinstance(apply_trigger_words, bool):
        issues.append("apply_trigger_words must be a boolean.")
    else:
        clean_apply_trigger_words = apply_trigger_words

    if len(issues) > start_count:
        return None
    return GenerationParameters(
        prompt=clean_prompt,
        negative_prompt=clean_negative,
        seed=clean_seed,
        steps=clean_steps,
        guidance_scale=clean_guidance,
        resolution=clean_resolution,
        capture_strip=clean_capture_strip,
        apply_trigger_words=clean_apply_trigger_words,
    )


def validate_generation_parameters(
    *,
    prompt: object,
    negative_prompt: object = "",
    seed: object = 42,
    steps: object = 25,
    guidance_scale: object = 7.5,
    resolution: object = 768,
    capture_strip: object = False,
    apply_trigger_words: object = True,
) -> GenerationParameters:
    """Validate shared generation parameters for Comparison and Worker Slot requests."""
    issues: list[str] = []
    params = _validate_generation_parameters_into(
        prompt=prompt,
        negative_prompt=negative_prompt,
        seed=seed,
        steps=steps,
        guidance_scale=guidance_scale,
        resolution=resolution,
        capture_strip=capture_strip,
        apply_trigger_words=apply_trigger_words,
        issues=issues,
    )
    if issues or params is None:
        raise ComparisonValidationError(tuple(issues))
    return params


def _validate_adapter_strength(
    strength: object,
    *,
    prefix: str,
    issues: list[str],
) -> float | None:
    if (
        isinstance(strength, bool)
        or not isinstance(strength, (int, float))
        or not math.isfinite(float(strength))
        or not (0.0 <= float(strength) <= 1.0)
    ):
        issues.append(f"{prefix}: strength {strength!r} must be within [0.0, 1.0].")
        return None
    return round(float(strength), 4)


def _parse_slot_spec_into(
    raw: object,
    *,
    prefix: str,
    issues: list[str],
) -> SlotSpec | None:
    dot_prefix = f"{prefix}." if prefix else ""
    colon_prefix = f"{prefix}: " if prefix else ""

    if not isinstance(raw, Mapping):
        target = prefix if prefix else "Slot specification"
        issues.append(f"{target} must be an object.")
        return None

    start_count = len(issues)

    base_model_id_raw = raw.get("base_model_id")
    base_model_id = ""
    if not isinstance(base_model_id_raw, str) or not base_model_id_raw.strip():
        issues.append(f"{dot_prefix}base_model_id must be a non-empty string.")
    else:
        base_model_id = base_model_id_raw.strip()

    raw_adapters = raw.get("adapters", [])
    if raw_adapters is None:
        raw_adapters = []

    adapters: list[AdapterWeight] = []
    if not isinstance(raw_adapters, list):
        issues.append(f"{dot_prefix}adapters must be a list of Style Adapter references.")
    else:
        if len(raw_adapters) > MAX_ADAPTERS_PER_SLOT:
            issues.append(
                f"{colon_prefix}supports at most {MAX_ADAPTERS_PER_SLOT} Style Adapters per Slot, "
                f"got {len(raw_adapters)}."
            )
        seen_adapter_ids: set[str] = set()
        for a_idx, raw_a in enumerate(raw_adapters):
            a_prefix = f"{dot_prefix}adapters[{a_idx}]"
            if not isinstance(raw_a, Mapping):
                issues.append(f"{a_prefix} must be an object.")
                continue
            adapter_id_raw = raw_a.get("adapter_id")
            if not isinstance(adapter_id_raw, str) or not adapter_id_raw.strip():
                issues.append(f"{a_prefix}.adapter_id must be a non-empty string.")
                continue
            adapter_id = adapter_id_raw.strip()
            if adapter_id in seen_adapter_ids:
                issues.append(
                    f"{a_prefix}: duplicate Style Adapter '{adapter_id}' within the same Slot."
                )
            seen_adapter_ids.add(adapter_id)

            strength = _validate_adapter_strength(
                raw_a.get("strength"),
                prefix=a_prefix,
                issues=issues,
            )
            if strength is None:
                continue
            adapters.append(AdapterWeight(adapter_id=adapter_id, strength=strength))

    label_raw = raw.get("label")
    label: str | None = None
    if label_raw is not None and not isinstance(label_raw, str):
        issues.append(f"{dot_prefix}label must be a string or null.")
    elif isinstance(label_raw, str):
        label = label_raw

    trigger_raw = raw.get("apply_trigger_words")
    apply_trigger_words: bool | None = None
    if trigger_raw is not None:
        if not isinstance(trigger_raw, bool):
            issues.append(f"{dot_prefix}apply_trigger_words must be a boolean or null.")
        else:
            apply_trigger_words = trigger_raw

    if len(issues) > start_count:
        return None
    return SlotSpec(
        base_model_id=base_model_id,
        adapters=tuple(adapters),
        label=label,
        apply_trigger_words=apply_trigger_words,
    )


def parse_slot_spec(raw: Mapping[str, Any], *, prefix: str = "") -> SlotSpec:
    """Parse and validate a raw Slot payload into an immutable SlotSpec."""
    issues: list[str] = []
    spec = _parse_slot_spec_into(raw, prefix=prefix, issues=issues)
    if issues or spec is None:
        raise ComparisonValidationError(tuple(issues))
    return spec


def _resolve_slot_spec_into(
    slot_spec: SlotSpec,
    *,
    base_models_by_id: Mapping[str, BaseModel],
    adapters_by_id: Mapping[str, StyleAdapter],
    slot_index: int,
    prefix: str,
    issues: list[str],
    default_apply_trigger_words: bool = True,
) -> ResolvedSlot | None:
    colon_prefix = f"{prefix}: " if prefix else ""
    dot_prefix = f"{prefix}." if prefix else ""
    start_count = len(issues)

    base_model = base_models_by_id.get(slot_spec.base_model_id)
    if base_model is None:
        issues.append(f"{colon_prefix}Unknown Base Model '{slot_spec.base_model_id}'.")
        return None

    if len(slot_spec.adapters) > MAX_ADAPTERS_PER_SLOT:
        issues.append(
            f"{colon_prefix}supports at most {MAX_ADAPTERS_PER_SLOT} Style Adapters per Slot, "
            f"got {len(slot_spec.adapters)}."
        )

    seen_adapter_ids: set[str] = set()
    resolved_adapters: list[ResolvedAdapter] = []
    for a_idx, ref in enumerate(slot_spec.adapters):
        a_prefix = f"{dot_prefix}adapters[{a_idx}]"
        adapter = adapters_by_id.get(ref.adapter_id)
        if adapter is None:
            issues.append(f"{a_prefix}: Unknown Style Adapter '{ref.adapter_id}'.")
            continue
        if adapter.base_model_id != base_model.id:
            issues.append(
                f"{a_prefix}: Style Adapter '{adapter.id}' belongs to Base Model "
                f"'{adapter.base_model_id}', not '{base_model.id}'."
            )
        if adapter.id in seen_adapter_ids:
            issues.append(
                f"{a_prefix}: duplicate Style Adapter '{adapter.id}' within the same Slot."
            )
        seen_adapter_ids.add(adapter.id)

        strength = _validate_adapter_strength(
            ref.strength,
            prefix=a_prefix,
            issues=issues,
        )
        if strength is None:
            continue
        resolved_adapters.append(ResolvedAdapter(adapter=adapter, strength=strength))

    if len(issues) > start_count:
        return None

    adapter_tuple = tuple(resolved_adapters)
    effective_triggers = (
        default_apply_trigger_words
        if slot_spec.apply_trigger_words is None
        else slot_spec.apply_trigger_words
    )
    custom_label = slot_spec.label.strip() if isinstance(slot_spec.label, str) else ""
    label = custom_label or format_slot_label(
        base_model,
        adapter_tuple,
        apply_trigger_words=effective_triggers,
    )
    return ResolvedSlot(
        slot_index=slot_index,
        label=label,
        base_model=base_model,
        adapters=adapter_tuple,
        apply_trigger_words=effective_triggers,
    )


def resolve_slot_spec(
    slot_spec: SlotSpec,
    registry: Registry,
    *,
    slot_index: int = 0,
    prefix: str = "",
    default_apply_trigger_words: bool = True,
) -> ResolvedSlot:
    """Resolve and validate a SlotSpec against the Registry into a ResolvedSlot."""
    issues: list[str] = []
    base_models_by_id: dict[str, BaseModel] = {bm.id: bm for bm in registry.base_models}
    adapters_by_id: dict[str, StyleAdapter] = {sa.id: sa for sa in registry.style_adapters}
    resolved = _resolve_slot_spec_into(
        slot_spec,
        base_models_by_id=base_models_by_id,
        adapters_by_id=adapters_by_id,
        slot_index=slot_index,
        prefix=prefix,
        issues=issues,
        default_apply_trigger_words=default_apply_trigger_words,
    )
    if issues or resolved is None:
        raise ComparisonValidationError(tuple(issues or ("Invalid Slot specification.",)))
    return resolved


def _validate_comparison_controls_into(
    *,
    slot_count: int | None,
    blind_mode: object,
    blind_seed: object,
    title: object,
    issues: list[str],
) -> tuple[bool, int | None, str | None]:
    clean_blind_mode = False
    if not isinstance(blind_mode, bool):
        issues.append("blind_mode must be a boolean.")
    else:
        clean_blind_mode = blind_mode

    clean_blind_seed: int | None = None
    if blind_seed is not None:
        if isinstance(blind_seed, bool) or not isinstance(blind_seed, int):
            issues.append("blind_seed must be an integer or null.")
        else:
            clean_blind_seed = blind_seed

    clean_title: str | None = None
    if title is not None:
        if not isinstance(title, str):
            issues.append("title must be a string or null.")
        else:
            clean_title = title

    if slot_count is not None:
        if slot_count < 1:
            issues.append(f"Generation requires at least 1 Slot, got {slot_count}.")
        if clean_blind_mode and slot_count < 2:
            issues.append(f"Blind Mode requires at least 2 Slots, got {slot_count}.")

    return clean_blind_mode, clean_blind_seed, clean_title


def parse_comparison_request(raw: Mapping[str, Any]) -> ComparisonRequest:
    """Parse and validate a raw Comparison JSON payload into an immutable ComparisonRequest."""
    if not isinstance(raw, Mapping):
        raise ComparisonValidationError("Request body must be a JSON object.")

    issues: list[str] = []

    raw_slots = raw.get("slots")
    parsed_slots: list[SlotSpec] = []
    slot_count: int | None = None
    if not isinstance(raw_slots, list):
        issues.append("slots must be a JSON list of Slot objects.")
    else:
        slot_count = len(raw_slots)
        for idx, item in enumerate(raw_slots):
            parsed = _parse_slot_spec_into(item, prefix=f"slots[{idx}]", issues=issues)
            if parsed is not None:
                parsed_slots.append(parsed)

    params = _validate_generation_parameters_into(
        prompt=raw.get("prompt", ""),
        negative_prompt=raw.get("negative_prompt", ""),
        seed=raw.get("seed", 42),
        steps=raw.get("steps", 25),
        guidance_scale=raw.get("guidance_scale", 7.5),
        resolution=raw.get("resolution", 768),
        capture_strip=raw.get("capture_strip", False),
        apply_trigger_words=raw.get("apply_trigger_words", True),
        issues=issues,
    )

    blind_mode, blind_seed, title = _validate_comparison_controls_into(
        slot_count=slot_count,
        blind_mode=raw.get("blind_mode", False),
        blind_seed=raw.get("blind_seed"),
        title=raw.get("title"),
        issues=issues,
    )

    if issues or params is None:
        raise ComparisonValidationError(tuple(issues))

    return ComparisonRequest(
        prompt=params.prompt,
        negative_prompt=params.negative_prompt,
        seed=params.seed,
        steps=params.steps,
        guidance_scale=params.guidance_scale,
        resolution=params.resolution,
        capture_strip=params.capture_strip,
        apply_trigger_words=params.apply_trigger_words,
        blind_mode=blind_mode,
        blind_seed=blind_seed,
        title=title,
        slots=tuple(parsed_slots),
    )


def plan_comparison(request: ComparisonRequest, registry: Registry) -> ComparisonPlan:
    """Validate an N-way ComparisonRequest against the Registry into an immutable ComparisonPlan."""
    issues: list[str] = []

    params = _validate_generation_parameters_into(
        prompt=request.prompt,
        negative_prompt=request.negative_prompt,
        seed=request.seed,
        steps=request.steps,
        guidance_scale=request.guidance_scale,
        resolution=request.resolution,
        capture_strip=request.capture_strip,
        apply_trigger_words=request.apply_trigger_words,
        issues=issues,
    )

    blind_mode, blind_seed, title_raw = _validate_comparison_controls_into(
        slot_count=len(request.slots),
        blind_mode=request.blind_mode,
        blind_seed=request.blind_seed,
        title=request.title,
        issues=issues,
    )

    base_models_by_id: dict[str, BaseModel] = {bm.id: bm for bm in registry.base_models}
    adapters_by_id: dict[str, StyleAdapter] = {sa.id: sa for sa in registry.style_adapters}

    default_triggers = params.apply_trigger_words if params is not None else True
    resolved_slots: list[ResolvedSlot] = []
    for idx, slot_spec in enumerate(request.slots):
        resolved = _resolve_slot_spec_into(
            slot_spec,
            base_models_by_id=base_models_by_id,
            adapters_by_id=adapters_by_id,
            slot_index=idx,
            prefix=f"slots[{idx}]",
            issues=issues,
            default_apply_trigger_words=default_triggers,
        )
        if resolved is not None:
            resolved_slots.append(resolved)

    if issues or params is None:
        raise ComparisonValidationError(tuple(issues))

    slots_tuple = tuple(resolved_slots)
    blind = create_blind_assignment(
        len(slots_tuple),
        enabled=blind_mode,
        blind_seed=blind_seed,
    )
    custom_title = title_raw.strip() if title_raw is not None else ""
    title = custom_title or derive_comparison_title(params.prompt, slots_tuple)

    return ComparisonPlan(
        prompt=params.prompt,
        negative_prompt=params.negative_prompt,
        seed=params.seed,
        steps=params.steps,
        guidance_scale=params.guidance_scale,
        resolution=params.resolution,
        capture_strip=params.capture_strip,
        slots=slots_tuple,
        blind=blind,
        title=title,
        apply_trigger_words=params.apply_trigger_words,
    )


def apply_slot_trigger_words(
    prompt: str,
    slot: ResolvedSlot,
    *,
    enabled: bool | None = None,
) -> str:
    """Prepend active Style Adapter trigger words for a Slot (deduplicated, idempotent).

    Active adapters (`strength > 0`) with a non-empty `trigger_word` are ordered by
    descending strength (preserving Slot order on ties) and prepended only when not
    already present in the prompt (case-insensitive). Bare Base Model Slots,
    zero-strength adapters, and `enabled=False` (or `slot.apply_trigger_words=False`)
    leave the prompt unchanged.
    """
    cleaned_prompt = prompt.strip()
    effective_enabled = slot.apply_trigger_words if enabled is None else enabled
    if not effective_enabled or not slot.adapters:
        return cleaned_prompt

    active = [
        (idx, item)
        for idx, item in enumerate(slot.adapters)
        if item.strength > 0.0 and item.adapter.trigger_word and item.adapter.trigger_word.strip()
    ]
    if not active:
        return cleaned_prompt

    # Strongest active adapter leads; preserve original Slot order on equal weights.
    active.sort(key=lambda pair: (-pair[1].strength, pair[0]))

    prompt_lower = cleaned_prompt.lower()
    seen_triggers: set[str] = set()
    to_prepend: list[str] = []
    for _idx, item in active:
        trigger = (item.adapter.trigger_word or "").strip()
        trigger_lower = trigger.lower()
        if not trigger_lower or trigger_lower in seen_triggers:
            continue
        seen_triggers.add(trigger_lower)
        if trigger_lower in prompt_lower:
            continue
        to_prepend.append(trigger)

    if not to_prepend:
        return cleaned_prompt
    if not cleaned_prompt:
        return ", ".join(to_prepend)
    return f"{', '.join(to_prepend)}, {cleaned_prompt}"


def build_slot_requests(plan: ComparisonPlan) -> tuple[SlotGenerationRequest, ...]:
    """Propagate shared ComparisonPlan parameters and per-Slot trigger words into requests."""
    return tuple(
        SlotGenerationRequest(
            slot=slot,
            prompt=apply_slot_trigger_words(
                plan.prompt,
                slot,
                enabled=slot.apply_trigger_words,
            ),
            negative_prompt=plan.negative_prompt,
            seed=plan.seed,
            steps=plan.steps,
            guidance_scale=plan.guidance_scale,
            resolution=plan.resolution,
            capture_strip=plan.capture_strip,
            apply_trigger_words=slot.apply_trigger_words,
        )
        for slot in plan.slots
    )
