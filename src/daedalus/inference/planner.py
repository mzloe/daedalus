"""Pure N-way Comparison planning and ADR-0004 Blind Mode contract."""

from __future__ import annotations

import math
import random
from dataclasses import replace

from daedalus.inference.records import (
    ALLOWED_RESOLUTIONS,
    MAX_ADAPTERS_PER_SLOT,
    BlindAssignment,
    ComparisonPlan,
    ComparisonRequest,
    ComparisonValidationError,
    ResolvedAdapter,
    ResolvedSlot,
    SlotGenerationRequest,
)
from daedalus.registry import BaseModel, Registry, StyleAdapter
from daedalus.runs import RunBlindState

_MIN_STEPS = 1
_MAX_STEPS = 150
_MAX_GUIDANCE_SCALE = 30.0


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
) -> BlindAssignment:
    """Create an immutable BlindAssignment with optional seeded or fresh shuffle."""
    if slot_count < 1:
        raise ComparisonValidationError("At least 1 Slot is required.")
    if enabled and slot_count < 2:
        raise ComparisonValidationError("Blind Mode requires at least 2 Slots.")

    if not enabled:
        return BlindAssignment(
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
    return BlindAssignment(
        enabled=True,
        display_order=tuple(order),
        anonymous_labels=labels,
        winner_anonymous_label=None,
        winner_slot_index=None,
        revealed=False,
    )


def record_blind_vote(
    blind: BlindAssignment,
    *,
    anonymous_label: str | None = None,
    slot_index: int | None = None,
    tie: bool = False,
) -> BlindAssignment:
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


def reveal_blind_assignment(blind: BlindAssignment) -> BlindAssignment:
    """Reveal the true Slot identities for a Blind Mode Comparison."""
    return replace(blind, revealed=True)


def blind_assignment_to_run_state(blind: BlindAssignment) -> RunBlindState:
    """Convert an inference BlindAssignment into a runs.RunBlindState for persistence."""
    return RunBlindState(
        enabled=blind.enabled,
        display_order=blind.display_order,
        anonymous_labels=blind.anonymous_labels,
        winner_anonymous_label=blind.winner_anonymous_label,
        winner_slot_index=blind.winner_slot_index,
        tie=blind.tie,
        revealed=blind.revealed,
    )


def blind_assignment_from_run_state(state: RunBlindState) -> BlindAssignment:
    """Convert a persisted runs.RunBlindState back into an inference BlindAssignment."""
    return BlindAssignment(
        enabled=state.enabled,
        display_order=state.display_order,
        anonymous_labels=state.anonymous_labels,
        winner_anonymous_label=state.winner_anonymous_label,
        winner_slot_index=state.winner_slot_index,
        tie=state.tie,
        revealed=state.revealed,
    )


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
) -> str:
    """Format a concise human-readable label for a Comparison Slot."""
    if not adapters:
        return "SDXL Base" if base_model.architecture == "sdxl" else base_model.name
    parts = [
        f"{_short_adapter_name(item.adapter)} · {_format_strength(item.strength)}"
        for item in adapters
    ]
    return " + ".join(parts)


def derive_comparison_title(prompt: str, slots: tuple[ResolvedSlot, ...]) -> str:
    """Build a concise Run title from the prompt (or fallback to Slot count)."""
    collapsed = " ".join(prompt.split())
    if not collapsed:
        return f"{len(slots)}-Slot Comparison"
    if len(collapsed) <= 58:
        return collapsed
    clipped = collapsed[:55].rsplit(" ", 1)[0].strip()
    return f"{clipped}…" if clipped else f"{collapsed[:55]}…"


def plan_comparison(request: ComparisonRequest, registry: Registry) -> ComparisonPlan:
    """Validate an N-way ComparisonRequest against the Registry into an immutable ComparisonPlan."""
    issues: list[str] = []

    prompt = request.prompt.strip() if isinstance(request.prompt, str) else ""
    if not prompt:
        issues.append("prompt must be a non-empty string.")

    negative_prompt = (
        request.negative_prompt.strip() if isinstance(request.negative_prompt, str) else ""
    )

    if isinstance(request.seed, bool) or not isinstance(request.seed, int) or request.seed < 0:
        issues.append("seed must be an integer >= 0.")

    if (
        isinstance(request.steps, bool)
        or not isinstance(request.steps, int)
        or not (_MIN_STEPS <= request.steps <= _MAX_STEPS)
    ):
        issues.append(f"steps must be an integer between {_MIN_STEPS} and {_MAX_STEPS}.")

    if (
        isinstance(request.guidance_scale, bool)
        or not isinstance(request.guidance_scale, (int, float))
        or not math.isfinite(float(request.guidance_scale))
        or not (0.0 <= float(request.guidance_scale) <= _MAX_GUIDANCE_SCALE)
    ):
        issues.append(
            f"guidance_scale must be a finite number between 0.0 and {_MAX_GUIDANCE_SCALE}."
        )

    if (
        isinstance(request.resolution, bool)
        or not isinstance(request.resolution, int)
        or request.resolution not in ALLOWED_RESOLUTIONS
    ):
        issues.append("resolution must be 768 or 1024 (Fast 768px or HD 1024px preset).")

    if request.blind_seed is not None and (
        isinstance(request.blind_seed, bool) or not isinstance(request.blind_seed, int)
    ):
        issues.append("blind_seed must be an integer or null.")

    if len(request.slots) < 1:
        issues.append(f"Generation requires at least 1 Slot, got {len(request.slots)}.")
    if request.blind_mode and len(request.slots) < 2:
        issues.append(f"Blind Mode requires at least 2 Slots, got {len(request.slots)}.")

    base_models_by_id: dict[str, BaseModel] = {bm.id: bm for bm in registry.base_models}
    adapters_by_id: dict[str, StyleAdapter] = {sa.id: sa for sa in registry.style_adapters}

    resolved_slots: list[ResolvedSlot] = []
    for idx, slot_spec in enumerate(request.slots):
        prefix = f"slots[{idx}]"
        base_model = base_models_by_id.get(slot_spec.base_model_id)
        if base_model is None:
            issues.append(
                f"{prefix}: Unknown Base Model '{slot_spec.base_model_id}'."
            )
            continue

        if len(slot_spec.adapters) > MAX_ADAPTERS_PER_SLOT:
            issues.append(
                f"{prefix}: supports at most {MAX_ADAPTERS_PER_SLOT} Style Adapters per Slot, "
                f"got {len(slot_spec.adapters)}."
            )

        seen_adapter_ids: set[str] = set()
        resolved_adapters: list[ResolvedAdapter] = []
        for a_idx, ref in enumerate(slot_spec.adapters):
            a_prefix = f"{prefix}.adapters[{a_idx}]"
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

            if (
                isinstance(ref.strength, bool)
                or not isinstance(ref.strength, (int, float))
                or not math.isfinite(float(ref.strength))
                or not (0.0 <= float(ref.strength) <= 1.0)
            ):
                issues.append(
                    f"{a_prefix}: strength {ref.strength!r} must be within [0.0, 1.0]."
                )
                continue

            resolved_adapters.append(
                ResolvedAdapter(adapter=adapter, strength=round(float(ref.strength), 4))
            )

        adapter_tuple = tuple(resolved_adapters)
        custom_label = slot_spec.label.strip() if isinstance(slot_spec.label, str) else ""
        label = custom_label or format_slot_label(base_model, adapter_tuple)
        resolved_slots.append(
            ResolvedSlot(
                slot_index=idx,
                label=label,
                base_model=base_model,
                adapters=adapter_tuple,
            )
        )

    if issues:
        raise ComparisonValidationError(tuple(issues))

    slots_tuple = tuple(resolved_slots)
    blind = create_blind_assignment(
        len(slots_tuple),
        enabled=bool(request.blind_mode),
        blind_seed=request.blind_seed,
    )
    custom_title = request.title.strip() if isinstance(request.title, str) else ""
    title = custom_title or derive_comparison_title(prompt, slots_tuple)

    return ComparisonPlan(
        prompt=prompt,
        negative_prompt=negative_prompt,
        seed=request.seed,
        steps=request.steps,
        guidance_scale=float(request.guidance_scale),
        resolution=request.resolution,
        capture_strip=bool(request.capture_strip),
        slots=slots_tuple,
        blind=blind,
        title=title,
    )


def apply_slot_trigger_words(prompt: str, slot: ResolvedSlot) -> str:
    """Prepend active Style Adapter trigger words for a Slot (deduplicated, idempotent).

    Active adapters (`strength > 0`) with a non-empty `trigger_word` are ordered by
    descending strength (preserving Slot order on ties) and prepended only when not
    already present in the prompt (case-insensitive). Bare Base Model Slots and
    zero-strength adapters leave the prompt unchanged.
    """
    cleaned_prompt = prompt.strip()
    if not slot.adapters:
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
            prompt=apply_slot_trigger_words(plan.prompt, slot),
            negative_prompt=plan.negative_prompt,
            seed=plan.seed,
            steps=plan.steps,
            guidance_scale=plan.guidance_scale,
            resolution=plan.resolution,
            capture_strip=plan.capture_strip,
        )
        for slot in plan.slots
    )
