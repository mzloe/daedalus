/**
 * Pure zero-DOM Compare state model, slot mutators, Run reloader, NDJSON stream
 * reducer, and ADR-0004 Blind Mode transitions.
 *
 * Touches zero DOM globals (`document`/`window`) so `node --test` can import and
 * verify every transition directly.
 */

import { formatStrength } from "./state.js";
import {
  formatAnonymousSlotLabel,
  formatSlotLabel,
  slotHasTriggerWords,
} from "./ui-helpers.js";

export const MAX_COMPARISON_SLOTS = 6;
export const MIN_COMPARISON_SLOTS = 2;

export function resolveSlotEffectiveTriggerWords(slot, runApplyTriggerWords = true) {
  if (typeof slot?.apply_trigger_words === "boolean") {
    return slot.apply_trigger_words;
  }
  return runApplyTriggerWords !== false;
}

export function getAnonymousLabel(comparison, displayIdx) {
  if (comparison?.anonymousLabels && comparison.anonymousLabels[displayIdx]) {
    return comparison.anonymousLabels[displayIdx];
  }
  return formatAnonymousSlotLabel(displayIdx);
}

function getSlotLabelForNotice(comparison, slotIndex) {
  const isMasked = Boolean(comparison?.blindEnabled && !comparison?.revealed);
  if (isMasked && Array.isArray(comparison.displayOrder)) {
    const displayIdx = comparison.displayOrder.indexOf(slotIndex);
    if (displayIdx >= 0) {
      return getAnonymousLabel(comparison, displayIdx);
    }
    return "Blind Slot";
  }
  return `Slot ${Number(slotIndex ?? 0) + 1}`;
}

function normalizeSlotTriggerOverride(value) {
  return typeof value === "boolean" ? value : null;
}

function cloneAdapters(adapters) {
  return (adapters || []).map((a) => ({
    adapter_id: a.adapter_id,
    strength: Number(a.strength),
  }));
}

function buildSlotRecord(
  { slot_index, base_model_id, adapters = [], apply_trigger_words = null, label = null },
  registry,
  defaultApplyTriggerWords = true
) {
  const normalizedAdapters = cloneAdapters(adapters);
  const override = normalizeSlotTriggerOverride(apply_trigger_words);
  const effectiveTriggers = resolveSlotEffectiveTriggerWords(
    { apply_trigger_words: override },
    defaultApplyTriggerWords
  );
  const computedLabel =
    label && String(label).trim()
      ? String(label).trim()
      : formatSlotLabel(base_model_id, normalizedAdapters, registry, {
          applyTriggerWords: effectiveTriggers,
        });
  return {
    slot_index,
    base_model_id,
    adapters: normalizedAdapters,
    apply_trigger_words: override,
    label: computedLabel,
  };
}

function reindexSlots(slots) {
  return slots.map((slot, idx) => ({
    ...slot,
    slot_index: idx,
    adapters: cloneAdapters(slot.adapters),
  }));
}

/* ============================================================================
 * SLOT LIST MUTATIONS (IMMUTABLE)
 * ========================================================================== */

export function addSlot(
  slots,
  registry,
  { maxSlots = MAX_COMPARISON_SLOTS, defaultApplyTriggerWords = true } = {}
) {
  const current = Array.isArray(slots) ? slots : [];
  if (current.length >= maxSlots) {
    return {
      ok: false,
      slots: current,
      addedSlot: null,
      reason: `Maximum ${maxSlots} Slots per Comparison.`,
    };
  }

  const baseModels = registry?.base_models || [];
  const styleAdapters = registry?.style_adapters || [];
  const primaryBase = baseModels[0]?.id || "sdxl-base-1.0";
  const compatible = styleAdapters.filter((a) => a.base_model_id === primaryBase);
  const usedAdapters = new Set(
    current.flatMap((s) => (s.adapters || []).map((a) => a.adapter_id))
  );
  const nextAdapter = compatible.find((a) => !usedAdapters.has(a.id));

  let adapters = [];
  if (nextAdapter) {
    adapters = [{ adapter_id: nextAdapter.id, strength: nextAdapter.default_strength ?? 0.8 }];
  } else if (compatible.length >= 2) {
    adapters = [
      { adapter_id: compatible[0].id, strength: 0.6 },
      { adapter_id: compatible[1].id, strength: 0.5 },
    ];
  }

  const addedSlot = buildSlotRecord(
    {
      slot_index: current.length,
      base_model_id: primaryBase,
      adapters,
      apply_trigger_words: null,
    },
    registry,
    defaultApplyTriggerWords
  );

  return {
    ok: true,
    slots: [...current, addedSlot],
    addedSlot,
    reason: null,
  };
}

export function removeSlot(
  slots,
  index,
  { minSlots = MIN_COMPARISON_SLOTS, editingSlotIndex = null } = {}
) {
  const current = Array.isArray(slots) ? slots : [];
  if (!Number.isInteger(index) || index < 0 || index >= current.length) {
    return {
      ok: false,
      slots: current,
      removedSlot: null,
      editingSlotIndex,
      reason: "Invalid Slot index.",
    };
  }
  if (current.length <= minSlots) {
    return {
      ok: false,
      slots: current,
      removedSlot: null,
      editingSlotIndex,
      reason: `Compare requires at least ${minSlots} Slots.`,
    };
  }

  const removedSlot = current[index];
  const nextSlots = reindexSlots(current.filter((_, idx) => idx !== index));
  let nextEditing = editingSlotIndex;
  if (editingSlotIndex === index) {
    nextEditing = null;
  } else if (editingSlotIndex !== null && editingSlotIndex > index) {
    nextEditing = editingSlotIndex - 1;
  }

  return {
    ok: true,
    slots: nextSlots,
    removedSlot,
    editingSlotIndex: nextEditing,
    reason: null,
  };
}

export function updateSlot(
  slots,
  index,
  patch,
  registry,
  { defaultApplyTriggerWords = true } = {}
) {
  const current = Array.isArray(slots) ? slots : [];
  if (!Number.isInteger(index) || index < 0 || index >= current.length) {
    return current;
  }

  const prev = current[index];
  const baseModelId = patch?.base_model_id || prev.base_model_id;
  const styleAdapters = registry?.style_adapters || [];
  const validIds = new Set(
    styleAdapters.filter((a) => a.base_model_id === baseModelId).map((a) => a.id)
  );

  const rawAdapters = patch?.adapters !== undefined ? patch.adapters : prev.adapters || [];
  const seen = new Set();
  const cleanAdapters = [];
  for (const item of rawAdapters) {
    const adapterId = item?.adapter_id || "";
    if (!adapterId || seen.has(adapterId)) continue;
    if (validIds.size > 0 && !validIds.has(adapterId)) continue;
    seen.add(adapterId);
    const strength = Math.min(1, Math.max(0, Number(item.strength ?? 0.8)));
    cleanAdapters.push({ adapter_id: adapterId, strength });
    if (cleanAdapters.length >= 2) break;
  }

  let nextTriggerOverride =
    patch && Object.prototype.hasOwnProperty.call(patch, "apply_trigger_words")
      ? normalizeSlotTriggerOverride(patch.apply_trigger_words)
      : normalizeSlotTriggerOverride(prev.apply_trigger_words);

  // Clear stale trigger override when no active adapter carries a trigger word
  if (cleanAdapters.length === 0 || !slotHasTriggerWords(cleanAdapters, registry)) {
    if (!patch || !Object.prototype.hasOwnProperty.call(patch, "apply_trigger_words")) {
      nextTriggerOverride = null;
    }
  }

  const updated = buildSlotRecord(
    {
      slot_index: index,
      base_model_id: baseModelId,
      adapters: cleanAdapters,
      apply_trigger_words: nextTriggerOverride,
    },
    registry,
    defaultApplyTriggerWords
  );

  return current.map((slot, idx) => (idx === index ? updated : slot));
}

export function setSlotTriggerWords(
  slots,
  index,
  applyTriggerWords,
  registry,
  { defaultApplyTriggerWords = true } = {}
) {
  const current = Array.isArray(slots) ? slots : [];
  if (!Number.isInteger(index) || index < 0 || index >= current.length) {
    return current;
  }

  const prev = current[index];
  const nextOverride = normalizeSlotTriggerOverride(applyTriggerWords);
  const updated = buildSlotRecord(
    {
      slot_index: index,
      base_model_id: prev.base_model_id,
      adapters: prev.adapters,
      apply_trigger_words: nextOverride,
    },
    registry,
    defaultApplyTriggerWords
  );

  return current.map((slot, idx) => (idx === index ? updated : slot));
}

export function recomputeSlotLabels(slots, registry, defaultApplyTriggerWords = true) {
  return (slots || []).map((slot, idx) =>
    buildSlotRecord(
      {
        slot_index: idx,
        base_model_id: slot.base_model_id,
        adapters: slot.adapters,
        apply_trigger_words: slot.apply_trigger_words,
      },
      registry,
      defaultApplyTriggerWords
    )
  );
}

export function shuffleSlots(slots, rng = Math.random) {
  const current = Array.isArray(slots) ? slots : [];
  if (current.length < 2) return current;
  const copy = current.map((slot) => ({ ...slot, adapters: cloneAdapters(slot.adapters) }));
  for (let i = copy.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rng() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return reindexSlots(copy);
}

/* ============================================================================
 * REQUEST PAYLOAD & SAVED RUN RELOAD
 * ========================================================================== */

export function buildComparisonRequestPayload(params, slots) {
  return {
    prompt: String(params?.prompt || "").trim(),
    negative_prompt: params?.negative_prompt || "",
    seed: Number(params?.seed ?? 42),
    steps: Number(params?.steps ?? 25),
    guidance_scale: Number(params?.guidance_scale ?? 7.5),
    resolution: Number(params?.resolution ?? 768),
    capture_strip: Boolean(params?.capture_strip),
    apply_trigger_words: params?.apply_trigger_words !== false,
    blind_mode: Boolean(params?.blind_mode),
    slots: (slots || []).map((slot) => ({
      base_model_id: slot.base_model_id,
      adapters: cloneAdapters(slot.adapters),
      label: slot.label,
      apply_trigger_words: normalizeSlotTriggerOverride(slot.apply_trigger_words),
    })),
  };
}

export function buildReloadedCompareState(runDetail, registry, fallbackSlots = []) {
  const rp = runDetail?.reloaded_params || {};
  const rawSeed = Number(rp.seed ?? 42);
  const rawSteps = Number(rp.steps ?? 25);
  const rawCfg = Number(rp.guidance_scale ?? 7.5);
  const rawRes = Number(rp.resolution ?? 768);
  const runApplyTriggerWords =
    rp.apply_trigger_words !== undefined
      ? Boolean(rp.apply_trigger_words)
      : runDetail?.parameters?.apply_trigger_words !== undefined
        ? Boolean(runDetail.parameters.apply_trigger_words)
        : true;
  const blindEnabled = Boolean(runDetail?.blind_state?.enabled);

  const nextParams = {
    prompt: rp.prompt || "",
    negative_prompt: rp.negative_prompt || "",
    seed: Number.isFinite(rawSeed) ? Math.max(0, Math.round(rawSeed)) : 42,
    steps: Number.isFinite(rawSteps) ? Math.min(50, Math.max(10, Math.round(rawSteps))) : 25,
    guidance_scale: Number.isFinite(rawCfg) ? Math.min(15, Math.max(1, rawCfg)) : 7.5,
    resolution: Number.isFinite(rawRes) && rawRes >= 1024 ? 1024 : 768,
    capture_strip: Boolean(rp.capture_strip),
    apply_trigger_words: runApplyTriggerWords,
    blind_mode: blindEnabled,
  };

  let nextSlots = fallbackSlots;
  if (Array.isArray(rp.slots) && rp.slots.length > 0) {
    const loadedSlots = rp.slots.slice(0, MAX_COMPARISON_SLOTS).map((s, idx) => {
      // Preserve explicit per-Slot override when it differs from Run-wide default;
      // slots matching Run-wide inherit (null) so toggling Run-wide stays natural.
      const slotOverride =
        typeof s.apply_trigger_words === "boolean" &&
        s.apply_trigger_words !== runApplyTriggerWords
          ? s.apply_trigger_words
          : null;
      return buildSlotRecord(
        {
          slot_index: idx,
          base_model_id: s.base_model_id,
          adapters: s.adapters || [],
          apply_trigger_words: slotOverride,
          label: s.label,
        },
        registry,
        runApplyTriggerWords
      );
    });

    // Keep reloaded Compare above the 2-Slot minimum even when reloading a 1-Slot [Partial] Run
    if (loadedSlots.length < MIN_COMPARISON_SLOTS) {
      const baseModelId =
        loadedSlots[0]?.base_model_id || registry?.base_models?.[0]?.id || "sdxl-base-1.0";
      const usedAdapterIds = new Set(
        loadedSlots.flatMap((slot) => (slot.adapters || []).map((a) => a.adapter_id))
      );
      const nextAdapter = (registry?.style_adapters || []).find(
        (a) => a.base_model_id === baseModelId && !usedAdapterIds.has(a.id)
      );
      const extraAdapters = nextAdapter
        ? [{ adapter_id: nextAdapter.id, strength: nextAdapter.default_strength ?? 0.8 }]
        : [];
      loadedSlots.push(
        buildSlotRecord(
          {
            slot_index: loadedSlots.length,
            base_model_id: baseModelId,
            adapters: extraAdapters,
            apply_trigger_words: null,
          },
          registry,
          runApplyTriggerWords
        )
      );
    }
    nextSlots = loadedSlots;
  }

  const comparisonSlots = (runDetail?.slots || []).map((s, idx) => ({
    slot_index: s.slot_index ?? idx,
    label: s.label,
    caption: s.caption,
    image_url: s.image_url,
    strip_url: s.strip_url || null,
    elapsed_seconds: s.elapsed_seconds,
    worker_label: s.worker_label || null,
    adapters: cloneAdapters(s.adapters),
    base_model_id: s.base_model_id,
    apply_trigger_words:
      typeof s.apply_trigger_words === "boolean" ? s.apply_trigger_words : runApplyTriggerWords,
    status: s.image_url ? "done" : "error",
  }));

  const displayOrder =
    runDetail?.blind_state?.display_order?.length === comparisonSlots.length
      ? [...runDetail.blind_state.display_order]
      : comparisonSlots.map((_, i) => i);

  const anonymousLabels =
    runDetail?.blind_state?.anonymous_labels?.length === comparisonSlots.length
      ? [...runDetail.blind_state.anonymous_labels]
      : comparisonSlots.map((_, i) => formatAnonymousSlotLabel(i));

  const activeComparison = {
    sourceRunId: runDetail?.run_id || null,
    sourceTitle: runDetail?.title || "",
    sourceOrigin: runDetail?.origin || "local",
    isReloaded: true,
    partial: false,
    status: "completed",
    prompt: rp.prompt || runDetail?.title || "",
    params: {
      seed: nextParams.seed,
      steps: nextParams.steps,
      guidance_scale: nextParams.guidance_scale,
      resolution: nextParams.resolution,
      capture_strip: nextParams.capture_strip,
      apply_trigger_words: nextParams.apply_trigger_words,
    },
    createdAt: runDetail?.created_at || null,
    blindEnabled,
    revealed: Boolean(runDetail?.blind_state?.revealed ?? !blindEnabled),
    winnerIndex: runDetail?.blind_state?.winner_slot_index ?? null,
    winnerLabel: runDetail?.blind_state?.winner_anonymous_label ?? null,
    tieSelected: Boolean(runDetail?.blind_state?.tie),
    displayOrder,
    anonymousLabels,
    slots: comparisonSlots,
  };

  return {
    params: nextParams,
    slots: nextSlots,
    activeComparison,
  };
}

/* ============================================================================
 * NDJSON STREAM REDUCER (ALL 6 EVENTS, ZERO BLIND LEAKS)
 * ========================================================================== */

export function reduceCompareStreamEvent(
  comparison,
  evt,
  { mode = "local", nowIso = () => new Date().toISOString() } = {}
) {
  const noOp = {
    comparison,
    notice: null,
    toast: null,
    render: false,
    effects: { runSaved: null, refreshWorkers: false },
  };

  if (!evt || !evt.event) return noOp;

  if (evt.event === "plan" && evt.plan) {
    const plan = evt.plan;
    const bs = plan.blind_state || {};
    const blindEnabled = Boolean(bs.enabled);
    const runApplyTriggerWords = plan.apply_trigger_words !== false;
    const slots = (plan.slots || []).map((s) => ({
      slot_index: s.slot_index,
      label: s.label,
      base_model_id: s.base_model_id,
      adapters: cloneAdapters(s.adapters),
      apply_trigger_words:
        typeof s.apply_trigger_words === "boolean" ? s.apply_trigger_words : runApplyTriggerWords,
      image_url: null,
      strip_url: null,
      elapsed_seconds: null,
      worker_label: null,
      error: null,
      status: "queued",
    }));

    const nextComparison = {
      sourceRunId: null,
      sourceTitle: plan.title,
      sourceOrigin: "local",
      executionMode: plan.mode || mode,
      isReloaded: false,
      partial: false,
      status: "running",
      prompt: plan.prompt,
      params: {
        seed: plan.seed,
        steps: plan.steps,
        guidance_scale: plan.guidance_scale,
        resolution: plan.resolution,
        capture_strip: Boolean(plan.capture_strip),
        apply_trigger_words: runApplyTriggerWords,
      },
      createdAt: nowIso(),
      blindEnabled,
      revealed: Boolean(bs.revealed ?? !blindEnabled),
      winnerIndex: null,
      winnerLabel: null,
      tieSelected: false,
      failovers: [],
      displayOrder:
        bs.display_order?.length === slots.length ? [...bs.display_order] : slots.map((_, i) => i),
      anonymousLabels:
        bs.anonymous_labels?.length === slots.length
          ? [...bs.anonymous_labels]
          : slots.map((_, i) => formatAnonymousSlotLabel(i)),
      slots,
    };

    return {
      comparison: nextComparison,
      notice: null,
      toast: null,
      render: true,
      effects: { runSaved: null, refreshWorkers: false },
    };
  }

  if (!comparison) return noOp;

  if (evt.event === "worker_failover") {
    const slotTag = getSlotLabelForNotice(comparison, evt.slot_index);
    const noticeMsg =
      `${slotTag}: ${evt.from_worker_label} disconnected ` +
      `(${evt.reason}) — automatically failed over to ${evt.to_worker_label}.`;
    const nextComparison = {
      ...comparison,
      failovers: [...(comparison.failovers || []), evt],
    };
    return {
      comparison: nextComparison,
      notice: {
        kind: "warning",
        title: `Worker Failover → ${evt.to_worker_label}`,
        detail: noticeMsg,
        showWorkerAction: true,
      },
      toast: `Failed over to ${evt.to_worker_label} (completed Slots preserved).`,
      render: false,
      effects: { runSaved: null, refreshWorkers: true },
    };
  }

  if (evt.event === "slot_started") {
    let matched = false;
    const nextSlots = comparison.slots.map((slot) => {
      if (slot.slot_index !== evt.slot_index) return slot;
      matched = true;
      return { ...slot, status: "generating" };
    });
    if (!matched) return noOp;
    return {
      comparison: { ...comparison, slots: nextSlots },
      notice: null,
      toast: null,
      render: true,
      effects: { runSaved: null, refreshWorkers: false },
    };
  }

  if (evt.event === "slot_completed") {
    let matched = false;
    const nextSlots = comparison.slots.map((slot) => {
      if (slot.slot_index !== evt.slot_index) return slot;
      matched = true;
      return {
        ...slot,
        status: evt.error ? "error" : "done",
        image_url: evt.image_data_url || slot.image_url,
        strip_url: evt.strip_data_url || null,
        elapsed_seconds: evt.elapsed_seconds ?? null,
        worker_label: evt.worker_label || null,
        error: evt.error || null,
      };
    });
    if (!matched) return noOp;
    return {
      comparison: { ...comparison, slots: nextSlots },
      notice: null,
      toast: null,
      render: true,
      effects: { runSaved: null, refreshWorkers: false },
    };
  }

  if (evt.event === "run_saved" && evt.run) {
    const run = evt.run;
    const isPartial = Boolean(evt.partial);
    const persistedByIndex = new Map(
      (Array.isArray(run.slots) ? run.slots : []).map((s) => [s.slot_index, s])
    );

    const nextSlots = comparison.slots.map((slot) => {
      const persisted = persistedByIndex.get(slot.slot_index);
      if (!persisted) return slot;
      return {
        ...slot,
        label: persisted.label,
        caption: persisted.caption,
        image_url: persisted.image_url || slot.image_url,
        strip_url: persisted.strip_url || slot.strip_url,
        elapsed_seconds: persisted.elapsed_seconds,
        worker_label: persisted.worker_label,
        apply_trigger_words:
          typeof persisted.apply_trigger_words === "boolean"
            ? persisted.apply_trigger_words
            : slot.apply_trigger_words,
        status: "done",
      };
    });

    const nextComparison = {
      ...comparison,
      sourceRunId: run.run_id,
      sourceTitle: run.title,
      sourceOrigin: run.origin || "local",
      createdAt: run.created_at || comparison.createdAt,
      partial: isPartial,
      status: isPartial ? "partial" : "completed",
      slots: nextSlots,
    };

    let toast = null;
    if (!isPartial) {
      toast = nextComparison.blindEnabled
        ? "Blind Comparison ready — pick a preferred pane or click Reveal."
        : `Comparison saved (${nextComparison.slots.length} Slots) to Runs Gallery.`;
    }

    return {
      comparison: nextComparison,
      notice: null,
      toast,
      render: true,
      effects: { runSaved: run, refreshWorkers: true },
    };
  }

  if (evt.event === "error") {
    const failedIdx = evt.failed_slot_index;
    const nextSlots = comparison.slots.map((slot) => {
      if (slot.status === "done") return slot;
      if (
        (failedIdx != null && slot.slot_index === failedIdx) ||
        slot.status === "generating"
      ) {
        return { ...slot, status: "error", error: evt.detail || "Worker failed" };
      }
      if (slot.status === "queued") {
        return { ...slot, status: "error", error: "Skipped after interruption" };
      }
      return slot;
    });

    const completedCount =
      evt.completed_slots ?? nextSlots.filter((s) => s.status === "done").length;
    const totalCount = evt.total_slots ?? nextSlots.length;
    const savedRunId = evt.saved_run_id || comparison.sourceRunId;
    const partialSaved = Boolean(evt.partial_saved || (completedCount > 0 && savedRunId));

    const nextComparison = {
      ...comparison,
      partial: partialSaved,
      status: partialSaved ? "partial" : "error",
      slots: nextSlots,
    };

    const effectiveFailedIndex = failedIdx != null ? Number(failedIdx) : completedCount;
    const failedLabel = getSlotLabelForNotice(nextComparison, effectiveFailedIndex);
    const title = partialSaved
      ? `${failedLabel} failed — ${completedCount}/${totalCount} completed Slot${completedCount === 1 ? "" : "s"} saved`
      : "Comparison generation interrupted";
    const baseDetail = evt.detail || "An adapter error occurred while generating Slots.";
    const detail = partialSaved
      ? `${baseDetail} · Completed Slot${completedCount === 1 ? "" : "s"} kept visible and saved to Runs Gallery (${savedRunId}).`
      : baseDetail;

    return {
      comparison: nextComparison,
      notice: {
        kind: "error",
        title,
        detail,
        showWorkerAction: mode !== "mock",
      },
      toast: partialSaved
        ? `${failedLabel} failed — ${completedCount}/${totalCount} completed Slot(s) saved.`
        : null,
      render: true,
      effects: { runSaved: null, refreshWorkers: true },
    };
  }

  return noOp;
}

/* ============================================================================
 * BLIND MODE TRANSITIONS & MASKED PRESENTATION
 * ========================================================================== */

export function applyBlindVote(comparison, { slotIndex, anonymousLabel = null }) {
  if (
    !comparison ||
    !comparison.blindEnabled ||
    comparison.revealed ||
    comparison.status === "running"
  ) {
    return { changed: false, comparison, payload: null, toast: null };
  }
  const targetSlot = (comparison.slots || []).find((s) => s.slot_index === slotIndex);
  if (!targetSlot || targetSlot.status !== "done" || !targetSlot.image_url) {
    return { changed: false, comparison, payload: null, toast: null };
  }

  const displayIdx = Array.isArray(comparison.displayOrder)
    ? comparison.displayOrder.indexOf(slotIndex)
    : -1;
  const resolvedLabel =
    anonymousLabel || (displayIdx >= 0 ? getAnonymousLabel(comparison, displayIdx) : null);

  const nextComparison = {
    ...comparison,
    winnerIndex: slotIndex,
    winnerLabel: resolvedLabel,
    tieSelected: false,
  };
  return {
    changed: true,
    comparison: nextComparison,
    payload: { winner_anonymous_label: resolvedLabel, winner_slot_index: slotIndex },
    toast: `Picked ${resolvedLabel} (labels stay hidden until Reveal).`,
  };
}

export function applyBlindTie(comparison) {
  if (
    !comparison ||
    !comparison.blindEnabled ||
    comparison.revealed ||
    comparison.status === "running"
  ) {
    return { changed: false, comparison, payload: null, toast: null };
  }
  const nextComparison = {
    ...comparison,
    winnerIndex: null,
    winnerLabel: null,
    tieSelected: true,
  };
  return {
    changed: true,
    comparison: nextComparison,
    payload: { tie: true },
    toast: "Marked Blind Comparison as Tie.",
  };
}

export function applyBlindReveal(comparison) {
  if (
    !comparison ||
    !comparison.blindEnabled ||
    comparison.revealed ||
    comparison.status === "running"
  ) {
    return { changed: false, comparison, payload: null, toast: null };
  }
  const nextComparison = {
    ...comparison,
    revealed: true,
  };
  const payload = { reveal: true };
  if (nextComparison.tieSelected) {
    payload.tie = true;
  } else if (nextComparison.winnerLabel) {
    payload.winner_anonymous_label = nextComparison.winnerLabel;
  }
  return {
    changed: true,
    comparison: nextComparison,
    payload,
    toast: "Revealed true Slot identities & saved to Run manifest.",
  };
}

export function reconcileBlindStateFromServer(comparison, blindState) {
  if (!comparison || !blindState) return comparison;
  return {
    ...comparison,
    revealed: Boolean(blindState.revealed),
    winnerIndex: blindState.winner_slot_index ?? null,
    winnerLabel: blindState.winner_anonymous_label ?? null,
    tieSelected: Boolean(blindState.tie),
  };
}

/**
 * Derive safe display presentation for a rendered arena pane.
 * When Blind Mode is active and unrevealed, guarantees real Slot labels,
 * adapter specs, and trigger-word overrides are completely hidden.
 */
export function getVisibleSlotPresentation(comparison, slot, displayIdx) {
  const isBlindMasked = Boolean(comparison?.blindEnabled && !comparison?.revealed);
  const anonLabel = getAnonymousLabel(comparison, displayIdx);
  const isWinner =
    Boolean(comparison?.blindEnabled) &&
    comparison.winnerIndex !== null &&
    comparison.winnerIndex === slot.slot_index;

  if (isBlindMasked) {
    return {
      isBlindMasked: true,
      anonLabel,
      title: anonLabel,
      specSummary: null,
      triggerStatusText: null,
      lightboxCaption: anonLabel,
      stripCaption: `${anonLabel} · Denoising progression`,
      isWinner,
    };
  }

  const baseSpec =
    slot.adapters && slot.adapters.length
      ? slot.adapters.map((a) => `${a.adapter_id} @ ${formatStrength(a.strength)}`).join(" + ")
      : slot.base_model_id || "Base Model";

  const hasAdapters = Boolean(slot.adapters && slot.adapters.length);
  const triggersOff = hasAdapters && slot.apply_trigger_words === false;
  const triggerStatusText = triggersOff ? "Triggers off" : null;
  const specSummary = triggersOff ? `${baseSpec} · triggers off` : baseSpec;

  return {
    isBlindMasked: false,
    anonLabel,
    title: slot.label,
    specSummary,
    triggerStatusText,
    lightboxCaption: slot.caption || slot.label,
    stripCaption: `${slot.label} · Denoising progression`,
    isWinner,
  };
}
