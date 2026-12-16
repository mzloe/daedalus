/**
 * Compare Workspace:
 * - Active Slot Pills bar + anchored Slot Editor popover (bare Base, 1 adapter, 2-adapter blend,
 *   and per-Slot trigger-word override)
 * - Odysseus hero state vs. docked live streaming Compare Arena
 * - Unified Prompt Composer + Parameters popover + Blind Mode (ADR-0004) Vote / Tie / Reveal
 * - Denoising Progression Strips + Lightbox zoom + automatic Runs persistence
 */

import { streamComparisonRun, updateComparisonBlind } from "./api.js";
import {
  addSlot,
  applyBlindReveal,
  applyBlindTie,
  applyBlindVote,
  buildComparisonRequestPayload,
  buildReloadedCompareState,
  getVisibleSlotPresentation,
  MAX_COMPARISON_SLOTS,
  recomputeSlotLabels,
  reconcileBlindStateFromServer,
  reduceCompareStreamEvent,
  removeSlot,
  resolveSlotEffectiveTriggerWords,
  setSlotTriggerWords,
  shuffleSlots,
  updateSlot,
} from "./compare-model.js";
import {
  bindSdxlComposerControls,
  positionAnchoredPopover,
  renderStarterPromptChips,
  syncSdxlComposerControls,
} from "./composer-controls.js";
import {
  buildAdapterOptionsHtml,
  emit,
  escapeHtml,
  EVENTS,
  hasConfiguredRemoteWorkers,
  on,
  shortAdapterName,
  showToast,
  state,
} from "./state.js";
import {
  copyTextWithFeedback,
  createLightboxRegistry,
  evaluateCompareGuard,
  getSlotTriggerWords,
  renderDenoisingStripsHtml,
  renderNoticeBanner,
} from "./ui-helpers.js";
import { openLightbox } from "./workspaces.js";

const COMPARE_COMPOSER_IDS = Object.freeze({
  prompt: "composer-prompt",
  negativePrompt: "param-negative-prompt",
  seed: "param-seed",
  seedRandom: "param-seed-random",
  steps: "param-steps",
  stepsValue: "param-steps-value",
  cfg: "param-cfg",
  cfgValue: "param-cfg-value",
  resolutionGroup: "param-resolution",
  captureStrip: "param-denoising-strip",
  triggerWords: "composer-trigger-words",
  summary: "composer-params-summary",
  submit: "composer-submit",
  settingsBtn: "composer-settings-btn",
  settingsPopover: "composer-settings-popover",
  closeSettingsBtn: "close-settings-btn",
});

let compareNotice = null; // { kind: "info" | "warning" | "error", title, detail, showWorkerAction }
let activeAbortController = null;

/* ============================================================================
 * INLINE NOTICE BANNER (e.g., Local CPU guidance or validation feedback)
 * ========================================================================== */

function setCompareNotice(notice) {
  compareNotice = notice;
  renderCompareNotice();
}

export function handleCompareWorkerPoolUpdated() {
  if (hasConfiguredRemoteWorkers() && compareNotice?.isUnavailableNotice) {
    setCompareNotice(null);
  }
}

export function renderCompareNotice() {
  const el = document.getElementById("compare-notice-banner");
  if (!compareNotice) {
    renderNoticeBanner(el, null);
    return;
  }

  const actions = compareNotice.showWorkerAction
    ? [
        {
          id: "compare-notice-worker-btn",
          label: "Worker Pool",
          onClick: () => emit(EVENTS.OPEN_WORKER_MODAL),
        },
      ]
    : [];

  renderNoticeBanner(el, {
    kind: compareNotice.kind || "warning",
    title: compareNotice.title,
    detail: compareNotice.detail,
    actions,
    dismissId: "compare-notice-dismiss",
    onDismiss: () => setCompareNotice(null),
  });
}

/* ============================================================================
 * HEADER SLOT PILLS & SLOT EDITOR POPOVER
 * ========================================================================== */

export function renderSlotBar() {
  const bar = document.getElementById("header-slot-bar");
  const countEl = document.getElementById("composer-slot-count");
  if (!bar) return;

  const canQuickRemove = state.slots.length > 2;
  bar.innerHTML = state.slots
    .map((slot, idx) => {
      const isEditing = state.editingSlotIndex === idx;
      const divider =
        idx > 0 ? `<span class="compare-vs-divider" aria-hidden="true">vs</span>` : "";
      const removeHtml = canQuickRemove
        ? `<span class="slot-inline-remove" role="button" tabindex="0" data-slot-remove="${idx}" title="Remove ${escapeHtml(slot.label)}" aria-label="Remove ${escapeHtml(slot.label)}">×</span>`
        : "";
      return `
        ${divider}
        <button
          class="slot-pill compare-model-tab ${isEditing ? "is-editing" : ""}"
          type="button"
          data-slot-index="${idx}"
          title="Click to configure Slot ${idx + 1}"
        >
          <span class="slot-pill-label">${escapeHtml(slot.label)}</span>
          <span class="slot-pill-chevron" aria-hidden="true">
            <svg viewBox="0 0 12 12" width="10" height="10" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
              <polyline points="3 4.5 6 7.5 9 4.5" />
            </svg>
          </span>
          ${removeHtml}
        </button>
      `;
    })
    .join("");

  bar.querySelectorAll(".slot-pill").forEach((btn) => {
    btn.addEventListener("click", (evt) => {
      const removeTarget = evt.target.closest?.("[data-slot-remove]");
      if (removeTarget) {
        evt.stopPropagation();
        const rmIdx = Number(removeTarget.dataset.slotRemove);
        const result = removeSlot(state.slots, rmIdx, {
          editingSlotIndex: state.editingSlotIndex,
        });
        if (result.ok) {
          const closedEditor = state.editingSlotIndex === rmIdx;
          state.slots = result.slots;
          state.editingSlotIndex = result.editingSlotIndex;
          if (closedEditor) {
            closeSlotEditor();
          } else {
            renderSlotBar();
          }
        }
        return;
      }
      evt.stopPropagation();
      const idx = Number(btn.dataset.slotIndex);
      if (state.editingSlotIndex === idx) {
        closeSlotEditor();
      } else {
        openSlotEditor(idx, btn);
      }
    });
  });

  if (countEl) {
    countEl.textContent = `${state.slots.length} slot${state.slots.length === 1 ? "" : "s"}`;
  }
  const addBtn = document.getElementById("add-slot-btn");
  if (addBtn) {
    const atMax = state.slots.length >= MAX_COMPARISON_SLOTS;
    addBtn.disabled = atMax;
    addBtn.title = atMax ? `Maximum ${MAX_COMPARISON_SLOTS} Slots` : "Add Comparison Slot";
  }
}

export function closeSlotEditor() {
  state.editingSlotIndex = null;
  const pop = document.getElementById("slot-editor-popover");
  if (pop) pop.hidden = true;
  renderSlotBar();
}

function openSlotEditor(slotIndex, anchorEl) {
  const slot = state.slots[slotIndex];
  const pop = document.getElementById("slot-editor-popover");
  const titleEl = document.getElementById("slot-editor-title");
  const body = document.getElementById("slot-editor-body");
  if (!slot || !pop || !body) return;

  // Capture anchor rect BEFORE renderSlotBar() replaces the pill DOM nodes.
  const rect = anchorEl.getBoundingClientRect();

  state.editingSlotIndex = slotIndex;
  renderSlotBar();

  if (titleEl) titleEl.textContent = `Configure Slot ${slotIndex + 1}`;

  const renderEditorFields = () => {
    const current = state.slots[slotIndex];
    if (!current) return;

    const compatibleAdapters = state.registry.style_adapters.filter(
      (ad) => ad.base_model_id === current.base_model_id
    );
    const primary = current.adapters[0] || { adapter_id: "", strength: 0.8 };
    const secondary = current.adapters[1] || { adapter_id: "", strength: 0.5 };
    const runApplyTriggers = state.params.apply_trigger_words !== false;
    const triggerWords = getSlotTriggerWords(current.adapters, state.registry);
    const effectiveTriggers = resolveSlotEffectiveTriggerWords(current, runApplyTriggers);

    const baseOptions = state.registry.base_models
      .map(
        (bm) =>
          `<option value="${escapeHtml(bm.id)}" ${bm.id === current.base_model_id ? "selected" : ""}>${escapeHtml(bm.name)}</option>`
      )
      .join("");

    const quickPresetButtons = [
      `<button class="slot-preset-chip ${!primary.adapter_id ? "is-active" : ""}" type="button" data-quick-adapter="" data-quick-strength="0.8">Base Only</button>`,
      ...compatibleAdapters.map((ad) => {
        const short = shortAdapterName(ad);
        const isActive = primary.adapter_id === ad.id && !secondary.adapter_id;
        return `<button class="slot-preset-chip ${isActive ? "is-active" : ""}" type="button" data-quick-adapter="${escapeHtml(ad.id)}" data-quick-strength="${escapeHtml(ad.default_strength ?? 0.8)}">${escapeHtml(short)}</button>`;
      }),
    ].join("");

    const showBaseSelect = state.registry.base_models.length > 1;
    const blendOpen = Boolean(secondary.adapter_id);

    let triggerToggleHtml = "";
    if (triggerWords.length > 0) {
      const wordsPreview = triggerWords.join(", ");
      const isOverride = typeof current.apply_trigger_words === "boolean";
      const subText = isOverride
        ? effectiveTriggers
          ? `Slot override: On (${wordsPreview})`
          : `Slot override: Off (raw prompt without ${wordsPreview})`
        : `Inheriting Run setting (${runApplyTriggers ? "On" : "Off"}) · ${wordsPreview}`;
      triggerToggleHtml = `
        <label class="toggle-row" for="slot-popover-trigger-toggle">
          <div>
            <div class="toggle-title">Apply Style Adapter trigger words</div>
            <div class="toggle-sub">${escapeHtml(subText)}</div>
          </div>
          <input
            id="slot-popover-trigger-toggle"
            class="switch-input"
            type="checkbox"
            ${effectiveTriggers ? "checked" : ""}
          />
        </label>
      `;
    }

    body.innerHTML = `
      <div class="field-block">
        <span class="field-label">Quick Style Preset</span>
        <div class="slot-preset-row">${quickPresetButtons}</div>
      </div>

      <label class="field-block" ${showBaseSelect ? "" : 'style="display:none;"'}>
        <span class="field-label">Base Model</span>
        <select id="slot-edit-base" class="field-select">${baseOptions}</select>
      </label>

      <div class="field-block">
        <span class="field-label">Primary Style Adapter</span>
        <select id="slot-edit-adapter-1" class="field-select">${buildAdapterOptionsHtml(compatibleAdapters, primary.adapter_id, secondary.adapter_id)}</select>
        <div class="field-label-row" style="margin-top:4px;${primary.adapter_id ? "" : "opacity:0.48;"}">
          <span>Strength (0.0 – 1.0)</span>
          <span id="slot-edit-strength-1-val" class="mono value-pill">${primary.adapter_id ? Number(primary.strength).toFixed(2) : "Off"}</span>
        </div>
        <input id="slot-edit-strength-1" class="field-range" type="range" min="0" max="1" step="0.05" value="${Math.min(1, Math.max(0, Number(primary.strength)))}" ${primary.adapter_id ? "" : "disabled"} />
      </div>

      <details id="slot-blend-details" class="slot-blend-details" ${blendOpen ? "open" : ""}>
        <summary id="slot-blend-toggle" class="slot-blend-summary">
          <span>Secondary Style Adapter (2-Adapter Blend)</span>
          ${secondary.adapter_id ? `<span class="mono value-pill">${Number(secondary.strength).toFixed(2)}</span>` : ""}
        </summary>
        <div class="field-block" style="margin-top:8px;">
          <select id="slot-edit-adapter-2" class="field-select">${buildAdapterOptionsHtml(compatibleAdapters, secondary.adapter_id, primary.adapter_id)}</select>
          <div class="field-label-row" style="margin-top:4px;${secondary.adapter_id ? "" : "opacity:0.48;"}">
            <span>Blend Strength (0.0 – 1.0)</span>
            <span id="slot-edit-strength-2-val" class="mono value-pill">${secondary.adapter_id ? Number(secondary.strength).toFixed(2) : "Off"}</span>
          </div>
          <input id="slot-edit-strength-2" class="field-range" type="range" min="0" max="1" step="0.05" value="${Math.min(1, Math.max(0, Number(secondary.strength)))}" ${secondary.adapter_id ? "" : "disabled"} />
        </div>
      </details>

      ${triggerToggleHtml}

      <div class="popover-footer-actions">
        ${
          state.slots.length > 2
            ? `<button id="slot-edit-remove" class="danger-btn-sm" type="button">Remove Slot</button>`
            : `<span class="section-hint">Compare requires 2+ Slots</span>`
        }
        <button id="slot-edit-done" class="ghost-btn-sm" type="button">Done</button>
      </div>
    `;

    body.querySelectorAll("[data-quick-adapter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const adId = btn.dataset.quickAdapter || "";
        const adStr = Number(btn.dataset.quickStrength || 0.8);
        const nextAdapters = adId ? [{ adapter_id: adId, strength: adStr }] : [];
        state.slots = updateSlot(
          state.slots,
          slotIndex,
          { base_model_id: current.base_model_id, adapters: nextAdapters },
          state.registry,
          { defaultApplyTriggerWords: state.params.apply_trigger_words !== false }
        );
        renderSlotBar();
        renderEditorFields();
      });
    });

    const applyChanges = ({ rebuildSelects = false } = {}) => {
      const baseModelId = body.querySelector("#slot-edit-base")?.value || current.base_model_id;
      const a1Id = body.querySelector("#slot-edit-adapter-1")?.value || "";
      const a1Str = Number(body.querySelector("#slot-edit-strength-1")?.value ?? 0.8);
      const a2Id = body.querySelector("#slot-edit-adapter-2")?.value || "";
      const a2Str = Number(body.querySelector("#slot-edit-strength-2")?.value ?? 0.5);

      const adapters = [];
      if (a1Id) adapters.push({ adapter_id: a1Id, strength: a1Str });
      if (a2Id) adapters.push({ adapter_id: a2Id, strength: a2Str });

      state.slots = updateSlot(
        state.slots,
        slotIndex,
        { base_model_id: baseModelId, adapters },
        state.registry,
        { defaultApplyTriggerWords: state.params.apply_trigger_words !== false }
      );
      renderSlotBar();
      if (rebuildSelects) {
        renderEditorFields();
      }
    };

    body.querySelector("#slot-edit-base")?.addEventListener("change", () =>
      applyChanges({ rebuildSelects: true })
    );
    body.querySelector("#slot-edit-adapter-1")?.addEventListener("change", () =>
      applyChanges({ rebuildSelects: true })
    );
    body.querySelector("#slot-edit-adapter-2")?.addEventListener("change", () =>
      applyChanges({ rebuildSelects: true })
    );

    const s1 = body.querySelector("#slot-edit-strength-1");
    const s1Val = body.querySelector("#slot-edit-strength-1-val");
    s1?.addEventListener("input", () => {
      if (s1Val) s1Val.textContent = Number(s1.value).toFixed(2);
      applyChanges();
    });

    const s2 = body.querySelector("#slot-edit-strength-2");
    const s2Val = body.querySelector("#slot-edit-strength-2-val");
    s2?.addEventListener("input", () => {
      if (s2Val) s2Val.textContent = Number(s2.value).toFixed(2);
      applyChanges();
    });

    body.querySelector("#slot-popover-trigger-toggle")?.addEventListener("change", (evt) => {
      const checked = Boolean(evt.target.checked);
      const runDefault = state.params.apply_trigger_words !== false;
      const nextOverride = checked === runDefault ? null : checked;
      state.slots = setSlotTriggerWords(state.slots, slotIndex, nextOverride, state.registry, {
        defaultApplyTriggerWords: runDefault,
      });
      renderSlotBar();
      renderEditorFields();
    });

    body.querySelector("#slot-edit-remove")?.addEventListener("click", () => {
      const result = removeSlot(state.slots, slotIndex, {
        editingSlotIndex: state.editingSlotIndex,
      });
      if (!result.ok) return;
      state.slots = result.slots;
      closeSlotEditor();
    });

    body.querySelector("#slot-edit-done")?.addEventListener("click", closeSlotEditor);
  };

  renderEditorFields();

  pop.hidden = false;
  positionAnchoredPopover(pop, rect, { width: 340 });
}

export function addComparisonSlot() {
  const result = addSlot(state.slots, state.registry, {
    maxSlots: MAX_COMPARISON_SLOTS,
    defaultApplyTriggerWords: state.params.apply_trigger_words !== false,
  });
  if (!result.ok) {
    showToast(result.reason || `Maximum ${MAX_COMPARISON_SLOTS} Slots per Comparison.`);
    return;
  }
  state.slots = result.slots;
  renderSlotBar();
  showToast(`Added Slot ${state.slots.length}: ${result.addedSlot.label}`);
}

export function shuffleActiveSlots() {
  if (state.slots.length < 2) return;
  state.slots = shuffleSlots(state.slots);
  renderSlotBar();
  showToast("Shuffled active Comparison Slots.");
}

/* ============================================================================
 * COMPOSER & PARAMETERS POPOVER
 * ========================================================================== */

export function syncComposerControls() {
  const p = state.params;

  syncSdxlComposerControls(COMPARE_COMPOSER_IDS, p, {
    running: state.compareRunning,
  });

  // Sync both Blind Mode toggles
  const heroBlind = document.getElementById("composer-blind-toggle");
  const pillBlind = document.getElementById("composer-blind-pill");
  [heroBlind, pillBlind].forEach((el) => {
    if (!el) return;
    el.classList.toggle("is-active", Boolean(p.blind_mode));
    el.setAttribute("aria-pressed", String(Boolean(p.blind_mode)));
  });
  const heroBlindText = heroBlind?.querySelector(".blind-toggle-text");
  if (heroBlindText) {
    heroBlindText.textContent = p.blind_mode ? "Blind Mode · On" : "Blind Mode";
  }
}

export function setSettingsPopoverOpen(isOpen) {
  const pop = document.getElementById("composer-settings-popover");
  const btn = document.getElementById("composer-settings-btn");
  if (!pop || !btn) return;
  pop.hidden = !isOpen;
  btn.classList.toggle("is-active", isOpen);
  btn.setAttribute("aria-expanded", String(isOpen));
}

export function renderStarterChips() {
  renderStarterPromptChips("compare-starter-chips", state.starterPrompts, {
    dataAttr: "starterIdx",
    dataAttrHtml: "data-starter-idx",
    onSelect: (starter) => {
      state.params.prompt = starter.prompt;
      syncComposerControls();
      document.getElementById("composer-prompt")?.focus();
    },
  });
}

/* ============================================================================
 * COMPARE VIEW (HERO vs LIVE STREAMING DOCKED ARENA)
 * ========================================================================== */

export function resetCompareToHero() {
  if (activeAbortController) {
    activeAbortController.abort();
    activeAbortController = null;
  }
  state.compareRunning = false;
  state.activeComparison = null;
  state.params.prompt = "";
  setCompareNotice(null);
  setSettingsPopoverOpen(false);
  closeSlotEditor();
  syncComposerControls();
  renderCompareView();
}

export function reloadRunIntoCompare(runDetail) {
  const reloaded = buildReloadedCompareState(runDetail, state.registry, state.slots);
  state.params = { ...state.params, ...reloaded.params };
  state.slots = reloaded.slots;
  state.activeComparison = reloaded.activeComparison;

  setCompareNotice(null);
  renderSlotBar();
  syncComposerControls();
  renderCompareView();
}

async function submitComparisonRun() {
  if (state.compareRunning) return;

  const prompt = state.params.prompt.trim();
  if (!prompt) {
    showToast("Enter a prompt to compare across your active Slots.");
    document.getElementById("composer-prompt")?.focus();
    return;
  }
  const guardNotice = evaluateCompareGuard({
    mode: state.mode,
    slotCount: state.slots.length,
    hasConfiguredWorkers: hasConfiguredRemoteWorkers(),
  });
  if (guardNotice) {
    setCompareNotice(guardNotice);
    return;
  }

  setCompareNotice(null);
  setSettingsPopoverOpen(false);
  closeSlotEditor();

  const requestPayload = buildComparisonRequestPayload(state.params, state.slots);

  state.compareRunning = true;
  activeAbortController = new AbortController();
  syncComposerControls();

  try {
    await streamComparisonRun(requestPayload, {
      signal: activeAbortController.signal,
      onEvent: (evt) => handleStreamEvent(evt),
    });
  } catch (err) {
    if (err.name === "AbortError") {
      return;
    }
    if (err.status === 503) {
      setCompareNotice({
        kind: "warning",
        title: "Live SDXL inference requires Mock mode or a remote GPU Worker",
        detail: err.detail || err.message,
        showWorkerAction: true,
        isUnavailableNotice: true,
      });
    } else {
      setCompareNotice({
        kind: "error",
        title: "Could not start Comparison",
        detail: err.detail || err.message || "Unexpected error starting Comparison.",
        showWorkerAction: false,
      });
      showToast(err.detail || err.message || "Comparison failed.");
    }
  } finally {
    state.compareRunning = false;
    activeAbortController = null;
    syncComposerControls();
  }
}

function handleStreamEvent(evt) {
  const reduced = reduceCompareStreamEvent(state.activeComparison, evt, { mode: state.mode });
  state.activeComparison = reduced.comparison;

  if (reduced.notice) {
    setCompareNotice(reduced.notice);
  }
  if (reduced.render) {
    renderCompareView();
  }
  if (reduced.effects.runSaved) {
    emit(EVENTS.RUN_SAVED, { run: reduced.effects.runSaved });
  }
  if (reduced.effects.refreshWorkers) {
    emit(EVENTS.WORKERS_REFRESH_REQUESTED);
  }
  if (reduced.toast) {
    showToast(reduced.toast);
  }
}

async function persistBlindUpdate(comparison, payload, toastMessage, prevComparison = null) {
  if (!comparison.sourceRunId || comparison.sourceOrigin !== "local") {
    if (toastMessage) showToast(toastMessage);
    return;
  }
  try {
    const updated = await updateComparisonBlind(comparison.sourceRunId, payload);
    if (updated?.blind_state && state.activeComparison === comparison) {
      state.activeComparison = reconcileBlindStateFromServer(comparison, updated.blind_state);
    }
    renderCompareView();
    emit(EVENTS.RUN_SAVED, { run: updated });
    emit(EVENTS.WORKERS_REFRESH_REQUESTED);
    if (toastMessage) showToast(toastMessage);
  } catch (err) {
    if (prevComparison && state.activeComparison === comparison) {
      state.activeComparison = prevComparison;
      renderCompareView();
    }
    showToast(err.detail || err.message || "Failed to save Blind Mode state.");
  }
}

export function renderCompareView() {
  const section = document.getElementById("view-compare");
  const feed = document.getElementById("compare-feed");
  if (!section || !feed) return;

  renderCompareNotice();

  const comparison = state.activeComparison;
  if (!comparison) {
    section.classList.add("is-hero");
    feed.innerHTML = "";
    return;
  }

  section.classList.remove("is-hero");
  const p = comparison.params || state.params;
  const order =
    comparison.displayOrder?.length === comparison.slots.length
      ? comparison.displayOrder
      : comparison.slots.map((_, i) => i);
  const orderedSlots = order
    .map((slotIdx) => comparison.slots.find((s) => s.slot_index === slotIdx))
    .filter(Boolean);

  const isBlindMasked = Boolean(comparison.blindEnabled && !comparison.revealed);
  const isRunning = comparison.status === "running";
  const doneCount = comparison.slots.filter((s) => s.status === "done").length;

  let metaTag = "";
  if (isRunning) {
    metaTag = comparison.blindEnabled
      ? `Generating Blind Comparison · ${doneCount}/${comparison.slots.length} Slots`
      : `Generating Comparison · ${doneCount}/${comparison.slots.length} Slots`;
  } else if (comparison.status === "partial") {
    metaTag = `Partial Comparison · ${doneCount}/${comparison.slots.length} Slots · Saved`;
  } else if (comparison.isReloaded) {
    metaTag = `Reloaded · ${comparison.sourceTitle}`;
  } else if (comparison.blindEnabled) {
    metaTag = comparison.revealed
      ? `Blind Comparison · Revealed · Saved`
      : `Blind Comparison · Labels Hidden`;
  } else {
    const execMode = (comparison.executionMode || state.mode || "local").toUpperCase();
    metaTag = `Comparison · ${execMode} · Saved`;
  }

  const lightbox = createLightboxRegistry();
  const stripItems = [];

  const panesHtml = orderedSlots
    .map((slot, displayIdx) => {
      const view = getVisibleSlotPresentation(comparison, slot, displayIdx);

      let timing = "";
      if (slot.status === "generating") {
        timing = "Generating…";
      } else if (slot.status === "queued") {
        timing = "Queued";
      } else if (slot.elapsed_seconds != null) {
        timing = `${Number(slot.elapsed_seconds).toFixed(2)}s`;
      }

      const headerSubRow =
        comparison.blindEnabled && comparison.revealed
          ? `
            <div class="arena-pane-subbadges">
              <span class="pane-anon-tag">${escapeHtml(view.anonLabel)}</span>
              ${view.isWinner ? `<span class="pane-winner-tag">★ Winner</span>` : ""}
            </div>
          `
          : "";

      let bodyHtml = "";
      let paneLbIdx = -1;
      if (slot.image_url) {
        paneLbIdx = lightbox.register(slot.image_url, view.lightboxCaption);
        bodyHtml = `
          <div class="arena-pane-body is-image">
            <button
              class="arena-pane-img-btn"
              type="button"
              data-arena-lb="${paneLbIdx}"
              title="Click to inspect in Lightbox"
            >
              <img src="${escapeHtml(slot.image_url)}" alt="${escapeHtml(view.title)}" />
            </button>
          </div>
        `;
      } else {
        const statusText =
          slot.status === "generating"
            ? "Denoising Slot…"
            : slot.status === "error"
              ? slot.error || "Generation failed"
              : "Waiting in sequential queue…";
        bodyHtml = `
          <div class="arena-pane-body is-loading">
            <div class="arena-skeleton ${slot.status === "generating" ? "is-active" : ""}">
              <span class="arena-skeleton-label mono">${escapeHtml(statusText)}</span>
            </div>
          </div>
        `;
      }

      let footerHtml = "";
      if (view.isBlindMasked) {
        const canVote = !isRunning && slot.status === "done" && Boolean(slot.image_url);
        footerHtml = `
          <div class="arena-pane-footer">
            <button
              id="arena-vote-btn-${displayIdx}"
              class="arena-vote-btn ${view.isWinner ? "is-selected" : ""}"
              type="button"
              data-vote-slot="${slot.slot_index}"
              data-vote-label="${escapeHtml(view.anonLabel)}"
              ${canVote ? "" : "disabled"}
            >
              ${
                !canVote && !isRunning
                  ? `${escapeHtml(view.anonLabel)} unavailable`
                  : view.isWinner
                    ? `✓ Picked ${escapeHtml(view.anonLabel)}`
                    : `✓ Vote ${escapeHtml(view.anonLabel)}`
              }
            </button>
          </div>
        `;
      } else if (comparison.blindEnabled && comparison.revealed) {
        footerHtml = `
          <div class="arena-pane-footer is-revealed">
            <span class="arena-revealed-spec mono" title="${escapeHtml(view.specSummary)}">${escapeHtml(view.specSummary)}</span>
            ${view.isWinner ? `<span class="arena-revealed-win mono">Selected Winner</span>` : ""}
          </div>
        `;
      } else {
        footerHtml = `
          <div class="arena-pane-footer is-spec">
            <span class="arena-revealed-spec mono" title="${escapeHtml(view.specSummary)}">${escapeHtml(view.specSummary)}</span>
            ${
              slot.worker_label
                ? `<span class="arena-worker-tag mono" title="Executed on ${escapeHtml(slot.worker_label)}">${escapeHtml(slot.worker_label)}</span>`
                : ""
            }
          </div>
        `;
      }

      if (slot.strip_url) {
        stripItems.push({
          url: slot.strip_url,
          caption: view.stripCaption,
        });
      }

      const paneUtilsHtml = `
        <div class="arena-pane-utils" role="group" aria-label="${escapeHtml(view.title)} actions">
          <button
            class="tile-micro-btn is-icon-only"
            type="button"
            data-pane-copy-seed="${escapeHtml(p.seed)}"
            title="Copy seed (${escapeHtml(p.seed)})"
            aria-label="Copy seed"
          >
            <svg data-copy-icon="true" viewBox="0 0 16 16" width="12" height="12" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <line x1="6" y1="2.8" x2="4.8" y2="13.2" />
              <line x1="11.2" y1="2.8" x2="10" y2="13.2" />
              <line x1="2.8" y1="6" x2="13.2" y2="6" />
              <line x1="2.4" y1="10" x2="12.8" y2="10" />
            </svg>
          </button>
          <button
            class="tile-micro-btn is-icon-only"
            type="button"
            data-pane-copy-prompt="true"
            title="Copy prompt"
            aria-label="Copy prompt"
          >
            <svg data-copy-icon="true" viewBox="0 0 16 16" width="12" height="12" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <rect x="5.5" y="5.5" width="8" height="8" rx="1.4" />
              <path d="M10.5 5.5V3.9A1.4 1.4 0 0 0 9.1 2.5H3.9A1.4 1.4 0 0 0 2.5 3.9v5.2a1.4 1.4 0 0 0 1.4 1.4h1.6" />
            </svg>
          </button>
          ${
            paneLbIdx >= 0
              ? `
                <button
                  class="tile-micro-btn is-icon-only"
                  type="button"
                  data-pane-expand="${paneLbIdx}"
                  title="Expand ${escapeHtml(view.title)} in Lightbox"
                  aria-label="Expand ${escapeHtml(view.title)} in Lightbox"
                >
                  <svg viewBox="0 0 16 16" width="12" height="12" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                    <polyline points="10 2.5 13.5 2.5 13.5 6" />
                    <polyline points="6 13.5 2.5 13.5 2.5 10" />
                    <line x1="13.5" y1="2.5" x2="9.3" y2="6.7" />
                    <line x1="2.5" y1="13.5" x2="6.7" y2="9.3" />
                  </svg>
                </button>
              `
              : ""
          }
        </div>
      `;

      return `
        <div
          class="arena-pane ${comparison.revealed && view.isWinner ? "is-winner" : ""}"
          data-display-index="${displayIdx}"
          data-slot-status="${escapeHtml(slot.status || "done")}"
        >
          <div class="arena-pane-header ${headerSubRow ? "has-subbadges" : ""}">
            <div class="arena-pane-header-top">
              <span class="arena-pane-title" title="${escapeHtml(view.title)}">${escapeHtml(view.title)}</span>
              <div class="arena-pane-header-right">
                <span class="arena-pane-timing tabular-nums">${escapeHtml(timing)}</span>
                ${paneUtilsHtml}
              </div>
            </div>
            ${headerSubRow}
          </div>
          ${bodyHtml}
          ${footerHtml}
        </div>
      `;
    })
    .join("");

  const controlsHtml = `
    <div id="arena-controls-bar" class="arena-controls-bar">
      ${
        comparison.blindEnabled
          ? `
            <button
              id="arena-tie-btn"
              class="arena-action-pill ${comparison.tieSelected ? "is-selected" : ""}"
              type="button"
              ${isRunning || comparison.revealed ? "disabled" : ""}
            >
              Tie
            </button>
            <button
              id="arena-reveal-btn"
              class="arena-action-pill ${comparison.revealed ? "is-revealed-pill" : "is-primary"}"
              type="button"
              ${isRunning || comparison.revealed ? "disabled" : ""}
            >
              ${comparison.revealed ? "✓ Revealed" : "👁 Reveal"}
            </button>
          `
          : ""
      }
      <button id="arena-reset-btn" class="arena-action-pill" type="button">↻ Reset</button>
    </div>
  `;

  // Register denoising strips after Slot images so Lightbox walks Slots then Strips
  const stripEntries = stripItems.map((entry) => ({
    url: entry.url,
    caption: entry.caption,
    dataIndex: lightbox.register(entry.url, entry.caption),
  }));

  const stripsHtml = renderDenoisingStripsHtml(stripEntries, {
    sectionId: "compare-strips-section",
    sectionClass: "compare-strips-section",
    listId: "compare-strips-list",
    title: "Denoising Progression Strips",
    hint: "t=1000 noise → t=0 final · Click any strip to zoom",
    dataAttr: "data-arena-lb",
  });

  feed.innerHTML = `
    <div class="feed-prompt-row">
      <div
        class="feed-prompt-bubble"
        data-reloaded-run-id="${escapeHtml(comparison.sourceRunId || "")}"
        data-blind-masked="${String(isBlindMasked)}"
      >
        <div class="feed-prompt-meta">
          <span>${escapeHtml(metaTag)}</span>
          <span>Seed ${escapeHtml(p.seed)} · ${escapeHtml(p.steps)} steps · CFG ${escapeHtml(p.guidance_scale)} · ${escapeHtml(p.resolution)}px</span>
        </div>
        <div class="feed-prompt-text">${escapeHtml(comparison.prompt)}</div>
      </div>
    </div>

    <div
      id="compare-arena-grid"
      class="arena-grid"
      style="--arena-cols: ${Math.min(Math.max(orderedSlots.length, 2), 4)};"
    >${panesHtml}</div>
    ${controlsHtml}
    ${stripsHtml}
  `;

  // Wire Lightbox triggers across Slot images & denoising strips
  feed.querySelectorAll("[data-arena-lb]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const lbIdx = Number(btn.dataset.arenaLb);
      if (lbIdx >= 0) openLightbox(lightbox.items, lbIdx);
    });
  });

  // Wire per-pane micro-actions (Blind-Mode safe: never leaks hidden Slot identity)
  feed.querySelectorAll("[data-pane-copy-seed]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const seedVal = btn.dataset.paneCopySeed || String(p.seed);
      copyTextWithFeedback(btn, seedVal, `Seed ${seedVal}`);
    });
  });
  feed.querySelectorAll("[data-pane-copy-prompt]").forEach((btn) => {
    btn.addEventListener("click", () => {
      copyTextWithFeedback(btn, comparison.prompt, "Prompt");
    });
  });
  feed.querySelectorAll("[data-pane-expand]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const lbIdx = Number(btn.dataset.paneExpand);
      if (lbIdx >= 0) openLightbox(lightbox.items, lbIdx);
    });
  });

  // Wire Blind Mode Voting, Tie & Reveal
  feed.querySelectorAll("[data-vote-slot]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (btn.disabled) return;
      const slotIndex = Number(btn.dataset.voteSlot);
      const anonLabel = btn.dataset.voteLabel || null;
      const prev = state.activeComparison;
      const transition = applyBlindVote(prev, { slotIndex, anonymousLabel: anonLabel });
      if (!transition.changed) return;
      state.activeComparison = transition.comparison;
      renderCompareView();
      await persistBlindUpdate(transition.comparison, transition.payload, transition.toast, prev);
    });
  });

  feed.querySelector("#arena-tie-btn")?.addEventListener("click", async () => {
    const prev = state.activeComparison;
    const transition = applyBlindTie(prev);
    if (!transition.changed) return;
    state.activeComparison = transition.comparison;
    renderCompareView();
    await persistBlindUpdate(transition.comparison, transition.payload, transition.toast, prev);
  });

  feed.querySelector("#arena-reveal-btn")?.addEventListener("click", async () => {
    const prev = state.activeComparison;
    const transition = applyBlindReveal(prev);
    if (!transition.changed) return;
    state.activeComparison = transition.comparison;
    renderCompareView();
    await persistBlindUpdate(transition.comparison, transition.payload, transition.toast, prev);
  });

  feed.querySelector("#arena-reset-btn")?.addEventListener("click", resetCompareToHero);
}

/* ============================================================================
 * EVENT BINDINGS
 * ========================================================================== */

export function bindCompareEvents() {
  bindSdxlComposerControls(COMPARE_COMPOSER_IDS, () => state.params, {
    onChange: syncComposerControls,
    onSubmit: submitComparisonRun,
    onSetSettingsOpen: setSettingsPopoverOpen,
    onTriggerWordsChange: (enabled) => {
      state.slots = recomputeSlotLabels(state.slots, state.registry, enabled);
      renderSlotBar();
    },
  });

  const toggleBlind = () => {
    state.params.blind_mode = !state.params.blind_mode;
    syncComposerControls();
  };

  document.getElementById("composer-blind-toggle")?.addEventListener("click", toggleBlind);
  document.getElementById("composer-blind-pill")?.addEventListener("click", toggleBlind);

  document.getElementById("add-slot-btn")?.addEventListener("click", addComparisonSlot);
  document.getElementById("header-shuffle-btn")?.addEventListener("click", shuffleActiveSlots);
  document.getElementById("slot-editor-popover")?.addEventListener("click", (evt) => {
    evt.stopPropagation();
  });
  document.getElementById("slot-editor-close")?.addEventListener("click", closeSlotEditor);

  on(EVENTS.WORKERS_CHANGED, handleCompareWorkerPoolUpdated);
}
