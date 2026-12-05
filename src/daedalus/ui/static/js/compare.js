/**
 * Compare Workspace:
 * - Active Slot Pills bar + anchored Slot Editor popover (bare Base, 1 adapter, or 2-adapter blend)
 * - Odysseus hero state vs. docked live streaming Compare Arena
 * - Unified Prompt Composer + Parameters popover + Blind Mode (ADR-0004) Vote / Tie / Reveal
 * - Denoising Progression Strips + Lightbox zoom + automatic Runs persistence
 */

import { streamComparisonRun, updateComparisonBlind } from "./api.js";
import { escapeHtml, showToast, state } from "./state.js";
import { openLightbox } from "./workspaces.js";

function makeAnonymousLabel(displayIdx) {
  if (displayIdx >= 0 && displayIdx < 26) {
    return `Model ${String.fromCharCode(65 + displayIdx)}`;
  }
  return `Model ${displayIdx + 1}`;
}
const MAX_COMPARISON_SLOTS = 6;

let onComparisonSaved = () => {};
let onOpenWorkerModal = () => {};
let onWorkerPoolChanged = () => {};
let compareNotice = null; // { kind: "info" | "warning" | "error", title, detail, showWorkerAction }
let activeAbortController = null;

export function configureCompareCallbacks({
  comparisonSaved,
  openWorkerModal,
  workerPoolChanged,
} = {}) {
  if (comparisonSaved) onComparisonSaved = comparisonSaved;
  if (openWorkerModal) onOpenWorkerModal = openWorkerModal;
  if (workerPoolChanged) onWorkerPoolChanged = workerPoolChanged;
}

function autoSizeTextarea(textarea) {
  if (!textarea) return;
  textarea.style.height = "auto";
  textarea.style.height = `${Math.min(Math.max(textarea.scrollHeight, 52), 180)}px`;
}

function formatStrength(val) {
  return Number(val).toFixed(2).replace(/\.?0+$/, "");
}

function makeSlotLabel(baseModelId, adapters) {
  const base = state.registry.base_models.find((m) => m.id === baseModelId);
  if (!adapters || !adapters.length) {
    if (!base) return baseModelId || "Base";
    return base.architecture === "sdxl" ? "SDXL Base" : base.name;
  }
  const parts = adapters.map((ref) => {
    const adapter = state.registry.style_adapters.find((a) => a.id === ref.adapter_id);
    const rawName = adapter ? adapter.name : ref.adapter_id;
    const lower = rawName.toLowerCase();
    let short = rawName.split(" ")[0];
    if (lower.includes("pokemon")) short = "Pokemon";
    else if (lower.includes("league") || lower.includes("lol")) short = "LoL Splash";
    else if (lower.includes("anime")) short = "Anime";
    return `${short} · ${formatStrength(ref.strength)}`;
  });
  return parts.join(" + ");
}

function getAnonymousLabel(comparison, displayIdx) {
  if (comparison.anonymousLabels && comparison.anonymousLabels[displayIdx]) {
    return comparison.anonymousLabels[displayIdx];
  }
  return makeAnonymousLabel(displayIdx);
}

/* ============================================================================
 * INLINE NOTICE BANNER (e.g., Local CPU guidance or validation feedback)
 * ========================================================================== */

function setCompareNotice(notice) {
  compareNotice = notice;
  renderCompareNotice();
}

export function handleCompareWorkerPoolUpdated() {
  const hasRemoteWorkers =
    (state.workerPool?.total_workers ?? 0) > 0 || (state.workerStatus?.active_workers ?? 0) > 0;
  if (hasRemoteWorkers && compareNotice?.isUnavailableNotice) {
    setCompareNotice(null);
  }
}

export function renderCompareNotice() {
  const el = document.getElementById("compare-notice-banner");
  if (!el) return;
  if (!compareNotice) {
    el.hidden = true;
    el.innerHTML = "";
    return;
  }

  const kindClass = `notice-${compareNotice.kind || "warning"}`;
  el.className = `compare-notice ${kindClass}`;
  el.hidden = false;
  el.innerHTML = `
    <div class="compare-notice-body">
      <div class="compare-notice-title">${escapeHtml(compareNotice.title)}</div>
      <div class="compare-notice-detail">${escapeHtml(compareNotice.detail)}</div>
    </div>
    <div class="compare-notice-actions">
      ${
        compareNotice.showWorkerAction
          ? `<button id="compare-notice-worker-btn" class="ghost-btn-sm" type="button">Worker Pool</button>`
          : ""
      }
      <button id="compare-notice-dismiss" class="icon-btn-sm" type="button" aria-label="Dismiss notice">
        <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round">
          <line x1="4" y1="4" x2="12" y2="12" />
          <line x1="12" y1="4" x2="4" y2="12" />
        </svg>
      </button>
    </div>
  `;

  el.querySelector("#compare-notice-worker-btn")?.addEventListener("click", () => {
    onOpenWorkerModal();
  });
  el.querySelector("#compare-notice-dismiss")?.addEventListener("click", () => {
    setCompareNotice(null);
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
          title="Click to configure model ${idx + 1}"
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
        if (state.slots.length > 2 && Number.isInteger(rmIdx)) {
          state.slots.splice(rmIdx, 1);
          state.slots.forEach((s, i) => {
            s.slot_index = i;
          });
          if (state.editingSlotIndex === rmIdx) {
            closeSlotEditor();
          } else {
            if (state.editingSlotIndex !== null && state.editingSlotIndex > rmIdx) {
              state.editingSlotIndex -= 1;
            }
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
    countEl.textContent = `${state.slots.length} models`;
  }
  const addBtn = document.getElementById("add-slot-btn");
  if (addBtn) {
    const atMax = state.slots.length >= MAX_COMPARISON_SLOTS;
    addBtn.disabled = atMax;
    addBtn.title = atMax ? `Maximum ${MAX_COMPARISON_SLOTS} Models` : "Add another model to compare";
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

    const baseOptions = state.registry.base_models
      .map(
        (bm) =>
          `<option value="${escapeHtml(bm.id)}" ${bm.id === current.base_model_id ? "selected" : ""}>${escapeHtml(bm.name)}</option>`
      )
      .join("");

    const makeAdapterOptions = (selectedId, excludedId = "") =>
      [
        `<option value="">None</option>`,
        ...compatibleAdapters.map((ad) => {
          const disabled = excludedId && ad.id === excludedId && ad.id !== selectedId;
          return `<option value="${escapeHtml(ad.id)}" ${ad.id === selectedId ? "selected" : ""} ${disabled ? "disabled" : ""}>${escapeHtml(ad.name)}</option>`;
        }),
      ].join("");

    const quickPresetButtons = [
      `<button class="slot-preset-chip ${!primary.adapter_id ? "is-active" : ""}" type="button" data-quick-adapter="" data-quick-strength="0.8">Base Only</button>`,
      ...compatibleAdapters.map((ad) => {
        const lower = ad.name.toLowerCase();
        let short = ad.name.split(" ")[0];
        if (lower.includes("pokemon")) short = "Pokemon";
        else if (lower.includes("league") || lower.includes("lol")) short = "LoL Splash";
        else if (lower.includes("anime")) short = "Anime";
        const isActive = primary.adapter_id === ad.id && !secondary.adapter_id;
        return `<button class="slot-preset-chip ${isActive ? "is-active" : ""}" type="button" data-quick-adapter="${escapeHtml(ad.id)}" data-quick-strength="${escapeHtml(ad.default_strength ?? 0.8)}">${escapeHtml(short)}</button>`;
      }),
    ].join("");

    const showBaseSelect = state.registry.base_models.length > 1;
    const blendOpen = Boolean(secondary.adapter_id);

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
        <select id="slot-edit-adapter-1" class="field-select">${makeAdapterOptions(primary.adapter_id, secondary.adapter_id)}</select>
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
          <select id="slot-edit-adapter-2" class="field-select">${makeAdapterOptions(secondary.adapter_id, primary.adapter_id)}</select>
          <div class="field-label-row" style="margin-top:4px;${secondary.adapter_id ? "" : "opacity:0.48;"}">
            <span>Blend Strength (0.0 – 1.0)</span>
            <span id="slot-edit-strength-2-val" class="mono value-pill">${secondary.adapter_id ? Number(secondary.strength).toFixed(2) : "Off"}</span>
          </div>
          <input id="slot-edit-strength-2" class="field-range" type="range" min="0" max="1" step="0.05" value="${Math.min(1, Math.max(0, Number(secondary.strength)))}" ${secondary.adapter_id ? "" : "disabled"} />
        </div>
      </details>

      <div class="popover-footer-actions">
        ${
          state.slots.length > 2
            ? `<button id="slot-edit-remove" class="danger-btn-sm" type="button">Remove Slot</button>`
            : `<span class="section-hint">Compare requires 2+ models</span>`
        }
        <button id="slot-edit-done" class="ghost-btn-sm" type="button">Done</button>
      </div>
    `;

    body.querySelectorAll("[data-quick-adapter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const adId = btn.dataset.quickAdapter || "";
        const adStr = Number(btn.dataset.quickStrength || 0.8);
        const nextAdapters = adId ? [{ adapter_id: adId, strength: adStr }] : [];
        state.slots[slotIndex] = {
          slot_index: slotIndex,
          base_model_id: current.base_model_id,
          adapters: nextAdapters,
          label: makeSlotLabel(current.base_model_id, nextAdapters),
        };
        renderSlotBar();
        renderEditorFields();
      });
    });

    const applyChanges = ({ rebuildSelects = false } = {}) => {
      const baseModelId = body.querySelector("#slot-edit-base")?.value || current.base_model_id;
      const validIds = new Set(
        state.registry.style_adapters
          .filter((a) => a.base_model_id === baseModelId)
          .map((a) => a.id)
      );
      let a1Id = body.querySelector("#slot-edit-adapter-1")?.value || "";
      const a1Str = Math.min(1, Math.max(0, Number(body.querySelector("#slot-edit-strength-1")?.value ?? 0.8)));
      let a2Id = body.querySelector("#slot-edit-adapter-2")?.value || "";
      const a2Str = Math.min(1, Math.max(0, Number(body.querySelector("#slot-edit-strength-2")?.value ?? 0.5)));

      if (!validIds.has(a1Id)) a1Id = "";
      if (!validIds.has(a2Id) || a2Id === a1Id) a2Id = "";

      const adapters = [];
      if (a1Id) adapters.push({ adapter_id: a1Id, strength: a1Str });
      if (a2Id) adapters.push({ adapter_id: a2Id, strength: a2Str });

      state.slots[slotIndex] = {
        slot_index: slotIndex,
        base_model_id: baseModelId,
        adapters,
        label: makeSlotLabel(baseModelId, adapters),
      };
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

    body.querySelector("#slot-edit-remove")?.addEventListener("click", () => {
      if (state.slots.length <= 2) return;
      state.slots.splice(slotIndex, 1);
      state.slots.forEach((s, idx) => {
        s.slot_index = idx;
      });
      closeSlotEditor();
    });

    body.querySelector("#slot-edit-done")?.addEventListener("click", closeSlotEditor);
  };

  renderEditorFields();

  pop.hidden = false;
  const popWidth = 340;
  const clampedLeft = Math.min(
    Math.max(rect.left, 16),
    Math.max(16, window.innerWidth - popWidth - 16)
  );
  pop.style.top = `${rect.bottom + 8}px`;
  pop.style.left = `${clampedLeft}px`;
}

export function addComparisonSlot() {
  if (state.slots.length >= MAX_COMPARISON_SLOTS) {
    showToast(`Maximum ${MAX_COMPARISON_SLOTS} Slots per Comparison.`);
    return;
  }
  const primaryBase = state.registry.base_models[0]?.id || "sdxl-base-1.0";
  const compatible = state.registry.style_adapters.filter((a) => a.base_model_id === primaryBase);
  const usedAdapters = new Set(
    state.slots.flatMap((s) => (s.adapters || []).map((a) => a.adapter_id))
  );
  const nextAdapter = compatible.find((a) => !usedAdapters.has(a.id));
  let adapters = [];
  if (nextAdapter) {
    adapters = [{ adapter_id: nextAdapter.id, strength: nextAdapter.default_strength }];
  } else if (compatible.length >= 2) {
    // Offer a 2-adapter blend as a natural 4th Slot preset
    adapters = [
      { adapter_id: compatible[0].id, strength: 0.6 },
      { adapter_id: compatible[1].id, strength: 0.5 },
    ];
  }
  const nextIndex = state.slots.length;
  state.slots.push({
    slot_index: nextIndex,
    base_model_id: primaryBase,
    adapters,
    label: makeSlotLabel(primaryBase, adapters),
  });
  renderSlotBar();
  showToast(`Added Slot ${nextIndex + 1}: ${state.slots[nextIndex].label}`);
}

export function shuffleActiveSlots() {
  if (state.slots.length < 2) return;
  const copy = [...state.slots];
  for (let i = copy.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  copy.forEach((slot, idx) => {
    slot.slot_index = idx;
  });
  state.slots = copy;
  renderSlotBar();
  showToast("Shuffled active Comparison Slots.");
}

/* ============================================================================
 * COMPOSER & PARAMETERS POPOVER
 * ========================================================================== */

export function syncComposerControls() {
  const p = state.params;

  const promptEl = document.getElementById("composer-prompt");
  if (promptEl && promptEl.value !== p.prompt) {
    promptEl.value = p.prompt;
    autoSizeTextarea(promptEl);
  }

  const negEl = document.getElementById("param-negative-prompt");
  if (negEl && negEl.value !== p.negative_prompt) {
    negEl.value = p.negative_prompt;
  }

  const seedEl = document.getElementById("param-seed");
  if (seedEl) seedEl.value = String(p.seed);

  const stepsEl = document.getElementById("param-steps");
  const stepsVal = document.getElementById("param-steps-value");
  if (stepsEl) stepsEl.value = String(p.steps);
  if (stepsVal) stepsVal.textContent = String(p.steps);

  const cfgEl = document.getElementById("param-cfg");
  const cfgVal = document.getElementById("param-cfg-value");
  if (cfgEl) cfgEl.value = String(p.guidance_scale);
  if (cfgVal) cfgVal.textContent = String(p.guidance_scale);

  const resGroup = document.getElementById("param-resolution");
  resGroup?.querySelectorAll(".seg-btn").forEach((btn) => {
    const val = Number(btn.dataset.resolution);
    const active = p.resolution <= 768 ? val === 768 : val === 1024;
    btn.classList.toggle("is-active", active);
  });

  const stripEl = document.getElementById("param-denoising-strip");
  if (stripEl) stripEl.checked = Boolean(p.capture_strip);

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

  // Live summary chip
  const summaryEl = document.getElementById("composer-params-summary");
  if (summaryEl) {
    const resTag = p.resolution <= 768 ? "768px" : "1024px";
    const stripTag = p.capture_strip ? " · Strip" : "";
    summaryEl.textContent = `${resTag} · ${p.steps} steps · Seed ${p.seed}${stripTag}`;
  }

  // Submit button readiness & running state
  const submitBtn = document.getElementById("composer-submit");
  if (submitBtn) {
    const isRunning = Boolean(state.compareRunning);
    submitBtn.disabled = isRunning;
    submitBtn.classList.toggle("is-running", isRunning);
    submitBtn.classList.toggle("is-ready", !isRunning && Boolean(p.prompt.trim()));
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
  const container = document.getElementById("compare-starter-chips");
  if (!container) return;
  container.innerHTML = state.starterPrompts
    .map(
      (item, idx) =>
        `<button class="starter-chip" type="button" data-starter-idx="${idx}">${escapeHtml(item.label)}</button>`
    )
    .join("");

  container.querySelectorAll(".starter-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.starterIdx);
      const starter = state.starterPrompts[idx];
      if (!starter) return;
      state.params.prompt = starter.prompt;
      syncComposerControls();
      const promptEl = document.getElementById("composer-prompt");
      promptEl?.focus();
    });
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
  const rp = runDetail.reloaded_params;
  const rawSeed = Number(rp.seed ?? 42);
  const rawSteps = Number(rp.steps ?? 25);
  const rawCfg = Number(rp.guidance_scale ?? 7.5);
  const rawRes = Number(rp.resolution ?? 768);

  state.params.prompt = rp.prompt || "";
  state.params.negative_prompt = rp.negative_prompt || "";
  state.params.seed = Number.isFinite(rawSeed) ? Math.max(0, Math.round(rawSeed)) : 42;
  state.params.steps = Number.isFinite(rawSteps)
    ? Math.min(50, Math.max(10, Math.round(rawSteps)))
    : 25;
  state.params.guidance_scale = Number.isFinite(rawCfg)
    ? Math.min(15, Math.max(1, rawCfg))
    : 7.5;
  state.params.resolution = Number.isFinite(rawRes) && rawRes >= 1024 ? 1024 : 768;
  state.params.capture_strip = Boolean(rp.capture_strip);

  if (rp.slots && rp.slots.length > 0) {
    const loadedSlots = rp.slots.slice(0, MAX_COMPARISON_SLOTS).map((s, idx) => ({
      slot_index: idx,
      label: s.label,
      base_model_id: s.base_model_id,
      adapters: s.adapters || [],
    }));
    // Keep reloaded Compare above the 2-Slot minimum even when reloading a 1-Slot [Partial] Run
    if (loadedSlots.length < 2) {
      const baseModelId =
        loadedSlots[0]?.base_model_id || state.registry.base_models[0]?.id || "sdxl-base-1.0";
      const usedAdapterIds = new Set(
        loadedSlots.flatMap((slot) => (slot.adapters || []).map((a) => a.adapter_id))
      );
      const nextAdapter = state.registry.style_adapters.find(
        (a) => a.base_model_id === baseModelId && !usedAdapterIds.has(a.id)
      );
      const extraAdapters = nextAdapter
        ? [{ adapter_id: nextAdapter.id, strength: nextAdapter.default_strength ?? 0.8 }]
        : [];
      loadedSlots.push({
        slot_index: loadedSlots.length,
        label: makeSlotLabel(baseModelId, extraAdapters),
        base_model_id: baseModelId,
        adapters: extraAdapters,
      });
    }
    state.slots = loadedSlots;
  }

  const blindEnabled = Boolean(runDetail.blind_state?.enabled);
  state.params.blind_mode = blindEnabled;

  const comparisonSlots = (runDetail.slots || []).map((s, idx) => ({
    slot_index: s.slot_index ?? idx,
    label: s.label,
    caption: s.caption,
    image_url: s.image_url,
    strip_url: s.strip_url || null,
    elapsed_seconds: s.elapsed_seconds,
    worker_label: s.worker_label || null,
    adapters: s.adapters || [],
    base_model_id: s.base_model_id,
    status: s.image_url ? "done" : "error",
  }));

  const displayOrder =
    runDetail.blind_state?.display_order?.length === comparisonSlots.length
      ? [...runDetail.blind_state.display_order]
      : comparisonSlots.map((_, i) => i);

  const anonymousLabels =
    runDetail.blind_state?.anonymous_labels?.length === comparisonSlots.length
      ? [...runDetail.blind_state.anonymous_labels]
      : comparisonSlots.map((_, i) => makeAnonymousLabel(i));

  setCompareNotice(null);
  state.activeComparison = {
    sourceRunId: runDetail.run_id,
    sourceTitle: runDetail.title,
    sourceOrigin: runDetail.origin,
    isReloaded: true,
    partial: false,
    status: "completed",
    prompt: rp.prompt || runDetail.title,
    params: {
      seed: state.params.seed,
      steps: state.params.steps,
      guidance_scale: state.params.guidance_scale,
      resolution: state.params.resolution,
      capture_strip: state.params.capture_strip,
    },
    createdAt: runDetail.created_at,
    blindEnabled,
    revealed: Boolean(runDetail.blind_state?.revealed ?? !blindEnabled),
    winnerIndex: runDetail.blind_state?.winner_slot_index ?? null,
    winnerLabel: runDetail.blind_state?.winner_anonymous_label ?? null,
    tieSelected: Boolean(runDetail.blind_state?.tie),
    displayOrder,
    anonymousLabels,
    slots: comparisonSlots,
  };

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
  if (state.slots.length < 2) {
    setCompareNotice({
      kind: "error",
      title: "At least 2 Slots required",
      detail: "Add another Slot in the top bar before running a side-by-side Comparison.",
      showWorkerAction: false,
    });
    return;
  }

  // Avoid triggering an expected HTTP 503 console error when in offline Local CPU mode
  const hasRemoteWorkers =
    (state.workerPool?.total_workers ?? 0) > 0 || (state.workerStatus?.active_workers ?? 0) > 0;
  if (state.mode !== "mock" && !hasRemoteWorkers) {
    setCompareNotice({
      kind: "warning",
      title: "Live SDXL inference requires Mock mode or a remote GPU Worker",
      detail:
        "Live SDXL Comparisons are unavailable in Local CPU mode. Attach a remote GPU Worker " +
        "in Worker Pool or launch with 'daedalus ui --mock' for instant zero-GPU mode.",
      showWorkerAction: true,
      isUnavailableNotice: true,
    });
    return;
  }

  setCompareNotice(null);
  setSettingsPopoverOpen(false);
  closeSlotEditor();

  const requestPayload = {
    prompt,
    negative_prompt: state.params.negative_prompt || "",
    seed: Number(state.params.seed),
    steps: Number(state.params.steps),
    guidance_scale: Number(state.params.guidance_scale),
    resolution: Number(state.params.resolution),
    capture_strip: Boolean(state.params.capture_strip),
    blind_mode: Boolean(state.params.blind_mode),
    slots: state.slots.map((slot) => ({
      base_model_id: slot.base_model_id,
      adapters: (slot.adapters || []).map((a) => ({
        adapter_id: a.adapter_id,
        strength: Number(a.strength),
      })),
      label: slot.label,
    })),
  };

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
  if (!evt || !evt.event) return;

  if (evt.event === "plan" && evt.plan) {
    const plan = evt.plan;
    const bs = plan.blind_state || {};
    const blindEnabled = Boolean(bs.enabled);
    const slots = (plan.slots || []).map((s) => ({
      slot_index: s.slot_index,
      label: s.label,
      base_model_id: s.base_model_id,
      adapters: s.adapters || [],
      image_url: null,
      strip_url: null,
      elapsed_seconds: null,
      worker_label: null,
      status: "queued",
    }));

    state.activeComparison = {
      sourceRunId: null,
      sourceTitle: plan.title,
      sourceOrigin: "local",
      executionMode: plan.mode || state.mode,
      isReloaded: false,
      partial: false,
      status: "running",
      prompt: plan.prompt,
      params: {
        seed: plan.seed,
        steps: plan.steps,
        guidance_scale: plan.guidance_scale,
        resolution: plan.resolution,
        capture_strip: plan.capture_strip,
      },
      createdAt: new Date().toISOString(),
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
          : slots.map((_, i) => makeAnonymousLabel(i)),
      slots,
    };
    renderCompareView();
    return;
  }

  const comparison = state.activeComparison;
  if (!comparison) return;

  if (evt.event === "worker_failover") {
    const noticeMsg =
      `Slot ${(evt.slot_index ?? 0) + 1}: ${evt.from_worker_label} disconnected ` +
      `(${evt.reason}) — automatically failed over to ${evt.to_worker_label}.`;
    comparison.failovers = [...(comparison.failovers || []), evt];
    setCompareNotice({
      kind: "warning",
      title: `Worker Failover → ${evt.to_worker_label}`,
      detail: noticeMsg,
      showWorkerAction: true,
    });
    showToast(`Failed over to ${evt.to_worker_label} (completed Slots preserved).`);
    onWorkerPoolChanged();
    return;
  }

  if (evt.event === "slot_started") {
    const target = comparison.slots.find((s) => s.slot_index === evt.slot_index);
    if (target) {
      target.status = "generating";
      renderCompareView();
    }
    return;
  }

  if (evt.event === "slot_completed") {
    const target = comparison.slots.find((s) => s.slot_index === evt.slot_index);
    if (target) {
      target.status = evt.error ? "error" : "done";
      target.image_url = evt.image_data_url || target.image_url;
      target.strip_url = evt.strip_data_url || null;
      target.elapsed_seconds = evt.elapsed_seconds ?? null;
      target.worker_label = evt.worker_label || null;
      target.error = evt.error || null;
      renderCompareView();
    }
    return;
  }

  if (evt.event === "run_saved" && evt.run) {
    const run = evt.run;
    const isPartial = Boolean(evt.partial);
    comparison.sourceRunId = run.run_id;
    comparison.sourceTitle = run.title;
    comparison.sourceOrigin = run.origin || "local";
    comparison.createdAt = run.created_at || comparison.createdAt;
    comparison.partial = isPartial;
    comparison.status = isPartial ? "partial" : "completed";

    if (Array.isArray(run.slots)) {
      run.slots.forEach((persisted) => {
        const target = comparison.slots.find((s) => s.slot_index === persisted.slot_index);
        if (target) {
          target.label = persisted.label;
          target.caption = persisted.caption;
          if (persisted.image_url) target.image_url = persisted.image_url;
          if (persisted.strip_url) target.strip_url = persisted.strip_url;
          target.elapsed_seconds = persisted.elapsed_seconds;
          target.worker_label = persisted.worker_label;
          target.status = "done";
        }
      });
    }

    renderCompareView();
    onComparisonSaved(run);

    if (!isPartial) {
      if (comparison.blindEnabled) {
        showToast("Blind Comparison ready — pick a preferred pane or click Reveal.");
      } else {
        showToast(`Comparison saved (${comparison.slots.length} Slots) to Runs Gallery.`);
      }
    }
    return;
  }

  if (evt.event === "error") {
    const failedIdx = evt.failed_slot_index;
    comparison.slots.forEach((slot) => {
      if (slot.status === "done") return;
      if (
        (failedIdx != null && slot.slot_index === failedIdx) ||
        slot.status === "generating"
      ) {
        slot.status = "error";
        slot.error = evt.detail || "Worker failed";
      } else if (slot.status === "queued") {
        slot.status = "error";
        slot.error = "Skipped after interruption";
      }
    });

    const completedCount =
      evt.completed_slots ?? comparison.slots.filter((s) => s.status === "done").length;
    const totalCount = evt.total_slots ?? comparison.slots.length;
    const savedRunId = evt.saved_run_id || comparison.sourceRunId;
    const partialSaved = Boolean(evt.partial_saved || (completedCount > 0 && savedRunId));

    comparison.partial = partialSaved;
    comparison.status = partialSaved ? "partial" : "error";

    const failedLabel =
      failedIdx != null ? `Slot ${Number(failedIdx) + 1}` : `Slot ${completedCount + 1}`;
    const title = partialSaved
      ? `${failedLabel} failed — ${completedCount}/${totalCount} completed Slot${completedCount === 1 ? "" : "s"} saved`
      : "Comparison generation interrupted";
    const baseDetail = evt.detail || "An adapter error occurred while generating Slots.";
    const detail = partialSaved
      ? `${baseDetail} · Completed Slot${completedCount === 1 ? "" : "s"} kept visible and saved to Runs Gallery (${savedRunId}).`
      : baseDetail;

    setCompareNotice({
      kind: "error",
      title,
      detail,
      showWorkerAction: state.mode !== "mock",
    });
    if (partialSaved) {
      showToast(
        `${failedLabel} failed — ${completedCount}/${totalCount} completed Slot(s) saved.`
      );
    }
    onWorkerPoolChanged();
    renderCompareView();
  }
}

async function persistBlindUpdate(comparison, payload, toastMessage, prevSnapshot = null) {
  if (!comparison.sourceRunId || comparison.sourceOrigin !== "local") {
    if (toastMessage) showToast(toastMessage);
    return;
  }
  try {
    const updated = await updateComparisonBlind(comparison.sourceRunId, payload);
    if (updated?.blind_state) {
      comparison.revealed = Boolean(updated.blind_state.revealed);
      comparison.winnerIndex = updated.blind_state.winner_slot_index ?? null;
      comparison.winnerLabel = updated.blind_state.winner_anonymous_label ?? null;
      comparison.tieSelected = Boolean(updated.blind_state.tie);
    }
    renderCompareView();
    onComparisonSaved(updated);
    if (toastMessage) showToast(toastMessage);
  } catch (err) {
    if (prevSnapshot) {
      comparison.revealed = prevSnapshot.revealed;
      comparison.winnerIndex = prevSnapshot.winnerIndex;
      comparison.winnerLabel = prevSnapshot.winnerLabel;
      comparison.tieSelected = prevSnapshot.tieSelected;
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

  const panesHtml = orderedSlots
    .map((slot, displayIdx) => {
      const anonLabel = getAnonymousLabel(comparison, displayIdx);
      const title = isBlindMasked ? anonLabel : slot.label;

      let timing = "";
      if (slot.status === "generating") {
        timing = "Generating…";
      } else if (slot.status === "queued") {
        timing = "Queued";
      } else if (slot.elapsed_seconds != null) {
        timing = `${Number(slot.elapsed_seconds).toFixed(2)}s`;
      }

      const specSummary =
        slot.adapters && slot.adapters.length
          ? slot.adapters.map((a) => `${a.adapter_id} @ ${formatStrength(a.strength)}`).join(" + ")
          : slot.base_model_id || "Base Model";

      const isWinner =
        comparison.blindEnabled &&
        comparison.winnerIndex !== null &&
        comparison.winnerIndex === slot.slot_index;

      const headerSubRow =
        comparison.blindEnabled && comparison.revealed
          ? `
            <div class="arena-pane-subbadges">
              <span class="pane-anon-tag">${escapeHtml(anonLabel)}</span>
              ${isWinner ? `<span class="pane-winner-tag">★ Winner</span>` : ""}
            </div>
          `
          : "";

      let bodyHtml = "";
      if (slot.image_url) {
        bodyHtml = `
          <div class="arena-pane-body is-image">
            <button
              class="arena-pane-img-btn"
              type="button"
              data-arena-img="${displayIdx}"
              title="Click to inspect in Lightbox"
            >
              <img src="${escapeHtml(slot.image_url)}" alt="${escapeHtml(title)}" />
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
      if (comparison.blindEnabled && !comparison.revealed) {
        const canVote = !isRunning && slot.status === "done" && Boolean(slot.image_url);
        footerHtml = `
          <div class="arena-pane-footer">
            <button
              id="arena-vote-btn-${displayIdx}"
              class="arena-vote-btn ${isWinner ? "is-selected" : ""}"
              type="button"
              data-vote-slot="${slot.slot_index}"
              data-vote-label="${escapeHtml(anonLabel)}"
              ${canVote ? "" : "disabled"}
            >
              ${
                !canVote && !isRunning
                  ? `${escapeHtml(anonLabel)} unavailable`
                  : isWinner
                    ? `✓ Picked ${escapeHtml(anonLabel)}`
                    : `✓ Vote ${escapeHtml(anonLabel)}`
              }
            </button>
          </div>
        `;
      } else if (comparison.blindEnabled && comparison.revealed) {
        footerHtml = `
          <div class="arena-pane-footer is-revealed">
            <span class="arena-revealed-spec mono" title="${escapeHtml(specSummary)}">${escapeHtml(specSummary)}</span>
            ${isWinner ? `<span class="arena-revealed-win mono">Selected Winner</span>` : ""}
          </div>
        `;
      } else {
        footerHtml = `
          <div class="arena-pane-footer is-spec">
            <span class="arena-revealed-spec mono" title="${escapeHtml(specSummary)}">${escapeHtml(specSummary)}</span>
            ${
              slot.worker_label
                ? `<span class="arena-worker-tag mono" title="Executed on ${escapeHtml(slot.worker_label)}">${escapeHtml(slot.worker_label)}</span>`
                : ""
            }
          </div>
        `;
      }

      return `
        <div
          class="arena-pane ${comparison.revealed && isWinner ? "is-winner" : ""}"
          data-display-index="${displayIdx}"
          data-slot-status="${escapeHtml(slot.status || "done")}"
        >
          <div class="arena-pane-header ${headerSubRow ? "has-subbadges" : ""}">
            <div class="arena-pane-header-top">
              <span class="arena-pane-title" title="${escapeHtml(title)}">${escapeHtml(title)}</span>
              <span class="arena-pane-timing">${escapeHtml(timing)}</span>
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

  // Denoising Progression Strips rendered directly under the Arena when captured
  const stripsEntries = orderedSlots
    .map((slot, displayIdx) => ({
      slot,
      displayIdx,
      anonLabel: getAnonymousLabel(comparison, displayIdx),
    }))
    .filter((entry) => Boolean(entry.slot.strip_url));

  const stripsHtml = stripsEntries.length
    ? `
      <div id="compare-strips-section" class="compare-strips-section">
        <div class="section-heading">
          <h2>Denoising Progression Strips</h2>
          <span class="section-hint">t=1000 noise → t=0 final · Click any strip to zoom</span>
        </div>
        <div id="compare-strips-list" class="run-strips">
          ${stripsEntries
            .map((entry, stripIdx) => {
              const label = isBlindMasked ? entry.anonLabel : entry.slot.label;
              const caption = `${label} · Denoising progression`;
              return `
                <div class="strip-card">
                  <div class="strip-caption">${escapeHtml(caption)}</div>
                  <button
                    class="strip-image-btn"
                    type="button"
                    data-arena-strip="${stripIdx}"
                    title="Open denoising strip in Lightbox"
                  >
                    <img src="${escapeHtml(entry.slot.strip_url)}" alt="${escapeHtml(caption)}" />
                  </button>
                </div>
              `;
            })
            .join("")}
        </div>
      </div>
    `
    : "";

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

  // Wire Lightbox items (Slot images followed by denoising strips, never leaking labels if masked!)
  const lightboxItems = [];
  const imgIndexMap = new Map();
  orderedSlots.forEach((s, displayIdx) => {
    if (!s.image_url) return;
    const label = isBlindMasked ? getAnonymousLabel(comparison, displayIdx) : s.caption || s.label;
    imgIndexMap.set(displayIdx, lightboxItems.push({ url: s.image_url, caption: label }) - 1);
  });

  const stripIndexMap = new Map();
  stripsEntries.forEach((entry, stripIdx) => {
    const label = isBlindMasked ? entry.anonLabel : entry.slot.label;
    stripIndexMap.set(
      stripIdx,
      lightboxItems.push({
        url: entry.slot.strip_url,
        caption: `${label} · Denoising progression`,
      }) - 1
    );
  });

  feed.querySelectorAll("[data-arena-img]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const displayIdx = Number(btn.dataset.arenaImg);
      const lbIdx = imgIndexMap.get(displayIdx);
      if (lbIdx !== undefined) openLightbox(lightboxItems, lbIdx);
    });
  });

  feed.querySelectorAll("[data-arena-strip]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const stripIdx = Number(btn.dataset.arenaStrip);
      const lbIdx = stripIndexMap.get(stripIdx);
      if (lbIdx !== undefined) openLightbox(lightboxItems, lbIdx);
    });
  });

  // Wire Blind Mode Voting, Tie & Reveal
  feed.querySelectorAll("[data-vote-slot]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (btn.disabled || comparison.revealed || comparison.status === "running") return;
      const slotIndex = Number(btn.dataset.voteSlot);
      const targetSlot = comparison.slots.find((s) => s.slot_index === slotIndex);
      if (!targetSlot || targetSlot.status !== "done" || !targetSlot.image_url) return;
      const anonLabel = btn.dataset.voteLabel || null;
      const prev = {
        revealed: comparison.revealed,
        winnerIndex: comparison.winnerIndex,
        winnerLabel: comparison.winnerLabel,
        tieSelected: comparison.tieSelected,
      };
      comparison.winnerIndex = slotIndex;
      comparison.winnerLabel = anonLabel;
      comparison.tieSelected = false;
      renderCompareView();
      await persistBlindUpdate(
        comparison,
        { winner_anonymous_label: anonLabel, winner_slot_index: slotIndex },
        `Picked ${anonLabel} (labels stay hidden until Reveal).`,
        prev
      );
    });
  });

  feed.querySelector("#arena-tie-btn")?.addEventListener("click", async () => {
    if (comparison.revealed || comparison.status === "running") return;
    const prev = {
      revealed: comparison.revealed,
      winnerIndex: comparison.winnerIndex,
      winnerLabel: comparison.winnerLabel,
      tieSelected: comparison.tieSelected,
    };
    comparison.winnerIndex = null;
    comparison.winnerLabel = null;
    comparison.tieSelected = true;
    renderCompareView();
    await persistBlindUpdate(comparison, { tie: true }, "Marked Blind Comparison as Tie.", prev);
  });

  feed.querySelector("#arena-reveal-btn")?.addEventListener("click", async () => {
    if (comparison.revealed || comparison.status === "running") return;
    const prev = {
      revealed: comparison.revealed,
      winnerIndex: comparison.winnerIndex,
      winnerLabel: comparison.winnerLabel,
      tieSelected: comparison.tieSelected,
    };
    comparison.revealed = true;
    renderCompareView();
    const payload = { reveal: true };
    if (comparison.tieSelected) {
      payload.tie = true;
    } else if (comparison.winnerLabel) {
      payload.winner_anonymous_label = comparison.winnerLabel;
    }
    await persistBlindUpdate(
      comparison,
      payload,
      "Revealed true Slot identities & saved to Run manifest.",
      prev
    );
  });

  feed.querySelector("#arena-reset-btn")?.addEventListener("click", resetCompareToHero);
}

/* ============================================================================
 * EVENT BINDINGS
 * ========================================================================== */

export function bindCompareEvents() {
  const promptEl = document.getElementById("composer-prompt");
  promptEl?.addEventListener("input", () => {
    state.params.prompt = promptEl.value;
    autoSizeTextarea(promptEl);
    syncComposerControls();
  });
  promptEl?.addEventListener("keydown", (evt) => {
    if ((evt.metaKey || evt.ctrlKey) && evt.key === "Enter") {
      evt.preventDefault();
      submitComparisonRun();
    }
  });

  const toggleBlind = () => {
    state.params.blind_mode = !state.params.blind_mode;
    syncComposerControls();
  };

  document.getElementById("composer-blind-toggle")?.addEventListener("click", toggleBlind);
  document.getElementById("composer-blind-pill")?.addEventListener("click", toggleBlind);

  const toggleSettings = (evt) => {
    evt.stopPropagation();
    const pop = document.getElementById("composer-settings-popover");
    setSettingsPopoverOpen(Boolean(pop?.hidden));
  };
  document.getElementById("composer-settings-btn")?.addEventListener("click", toggleSettings);
  document.getElementById("composer-params-summary")?.addEventListener("click", toggleSettings);
  document.getElementById("close-settings-btn")?.addEventListener("click", () => {
    setSettingsPopoverOpen(false);
  });

  document.getElementById("param-negative-prompt")?.addEventListener("input", (evt) => {
    state.params.negative_prompt = evt.target.value;
  });

  document.getElementById("param-seed")?.addEventListener("input", (evt) => {
    const val = Number.parseInt(evt.target.value, 10);
    if (!Number.isNaN(val) && val >= 0) {
      state.params.seed = val;
      syncComposerControls();
    }
  });

  document.getElementById("param-seed-random")?.addEventListener("click", () => {
    state.params.seed = Math.floor(Math.random() * 999999) + 1;
    syncComposerControls();
  });

  document.getElementById("param-steps")?.addEventListener("input", (evt) => {
    state.params.steps = Number.parseInt(evt.target.value, 10);
    syncComposerControls();
  });

  document.getElementById("param-cfg")?.addEventListener("input", (evt) => {
    state.params.guidance_scale = Number.parseFloat(evt.target.value);
    syncComposerControls();
  });

  document.getElementById("param-resolution")?.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.params.resolution = Number(btn.dataset.resolution);
      syncComposerControls();
    });
  });

  document.getElementById("param-denoising-strip")?.addEventListener("change", (evt) => {
    state.params.capture_strip = Boolean(evt.target.checked);
    syncComposerControls();
  });

  document.getElementById("composer-submit")?.addEventListener("click", submitComparisonRun);
  document.getElementById("add-slot-btn")?.addEventListener("click", addComparisonSlot);
  document.getElementById("header-shuffle-btn")?.addEventListener("click", shuffleActiveSlots);
  document.getElementById("slot-editor-popover")?.addEventListener("click", (evt) => {
    evt.stopPropagation();
  });
  document.getElementById("slot-editor-close")?.addEventListener("click", closeSlotEditor);
}
