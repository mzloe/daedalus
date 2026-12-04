/**
 * Compare Workspace:
 * - Active Slot Pills bar + anchored Slot Editor popover
 * - Odysseus hero state vs. docked Compare Arena state
 * - Unified Prompt Composer + Parameters popover + Blind Mode sync
 */

import { escapeHtml, showToast, state } from "./state.js";
import { openLightbox } from "./workspaces.js";

const BLIND_LABELS = ["Model A", "Model B", "Model C", "Model D", "Model E", "Model F"];

function autoSizeTextarea(textarea) {
  if (!textarea) return;
  textarea.style.height = "auto";
  textarea.style.height = `${Math.min(Math.max(textarea.scrollHeight, 52), 180)}px`;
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
    return `${short} · ${Number(ref.strength).toFixed(2).replace(/\.?0+$/, "")}`;
  });
  return parts.join(" + ");
}

/* ============================================================================
 * HEADER SLOT PILLS & SLOT EDITOR POPOVER
 * ========================================================================== */

export function renderSlotBar() {
  const bar = document.getElementById("header-slot-bar");
  const countEl = document.getElementById("composer-slot-count");
  const regPill = document.getElementById("header-registry-pill");
  if (!bar) return;

  bar.innerHTML = state.slots
    .map((slot, idx) => {
      const isEditing = state.editingSlotIndex === idx;
      return `
        <button
          class="slot-pill ${isEditing ? "is-editing" : ""}"
          type="button"
          data-slot-index="${idx}"
          title="Click to configure Slot ${idx + 1}"
        >
          <span class="slot-pill-index">${idx + 1}</span>
          <span>${escapeHtml(slot.label)}</span>
          <span class="slot-pill-chevron" aria-hidden="true">
            <svg viewBox="0 0 12 12" width="10" height="10" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
              <polyline points="3 4.5 6 7.5 9 4.5" />
            </svg>
          </span>
        </button>
      `;
    })
    .join("");

  bar.querySelectorAll(".slot-pill").forEach((btn) => {
    btn.addEventListener("click", (evt) => {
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
  if (regPill) {
    const c = state.counts;
    regPill.textContent = `${c.base_models} Base · ${c.style_adapters} Adapters`;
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

  state.editingSlotIndex = slotIndex;
  renderSlotBar();

  if (titleEl) titleEl.textContent = `Configure Slot ${slotIndex + 1}`;

  const primary = slot.adapters[0] || { adapter_id: "", strength: 0.8 };
  const secondary = slot.adapters[1] || { adapter_id: "", strength: 0.5 };

  const baseOptions = state.registry.base_models
    .map(
      (bm) =>
        `<option value="${escapeHtml(bm.id)}" ${bm.id === slot.base_model_id ? "selected" : ""}>${escapeHtml(bm.name)}</option>`
    )
    .join("");

  const makeAdapterOptions = (selectedId) =>
    [
      `<option value="">None</option>`,
      ...state.registry.style_adapters.map(
        (ad) =>
          `<option value="${escapeHtml(ad.id)}" ${ad.id === selectedId ? "selected" : ""}>${escapeHtml(ad.name)}</option>`
      ),
    ].join("");

  body.innerHTML = `
    <label class="field-block">
      <span class="field-label">Base Model</span>
      <select id="slot-edit-base" class="field-select">${baseOptions}</select>
    </label>

    <div class="field-block">
      <span class="field-label">Primary Style Adapter</span>
      <select id="slot-edit-adapter-1" class="field-select">${makeAdapterOptions(primary.adapter_id)}</select>
      <div class="field-label-row" style="margin-top:4px;">
        <span>Strength</span>
        <span id="slot-edit-strength-1-val" class="mono value-pill">${Number(primary.strength).toFixed(2)}</span>
      </div>
      <input id="slot-edit-strength-1" class="field-range" type="range" min="0" max="1.5" step="0.05" value="${primary.strength}" />
    </div>

    <div class="field-block">
      <span class="field-label">Secondary Style Adapter (Optional Blend)</span>
      <select id="slot-edit-adapter-2" class="field-select">${makeAdapterOptions(secondary.adapter_id)}</select>
      <div class="field-label-row" style="margin-top:4px;">
        <span>Blend Strength</span>
        <span id="slot-edit-strength-2-val" class="mono value-pill">${Number(secondary.strength).toFixed(2)}</span>
      </div>
      <input id="slot-edit-strength-2" class="field-range" type="range" min="0" max="1.5" step="0.05" value="${secondary.strength}" />
    </div>

    <div class="popover-footer-actions">
      ${
        state.slots.length > 1
          ? `<button id="slot-edit-remove" class="danger-btn-sm" type="button">Remove Slot</button>`
          : `<span class="section-hint">At least 1 Slot required</span>`
      }
      <button id="slot-edit-done" class="ghost-btn-sm" type="button">Done</button>
    </div>
  `;

  const applyChanges = () => {
    const baseModelId = body.querySelector("#slot-edit-base")?.value || slot.base_model_id;
    const a1Id = body.querySelector("#slot-edit-adapter-1")?.value || "";
    const a1Str = Number(body.querySelector("#slot-edit-strength-1")?.value || 0.8);
    const a2Id = body.querySelector("#slot-edit-adapter-2")?.value || "";
    const a2Str = Number(body.querySelector("#slot-edit-strength-2")?.value || 0.5);

    const adapters = [];
    if (a1Id) adapters.push({ adapter_id: a1Id, strength: a1Str });
    if (a2Id && a2Id !== a1Id) adapters.push({ adapter_id: a2Id, strength: a2Str });

    state.slots[slotIndex] = {
      slot_index: slotIndex,
      base_model_id: baseModelId,
      adapters,
      label: makeSlotLabel(baseModelId, adapters),
    };
    renderSlotBar();
    renderCompareView();
  };

  body.querySelector("#slot-edit-base")?.addEventListener("change", applyChanges);
  body.querySelector("#slot-edit-adapter-1")?.addEventListener("change", applyChanges);
  body.querySelector("#slot-edit-adapter-2")?.addEventListener("change", applyChanges);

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
    if (state.slots.length <= 1) return;
    state.slots.splice(slotIndex, 1);
    state.slots.forEach((s, idx) => {
      s.slot_index = idx;
    });
    closeSlotEditor();
    renderCompareView();
  });

  body.querySelector("#slot-edit-done")?.addEventListener("click", closeSlotEditor);

  pop.hidden = false;
  const rect = anchorEl.getBoundingClientRect();
  const popWidth = 340;
  const clampedLeft = Math.min(
    Math.max(rect.left, 16),
    Math.max(16, window.innerWidth - popWidth - 16)
  );
  pop.style.top = `${rect.bottom + 8}px`;
  pop.style.left = `${clampedLeft}px`;
}

export function addComparisonSlot() {
  const primaryBase = state.registry.base_models[0]?.id || "sdxl-base-1.0";
  const usedAdapters = new Set(
    state.slots.flatMap((s) => (s.adapters || []).map((a) => a.adapter_id))
  );
  const nextAdapter = state.registry.style_adapters.find((a) => !usedAdapters.has(a.id));
  const adapters = nextAdapter
    ? [{ adapter_id: nextAdapter.id, strength: nextAdapter.default_strength }]
    : [];
  const nextIndex = state.slots.length;
  state.slots.push({
    slot_index: nextIndex,
    base_model_id: primaryBase,
    adapters,
    label: makeSlotLabel(primaryBase, adapters),
  });
  renderSlotBar();
  renderCompareView();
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
  if (state.compareSession) {
    const order = state.compareSession.displayOrder;
    if (order && order.length > 1) {
      const shuffled = [...order];
      for (let i = shuffled.length - 1; i > 0; i -= 1) {
        const j = Math.floor(Math.random() * (i + 1));
        [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
      }
      state.compareSession.displayOrder = shuffled;
    }
  }
  renderSlotBar();
  renderCompareView();
  showToast("Shuffled Comparison Slot order.");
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

  // Submit button readiness highlight
  const submitBtn = document.getElementById("composer-submit");
  if (submitBtn) {
    submitBtn.classList.toggle("is-ready", Boolean(p.prompt.trim()));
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
 * COMPARE VIEW (HERO vs DOCKED ARENA)
 * ========================================================================== */

export function resetCompareToHero() {
  state.compareSession = null;
  state.params.prompt = "";
  setSettingsPopoverOpen(false);
  closeSlotEditor();
  syncComposerControls();
  renderCompareView();
}

export function reloadRunIntoCompare(runDetail) {
  const rp = runDetail.reloaded_params;
  state.params.prompt = rp.prompt || "";
  state.params.negative_prompt = rp.negative_prompt || "";
  state.params.seed = Number(rp.seed ?? 42);
  state.params.steps = Number(rp.steps ?? 25);
  state.params.guidance_scale = Number(rp.guidance_scale ?? 7.5);
  state.params.resolution = Number(rp.resolution ?? 768);
  state.params.capture_strip = Boolean(rp.capture_strip);

  if (rp.slots && rp.slots.length > 0) {
    state.slots = rp.slots.map((s, idx) => ({
      slot_index: idx,
      label: s.label,
      base_model_id: s.base_model_id,
      adapters: s.adapters || [],
    }));
  }

  const blindEnabled = Boolean(runDetail.blind_state?.enabled);
  state.params.blind_mode = blindEnabled;

  const sessionSlots = (runDetail.slots || []).map((s, idx) => ({
    slot_index: idx,
    label: s.label,
    caption: s.caption,
    image_url: s.image_url,
    elapsed_seconds: s.elapsed_seconds,
    adapters: s.adapters || [],
    base_model_id: s.base_model_id,
  }));

  const displayOrder =
    runDetail.blind_state?.display_order?.length === sessionSlots.length
      ? [...runDetail.blind_state.display_order]
      : sessionSlots.map((_, i) => i);

  state.compareSession = {
    sourceRunId: runDetail.run_id,
    sourceTitle: runDetail.title,
    sourceOrigin: runDetail.origin,
    prompt: rp.prompt || runDetail.title,
    createdAt: runDetail.created_at,
    blindEnabled,
    revealed: Boolean(runDetail.blind_state?.revealed ?? !blindEnabled),
    winnerIndex: runDetail.blind_state?.winner_slot_index ?? null,
    displayOrder,
    slots: sessionSlots,
    isDraft: false,
  };

  renderSlotBar();
  syncComposerControls();
  renderCompareView();
}

function submitComparisonDraft() {
  const prompt = state.params.prompt.trim();
  if (!prompt) {
    showToast("Enter a prompt to compare across your active Slots.");
    document.getElementById("composer-prompt")?.focus();
    return;
  }

  const blindEnabled = Boolean(state.params.blind_mode);
  const slots = state.slots.map((slot, idx) => ({
    slot_index: idx,
    label: slot.label,
    base_model_id: slot.base_model_id,
    adapters: slot.adapters || [],
    image_url: null,
    elapsed_seconds: null,
  }));

  const order = slots.map((_, idx) => idx);
  if (blindEnabled && order.length > 1) {
    for (let i = order.length - 1; i > 0; i -= 1) {
      const j = Math.floor(Math.random() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }
  }

  state.compareSession = {
    sourceRunId: null,
    sourceTitle: "Active Comparison",
    sourceOrigin: "local",
    prompt,
    createdAt: new Date().toISOString(),
    blindEnabled,
    revealed: !blindEnabled,
    winnerIndex: null,
    displayOrder: order,
    slots,
    isDraft: true,
  };

  setSettingsPopoverOpen(false);
  renderCompareView();
  showToast(
    `Comparison queued across ${slots.length} Slot${slots.length === 1 ? "" : "s"} — live inference wires in Ticket #6.`
  );
}

export function renderCompareView() {
  const section = document.getElementById("view-compare");
  const feed = document.getElementById("compare-feed");
  if (!section || !feed) return;

  const session = state.compareSession;
  if (!session) {
    section.classList.add("is-hero");
    feed.innerHTML = "";
    return;
  }

  section.classList.remove("is-hero");
  const p = state.params;
  const order = session.displayOrder?.length ? session.displayOrder : session.slots.map((_, i) => i);
  const orderedSlots = order.map((idx) => session.slots[idx]).filter(Boolean);
  const isBlindMasked = Boolean(session.blindEnabled && !session.revealed);

  const metaTag = session.sourceRunId
    ? `Reloaded · ${session.sourceTitle}`
    : `Draft Comparison · ${state.mode.toUpperCase()} mode`;

  const panesHtml = orderedSlots
    .map((slot, displayIdx) => {
      const anonLabel = BLIND_LABELS[displayIdx] || `Model ${displayIdx + 1}`;
      const title = isBlindMasked ? anonLabel : slot.label;
      const timing =
        slot.elapsed_seconds != null
          ? `${Number(slot.elapsed_seconds).toFixed(1)}s`
          : session.isDraft
            ? "Ready (Ticket #6)"
            : "";

      const specSummary =
        slot.adapters && slot.adapters.length
          ? slot.adapters.map((a) => `${a.adapter_id} @ ${a.strength}`).join(" + ")
          : slot.base_model_id || "Base Model";

      const isWinner = session.winnerIndex === slot.slot_index;

      const bodyHtml = slot.image_url
        ? `
          <div class="arena-pane-body is-image">
            <button class="arena-pane-img-btn" type="button" data-arena-img="${displayIdx}">
              <img src="${escapeHtml(slot.image_url)}" alt="${escapeHtml(title)}" />
            </button>
          </div>
        `
        : `
          <div class="arena-pane-body">
            <div class="arena-pane-spec">${isBlindMasked ? "Configuration hidden until Reveal" : escapeHtml(specSummary)}</div>
            <div class="arena-pane-empty-hint">
              Locked seed <code>${p.seed}</code> · ${p.steps} steps · CFG ${p.guidance_scale} · ${p.resolution}px.
              Live per-Slot image generation &amp; streaming wire into <code>/api/compare</code> in Ticket #6.
            </div>
          </div>
        `;

      const footerHtml = session.blindEnabled
        ? `
          <div class="arena-pane-footer">
            <button
              class="arena-vote-btn ${isWinner ? "is-selected" : ""}"
              type="button"
              data-vote-slot="${slot.slot_index}"
            >
              ${isWinner ? `✓ Picked ${escapeHtml(anonLabel)}` : `✓ Vote ${escapeHtml(anonLabel)}`}
            </button>
          </div>
        `
        : "";

      return `
        <div class="arena-pane">
          <div class="arena-pane-header">
            <span class="arena-pane-title">${escapeHtml(title)}</span>
            <span class="arena-pane-timing">${escapeHtml(timing)}</span>
          </div>
          ${bodyHtml}
          ${footerHtml}
        </div>
      `;
    })
    .join("");

  const controlsHtml = `
    <div class="arena-controls-bar">
      ${
        session.blindEnabled
          ? `
            <button id="arena-tie-btn" class="arena-action-pill" type="button">Tie</button>
            <button id="arena-reveal-btn" class="arena-action-pill is-primary" type="button">
              ${session.revealed ? "Hide Labels" : "👁 Reveal"}
            </button>
          `
          : ""
      }
      <button id="arena-reset-btn" class="arena-action-pill" type="button">↻ Reset</button>
    </div>
  `;

  feed.innerHTML = `
    <div class="feed-prompt-row">
      <div class="feed-prompt-bubble" data-reloaded-run-id="${escapeHtml(session.sourceRunId || "")}">
        <div class="feed-prompt-meta">
          <span>${escapeHtml(metaTag)}</span>
          <span>Seed ${p.seed} · ${p.steps} steps · CFG ${p.guidance_scale} · ${p.resolution}px</span>
        </div>
        <div class="feed-prompt-text">${escapeHtml(session.prompt)}</div>
      </div>
    </div>

    <div class="arena-grid">${panesHtml}</div>
    ${controlsHtml}
  `;

  // Wire Arena interactions
  const lightboxItems = orderedSlots
    .filter((s) => Boolean(s.image_url))
    .map((s, idx) => ({
      url: s.image_url,
      caption: isBlindMasked ? BLIND_LABELS[idx] || `Model ${idx + 1}` : s.caption || s.label,
    }));

  feed.querySelectorAll("[data-arena-img]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.arenaImg);
      openLightbox(lightboxItems, idx);
    });
  });

  feed.querySelectorAll("[data-vote-slot]").forEach((btn) => {
    btn.addEventListener("click", () => {
      session.winnerIndex = Number(btn.dataset.voteSlot);
      renderCompareView();
      showToast("Recorded Blind Mode preference.");
    });
  });

  feed.querySelector("#arena-tie-btn")?.addEventListener("click", () => {
    session.winnerIndex = null;
    renderCompareView();
    showToast("Marked as Tie.");
  });

  feed.querySelector("#arena-reveal-btn")?.addEventListener("click", () => {
    session.revealed = !session.revealed;
    renderCompareView();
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
      submitComparisonDraft();
    }
  });

  const toggleBlind = () => {
    state.params.blind_mode = !state.params.blind_mode;
    if (state.compareSession) {
      state.compareSession.blindEnabled = state.params.blind_mode;
      state.compareSession.revealed = !state.params.blind_mode;
    }
    syncComposerControls();
    renderCompareView();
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

  document.getElementById("composer-submit")?.addEventListener("click", submitComparisonDraft);
  document.getElementById("add-slot-btn")?.addEventListener("click", addComparisonSlot);
  document.getElementById("header-shuffle-btn")?.addEventListener("click", shuffleActiveSlots);
  document.getElementById("slot-editor-close")?.addEventListener("click", closeSlotEditor);
}
