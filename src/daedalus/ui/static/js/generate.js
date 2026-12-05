/**
 * Dedicated Single-Image Generation Workspace:
 * - Open WebUI / Odysseus-style borderless model selector supporting BOTH:
 *     1. Text-to-Image (SDXL 1.0 Base + 0–2 weighted Style Adapters) via 1-Slot /api/compare/run
 *     2. From-Scratch DDPM (Unconditional Scratch Checkpoints) via 1-Checkpoint /api/ddpm/compare
 * - Clear Local CPU vs. Remote GPU Worker switcher (#generate-compute-toggle)
 * - Clean single-image result canvas with Lightbox zoom, denoising strip, and Run persistence
 */

import { runDdpmComparison, streamComparisonRun } from "./api.js";
import { escapeHtml, showToast, state } from "./state.js";
import { openLightbox } from "./workspaces.js";

let onRunSaved = async () => {};
let onInspectRun = async () => {};
let onOpenWorkerModal = () => {};
let onOpenCompare = () => {};
let onWorkerPoolChanged = async () => {};
let activeAbortController = null;
let blendSectionExpanded = false;

export function configureGenerateCallbacks({
  runSaved,
  inspectRun,
  openWorkerModal,
  openCompare,
  workerPoolChanged,
} = {}) {
  if (runSaved) onRunSaved = runSaved;
  if (inspectRun) onInspectRun = inspectRun;
  if (openWorkerModal) onOpenWorkerModal = openWorkerModal;
  if (openCompare) onOpenCompare = openCompare;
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

function shortAdapterName(adapter) {
  const rawName = adapter?.name || adapter?.id || "";
  const lower = rawName.toLowerCase();
  if (lower.includes("pokemon")) return "Pokemon";
  if (lower.includes("league") || lower.includes("lol")) return "LoL Splash";
  if (lower.includes("anime")) return "Anime";
  return rawName.split(" ")[0] || "Adapter";
}

function hasRemoteWorkers() {
  return (
    (state.workerPool?.total_workers ?? 0) > 0 ||
    (state.workerStatus?.active_workers ?? 0) > 0
  );
}

function hasHealthyWorkers() {
  return (
    (state.workerPool?.healthy_workers ?? 0) > 0 ||
    Boolean(state.ddpm?.workerConnected)
  );
}

function getSelectableCheckpoints() {
  return (state.ddpm?.checkpoints || []).filter(
    (c) => Boolean(c.available) || Boolean(c.remote_available)
  );
}

function getSelectedCheckpoint() {
  const id = state.generate.checkpointId;
  if (!id) return null;
  return (state.ddpm?.checkpoints || []).find((c) => c.id === id) || null;
}

function getCurrentModelLabel() {
  const g = state.generate;
  if (g.modelKind === "ddpm") {
    const ckpt = getSelectedCheckpoint();
    if (!ckpt) return "Scratch DDPM";
    return ckpt.name
      .replace(" Cosine ", " · ")
      .replace(" Linear ", " · ")
      .replace("(Epoch ", "E")
      .replace(")", "");
  }
  const base = state.registry.base_models.find((m) => m.id === g.baseModelId);
  const baseLabel = !base
    ? "SDXL Base"
    : base.architecture === "sdxl"
      ? "SDXL 1.0 Base"
      : base.name;
  if (!g.adapters || !g.adapters.length) {
    return baseLabel;
  }
  const adapterParts = g.adapters.map((ref) => {
    const ad = state.registry.style_adapters.find((a) => a.id === ref.adapter_id);
    return `${shortAdapterName(ad || { id: ref.adapter_id })} · ${formatStrength(ref.strength)}`;
  });
  return adapterParts.join(" + ");
}

function setGenerateNotice(notice) {
  state.generate.notice = notice;
  renderGenerateNotice();
}

export function reconcileGenerateComputeTarget() {
  const g = state.generate;
  const workerHealthy = hasHealthyWorkers();
  if (!g.userSelectedTarget) {
    if (workerHealthy) {
      g.computeTarget = "remote";
    } else if (g.modelKind === "ddpm") {
      const ckpt = getSelectedCheckpoint();
      g.computeTarget = ckpt && !ckpt.available && ckpt.remote_available ? "remote" : "cpu";
    } else {
      g.computeTarget = "cpu";
    }
  } else if (g.computeTarget === "remote" && !hasRemoteWorkers()) {
    g.computeTarget = "cpu";
    g.userSelectedTarget = false;
  }
}

export function handleGenerateWorkerPoolUpdated() {
  reconcileGenerateComputeTarget();
  if (hasRemoteWorkers() && state.generate.notice?.isUnavailableNotice) {
    state.generate.notice = null;
  }
  renderGenerateWorkspace();
}

export function handleGenerateCheckpointsUpdated() {
  const g = state.generate;
  const selectable = getSelectableCheckpoints();
  if (g.checkpointId && !selectable.some((c) => c.id === g.checkpointId)) {
    g.checkpointId = selectable[0]?.id || null;
  }
  reconcileGenerateComputeTarget();
  renderGenerateWorkspace();
}

/* ============================================================================
 * HEADER MODEL SELECTOR & COMPUTE TOGGLE
 * ========================================================================== */

export function setGenerateModelPopoverOpen(isOpen) {
  const pop = document.getElementById("generate-model-popover");
  const btn = document.getElementById("generate-model-btn");
  if (!pop || !btn) return;
  if (isOpen) {
    renderGenerateModelPopover();
    const rect = btn.getBoundingClientRect();
    const popWidth = 396;
    const clampedLeft = Math.min(
      Math.max(rect.left, 16),
      Math.max(16, window.innerWidth - popWidth - 16)
    );
    pop.style.top = `${rect.bottom + 8}px`;
    pop.style.left = `${clampedLeft}px`;
  }
  pop.hidden = !isOpen;
  btn.classList.toggle("is-open", isOpen);
  btn.setAttribute("aria-expanded", String(isOpen));
}

export function setGenerateSettingsOpen(isOpen) {
  const pop = document.getElementById("generate-settings-popover");
  const btn = document.getElementById("generate-settings-btn");
  if (!pop || !btn) return;
  pop.hidden = !isOpen;
  btn.classList.toggle("is-active", isOpen);
  btn.setAttribute("aria-expanded", String(isOpen));
}

function renderGenerateHeader() {
  const labelEl = document.getElementById("generate-model-btn-label");
  const kindBadgeEl = document.getElementById("generate-model-kind-badge");
  const toggleEl = document.getElementById("generate-compute-toggle");
  const mockPill = document.getElementById("generate-mock-pill");
  const remoteDot = document.getElementById("generate-remote-dot");

  const g = state.generate;
  if (labelEl) labelEl.textContent = getCurrentModelLabel();
  if (kindBadgeEl) {
    kindBadgeEl.textContent = g.modelKind === "ddpm" ? "Unconditional DDPM" : "SDXL";
    kindBadgeEl.className = `gen-kind-pill ${g.modelKind === "ddpm" ? "is-ddpm" : "is-sdxl"}`;
  }

  const workerConnected = hasHealthyWorkers();
  const isMock = state.mode === "mock";
  if (mockPill) {
    mockPill.hidden = !isMock || workerConnected;
  }
  if (remoteDot) {
    remoteDot.className = `status-dot ${
      workerConnected
        ? "status-connected"
        : hasRemoteWorkers()
          ? "status-degraded"
          : "status-idle"
    }`;
  }
  if (toggleEl) {
    toggleEl.querySelectorAll(".seg-btn").forEach((btn) => {
      const target = btn.dataset.computeTarget;
      btn.classList.toggle("is-active", target === g.computeTarget);
    });
  }
}

function renderGenerateModelPopover() {
  const body = document.getElementById("generate-model-popover-body");
  if (!body) return;

  const g = state.generate;
  const primaryBase = state.registry.base_models[0];
  const baseId = g.baseModelId || primaryBase?.id || "sdxl-base-1.0";
  const compatibleAdapters = state.registry.style_adapters.filter(
    (a) => a.base_model_id === baseId
  );

  const primaryAdapter = g.adapters[0] || { adapter_id: "", strength: 0.8 };
  const secondaryAdapter = g.adapters[1] || { adapter_id: "", strength: 0.5 };
  if (secondaryAdapter.adapter_id) {
    blendSectionExpanded = true;
  }

  const sdxlPresets = [
    {
      key: "base",
      title: primaryBase?.architecture === "sdxl" ? "SDXL 1.0 Base" : primaryBase?.name || "Base Model",
      sub: "Clean pretrained canvas · No Style Adapter",
      adapterId: "",
      strength: 0.8,
      active: g.modelKind === "sdxl" && g.adapters.length === 0,
    },
    ...compatibleAdapters.map((ad) => ({
      key: ad.id,
      title: ad.name,
      sub: `Style Adapter · default ${formatStrength(ad.default_strength)}`,
      adapterId: ad.id,
      strength: ad.default_strength ?? 0.8,
      active:
        g.modelKind === "sdxl" &&
        g.adapters.length === 1 &&
        g.adapters[0].adapter_id === ad.id,
    })),
  ];

  const checkpoints = getSelectableCheckpoints();
  const workerReady = hasHealthyWorkers();

  const makeAdapterOptions = (selectedId, excludedId = "") =>
    [
      `<option value="">None</option>`,
      ...compatibleAdapters.map((ad) => {
        const disabled = excludedId && ad.id === excludedId && ad.id !== selectedId;
        return `<option value="${escapeHtml(ad.id)}" ${ad.id === selectedId ? "selected" : ""} ${disabled ? "disabled" : ""}>${escapeHtml(ad.name)}</option>`;
      }),
    ].join("");

  const sdxlTuningHtml =
    g.modelKind === "sdxl" && primaryAdapter.adapter_id
      ? `
      <div class="model-picker-tuning">
        <div class="field-block">
          <div class="field-label-row">
            <span class="field-label">Style Strength</span>
            <span id="generate-strength-1-val" class="mono value-pill">${Number(primaryAdapter.strength).toFixed(2)}</span>
          </div>
          <input id="generate-strength-1" class="field-range" type="range" min="0" max="1" step="0.05" value="${Math.min(1, Math.max(0, Number(primaryAdapter.strength)))}" />
        </div>

        <div class="model-picker-blend-wrap">
          <button id="generate-blend-toggle" class="inline-disclosure-btn" type="button" aria-expanded="${String(blendSectionExpanded)}">
            <span>${blendSectionExpanded ? "− Hide 2nd Blend Adapter" : "+ Blend 2nd Style Adapter"}</span>
          </button>
          <div id="generate-blend-fields" class="field-block" ${blendSectionExpanded ? "" : "hidden"}>
            <div class="field-label-row">
              <span class="field-label">Secondary Style Adapter</span>
              <span id="generate-strength-2-val" class="mono value-pill">${
                secondaryAdapter.adapter_id ? Number(secondaryAdapter.strength).toFixed(2) : "Off"
              }</span>
            </div>
            <select id="generate-adapter-2" class="field-select">
              ${makeAdapterOptions(secondaryAdapter.adapter_id, primaryAdapter.adapter_id)}
            </select>
            ${
              secondaryAdapter.adapter_id
                ? `<input id="generate-strength-2" class="field-range" type="range" min="0" max="1" step="0.05" value="${Math.min(1, Math.max(0, Number(secondaryAdapter.strength)))}" />`
                : ""
            }
          </div>
        </div>
      </div>
    `
      : "";

  const ddpmListHtml = checkpoints.length
    ? checkpoints
        .map((ckpt) => {
          const active = g.modelKind === "ddpm" && g.checkpointId === ckpt.id;
          let badge = "";
          if (ckpt.available && ckpt.remote_available) {
            badge = `<span class="badge badge-local">Local + GPU</span>`;
          } else if (ckpt.available) {
            badge = `<span class="badge badge-local">Local CPU</span>`;
          } else {
            badge = `<span class="badge badge-subtle">${workerReady ? "HF · Remote GPU" : "HF · Worker"}</span>`;
          }
          return `
            <button
              class="model-picker-item ${active ? "is-active" : ""}"
              type="button"
              data-pick-ddpm="${escapeHtml(ckpt.id)}"
            >
              <div class="model-picker-item-main">
                <span class="model-picker-item-title">${escapeHtml(ckpt.name)}</span>
                <span class="model-picker-item-sub mono">${escapeHtml(ckpt.in_channels)}×${escapeHtml(ckpt.image_size)}×${escapeHtml(ckpt.image_size)} · ${escapeHtml(ckpt.noise_schedule)} · Epoch ${escapeHtml(ckpt.epoch)}</span>
              </div>
              ${badge}
            </button>
          `;
        })
        .join("")
    : `<div class="model-picker-empty">No ready or hosted Scratch Checkpoints discovered yet.</div>`;

  body.innerHTML = `
    <div class="model-picker-section">
      <div class="model-picker-section-head">
        <span class="model-picker-section-title">Text-to-Image · SDXL 1.0</span>
        <span class="model-picker-section-hint">Prompt-conditioned</span>
      </div>
      <div class="model-picker-list">
        ${sdxlPresets
          .map(
            (item) => `
          <button
            class="model-picker-item ${item.active ? "is-active" : ""}"
            type="button"
            data-pick-sdxl-adapter="${escapeHtml(item.adapterId)}"
            data-pick-sdxl-strength="${escapeHtml(item.strength)}"
          >
            <div class="model-picker-item-main">
              <span class="model-picker-item-title">${escapeHtml(item.title)}</span>
              <span class="model-picker-item-sub">${escapeHtml(item.sub)}</span>
            </div>
            ${item.active ? `<span class="model-picker-check" aria-hidden="true">✓</span>` : ""}
          </button>
        `
          )
          .join("")}
      </div>
      ${sdxlTuningHtml}
    </div>

    <div class="model-picker-divider"></div>

    <div class="model-picker-section">
      <div class="model-picker-section-head">
        <span class="model-picker-section-title">From-Scratch DDPM</span>
        <span class="model-picker-section-hint">Unconditional · No prompt</span>
      </div>
      <div class="model-picker-list">
        ${ddpmListHtml}
      </div>
    </div>
  `;

  // Bind SDXL quick picks
  body.querySelectorAll("[data-pick-sdxl-adapter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const adapterId = btn.dataset.pickSdxlAdapter || "";
      const strength = Number(btn.dataset.pickSdxlStrength || 0.8);
      state.generate.modelKind = "sdxl";
      state.generate.baseModelId = baseId;
      state.generate.adapters = adapterId ? [{ adapter_id: adapterId, strength }] : [];
      blendSectionExpanded = false;
      state.generate.notice = null;
      reconcileGenerateComputeTarget();
      renderGenerateWorkspace();
      renderGenerateModelPopover();
    });
  });

  // Bind DDPM checkpoint picks
  body.querySelectorAll("[data-pick-ddpm]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const ckptId = btn.dataset.pickDdpm || "";
      const ckpt = checkpoints.find((c) => c.id === ckptId);
      if (!ckpt) return;
      state.generate.modelKind = "ddpm";
      state.generate.checkpointId = ckpt.id;
      state.generate.notice = null;
      // Pick the natural compute target for this checkpoint cleanly
      if (ckpt.available && !hasHealthyWorkers()) {
        state.generate.computeTarget = "cpu";
      } else if (!ckpt.available && ckpt.remote_available) {
        state.generate.computeTarget = "remote";
      } else {
        reconcileGenerateComputeTarget();
      }
      setGenerateModelPopoverOpen(false);
      renderGenerateWorkspace();
    });
  });

  // Bind SDXL adapter dropdowns & strength sliders
  const applySdxlTuning = ({ rebuild = false } = {}) => {
    const a1Id = state.generate.adapters[0]?.adapter_id || "";
    const s1El = body.querySelector("#generate-strength-1");
    const a1Str = s1El
      ? Math.min(1, Math.max(0, Number(s1El.value)))
      : (state.generate.adapters[0]?.strength ?? 0.8);

    const a2IdRaw = body.querySelector("#generate-adapter-2")?.value || "";
    const a2Id = a1Id && a2IdRaw && a2IdRaw !== a1Id ? a2IdRaw : "";
    const s2El = body.querySelector("#generate-strength-2");
    const a2Str = s2El
      ? Math.min(1, Math.max(0, Number(s2El.value)))
      : (state.registry.style_adapters.find((a) => a.id === a2Id)?.default_strength ?? 0.5);

    const adapters = [];
    if (a1Id) adapters.push({ adapter_id: a1Id, strength: a1Str });
    if (a2Id) adapters.push({ adapter_id: a2Id, strength: a2Str });
    state.generate.adapters = adapters;
    renderGenerateHeader();
    syncGenerateComposerControls();
    if (rebuild) {
      renderGenerateModelPopover();
    }
  };

  body.querySelector("#generate-adapter-2")?.addEventListener("change", () =>
    applySdxlTuning({ rebuild: true })
  );
  body.querySelector("#generate-strength-1")?.addEventListener("input", (evt) => {
    const valEl = body.querySelector("#generate-strength-1-val");
    if (valEl) valEl.textContent = Number(evt.target.value).toFixed(2);
    applySdxlTuning();
  });
  body.querySelector("#generate-strength-2")?.addEventListener("input", (evt) => {
    const valEl = body.querySelector("#generate-strength-2-val");
    if (valEl) valEl.textContent = Number(evt.target.value).toFixed(2);
    applySdxlTuning();
  });
  body.querySelector("#generate-blend-toggle")?.addEventListener("click", () => {
    blendSectionExpanded = !blendSectionExpanded;
    renderGenerateModelPopover();
  });
}

/* ============================================================================
 * NOTICE BANNER & COMPOSER CONTROLS
 * ========================================================================== */

function renderGenerateNotice() {
  const el = document.getElementById("generate-notice-banner");
  if (!el) return;
  const notice = state.generate.notice;
  if (!notice) {
    el.hidden = true;
    el.innerHTML = "";
    return;
  }

  el.className = `compare-notice notice-${notice.kind || "warning"}`;
  el.hidden = false;
  el.innerHTML = `
    <div class="compare-notice-body">
      <div class="compare-notice-title">${escapeHtml(notice.title)}</div>
      <div class="compare-notice-detail">${escapeHtml(notice.detail)}</div>
    </div>
    <div class="compare-notice-actions">
      ${
        notice.showSwitchToRemote
          ? `<button id="generate-notice-remote-btn" class="ghost-btn-sm" type="button">Use Remote GPU</button>`
          : ""
      }
      ${
        notice.showWorkerAction
          ? `<button id="generate-notice-worker-btn" class="ghost-btn-sm" type="button">Worker Pool</button>`
          : ""
      }
      <button id="generate-notice-dismiss" class="icon-btn-sm" type="button" aria-label="Dismiss notice">
        <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round">
          <line x1="4" y1="4" x2="12" y2="12" />
          <line x1="12" y1="4" x2="4" y2="12" />
        </svg>
      </button>
    </div>
  `;

  el.querySelector("#generate-notice-worker-btn")?.addEventListener("click", () => {
    onOpenWorkerModal();
  });
  el.querySelector("#generate-notice-remote-btn")?.addEventListener("click", () => {
    state.generate.computeTarget = "remote";
    state.generate.userSelectedTarget = true;
    setGenerateNotice(null);
    renderGenerateWorkspace();
  });
  el.querySelector("#generate-notice-dismiss")?.addEventListener("click", () => {
    setGenerateNotice(null);
  });
}

export function renderGenerateStarterChips() {
  const container = document.getElementById("generate-starter-chips");
  if (!container) return;
  container.innerHTML = (state.starterPrompts || [])
    .map(
      (item, idx) =>
        `<button class="starter-chip" type="button" data-gen-starter="${idx}">${escapeHtml(item.label)}</button>`
    )
    .join("");

  container.querySelectorAll("[data-gen-starter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.genStarter);
      const starter = state.starterPrompts[idx];
      if (!starter) return;
      state.generate.params.prompt = starter.prompt;
      syncGenerateComposerControls();
      document.getElementById("generate-prompt")?.focus();
    });
  });
}

export function syncGenerateComposerControls() {
  const g = state.generate;
  const isDdpm = g.modelKind === "ddpm";

  const sdxlComposer = document.getElementById("generate-sdxl-composer");
  const ddpmComposer = document.getElementById("generate-ddpm-composer");
  const starterChips = document.getElementById("generate-starter-chips");
  if (sdxlComposer) sdxlComposer.hidden = isDdpm;
  if (ddpmComposer) ddpmComposer.hidden = !isDdpm;
  if (starterChips) starterChips.hidden = isDdpm || Boolean(g.activeResult);

  // Hero text adapts clearly to Text-to-Image SDXL vs Unconditional DDPM
  const heroSub = document.getElementById("generate-hero-subtitle");
  const heroTip = document.getElementById("generate-hero-tip");
  const heroMeta = document.getElementById("generate-hero-meta");
  if (isDdpm) {
    const ckpt = getSelectedCheckpoint();
    if (heroSub) {
      heroSub.textContent = "Unconditional Scratch DDPM — samples directly from Gaussian noise.";
    }
    if (heroTip) {
      heroTip.textContent = "No text prompt needed. Choose seed, DDIM steps, and Local CPU or Remote GPU above.";
    }
    if (heroMeta) {
      heroMeta.hidden = !ckpt;
      if (ckpt) {
        heroMeta.innerHTML = `
          <span class="param-chip">Checkpoint <strong>${escapeHtml(ckpt.name)}</strong></span>
          <span class="param-chip">Shape <strong>${escapeHtml(ckpt.in_channels)}×${escapeHtml(ckpt.image_size)}×${escapeHtml(ckpt.image_size)}</strong></span>
          <span class="param-chip">Schedule <strong>${escapeHtml(ckpt.noise_schedule)}</strong></span>
        `;
      }
    }
  } else {
    if (heroSub) {
      heroSub.textContent = "Generate images with SDXL 1.0 & fine-tuned Style Adapters.";
    }
    if (heroTip) {
      heroTip.textContent = "Switch between SDXL Style Adapters or unconditional Scratch DDPM models in the top bar.";
    }
    if (heroMeta) {
      heroMeta.hidden = true;
      heroMeta.innerHTML = "";
    }
  }

  // Sync SDXL composer inputs
  const p = g.params;
  const promptEl = document.getElementById("generate-prompt");
  if (promptEl && promptEl.value !== p.prompt) {
    promptEl.value = p.prompt;
    autoSizeTextarea(promptEl);
  }
  const negEl = document.getElementById("gen-param-negative-prompt");
  if (negEl && negEl.value !== p.negative_prompt) negEl.value = p.negative_prompt;
  const seedEl = document.getElementById("gen-param-seed");
  if (seedEl && document.activeElement !== seedEl) seedEl.value = String(p.seed);
  const stepsEl = document.getElementById("gen-param-steps");
  const stepsVal = document.getElementById("gen-param-steps-value");
  if (stepsEl) stepsEl.value = String(p.steps);
  if (stepsVal) stepsVal.textContent = String(p.steps);
  const cfgEl = document.getElementById("gen-param-cfg");
  const cfgVal = document.getElementById("gen-param-cfg-value");
  if (cfgEl) cfgEl.value = String(p.guidance_scale);
  if (cfgVal) cfgVal.textContent = String(p.guidance_scale);
  document.querySelectorAll("#gen-param-resolution .seg-btn").forEach((btn) => {
    const val = Number(btn.dataset.resolution);
    btn.classList.toggle("is-active", p.resolution <= 768 ? val === 768 : val === 1024);
  });
  const stripEl = document.getElementById("gen-param-denoising-strip");
  if (stripEl) stripEl.checked = Boolean(p.capture_strip);

  const summaryEl = document.getElementById("generate-params-summary");
  if (summaryEl) {
    const resTag = p.resolution <= 768 ? "768px" : "1024px";
    const stripTag = p.capture_strip ? " · Strip" : "";
    summaryEl.textContent = `${resTag} · ${p.steps} steps · Seed ${p.seed}${stripTag}`;
  }
  const activeChip = document.getElementById("generate-active-model-chip");
  if (activeChip) activeChip.textContent = getCurrentModelLabel();

  const submitBtn = document.getElementById("generate-submit");
  if (submitBtn) {
    submitBtn.disabled = Boolean(g.running);
    submitBtn.classList.toggle("is-running", Boolean(g.running));
    submitBtn.classList.toggle("is-ready", !g.running && Boolean(p.prompt.trim()));
  }

  // Sync DDPM composer inputs
  const dp = g.ddpmParams;
  const dSeed = document.getElementById("gen-ddpm-seed");
  if (dSeed && document.activeElement !== dSeed) dSeed.value = String(dp.seed);
  const dSteps = document.getElementById("gen-ddpm-steps");
  const dStepsVal = document.getElementById("gen-ddpm-steps-value");
  if (dSteps) dSteps.value = String(dp.ddimSteps);
  if (dStepsVal) dStepsVal.textContent = String(dp.ddimSteps);
  document.querySelectorAll("#gen-ddpm-grid-size .seg-btn").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.grid === dp.gridSize);
  });
  const dStrip = document.getElementById("gen-ddpm-strip");
  if (dStrip) dStrip.checked = Boolean(dp.captureStrip);

  const dSummary = document.getElementById("gen-ddpm-summary");
  const ckpt = getSelectedCheckpoint();
  if (dSummary) {
    const targetLabel = g.computeTarget === "remote" ? "Remote GPU Worker" : "Local CPU";
    dSummary.textContent = ckpt
      ? `${targetLabel} · ${dp.gridSize} grid · ${dp.ddimSteps} DDIM steps · Seed ${dp.seed}`
      : "Choose a Scratch Checkpoint in the top model picker";
  }

  const dSubmit = document.getElementById("generate-ddpm-submit");
  const dSubmitLabel = document.getElementById("generate-ddpm-submit-label");
  if (dSubmit) {
    dSubmit.disabled = Boolean(g.running) || !ckpt;
    dSubmit.classList.toggle("is-loading", Boolean(g.running));
  }
  if (dSubmitLabel) {
    dSubmitLabel.textContent = g.running
      ? g.computeTarget === "remote"
        ? "Sampling on Worker…"
        : "Sampling on CPU…"
      : "Sample Image Grid";
  }
}

/* ============================================================================
 * RESULT STAGE RENDERING
 * ========================================================================== */

export function resetGenerateToHero() {
  if (activeAbortController) {
    activeAbortController.abort();
    activeAbortController = null;
  }
  state.generate.running = false;
  state.generate.activeResult = null;
  state.generate.notice = null;
  setGenerateModelPopoverOpen(false);
  setGenerateSettingsOpen(false);
  renderGenerateWorkspace();
}

function renderGenerateResult() {
  const section = document.getElementById("view-generate");
  const feed = document.getElementById("generate-feed");
  if (!section || !feed) return;

  const result = state.generate.activeResult;
  if (!result) {
    section.classList.add("is-hero");
    feed.innerHTML = "";
    return;
  }

  section.classList.remove("is-hero");
  const isDdpm = result.kind === "ddpm";
  const isLoading = result.status === "running";
  const imgClass = isDdpm ? "pixel-crisp" : "";

  const metaLine = isDdpm
    ? `Seed ${result.seed} · ${result.steps} DDIM steps · ${result.gridSize} grid`
    : `Seed ${result.seed} · ${result.steps} steps · CFG ${result.guidanceScale} · ${result.resolution}px`;

  const modeBadge =
    result.workerLabel ||
    (result.executionMode === "remote"
      ? "Remote GPU"
      : result.executionMode === "mock"
        ? "Mock"
        : "Local CPU");

  const bodyHtml = result.imageUrl
    ? `
      <button
        id="generate-result-img-btn"
        class="generate-result-img-btn"
        type="button"
        title="Click to inspect full resolution in Lightbox"
      >
        <img
          id="generate-result-img"
          class="${imgClass}"
          src="${escapeHtml(result.imageUrl)}"
          alt="${escapeHtml(result.modelLabel)}"
        />
        <span class="slot-zoom-hint">Zoom</span>
      </button>
    `
    : `
      <div class="generate-result-skeleton">
        <div class="arena-skeleton is-active">
          <span class="arena-skeleton-label mono">${
            result.status === "error"
              ? escapeHtml(result.error || "Generation failed")
              : isDdpm
                ? "Running DDIM reverse sampling…"
                : "Generating image…"
          }</span>
        </div>
      </div>
    `;

  const stripHtml = result.stripUrl
    ? `
      <div id="generate-strips-section" class="compare-strips-section">
        <div class="section-heading">
          <h2>Denoising Progression Strip</h2>
          <span class="section-hint">Noise → final image · Click to zoom</span>
        </div>
        <div class="strip-card">
          <div class="strip-caption">${escapeHtml(result.modelLabel)} · Denoising progression</div>
          <button
            id="generate-strip-btn"
            class="strip-image-btn"
            type="button"
            title="Open denoising strip in Lightbox"
          >
            <img src="${escapeHtml(result.stripUrl)}" alt="${escapeHtml(result.modelLabel)} denoising progression" />
          </button>
        </div>
      </div>
    `
    : "";

  feed.innerHTML = `
    <div class="generate-result-shell" data-generated-run-id="${escapeHtml(result.runId || "")}">
      <div class="generate-result-header">
        <div class="generate-result-title-block">
          <div class="generate-result-badges">
            <span class="badge ${isDdpm ? "badge-kind-ddpm" : "badge-kind-comparison"}">${escapeHtml(result.modelLabel)}</span>
            <span class="param-chip">${escapeHtml(modeBadge)}</span>
            ${
              result.elapsedSeconds != null
                ? `<span class="param-chip mono">${Number(result.elapsedSeconds).toFixed(2)}s</span>`
                : isLoading
                  ? `<span class="param-chip mono">Running…</span>`
                  : ""
            }
          </div>
          <div class="generate-result-prompt">${escapeHtml(result.prompt)}</div>
          <div class="generate-result-meta mono">${escapeHtml(metaLine)}</div>
        </div>
        <div class="generate-result-actions">
          ${
            result.runId
              ? `<button id="generate-inspect-btn" class="ghost-btn-sm" type="button">Inspect in Gallery</button>`
              : ""
          }
          <button id="generate-reset-btn" class="ghost-btn-sm" type="button">New</button>
        </div>
      </div>

      <div id="generate-result-card" class="generate-result-card">
        ${bodyHtml}
      </div>

      ${stripHtml}
    </div>
  `;

  const lbItems = [];
  if (result.imageUrl) {
    lbItems.push({ url: result.imageUrl, caption: `${result.modelLabel} · ${result.prompt}` });
  }
  if (result.stripUrl) {
    lbItems.push({ url: result.stripUrl, caption: `${result.modelLabel} · Denoising progression` });
  }
  feed.querySelector("#generate-result-img-btn")?.addEventListener("click", () => {
    if (lbItems.length) openLightbox(lbItems, 0);
  });
  feed.querySelector("#generate-strip-btn")?.addEventListener("click", () => {
    if (lbItems.length > 1) openLightbox(lbItems, 1);
    else if (lbItems.length) openLightbox(lbItems, 0);
  });
  feed.querySelector("#generate-inspect-btn")?.addEventListener("click", () => {
    if (result.runId) {
      onInspectRun(result.runId, "local");
    }
  });
  feed.querySelector("#generate-reset-btn")?.addEventListener("click", resetGenerateToHero);
}

export function renderGenerateWorkspace() {
  renderGenerateHeader();
  renderGenerateNotice();
  syncGenerateComposerControls();
  renderGenerateResult();
}

/* ============================================================================
 * LIVE GENERATION SUBMISSION (1-Slot SDXL OR 1-Checkpoint Scratch DDPM)
 * ========================================================================== */

async function submitSdxlGeneration() {
  const g = state.generate;
  if (g.running) return;
  const prompt = g.params.prompt.trim();
  if (!prompt) {
    showToast("Enter a prompt to generate an image.");
    document.getElementById("generate-prompt")?.focus();
    return;
  }

  const workerPresent = hasRemoteWorkers();
  if (state.mode !== "mock" && !workerPresent) {
    setGenerateNotice({
      kind: "warning",
      title: "SDXL generation requires a Remote GPU Worker or Mock mode",
      detail:
        "Attach a Colab GPU Worker in Worker Pool (or launch with 'daedalus ui --mock'). " +
        "You can also switch the top model picker to a Scratch DDPM checkpoint to sample on Local CPU.",
      showWorkerAction: true,
      isUnavailableNotice: true,
    });
    return;
  }

  setGenerateNotice(null);
  setGenerateSettingsOpen(false);
  setGenerateModelPopoverOpen(false);

  const modelLabel = getCurrentModelLabel();
  const payload = {
    prompt,
    negative_prompt: g.params.negative_prompt || "",
    seed: Number(g.params.seed),
    steps: Number(g.params.steps),
    guidance_scale: Number(g.params.guidance_scale),
    resolution: Number(g.params.resolution),
    capture_strip: Boolean(g.params.capture_strip),
    blind_mode: false,
    slots: [
      {
        base_model_id: g.baseModelId || state.registry.base_models[0]?.id || "sdxl-base-1.0",
        adapters: (g.adapters || []).map((a) => ({
          adapter_id: a.adapter_id,
          strength: Number(a.strength),
        })),
        label: modelLabel,
      },
    ],
  };

  g.running = true;
  g.activeResult = {
    kind: "sdxl",
    status: "running",
    runId: null,
    prompt,
    modelLabel,
    seed: payload.seed,
    steps: payload.steps,
    guidanceScale: payload.guidance_scale,
    resolution: payload.resolution,
    executionMode: workerPresent ? "remote" : state.mode,
    workerLabel: null,
    elapsedSeconds: null,
    imageUrl: null,
    stripUrl: null,
    error: null,
  };
  activeAbortController = new AbortController();
  renderGenerateWorkspace();

  try {
    await streamComparisonRun(payload, {
      signal: activeAbortController.signal,
      onEvent: (evt) => {
        if (!evt || !state.generate.activeResult) return;
        const res = state.generate.activeResult;
        if (evt.event === "slot_completed") {
          res.imageUrl = evt.image_data_url || res.imageUrl;
          res.stripUrl = evt.strip_data_url || null;
          res.elapsedSeconds = evt.elapsed_seconds ?? null;
          res.workerLabel = evt.worker_label || null;
          res.status = evt.error ? "error" : "done";
          res.error = evt.error || null;
          renderGenerateResult();
        } else if (evt.event === "run_saved" && evt.run) {
          res.runId = evt.run.run_id;
          res.status = "done";
          const savedSlot = evt.run.slots?.[0];
          if (savedSlot?.image_url) res.imageUrl = savedSlot.image_url;
          if (savedSlot?.strip_url) res.stripUrl = savedSlot.strip_url;
          renderGenerateResult();
          showToast(`Saved generated image (${modelLabel}) to Runs Gallery.`);
          onRunSaved(evt.run);
        } else if (evt.event === "error") {
          res.status = "error";
          res.error = evt.detail || "Generation failed.";
          setGenerateNotice({
            kind: "error",
            title: "Image generation failed",
            detail: res.error,
            showWorkerAction: state.mode !== "mock",
          });
          renderGenerateResult();
        }
      },
    });
  } catch (err) {
    if (err.name === "AbortError") return;
    if (state.generate.activeResult) {
      state.generate.activeResult.status = "error";
      state.generate.activeResult.error = err.detail || err.message;
    }
    setGenerateNotice({
      kind: err.status === 503 ? "warning" : "error",
      title: err.status === 503 ? "Remote GPU Worker required" : "Generation failed",
      detail: err.detail || err.message || "Unexpected error generating image.",
      showWorkerAction: err.status === 503 || state.mode !== "mock",
      isUnavailableNotice: err.status === 503,
    });
  } finally {
    state.generate.running = false;
    activeAbortController = null;
    renderGenerateWorkspace();
  }
}

async function submitDdpmGeneration() {
  const g = state.generate;
  if (g.running) return;
  const ckpt = getSelectedCheckpoint();
  if (!ckpt) {
    showToast("Select a Scratch DDPM checkpoint from the top model picker.");
    return;
  }

  const target = g.computeTarget;
  if (target === "remote" && !hasHealthyWorkers()) {
    setGenerateNotice({
      kind: "warning",
      title: "Connect a Remote GPU Worker first",
      detail: `Attach a Worker in Worker Pool to sample "${ckpt.name}" on GPU, or switch Compute to Local CPU.`,
      showWorkerAction: true,
      isUnavailableNotice: true,
    });
    return;
  }
  if (target === "cpu" && !ckpt.available) {
    setGenerateNotice({
      kind: "warning",
      title: `"${ckpt.name}" is hosted on Hugging Face (not downloaded locally)`,
      detail: hasHealthyWorkers()
        ? "Switch Compute to Remote GPU to sample it immediately on your connected Worker."
        : "Connect a Remote GPU Worker in Worker Pool to sample it directly from Hugging Face.",
      showSwitchToRemote: hasHealthyWorkers() && ckpt.remote_available,
      showWorkerAction: !hasHealthyWorkers(),
      isUnavailableNotice: true,
    });
    return;
  }
  if (target === "remote" && !ckpt.remote_available) {
    setGenerateNotice({
      kind: "warning",
      title: `"${ckpt.name}" is local-only`,
      detail: "Switch Compute to Local CPU to sample this local checkpoint.",
      showWorkerAction: false,
    });
    return;
  }

  setGenerateNotice(null);
  setGenerateModelPopoverOpen(false);

  const dp = g.ddpmParams;
  g.running = true;
  g.activeResult = {
    kind: "ddpm",
    status: "running",
    runId: null,
    prompt: `Unconditional ${ckpt.in_channels}×${ckpt.image_size}×${ckpt.image_size} ${ckpt.dataset} · ${ckpt.noise_schedule} DDIM`,
    modelLabel: ckpt.name,
    seed: Number(dp.seed),
    steps: Number(dp.ddimSteps),
    gridSize: dp.gridSize,
    executionMode: target === "remote" ? "remote" : "local",
    workerLabel: null,
    elapsedSeconds: null,
    imageUrl: null,
    stripUrl: null,
    error: null,
  };
  renderGenerateWorkspace();

  try {
    const runDetail = await runDdpmComparison({
      checkpointIds: [ckpt.id],
      seed: Number(dp.seed),
      ddimSteps: Number(dp.ddimSteps),
      gridSize: dp.gridSize,
      captureStrip: Boolean(dp.captureStrip),
      executionTarget: target,
    });
    const slot = runDetail.slots?.[0];
    const strip = runDetail.strips?.[0];
    g.activeResult = {
      kind: "ddpm",
      status: "done",
      runId: runDetail.run_id,
      prompt: runDetail.parameters?.prompt || g.activeResult.prompt,
      modelLabel: slot?.label || ckpt.name,
      seed: Number(dp.seed),
      steps: Number(dp.ddimSteps),
      gridSize: dp.gridSize,
      executionMode: runDetail.parameters?.execution_mode || (target === "remote" ? "remote" : "local"),
      workerLabel: slot?.worker_label || (target === "remote" ? "Remote Worker" : "local-cpu"),
      elapsedSeconds: slot?.elapsed_seconds ?? null,
      imageUrl: slot?.image_url || null,
      stripUrl: strip?.strip_url || null,
      error: null,
    };
    showToast(`Saved Scratch DDPM image (${ckpt.name}) to Runs Gallery.`);
    await onRunSaved(runDetail);
    if (target === "remote") {
      await onWorkerPoolChanged();
    }
  } catch (err) {
    if (g.activeResult) {
      g.activeResult.status = "error";
      g.activeResult.error = err.message;
    }
    setGenerateNotice({
      kind: "error",
      title: "Scratch DDPM sampling failed",
      detail: err.message,
      showWorkerAction: target === "remote",
    });
    showToast(`Sampling failed: ${err.message}`);
  } finally {
    g.running = false;
    renderGenerateWorkspace();
  }
}

/* ============================================================================
 * EVENT BINDINGS
 * ========================================================================== */

export function bindGenerateEvents() {
  document.getElementById("generate-model-popover")?.addEventListener("click", (evt) => {
    evt.stopPropagation();
  });
  document.getElementById("generate-model-btn")?.addEventListener("click", (evt) => {
    evt.stopPropagation();
    const pop = document.getElementById("generate-model-popover");
    setGenerateModelPopoverOpen(Boolean(pop?.hidden));
  });
  document.getElementById("generate-model-popover-close")?.addEventListener("click", () => {
    setGenerateModelPopoverOpen(false);
  });

  // Quick "+" shortcut next to model picker jumps straight to Compare workspace
  document.getElementById("generate-compare-shortcut-btn")?.addEventListener("click", () => {
    onOpenCompare();
  });

  // Compute target switcher (Local CPU | Remote GPU)
  document.querySelectorAll("#generate-compute-toggle .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.computeTarget === "remote" ? "remote" : "cpu";
      if (target === "remote" && !hasHealthyWorkers()) {
        showToast("Attach a Remote GPU Worker in Worker Pool to run on GPU.");
        onOpenWorkerModal();
        return;
      }
      state.generate.computeTarget = target;
      state.generate.userSelectedTarget = true;
      state.generate.notice = null;
      renderGenerateWorkspace();
    });
  });

  // SDXL Prompt Composer bindings
  const promptEl = document.getElementById("generate-prompt");
  promptEl?.addEventListener("input", () => {
    state.generate.params.prompt = promptEl.value;
    autoSizeTextarea(promptEl);
    syncGenerateComposerControls();
  });
  promptEl?.addEventListener("keydown", (evt) => {
    if ((evt.metaKey || evt.ctrlKey) && evt.key === "Enter") {
      evt.preventDefault();
      submitSdxlGeneration();
    }
  });

  const toggleSettings = (evt) => {
    evt.stopPropagation();
    const pop = document.getElementById("generate-settings-popover");
    setGenerateSettingsOpen(Boolean(pop?.hidden));
  };
  document.getElementById("generate-settings-btn")?.addEventListener("click", toggleSettings);
  document.getElementById("generate-params-summary")?.addEventListener("click", toggleSettings);
  document.getElementById("generate-close-settings-btn")?.addEventListener("click", () => {
    setGenerateSettingsOpen(false);
  });

  document.getElementById("gen-param-negative-prompt")?.addEventListener("input", (evt) => {
    state.generate.params.negative_prompt = evt.target.value;
  });
  document.getElementById("gen-param-seed")?.addEventListener("input", (evt) => {
    const val = Number.parseInt(evt.target.value, 10);
    if (!Number.isNaN(val) && val >= 0) {
      state.generate.params.seed = val;
      syncGenerateComposerControls();
    }
  });
  document.getElementById("gen-param-seed-random")?.addEventListener("click", () => {
    state.generate.params.seed = Math.floor(Math.random() * 999999) + 1;
    syncGenerateComposerControls();
  });
  document.getElementById("gen-param-steps")?.addEventListener("input", (evt) => {
    state.generate.params.steps = Number.parseInt(evt.target.value, 10);
    syncGenerateComposerControls();
  });
  document.getElementById("gen-param-cfg")?.addEventListener("input", (evt) => {
    state.generate.params.guidance_scale = Number.parseFloat(evt.target.value);
    syncGenerateComposerControls();
  });
  document.querySelectorAll("#gen-param-resolution .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.generate.params.resolution = Number(btn.dataset.resolution);
      syncGenerateComposerControls();
    });
  });
  document.getElementById("gen-param-denoising-strip")?.addEventListener("change", (evt) => {
    state.generate.params.capture_strip = Boolean(evt.target.checked);
    syncGenerateComposerControls();
  });
  document.getElementById("generate-submit")?.addEventListener("click", submitSdxlGeneration);

  // DDPM Composer bindings
  document.getElementById("gen-ddpm-seed")?.addEventListener("input", (evt) => {
    const val = Number.parseInt(evt.target.value, 10);
    if (!Number.isNaN(val) && val >= 0) {
      state.generate.ddpmParams.seed = Math.min(val, 2147483647);
      syncGenerateComposerControls();
    }
  });
  document.getElementById("gen-ddpm-seed-random")?.addEventListener("click", () => {
    state.generate.ddpmParams.seed = Math.floor(Math.random() * 999999) + 1;
    syncGenerateComposerControls();
  });
  document.getElementById("gen-ddpm-steps")?.addEventListener("input", (evt) => {
    const val = Number.parseInt(evt.target.value, 10);
    if (!Number.isNaN(val)) {
      state.generate.ddpmParams.ddimSteps = val;
      syncGenerateComposerControls();
    }
  });
  document.querySelectorAll("#gen-ddpm-grid-size .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.generate.ddpmParams.gridSize = btn.dataset.grid || "2x2";
      syncGenerateComposerControls();
    });
  });
  document.getElementById("gen-ddpm-strip")?.addEventListener("change", (evt) => {
    state.generate.ddpmParams.captureStrip = Boolean(evt.target.checked);
    syncGenerateComposerControls();
  });
  document.getElementById("generate-ddpm-submit")?.addEventListener("click", submitDdpmGeneration);
}
