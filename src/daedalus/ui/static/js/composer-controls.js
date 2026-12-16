/**
 * Shared ID-parameterized DOM primitives for SDXL & Scratch DDPM composers,
 * starter prompt chips, and viewport-clamped anchored popovers.
 *
 * Consumed by Generate, Compare, and Scratch DDPM workspaces while preserving
 * every workspace's existing stable HTML `#id` contract.
 */

import { escapeHtml } from "./state.js";
import { autoSizeTextarea, formatComposerParamsSummary } from "./ui-helpers.js";

const MAX_DDPM_SEED = 2147483647;

function byId(id) {
  return id ? document.getElementById(id) : null;
}

/**
 * Clamp and position a fixed/floating popover relative to an anchor bounding rect.
 */
export function positionAnchoredPopover(popoverEl, anchorRect, { width = 340, margin = 16, gap = 8 } = {}) {
  if (!popoverEl || !anchorRect) return;
  const clampedLeft = Math.min(
    Math.max(anchorRect.left, margin),
    Math.max(margin, window.innerWidth - width - margin)
  );
  popoverEl.style.top = `${anchorRect.bottom + gap}px`;
  popoverEl.style.left = `${clampedLeft}px`;
}

/**
 * Render clickable starter prompt chips into `containerId`.
 */
export function renderStarterPromptChips(
  containerId,
  prompts,
  { onSelect, dataAttr = "starterIdx", dataAttrHtml = "data-starter-idx" } = {}
) {
  const container = byId(containerId);
  if (!container) return;
  const list = Array.isArray(prompts) ? prompts : [];

  container.innerHTML = list
    .map(
      (item, idx) =>
        `<button class="starter-chip" type="button" ${dataAttrHtml}="${idx}">${escapeHtml(item.label)}</button>`
    )
    .join("");

  container.querySelectorAll(".starter-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset[dataAttr]);
      const starter = list[idx];
      if (!starter) return;
      if (typeof onSelect === "function") {
        onSelect(starter, idx);
      }
    });
  });
}

/* ============================================================================
 * SDXL PARAMETER COMPOSER SYNC & BINDING
 * ========================================================================== */

export function syncSdxlComposerControls(
  ids,
  params,
  { running = false, summaryFormatter = formatComposerParamsSummary } = {}
) {
  if (!ids || !params) return;

  const promptEl = byId(ids.prompt);
  if (promptEl && promptEl.value !== params.prompt) {
    promptEl.value = params.prompt;
    autoSizeTextarea(promptEl);
  }

  const negEl = byId(ids.negativePrompt);
  if (negEl && negEl.value !== params.negative_prompt) {
    negEl.value = params.negative_prompt;
  }

  const seedEl = byId(ids.seed);
  if (seedEl && document.activeElement !== seedEl) {
    seedEl.value = String(params.seed);
  }

  const stepsEl = byId(ids.steps);
  const stepsVal = byId(ids.stepsValue);
  if (stepsEl) stepsEl.value = String(params.steps);
  if (stepsVal) stepsVal.textContent = String(params.steps);

  const cfgEl = byId(ids.cfg);
  const cfgVal = byId(ids.cfgValue);
  if (cfgEl) cfgEl.value = String(params.guidance_scale);
  if (cfgVal) cfgVal.textContent = String(params.guidance_scale);

  const resGroup = byId(ids.resolutionGroup);
  resGroup?.querySelectorAll(".seg-btn").forEach((btn) => {
    const val = Number(btn.dataset.resolution);
    const active = params.resolution <= 768 ? val === 768 : val === 1024;
    btn.classList.toggle("is-active", active);
  });

  const stripEl = byId(ids.captureStrip);
  if (stripEl) stripEl.checked = Boolean(params.capture_strip);

  const triggerEl = byId(ids.triggerWords);
  if (triggerEl) triggerEl.checked = params.apply_trigger_words !== false;

  const summaryEl = byId(ids.summary);
  if (summaryEl) {
    summaryEl.textContent = summaryFormatter(params);
  }

  const submitBtn = byId(ids.submit);
  if (submitBtn) {
    const isRunning = Boolean(running);
    submitBtn.disabled = isRunning;
    submitBtn.classList.toggle("is-running", isRunning);
    submitBtn.classList.toggle("is-ready", !isRunning && Boolean(String(params.prompt || "").trim()));
  }
}

export function bindSdxlComposerControls(
  ids,
  getParams,
  {
    onChange = () => {},
    onSubmit = () => {},
    onSetSettingsOpen = null,
    onTriggerWordsChange = null,
  } = {}
) {
  if (!ids || typeof getParams !== "function") return;

  const promptEl = byId(ids.prompt);
  promptEl?.addEventListener("input", () => {
    getParams().prompt = promptEl.value;
    autoSizeTextarea(promptEl);
    onChange();
  });
  promptEl?.addEventListener("keydown", (evt) => {
    if ((evt.metaKey || evt.ctrlKey) && evt.key === "Enter") {
      evt.preventDefault();
      onSubmit();
    }
  });

  if (typeof onSetSettingsOpen === "function") {
    const toggleSettings = (evt) => {
      evt.stopPropagation();
      const pop = byId(ids.settingsPopover);
      onSetSettingsOpen(Boolean(pop?.hidden));
    };
    byId(ids.settingsBtn)?.addEventListener("click", toggleSettings);
    byId(ids.summary)?.addEventListener("click", toggleSettings);
    byId(ids.closeSettingsBtn)?.addEventListener("click", () => {
      onSetSettingsOpen(false);
    });
  }

  byId(ids.negativePrompt)?.addEventListener("input", (evt) => {
    getParams().negative_prompt = evt.target.value;
  });

  byId(ids.seed)?.addEventListener("input", (evt) => {
    const val = Number.parseInt(evt.target.value, 10);
    if (!Number.isNaN(val) && val >= 0) {
      getParams().seed = val;
      onChange();
    }
  });

  byId(ids.seedRandom)?.addEventListener("click", () => {
    getParams().seed = Math.floor(Math.random() * 999999) + 1;
    onChange();
  });

  byId(ids.steps)?.addEventListener("input", (evt) => {
    const val = Number.parseInt(evt.target.value, 10);
    if (!Number.isNaN(val)) {
      getParams().steps = val;
      onChange();
    }
  });

  byId(ids.cfg)?.addEventListener("input", (evt) => {
    const val = Number.parseFloat(evt.target.value);
    if (!Number.isNaN(val)) {
      getParams().guidance_scale = val;
      onChange();
    }
  });

  byId(ids.resolutionGroup)
    ?.querySelectorAll(".seg-btn")
    .forEach((btn) => {
      btn.addEventListener("click", () => {
        getParams().resolution = Number(btn.dataset.resolution);
        onChange();
      });
    });

  byId(ids.captureStrip)?.addEventListener("change", (evt) => {
    getParams().capture_strip = Boolean(evt.target.checked);
    onChange();
  });

  byId(ids.triggerWords)?.addEventListener("change", (evt) => {
    const enabled = Boolean(evt.target.checked);
    getParams().apply_trigger_words = enabled;
    if (typeof onTriggerWordsChange === "function") {
      onTriggerWordsChange(enabled);
    }
    onChange();
  });

  byId(ids.submit)?.addEventListener("click", onSubmit);
}

/* ============================================================================
 * SCRATCH DDPM PARAMETER COMPOSER SYNC & BINDING
 * ========================================================================== */

export function syncDdpmComposerControls(ids, ddpmParams) {
  if (!ids || !ddpmParams) return;

  const seedEl = byId(ids.seed);
  if (seedEl && document.activeElement !== seedEl) {
    seedEl.value = String(ddpmParams.seed);
  }

  const stepsEl = byId(ids.steps);
  const stepsVal = byId(ids.stepsValue);
  if (stepsEl) stepsEl.value = String(ddpmParams.ddimSteps);
  if (stepsVal) stepsVal.textContent = String(ddpmParams.ddimSteps);

  const gridGroup = byId(ids.gridSizeGroup);
  gridGroup?.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.grid === ddpmParams.gridSize);
  });

  const stripEl = byId(ids.captureStrip);
  if (stripEl) stripEl.checked = Boolean(ddpmParams.captureStrip);
}

export function bindDdpmComposerControls(ids, getDdpmParams, { onChange = () => {}, onSubmit = null } = {}) {
  if (!ids || typeof getDdpmParams !== "function") return;

  byId(ids.seed)?.addEventListener("input", (evt) => {
    const val = Number.parseInt(evt.target.value, 10);
    if (!Number.isNaN(val) && val >= 0) {
      getDdpmParams().seed = Math.min(val, MAX_DDPM_SEED);
      onChange();
    }
  });

  byId(ids.seedRandom)?.addEventListener("click", () => {
    getDdpmParams().seed = Math.floor(Math.random() * 999999) + 1;
    onChange();
  });

  byId(ids.steps)?.addEventListener("input", (evt) => {
    const val = Number.parseInt(evt.target.value, 10);
    if (!Number.isNaN(val)) {
      getDdpmParams().ddimSteps = val;
      onChange();
    }
  });

  byId(ids.gridSizeGroup)
    ?.querySelectorAll(".seg-btn")
    .forEach((btn) => {
      btn.addEventListener("click", () => {
        getDdpmParams().gridSize = btn.dataset.grid || "2x2";
        onChange();
      });
    });

  byId(ids.captureStrip)?.addEventListener("change", (evt) => {
    getDdpmParams().captureStrip = Boolean(evt.target.checked);
    onChange();
  });

  if (ids.submit && typeof onSubmit === "function") {
    byId(ids.submit)?.addEventListener("click", onSubmit);
  }
}
