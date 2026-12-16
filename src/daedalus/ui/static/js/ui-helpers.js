/**
 * Shared pure formatting/compute-target rules and DOM helpers for Daedalus Studio.
 *
 * Pure helpers (top section) touch zero DOM globals so `node --test` can import
 * and verify them directly with zero mocking or npm packages.
 */

import { escapeHtml, formatStrength, shortAdapterName, showToast } from "./state.js";

/* ============================================================================
 * PURE FORMATTING HELPERS (ZERO DOM)
 * ========================================================================== */

export function formatCheckpointShortName(name, fallback = "Scratch DDPM") {
  if (!name) return fallback;
  return String(name)
    .replace(" Cosine ", " · ")
    .replace(" Linear ", " · ")
    .replace("(Epoch ", "E")
    .replace(")", "");
}

export function getSlotTriggerWords(adapters, registry) {
  const styleAdapters = registry?.style_adapters || [];
  const active = (adapters || [])
    .map((ref, idx) => {
      const strength = Number(ref?.strength ?? 0);
      if (strength <= 0) return null;
      const adapter = styleAdapters.find((a) => a.id === ref.adapter_id);
      const word = typeof adapter?.trigger_word === "string" ? adapter.trigger_word.trim() : "";
      return word ? { idx, strength, word } : null;
    })
    .filter(Boolean);

  active.sort((a, b) => (b.strength !== a.strength ? b.strength - a.strength : a.idx - b.idx));

  const seen = new Set();
  const words = [];
  for (const item of active) {
    const lower = item.word.toLowerCase();
    if (seen.has(lower)) continue;
    seen.add(lower);
    words.push(item.word);
  }
  return words;
}

export function slotHasTriggerWords(adapters, registry) {
  return getSlotTriggerWords(adapters, registry).length > 0;
}

export function formatSlotLabel(
  baseModelId,
  adapters,
  registry,
  { sdxlBaseLabel = "SDXL Base", missingBaseLabel = null, applyTriggerWords = true } = {}
) {
  const baseModels = registry?.base_models || [];
  const styleAdapters = registry?.style_adapters || [];
  const base = baseModels.find((m) => m.id === baseModelId);
  if (!adapters || !adapters.length) {
    if (!base) return missingBaseLabel ?? baseModelId ?? "Base";
    return base.architecture === "sdxl" ? sdxlBaseLabel : base.name;
  }
  const parts = adapters.map((ref) => {
    const adapter = styleAdapters.find((a) => a.id === ref.adapter_id);
    return `${shortAdapterName(adapter || { id: ref.adapter_id })} · ${formatStrength(ref.strength)}`;
  });
  const baseLabel = parts.join(" + ");
  if (applyTriggerWords === false && slotHasTriggerWords(adapters, registry)) {
    return `${baseLabel} (no trigger)`;
  }
  return baseLabel;
}

export function formatAnonymousSlotLabel(displayIdx) {
  if (displayIdx >= 0 && displayIdx < 26) {
    return `Model ${String.fromCharCode(65 + displayIdx)}`;
  }
  return `Model ${displayIdx + 1}`;
}

export function formatComposerParamsSummary({
  resolution,
  steps,
  seed,
  capture_strip,
  apply_trigger_words = true,
}) {
  const resTag = Number(resolution) <= 768 ? "768px" : "1024px";
  const stripTag = capture_strip ? " · Strip" : "";
  const triggerTag = apply_trigger_words === false ? " · Triggers off" : "";
  return `${resTag} · ${steps} steps · Seed ${seed}${stripTag}${triggerTag}`;
}

export function formatHeaderComputeLabel(workerStatus) {
  const kind = workerStatus?.kind || "local_cpu";
  if (kind === "connected") {
    return `Remote Worker (${workerStatus.active_workers || 1})`;
  }
  if (kind === "mock") {
    return "Mock Mode";
  }
  if (kind === "degraded") {
    return "Workers Offline";
  }
  if (kind === "local_gpu") {
    return "Local GPU";
  }
  return "Local CPU · Connect Worker";
}

export function formatWorkerHealthSummary(worker) {
  const health = worker?.health;
  if (!health) {
    return { healthy: false, text: "Not probed yet", modeTag: null };
  }
  if (health.healthy) {
    const parts = [];
    if (health.mode) parts.push(health.mode.toUpperCase());
    if (health.loaded_base_model) parts.push(health.loaded_base_model);
    if (health.latency_ms != null) parts.push(`${Math.round(health.latency_ms)}ms`);
    return {
      healthy: true,
      text: parts.join(" · ") || "Healthy",
      modeTag: health.mode || null,
    };
  }
  return {
    healthy: false,
    text: health.error || "Unreachable",
    modeTag: health.mode || null,
  };
}

export function resolveRemoteDotStatus({ hasHealthyWorkers, hasConfiguredWorkers }) {
  if (hasHealthyWorkers) return "status-connected";
  if (hasConfiguredWorkers) return "status-degraded";
  return "status-idle";
}

/* ============================================================================
 * PURE COMPUTE-TARGET & EXECUTION-GUARD RULES (ZERO DOM)
 * ========================================================================== */

export function isCheckpointReadyForTarget(ckpt, target, hasHealthyWorkers) {
  if (!ckpt) return false;
  if (target === "remote") {
    return Boolean(ckpt.remote_available) && Boolean(hasHealthyWorkers);
  }
  return Boolean(ckpt.available);
}

export function resolveGenerateComputeTarget({
  currentTarget = "cpu",
  userSelectedTarget = false,
  modelKind = "sdxl",
  selectedCheckpoint = null,
  hasHealthyWorkers = false,
  hasConfiguredWorkers = false,
}) {
  if (!userSelectedTarget) {
    if (hasHealthyWorkers) {
      return { computeTarget: "remote", userSelectedTarget: false };
    }
    if (modelKind === "ddpm") {
      const preferRemote = Boolean(
        selectedCheckpoint && !selectedCheckpoint.available && selectedCheckpoint.remote_available
      );
      return { computeTarget: preferRemote ? "remote" : "cpu", userSelectedTarget: false };
    }
    return { computeTarget: "cpu", userSelectedTarget: false };
  }

  if (currentTarget === "remote" && !hasConfiguredWorkers) {
    return { computeTarget: "cpu", userSelectedTarget: false };
  }
  return { computeTarget: currentTarget, userSelectedTarget };
}

export function resolveDdpmComputeTarget({
  currentTarget = "cpu",
  userSelectedTarget = false,
  checkpoints = [],
  hasHealthyWorkers = false,
}) {
  const localReadyCount = checkpoints.filter((c) =>
    isCheckpointReadyForTarget(c, "cpu", hasHealthyWorkers)
  ).length;
  const remoteReadyCount = checkpoints.filter((c) =>
    isCheckpointReadyForTarget(c, "remote", hasHealthyWorkers)
  ).length;

  if (!userSelectedTarget) {
    if (remoteReadyCount >= 2 && localReadyCount < 2) {
      return { computeTarget: "remote", userSelectedTarget: false };
    }
    if (currentTarget === "remote" && !hasHealthyWorkers && localReadyCount > 0) {
      return { computeTarget: "cpu", userSelectedTarget: false };
    }
    return { computeTarget: currentTarget, userSelectedTarget: false };
  }

  if (currentTarget === "remote" && !hasHealthyWorkers && localReadyCount >= 2) {
    return { computeTarget: "cpu", userSelectedTarget: false };
  }
  return { computeTarget: currentTarget, userSelectedTarget };
}

export function evaluateSdxlGenerateGuard({ mode, computeTarget, hasConfiguredWorkers }) {
  if (mode === "mock") return null;
  if (computeTarget === "cpu") {
    return {
      kind: "warning",
      title: "SDXL 1.0 requires Remote Worker (cannot run on Local CPU)",
      detail: hasConfiguredWorkers
        ? "Switch Compute to Remote Worker to run SDXL on your connected GPU Worker, or pick a Scratch Checkpoint for Local CPU."
        : "Attach a Remote Worker in Worker Pool (or launch with 'daedalus ui --mock'). You can also select a Scratch Checkpoint to sample on Local CPU.",
      showSwitchToRemote: Boolean(hasConfiguredWorkers),
      showWorkerAction: !hasConfiguredWorkers,
      isUnavailableNotice: true,
    };
  }
  if (!hasConfiguredWorkers) {
    return {
      kind: "warning",
      title: "SDXL generation requires a Remote Worker or Mock mode",
      detail:
        "Attach a GPU Worker in Worker Pool (or launch with 'daedalus ui --mock'). " +
        "You can also switch the top picker to a Scratch Checkpoint to sample on Local CPU.",
      showSwitchToRemote: false,
      showWorkerAction: true,
      isUnavailableNotice: true,
    };
  }
  return null;
}

export function evaluateDdpmGenerateGuard({ checkpoint, computeTarget, hasHealthyWorkers }) {
  if (!checkpoint) return null;
  if (computeTarget === "remote" && !hasHealthyWorkers) {
    return {
      kind: "warning",
      title: "Connect a Remote GPU Worker first",
      detail: `Attach a Worker in Worker Pool to sample "${checkpoint.name}" on GPU, or switch Compute to Local CPU.`,
      showSwitchToRemote: false,
      showWorkerAction: true,
      isUnavailableNotice: true,
    };
  }
  if (computeTarget === "cpu" && !checkpoint.available) {
    return {
      kind: "warning",
      title: `"${checkpoint.name}" is hosted on Hugging Face (not downloaded locally)`,
      detail: hasHealthyWorkers
        ? "Switch Compute to Remote GPU to sample it immediately on your connected Worker."
        : "Connect a Remote GPU Worker in Worker Pool to sample it directly from Hugging Face.",
      showSwitchToRemote: Boolean(hasHealthyWorkers && checkpoint.remote_available),
      showWorkerAction: !hasHealthyWorkers,
      isUnavailableNotice: true,
    };
  }
  if (computeTarget === "remote" && !checkpoint.remote_available) {
    return {
      kind: "warning",
      title: `"${checkpoint.name}" is local-only`,
      detail: "Switch Compute to Local CPU to sample this local checkpoint.",
      showSwitchToRemote: false,
      showWorkerAction: false,
      isUnavailableNotice: false,
    };
  }
  return null;
}

export function evaluateCompareGuard({ mode, slotCount, hasConfiguredWorkers }) {
  if (slotCount < 2) {
    return {
      kind: "error",
      title: "At least 2 Slots required",
      detail: "Add another Slot in the top bar before running a side-by-side Comparison.",
      showWorkerAction: false,
      isUnavailableNotice: false,
    };
  }
  if (mode !== "mock" && !hasConfiguredWorkers) {
    return {
      kind: "warning",
      title: "Live SDXL inference requires Mock mode or a remote GPU Worker",
      detail:
        "Live SDXL Comparisons are unavailable in Local CPU mode. Attach a remote GPU Worker " +
        "in Worker Pool or launch with 'daedalus ui --mock' for instant zero-GPU mode.",
      showWorkerAction: true,
      isUnavailableNotice: true,
    };
  }
  return null;
}

export function evaluateDdpmRunState({
  running = false,
  selectedCount = 0,
  availableCount = 0,
  computeTarget = "cpu",
  hasHealthyWorkers = false,
  ddimSteps = 50,
  seed = 42,
  gridSize = "2x2",
}) {
  const isRemote = computeTarget === "remote";
  const targetLabel = isRemote ? "Remote Worker" : "Local CPU";
  const canRun = !running && selectedCount >= 1 && selectedCount <= 4;

  let runTitle;
  if (canRun) {
    runTitle = `Run deterministic ${targetLabel} DDIM (${ddimSteps} steps) across ${selectedCount} Scratch Checkpoint${selectedCount === 1 ? "" : "s"}`;
  } else if (isRemote && !hasHealthyWorkers) {
    runTitle = "Connect a remote GPU Worker in Worker Pool first, or switch Compute to Local CPU";
  } else if (availableCount < 1) {
    runTitle = "Need at least 1 ready Scratch Checkpoint for this compute target";
  } else {
    runTitle = "Select 1 to 4 ready Scratch Checkpoints";
  }

  let runLabel;
  if (running) {
    runLabel = isRemote ? "Sampling on Worker…" : "Sampling on CPU…";
  } else if (selectedCount === 1) {
    runLabel = "Sample Checkpoint";
  } else {
    runLabel = "Compare Checkpoints";
  }

  let statusText;
  if (running) {
    statusText = `Running ${ddimSteps}-step DDIM on ${targetLabel} across ${selectedCount} checkpoint${selectedCount === 1 ? "" : "s"} (seed ${seed})…`;
  } else if (isRemote && !hasHealthyWorkers) {
    statusText =
      "No Remote Worker connected — open Worker Pool to attach a remote GPU Worker, or switch to Local CPU";
  } else if (availableCount < 1) {
    statusText = isRemote
      ? "No remotely hosted Scratch Checkpoints available for Worker sampling"
      : "No local .pt files on disk — switch Compute to Remote Worker or run `daedalus ddpm train`";
  } else if (selectedCount < 1) {
    statusText = `Select 1–4 ready Scratch Checkpoints above (${targetLabel})`;
  } else {
    statusText = `Ready (${targetLabel}) · Shared seed ${seed} · ${gridSize} grid · saves Run automatically`;
  }

  return { canRun, runTitle, runLabel, statusText };
}

export function resolveBenchmarkNoticeState({
  error = null,
  loaded = false,
  executionAvailable = false,
  unavailableReason = null,
}) {
  if (error) {
    return {
      kind: "error",
      text: error,
      workerActionLabel: "Worker Pool",
    };
  }
  if (loaded && !executionAvailable && unavailableReason) {
    return {
      kind: null,
      text: unavailableReason,
      workerActionLabel: "Open Worker Pool",
    };
  }
  return null;
}

/* ============================================================================
 * PURE LIGHTBOX REGISTRY & DENOISING-STRIP HTML BUILDER (ZERO DOM)
 * ========================================================================== */

/**
 * Create a lightweight registry for Lightbox items with optional URL deduplication.
 */
export function createLightboxRegistry({ deduplicateByUrl = false } = {}) {
  const items = [];
  const indexByUrl = new Map();

  function register(url, caption = "") {
    if (!url) return -1;
    if (deduplicateByUrl && indexByUrl.has(url)) {
      return indexByUrl.get(url);
    }
    const idx = items.push({ url, caption: caption || "" }) - 1;
    if (deduplicateByUrl) {
      indexByUrl.set(url, idx);
    }
    return idx;
  }

  function getIndex(url) {
    if (!url) return -1;
    if (deduplicateByUrl) {
      return indexByUrl.has(url) ? indexByUrl.get(url) : -1;
    }
    return items.findIndex((item) => item.url === url);
  }

  return {
    items,
    register,
    getIndex,
    get size() {
      return items.length;
    },
  };
}

/**
 * Render one or more Denoising Progression Strip cards (with optional section wrapper).
 * Pure zero-DOM string builder shared across Generate, Compare, Scratch DDPM, and Gallery.
 */
export function renderDenoisingStripsHtml(
  strips,
  {
    includeSection = true,
    sectionId = "",
    sectionClass = "compare-strips-section",
    listId = "",
    listClass = "run-strips",
    wrapList = true,
    title = "Denoising Progression Strips",
    hint = "Intermediate sampling snapshots from noise to image",
    cardClass = "strip-card",
    buttonClass = "strip-image-btn",
    dataAttr = "data-lb-index",
    buttonTitle = "Open denoising strip in Lightbox",
  } = {}
) {
  const validStrips = (Array.isArray(strips) ? strips : []).filter((s) =>
    Boolean(s && (s.url || s.strip_url))
  );
  if (!validStrips.length) return "";

  const cardsHtml = validStrips
    .map((strip, idx) => {
      const url = strip.url || strip.strip_url;
      const caption = strip.caption || strip.label || "Denoising progression";
      const alt = strip.alt || caption;
      const idAttr = strip.buttonId ? ` id="${escapeHtml(strip.buttonId)}"` : "";
      const dataIdx = strip.dataIndex !== undefined ? strip.dataIndex : idx;
      const dataAttrHtml =
        dataAttr && dataIdx !== null && dataIdx !== undefined
          ? ` ${dataAttr}="${escapeHtml(dataIdx)}"`
          : "";

      return `
        <div class="${escapeHtml(cardClass)}">
          <div class="strip-caption">${escapeHtml(caption)}</div>
          <button${idAttr} class="${escapeHtml(buttonClass)}" type="button"${dataAttrHtml} title="${escapeHtml(buttonTitle)}">
            <img src="${escapeHtml(url)}" alt="${escapeHtml(alt)}" />
          </button>
        </div>
      `;
    })
    .join("");

  if (!includeSection) {
    return cardsHtml;
  }

  const sectionIdAttr = sectionId ? ` id="${escapeHtml(sectionId)}"` : "";
  const listIdAttr = listId ? ` id="${escapeHtml(listId)}"` : "";
  const bodyHtml = wrapList
    ? `<div${listIdAttr} class="${escapeHtml(listClass)}">${cardsHtml}</div>`
    : cardsHtml;

  return `
    <div${sectionIdAttr} class="${escapeHtml(sectionClass)}">
      <div class="section-heading">
        <h2>${escapeHtml(title)}</h2>
        ${hint ? `<span class="section-hint">${escapeHtml(hint)}</span>` : ""}
      </div>
      ${bodyHtml}
    </div>
  `;
}

export function filterSidebarRuns(runs, query = "", { limit = 18 } = {}) {
  const list = Array.isArray(runs) ? runs : [];
  const needle = String(query || "").trim().toLowerCase();
  if (!needle) {
    return list.slice(0, limit);
  }
  return list
    .filter((run) => {
      const fields = [run?.title, run?.prompt, run?.kind, run?.origin, run?.run_id];
      return fields.some((val) => String(val || "").toLowerCase().includes(needle));
    })
    .slice(0, limit);
}

/* ============================================================================
 * DOM HELPERS
 * ========================================================================== */

const CHECKMARK_SVG =
  '<svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="3.5 8.5 6.5 11.5 12.5 4.8" /></svg>';

export async function copyTextWithFeedback(btn, text, label = "Text", { onNotify } = {}) {
  const value = String(text ?? "");
  if (!value) return false;
  try {
    await navigator.clipboard.writeText(value);
  } catch {
    const notify = typeof onNotify === "function" ? onNotify : showToast;
    notify(`Could not copy ${label.toLowerCase()}.`);
    return false;
  }

  if (btn) {
    const iconSlot = btn.querySelector("[data-copy-icon]") || btn.querySelector("svg");
    if (iconSlot) {
      if (!btn.dataset.origIconHtml) {
        btn.dataset.origIconHtml = iconSlot.outerHTML;
      }
      if (btn._copyFeedbackTimer) {
        window.clearTimeout(btn._copyFeedbackTimer);
      }
      const wrapper = document.createElement("span");
      wrapper.innerHTML = CHECKMARK_SVG;
      const checkSvg = wrapper.firstElementChild;
      if (checkSvg) {
        const w = iconSlot.getAttribute("width");
        const h = iconSlot.getAttribute("height");
        if (w) checkSvg.setAttribute("width", w);
        if (h) checkSvg.setAttribute("height", h);
        checkSvg.setAttribute("data-copy-icon", "true");
        iconSlot.replaceWith(checkSvg);
      }
      btn.classList.add("is-copied");
      btn._copyFeedbackTimer = window.setTimeout(() => {
        const current = btn.querySelector("[data-copy-icon]");
        if (current && btn.dataset.origIconHtml) {
          const restore = document.createElement("span");
          restore.innerHTML = btn.dataset.origIconHtml;
          if (restore.firstElementChild) {
            current.replaceWith(restore.firstElementChild);
          }
        }
        btn.classList.remove("is-copied");
        btn._copyFeedbackTimer = null;
      }, 1400);
    }
  }

  const notify = typeof onNotify === "function" ? onNotify : showToast;
  notify(`${label} copied to clipboard.`);
  return true;
}

export function autoSizeTextarea(textarea, { minHeight = 52, maxHeight = 180 } = {}) {
  if (!textarea) return;
  textarea.style.height = "auto";
  textarea.style.height = `${Math.min(Math.max(textarea.scrollHeight, minHeight), maxHeight)}px`;
}

/**
 * Render or clear an inline notice banner element.
 * Supports both structured `{ title, detail }` notices (Generate/Compare)
 * and single-line `{ text }` notices (Benchmark).
 */
export function renderNoticeBanner(el, notice) {
  if (!el) return;
  if (!notice) {
    el.hidden = true;
    el.innerHTML = "";
    return;
  }

  const kindClass = notice.kind ? ` notice-${notice.kind}` : "";
  el.className = `compare-notice${kindClass}`;
  el.hidden = false;

  const bodyHtml = notice.title
    ? `
      <div class="compare-notice-body">
        <div class="compare-notice-title">${escapeHtml(notice.title)}</div>
        ${notice.detail ? `<div class="compare-notice-detail">${escapeHtml(notice.detail)}</div>` : ""}
      </div>
    `
    : `<span class="compare-notice-text">${escapeHtml(notice.text || notice.detail || "")}</span>`;

  const actions = Array.isArray(notice.actions) ? notice.actions : [];
  const actionButtonsHtml = actions
    .map((action, idx) => {
      const idAttr = action.id ? ` id="${escapeHtml(action.id)}"` : "";
      const cls = action.className || "ghost-btn-sm";
      return `<button${idAttr} class="${escapeHtml(cls)}" type="button" data-notice-action="${idx}">${escapeHtml(action.label)}</button>`;
    })
    .join("");

  const dismissHtml = notice.onDismiss
    ? `
      <button${notice.dismissId ? ` id="${escapeHtml(notice.dismissId)}"` : ""} class="icon-btn-sm" type="button" data-notice-dismiss="true" aria-label="Dismiss notice">
        <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round">
          <line x1="4" y1="4" x2="12" y2="12" />
          <line x1="12" y1="4" x2="4" y2="12" />
        </svg>
      </button>
    `
    : "";

  el.innerHTML = `
    ${bodyHtml}
    <div class="compare-notice-actions">
      ${actionButtonsHtml}
      ${dismissHtml}
    </div>
  `;

  actions.forEach((action, idx) => {
    if (typeof action.onClick === "function") {
      el.querySelector(`[data-notice-action="${idx}"]`)?.addEventListener("click", action.onClick);
    }
  });
  if (typeof notice.onDismiss === "function") {
    el.querySelector("[data-notice-dismiss]")?.addEventListener("click", notice.onDismiss);
  }
}
