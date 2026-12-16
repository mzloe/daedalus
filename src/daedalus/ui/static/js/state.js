/**
 * Central reactive-lite client state store and pub/sub event bus for Daedalus Studio.
 */

export const EVENTS = Object.freeze({
  RUN_SAVED: "run:saved",
  RUNS_UPDATED: "runs:updated",
  LOAD_RUN: "run:load",
  NAVIGATE_VIEW: "nav:view",
  OPEN_WORKER_MODAL: "worker:open-modal",
  WORKERS_REFRESH_REQUESTED: "worker:refresh-requested",
  WORKERS_CHANGED: "worker:changed",
  CHECKPOINTS_UPDATED: "ddpm:checkpoints-updated",
});

export function createEventBus({ onError } = {}) {
  const listeners = new Map();
  const reportError =
    typeof onError === "function"
      ? onError
      : (err, eventName) => {
          console.error(`[daedalus-bus] Listener failed for '${eventName}':`, err);
        };

  function on(eventName, handler) {
    if (typeof eventName !== "string" || !eventName) {
      throw new TypeError("Event name must be a non-empty string.");
    }
    if (typeof handler !== "function") {
      throw new TypeError("Event handler must be a function.");
    }
    let set = listeners.get(eventName);
    if (!set) {
      set = new Set();
      listeners.set(eventName, set);
    }
    set.add(handler);
    return () => {
      const current = listeners.get(eventName);
      if (!current) return;
      current.delete(handler);
      if (current.size === 0) {
        listeners.delete(eventName);
      }
    };
  }

  function emit(eventName, detail) {
    const set = listeners.get(eventName);
    if (!set || set.size === 0) return 0;
    const snapshot = [...set];
    for (const handler of snapshot) {
      try {
        const result = handler(detail);
        if (result && typeof result.then === "function") {
          result.catch((err) => reportError(err, eventName));
        }
      } catch (err) {
        reportError(err, eventName);
      }
    }
    return snapshot.length;
  }

  function clear() {
    listeners.clear();
  }

  return { on, emit, clear };
}

const defaultBus = createEventBus();

export const on = defaultBus.on;
export const emit = defaultBus.emit;
export const clearEventBus = defaultBus.clear;

export const state = {
  view: "generate", // "generate" | "compare" | "gallery" | "benchmark" | "ddpm"
  sidebarCollapsed: false,
  sidebarSearch: "",
  mode: "local",
  version: "0.1.0",
  workerStatus: {
    kind: "local_cpu",
    label: "Local CPU",
    detail: "Offline-ready — Scratch DDPM & Runs Gallery active",
    active_workers: 0,
  },
  workerPool: {
    active_worker_id: null,
    total_workers: 0,
    healthy_workers: 0,
    workers: [],
  },
  registry: {
    base_models: [],
    style_adapters: [],
    scratch_checkpoints: [],
  },
  counts: {
    total_runs: 0,
    local_runs: 0,
    showcase_runs: 0,
    base_models: 0,
    style_adapters: 0,
    scratch_checkpoints: 0,
  },
  starterPrompts: [],

  // Single-Image Generate workspace state
  generate: {
    modelKind: "sdxl", // "sdxl" | "ddpm"
    baseModelId: "sdxl-base-1.0",
    adapters: [], // [{ adapter_id, strength }]
    checkpointId: null,
    computeTarget: "cpu", // "cpu" | "remote"
    userSelectedTarget: false,
    params: {
      prompt: "",
      negative_prompt: "blurry, low quality, deformed, watermark",
      seed: 42,
      steps: 25,
      guidance_scale: 7.5,
      resolution: 768,
      capture_strip: false,
      apply_trigger_words: true,
    },
    ddpmParams: {
      seed: 42,
      ddimSteps: 50,
      gridSize: "2x2",
      captureStrip: true,
    },
    running: false,
    activeResult: null, // null -> hero state; object -> single-image output state
    notice: null,
  },

  // Compare state
  slots: [],
  editingSlotIndex: null,
  params: {
    prompt: "",
    negative_prompt: "blurry, low quality, deformed, watermark",
    seed: 42,
    steps: 25,
    guidance_scale: 7.5,
    resolution: 768,
    capture_strip: false,
    apply_trigger_words: true,
    blind_mode: false,
  },
  activeComparison: null, // null -> clean hero state; object -> docked arena state
  compareRunning: false,

  // Runs Gallery state
  allRuns: [],
  filteredRuns: [],
  galleryFilters: {
    origin: "all",
    kind: "all",
    search: "",
  },
  selectedRun: null, // full detail payload when inspecting a Run

  // Lightbox state
  lightbox: {
    items: [], // [{ url, caption }]
    index: 0,
  },

  // Scratch DDPM workspace state
  ddpm: {
    checkpoints: [],
    selectedIds: [],
    seed: 42,
    ddimSteps: 50,
    gridSize: "2x2",
    captureStrip: true,
    computeTarget: "cpu", // "cpu" | "remote"
    userSelectedTarget: false,
    workerConnected: false,
    running: false,
    lastRun: null,
    error: null,
    loaded: false,
  },

  // Benchmark workspace state
  benchmark: {
    suites: [],
    selectedSuiteId: null,
    selectedSlotIndicesBySuite: {},
    applyTriggerWords: true,
    executionAvailable: false,
    unavailableReason: null,
    mode: "local",
    loaded: false,
    running: false,
    totalPrompts: 0,
    totalSlots: 0,
    totalCells: 0,
    completedCells: 0,
    scorerModel: "",
    activeSuite: null,
    cells: [],
    aggregates: [],
    savedRun: null,
    partial: false,
    error: null,
  },
};

export function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export function formatStrength(val) {
  return Number(val).toFixed(2).replace(/\.?0+$/, "");
}

export function shortAdapterName(adapter) {
  const rawName = adapter?.name || adapter?.id || "";
  const lower = rawName.toLowerCase();
  if (lower.includes("pokemon")) return "Pokemon";
  if (lower.includes("league") || lower.includes("lol")) return "LoL Splash";
  if (lower.includes("anime")) return "Anime";
  return rawName.split(" ")[0] || "Adapter";
}

export function buildAdapterOptionsHtml(compatibleAdapters, selectedId, excludedId = "") {
  return [
    `<option value="">None</option>`,
    ...compatibleAdapters.map((ad) => {
      const disabled = excludedId && ad.id === excludedId && ad.id !== selectedId;
      return `<option value="${escapeHtml(ad.id)}" ${ad.id === selectedId ? "selected" : ""} ${disabled ? "disabled" : ""}>${escapeHtml(ad.name)}</option>`;
    }),
  ].join("");
}

export function hasConfiguredRemoteWorkers() {
  return (
    (state.workerPool?.total_workers ?? 0) > 0 ||
    (state.workerStatus?.active_workers ?? 0) > 0
  );
}

export function hasHealthyRemoteWorkers() {
  return (
    (state.workerPool?.healthy_workers ?? 0) > 0 ||
    Boolean(state.ddpm?.workerConnected)
  );
}

export function formatShortTimestamp(isoString) {
  if (!isoString) return "";
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return isoString;
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function showToast(message, { duration = 2600 } = {}) {
  const container = document.getElementById("toast-container");
  if (!container) return;
  // Keep at most 1 toast visible so rapid updates never stack over content.
  while (container.children.length >= 1) {
    const prev = container.firstElementChild;
    prev?._cleanupToast?.();
    prev?.remove();
  }

  const toast = document.createElement("div");
  toast.className = "toast";
  toast.textContent = message;
  toast.title = "Click to dismiss";
  toast.tabIndex = 0;

  let remainingMs = Math.max(400, Number(duration) || 2600);
  let startedAt = 0;
  let dismissTimer = null;
  let removeTimer = null;
  let pointerPaused = false;
  let isLeaving = false;

  const clearTimers = () => {
    if (dismissTimer !== null) {
      window.clearTimeout(dismissTimer);
      dismissTimer = null;
    }
    if (removeTimer !== null) {
      window.clearTimeout(removeTimer);
      removeTimer = null;
    }
  };

  const cleanup = () => {
    clearTimers();
    document.removeEventListener("visibilitychange", onVisibilityChange);
  };

  const finalizeRemove = () => {
    cleanup();
    toast.remove();
  };

  const dismiss = () => {
    if (isLeaving) return;
    isLeaving = true;
    clearTimers();
    document.removeEventListener("visibilitychange", onVisibilityChange);
    toast.classList.add("is-leaving");
    toast.addEventListener("transitionend", finalizeRemove, { once: true });
    removeTimer = window.setTimeout(finalizeRemove, 260);
  };

  const pauseTimer = () => {
    if (dismissTimer !== null) {
      const elapsed = Date.now() - startedAt;
      remainingMs = Math.max(400, remainingMs - elapsed);
      window.clearTimeout(dismissTimer);
      dismissTimer = null;
    }
  };

  const schedule = () => {
    if (isLeaving || pointerPaused || document.hidden) return;
    clearTimers();
    startedAt = Date.now();
    dismissTimer = window.setTimeout(dismiss, remainingMs);
  };

  const onPointerPause = () => {
    if (isLeaving || pointerPaused) return;
    pointerPaused = true;
    pauseTimer();
  };

  const onPointerResume = () => {
    if (isLeaving || !pointerPaused) return;
    pointerPaused = false;
    schedule();
  };

  function onVisibilityChange() {
    if (isLeaving) return;
    if (document.hidden) {
      pauseTimer();
    } else if (!pointerPaused && dismissTimer === null) {
      schedule();
    }
  }

  toast._cleanupToast = cleanup;
  toast.addEventListener("mouseenter", onPointerPause);
  toast.addEventListener("mouseleave", onPointerResume);
  toast.addEventListener("focusin", onPointerPause);
  toast.addEventListener("focusout", onPointerResume);
  toast.addEventListener("click", dismiss);
  toast.addEventListener("keydown", (evt) => {
    if (evt.key === "Escape" || evt.key === "Enter" || evt.key === " ") {
      evt.preventDefault();
      dismiss();
    }
  });
  document.addEventListener("visibilitychange", onVisibilityChange);

  container.appendChild(toast);
  schedule();
}
