/**
 * Central reactive-lite client state store for Daedalus Studio.
 */

export const state = {
  view: "generate", // "generate" | "compare" | "gallery" | "benchmark" | "ddpm"
  sidebarCollapsed: false,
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

export function showToast(message) {
  const container = document.getElementById("toast-container");
  if (!container) return;
  // Keep at most 1 toast visible so rapid updates never stack over content.
  while (container.children.length >= 1) {
    container.firstElementChild?.remove();
  }
  const toast = document.createElement("div");
  toast.className = "toast";
  toast.textContent = message;
  toast.title = "Click to dismiss";
  toast.addEventListener("click", () => toast.remove());
  container.appendChild(toast);
  window.setTimeout(() => {
    toast.style.opacity = "0";
    toast.style.transition = "opacity 180ms ease";
    window.setTimeout(() => toast.remove(), 200);
  }, 2600);
}
