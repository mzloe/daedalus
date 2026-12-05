/**
 * Daedalus Studio SPA entry point.
 * Orchestrates bootstrap, sidebar navigation, recent runs history, and global shortcuts.
 */

import { fetchBootstrap } from "./api.js";
import {
  bindBenchmarkEvents,
  configureBenchmarkCallbacks,
  handleBenchmarkWorkerPoolUpdated,
  loadBenchmarkSuites,
  renderBenchmarkWorkspace,
  resizeBenchmarkChart,
} from "./benchmark.js";
import {
  bindCompareEvents,
  closeSlotEditor,
  configureCompareCallbacks,
  handleCompareWorkerPoolUpdated,
  renderCompareView,
  renderSlotBar,
  renderStarterChips,
  resetCompareToHero,
  setSettingsPopoverOpen,
  syncComposerControls,
} from "./compare.js";
import {
  bindDdpmEvents,
  configureDdpmCallbacks,
  handleDdpmWorkerPoolUpdated,
  loadDdpmCheckpoints,
  renderDdpmWorkspace,
} from "./ddpm.js";
import {
  bindGenerateEvents,
  configureGenerateCallbacks,
  handleGenerateCheckpointsUpdated,
  handleGenerateWorkerPoolUpdated,
  renderGenerateStarterChips,
  renderGenerateWorkspace,
  resetGenerateToHero,
  setGenerateModelPopoverOpen,
  setGenerateSettingsOpen,
} from "./generate.js";
import {
  bindGalleryEvents,
  closeRunInspector,
  configureGalleryCallbacks,
  openRunInspector,
  refreshGalleryRuns,
  renderGalleryGrid,
  syncGalleryFilterControls,
} from "./gallery.js";
import { escapeHtml, showToast, state } from "./state.js";
import {
  applyWorkerPoolPayload,
  bindLightboxEvents,
  bindWorkerModalEvents,
  closeLightbox,
  closeWorkerModal,
  configureWorkerPoolCallbacks,
  openWorkerModal,
  refreshWorkerPool,
  renderWorkerStatusButton,
  stepLightbox,
} from "./workspaces.js";

const VIEW_MAP = {
  generate: { navId: "nav-generate", headerId: "header-generate-bar", viewId: "view-generate" },
  compare: { navId: "nav-compare", headerId: "header-compare-bar", viewId: "view-compare" },
  benchmark: { navId: "nav-benchmark", headerId: "header-benchmark-bar", viewId: "view-benchmark" },
  ddpm: { navId: "nav-ddpm", headerId: "header-ddpm-bar", viewId: "view-ddpm" },
  gallery: { navId: "nav-gallery", headerId: "header-gallery-bar", viewId: "view-gallery" },
};

function setActiveView(viewName, { preserveInspector = false } = {}) {
  if (!VIEW_MAP[viewName]) return;
  state.view = viewName;

  closeSlotEditor();
  setSettingsPopoverOpen(false);
  setGenerateModelPopoverOpen(false);
  setGenerateSettingsOpen(false);

  Object.entries(VIEW_MAP).forEach(([name, ids]) => {
    const active = name === viewName;
    const navEl = document.getElementById(ids.navId);
    const headerEl = document.getElementById(ids.headerId);
    const viewEl = document.getElementById(ids.viewId);

    navEl?.classList.toggle("is-active", active);
    if (navEl) {
      if (active) navEl.setAttribute("aria-current", "page");
      else navEl.removeAttribute("aria-current");
    }
    headerEl?.classList.toggle("is-visible", active);
    viewEl?.classList.toggle("is-active", active);
  });

  if (viewName === "generate") {
    renderGenerateWorkspace();
  }
  if (viewName === "gallery" && !preserveInspector) {
    closeRunInspector();
  }
  if (viewName === "benchmark") {
    loadBenchmarkSuites();
    window.requestAnimationFrame(() => resizeBenchmarkChart());
  }
  if (viewName === "ddpm") {
    if (!state.ddpm.loaded) {
      loadDdpmCheckpoints();
    } else {
      renderDdpmWorkspace();
    }
  }
  renderSidebarRecentRuns();
}

function renderSidebarRecentRuns() {
  const container = document.getElementById("sidebar-recent-runs");
  const badge = document.getElementById("sidebar-runs-badge");
  if (badge) badge.textContent = String(state.counts.total_runs ?? state.allRuns.length);
  if (!container) return;

  if (!state.allRuns.length) {
    container.innerHTML = `<div class="sidebar-empty">No saved runs yet</div>`;
    return;
  }

  const activeKey = state.selectedRun?.key || null;
  container.innerHTML = state.allRuns
    .slice(0, 18)
    .map((run) => {
      const originTag = run.origin === "showcase" ? "Showcase" : "Local";
      const selected = state.view === "gallery" && activeKey === run.key;
      return `
        <button
          class="recent-run-item ${selected ? "is-selected" : ""}"
          type="button"
          role="listitem"
          data-recent-run-id="${escapeHtml(run.run_id)}"
          data-recent-run-origin="${escapeHtml(run.origin)}"
          title="${escapeHtml(run.title)}"
        >
          <span class="run-kind-dot kind-${escapeHtml(run.kind)}" aria-hidden="true"></span>
          <span class="recent-run-text">
            <span class="recent-run-title">${escapeHtml(run.title)}</span>
            <span class="recent-run-meta">${originTag} · ${escapeHtml(run.kind)}</span>
          </span>
        </button>
      `;
    })
    .join("");

  container.querySelectorAll(".recent-run-item").forEach((btn) => {
    btn.addEventListener("click", async () => {
      setActiveView("gallery", { preserveInspector: true });
      await openRunInspector(btn.dataset.recentRunId, btn.dataset.recentRunOrigin);
    });
  });
}

function bindGlobalEvents() {
  // Sidebar collapse toggle
  const sidebar = document.getElementById("sidebar");
  const appShell = document.getElementById("app-shell");
  const toggleBtn = document.getElementById("sidebar-toggle");
  toggleBtn?.addEventListener("click", () => {
    state.sidebarCollapsed = !state.sidebarCollapsed;
    sidebar?.classList.toggle("is-collapsed", state.sidebarCollapsed);
    appShell?.classList.toggle("sidebar-collapsed", state.sidebarCollapsed);
    document.body.classList.toggle("sidebar-collapsed", state.sidebarCollapsed);
    toggleBtn.setAttribute("aria-expanded", String(!state.sidebarCollapsed));
    toggleBtn.title = state.sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar";
    // Resize Plotly chart cleanly after sidebar transition
    window.setTimeout(() => {
      resizeBenchmarkChart();
    }, 210);
  });

  // + New Generation CTA
  document.getElementById("nav-new-generation")?.addEventListener("click", () => {
    setActiveView("generate");
    resetGenerateToHero();
    document.getElementById("generate-prompt")?.focus();
  });

  // Header Compute Mode buttons (Compare / Benchmark / DDPM) open Worker Pool directly
  document.getElementById("compare-compute-btn")?.addEventListener("click", openWorkerModal);
  document.getElementById("benchmark-compute-btn")?.addEventListener("click", openWorkerModal);
  document.getElementById("header-ddpm-pill")?.addEventListener("click", openWorkerModal);

  // Sidebar workspace nav buttons
  Object.entries(VIEW_MAP).forEach(([viewName, ids]) => {
    document.getElementById(ids.navId)?.addEventListener("click", () => {
      setActiveView(viewName);
    });
  });

  // Cross-workspace deep link to filtered Runs Gallery
  window.addEventListener("daedalus:open-gallery-filter", async (evt) => {
    const kind = evt.detail?.kind || "all";
    state.galleryFilters.origin = "all";
    state.galleryFilters.kind = kind;
    state.galleryFilters.search = "";
    syncGalleryFilterControls();
    setActiveView("gallery");
    await refreshGalleryRuns();
  });

  // Click-away closes popovers
  document.addEventListener("click", (evt) => {
    const slotPop = document.getElementById("slot-editor-popover");
    if (
      slotPop &&
      !slotPop.hidden &&
      !slotPop.contains(evt.target) &&
      !evt.target.closest?.(".slot-pill")
    ) {
      closeSlotEditor();
    }

    const settingsPop = document.getElementById("composer-settings-popover");
    if (
      settingsPop &&
      !settingsPop.hidden &&
      !settingsPop.contains(evt.target) &&
      !evt.target.closest?.("#composer-settings-btn") &&
      !evt.target.closest?.("#composer-params-summary")
    ) {
      setSettingsPopoverOpen(false);
    }

    const genModelPop = document.getElementById("generate-model-popover");
    if (
      genModelPop &&
      !genModelPop.hidden &&
      !genModelPop.contains(evt.target) &&
      !evt.target.closest?.("#generate-model-btn")
    ) {
      setGenerateModelPopoverOpen(false);
    }

    const genSettingsPop = document.getElementById("generate-settings-popover");
    if (
      genSettingsPop &&
      !genSettingsPop.hidden &&
      !genSettingsPop.contains(evt.target) &&
      !evt.target.closest?.("#generate-settings-btn") &&
      !evt.target.closest?.("#generate-params-summary")
    ) {
      setGenerateSettingsOpen(false);
    }
  });

  // Keyboard shortcuts
  document.addEventListener("keydown", (evt) => {
    const lightboxModal = document.getElementById("lightbox-modal");
    if (lightboxModal && !lightboxModal.hidden) {
      if (evt.key === "Escape") {
        closeLightbox();
      } else if (evt.key === "ArrowLeft") {
        stepLightbox(-1);
      } else if (evt.key === "ArrowRight") {
        stepLightbox(1);
      }
      return;
    }

    if (evt.key === "Escape") {
      closeWorkerModal();
      closeSlotEditor();
      setSettingsPopoverOpen(false);
      setGenerateModelPopoverOpen(false);
      setGenerateSettingsOpen(false);
    }
  });
}

async function init() {
  bindGlobalEvents();
  bindGenerateEvents();
  bindCompareEvents();
  bindBenchmarkEvents();
  bindDdpmEvents();
  bindGalleryEvents();
  bindWorkerModalEvents();
  bindLightboxEvents();

  configureGenerateCallbacks({
    runSaved: async () => {
      try {
        await refreshGalleryRuns({ keepInspector: true });
      } catch {
        // Non-fatal
      }
      await refreshWorkerPool();
    },
    inspectRun: async (runId, origin) => {
      setActiveView("gallery", { preserveInspector: true });
      await openRunInspector(runId, origin);
    },
    openWorkerModal,
    openCompare: () => setActiveView("compare"),
    workerPoolChanged: refreshWorkerPool,
  });

  configureBenchmarkCallbacks({
    benchmarkSaved: async () => {
      try {
        await refreshGalleryRuns({ keepInspector: true });
      } catch {
        // Non-fatal; sidebar refreshes on next gallery visit
      }
    },
    openWorkerModal,
    inspectRun: async (runId, origin) => {
      setActiveView("gallery", { preserveInspector: true });
      await openRunInspector(runId, origin);
    },
    workerPoolChanged: refreshWorkerPool,
  });

  configureDdpmCallbacks({
    runCreated: async () => {
      await refreshGalleryRuns({ keepInspector: true });
    },
    inspectRun: async (runId, origin) => {
      setActiveView("gallery", { preserveInspector: true });
      await openRunInspector(runId, origin);
    },
    openWorkerModal,
    workerPoolChanged: refreshWorkerPool,
    checkpointsUpdated: handleGenerateCheckpointsUpdated,
  });

  configureGalleryCallbacks({
    navigateToCompare: () => setActiveView("compare"),
    runsListUpdated: () => {
      renderSidebarRecentRuns();
      if (!state.benchmark.cells.length && !state.benchmark.running) {
        renderBenchmarkWorkspace();
      }
    },
  });

  configureCompareCallbacks({
    comparisonSaved: async () => {
      try {
        await refreshGalleryRuns({ keepInspector: true });
      } catch {
        // Non-fatal; sidebar refreshes on next gallery visit
      }
      await refreshWorkerPool();
    },
    openWorkerModal,
    workerPoolChanged: refreshWorkerPool,
  });

  configureWorkerPoolCallbacks({
    poolUpdated: () => {
      handleGenerateWorkerPoolUpdated();
      handleCompareWorkerPoolUpdated();
      handleBenchmarkWorkerPoolUpdated();
      handleDdpmWorkerPoolUpdated();
    },
  });

  try {
    const boot = await fetchBootstrap();
    state.mode = boot.mode || "local";
    state.version = boot.version || "0.1.0";
    state.workerStatus = boot.worker_status || state.workerStatus;
    if (boot.worker_pool) {
      applyWorkerPoolPayload(boot.worker_pool, { notify: false });
    }
    state.registry = boot.registry || state.registry;
    state.counts = boot.counts || state.counts;
    state.starterPrompts = boot.starter_prompts || [];
    state.slots = (boot.default_slots || []).map((s) => ({ ...s }));
    state.params = { ...state.params, ...(boot.default_parameters || {}) };
    state.generate.baseModelId = state.registry.base_models?.[0]?.id || "sdxl-base-1.0";
    state.generate.params = { ...state.generate.params, ...(boot.default_parameters || {}) };
    state.allRuns = boot.runs || [];
    state.filteredRuns = [...state.allRuns];

    renderWorkerStatusButton();
    renderGenerateStarterChips();
    renderGenerateWorkspace();
    renderSlotBar();
    renderStarterChips();
    syncComposerControls();
    renderCompareView();
    renderSidebarRecentRuns();
    renderGalleryGrid();
    await loadBenchmarkSuites();
    await loadDdpmCheckpoints();
    handleGenerateCheckpointsUpdated();
  } catch (err) {
    showToast(`Failed to bootstrap Daedalus Studio: ${err.message}`);
  }
}

init();
