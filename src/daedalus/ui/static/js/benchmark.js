/**
 * Quantitative CLIP Benchmark Studio Workspace:
 * - Declarative suite selector & header metadata pills
 * - Live NDJSON streaming per-prompt / per-Slot progress
 * - 100% offline Plotly Alignment-vs-Style Trade-off chart (loaded from /api/vendor/plotly.min.js)
 * - Ranked Slot summary table (n, mean ± std, composite, CSV/JSON export links)
 * - Per-Prompt breakdown with clickable Lightbox thumbnails
 */

import { fetchBenchmarkSuites, streamBenchmarkRun } from "./api.js";
import { escapeHtml, formatShortTimestamp, showToast, state } from "./state.js";
import { openLightbox } from "./workspaces.js";

const PLOTLY_VENDOR_URL = "/api/vendor/plotly.min.js";
const SLOT_COLORS = [
  "#7aa7f7", // Sky blue (often Base)
  "#e27878", // Warm coral
  "#4ade80", // Emerald
  "#f5b95e", // Amber
  "#c084fc", // Violet
  "#38bdf8", // Cyan
];

let plotlyLoadPromise = null;
let onBenchmarkSaved = async () => {};
let onOpenWorkerModal = () => {};
let onInspectRun = async () => {};
let onWorkerPoolChanged = async () => {};
let chartViewMode = "bars";

export function configureBenchmarkCallbacks({
  benchmarkSaved,
  openWorkerModal,
  inspectRun,
  workerPoolChanged,
}) {
  if (benchmarkSaved) onBenchmarkSaved = benchmarkSaved;
  if (openWorkerModal) onOpenWorkerModal = openWorkerModal;
  if (inspectRun) onInspectRun = inspectRun;
  if (workerPoolChanged) onWorkerPoolChanged = workerPoolChanged;
}

export function ensurePlotlyLoaded() {
  if (window.Plotly) {
    return Promise.resolve(window.Plotly);
  }
  if (plotlyLoadPromise) {
    return plotlyLoadPromise;
  }
  plotlyLoadPromise = new Promise((resolve, reject) => {
    const existing = document.querySelector(`script[data-vendor="plotly"]`);
    if (existing) {
      existing.addEventListener("load", () => resolve(window.Plotly), { once: true });
      existing.addEventListener(
        "error",
        () => reject(new Error("Failed to load offline Plotly bundle.")),
        { once: true }
      );
      return;
    }
    const script = document.createElement("script");
    script.src = PLOTLY_VENDOR_URL;
    script.async = true;
    script.dataset.vendor = "plotly";
    script.onload = () => {
      if (window.Plotly) {
        resolve(window.Plotly);
      } else {
        reject(new Error("Offline Plotly bundle loaded without window.Plotly."));
      }
    };
    script.onerror = () => {
      plotlyLoadPromise = null;
      reject(new Error("Failed to load /api/vendor/plotly.min.js."));
    };
    document.head.appendChild(script);
  });
  return plotlyLoadPromise;
}

function getSelectedSuite() {
  const b = state.benchmark;
  if (!b.suites.length) return null;
  return b.suites.find((s) => s.id === b.selectedSuiteId) || b.suites[0];
}

function getSelectedSlotIndices(suite) {
  if (!suite || !Array.isArray(suite.slots) || !suite.slots.length) return [];
  const allIndices = suite.slots.map((_, idx) => idx);
  const stored = state.benchmark.selectedSlotIndicesBySuite?.[suite.id];
  if (!Array.isArray(stored)) {
    return allIndices;
  }
  const valid = [...new Set(stored)]
    .filter((idx) => Number.isInteger(idx) && idx >= 0 && idx < suite.slots.length)
    .sort((a, z) => a - z);
  return valid.length ? valid : allIndices;
}

function setSelectedSlotIndices(suite, indices) {
  if (!suite) return;
  if (!state.benchmark.selectedSlotIndicesBySuite) {
    state.benchmark.selectedSlotIndicesBySuite = {};
  }
  state.benchmark.selectedSlotIndicesBySuite[suite.id] = [...new Set(indices)].sort(
    (a, z) => a - z
  );
}

function toggleBenchmarkSlot(suite, slotIndex) {
  if (!suite || state.benchmark.running) return;
  const current = getSelectedSlotIndices(suite);
  if (current.includes(slotIndex)) {
    if (current.length <= 1) {
      showToast("Keep at least 1 Slot selected for Benchmark.");
      return;
    }
    setSelectedSlotIndices(
      suite,
      current.filter((idx) => idx !== slotIndex)
    );
  } else {
    setSelectedSlotIndices(suite, [...current, slotIndex]);
  }
  renderBenchmarkHeader();
  renderOverview();
}

export function resizeBenchmarkChart() {
  if (state.view !== "benchmark" || !window.Plotly) return;
  const chartEl = document.getElementById("benchmark-plotly-chart");
  if (chartEl && chartEl.classList.contains("js-plotly-plot")) {
    window.Plotly.Plots.resize(chartEl);
  }
}

export function handleBenchmarkWorkerPoolUpdated() {
  const b = state.benchmark;
  const hasHealthyWorkers = (state.workerPool?.healthy_workers ?? 0) > 0;
  const hasAnyWorkers =
    (state.workerPool?.total_workers ?? 0) > 0 || (state.workerStatus?.active_workers ?? 0) > 0;
  if (hasHealthyWorkers) {
    b.executionAvailable = true;
    b.unavailableReason = null;
    b.mode = "remote";
    if (b.errorIsUnavailableNotice) {
      b.error = null;
      b.errorIsUnavailableNotice = false;
    }
    renderNoticeBanner();
    renderBenchmarkHeader();
    renderOverview();
  } else if (!hasAnyWorkers && state.mode === "local") {
    b.executionAvailable = false;
    renderNoticeBanner();
    renderBenchmarkHeader();
  }
  if (b.loaded && !b.running) {
    loadBenchmarkSuites();
  }
}

export async function loadBenchmarkSuites() {
  try {
    const payload = await fetchBenchmarkSuites();
    const b = state.benchmark;
    b.suites = Array.isArray(payload.suites) ? payload.suites : [];
    b.mode = payload.mode || state.mode;
    b.executionAvailable = Boolean(payload.execution_available);
    b.unavailableReason = payload.unavailable_reason || null;
    if (!b.selectedSuiteId || !b.suites.some((s) => s.id === b.selectedSuiteId)) {
      b.selectedSuiteId = b.suites.length ? b.suites[0].id : null;
    }
    b.loaded = true;
    renderBenchmarkHeader();
    renderNoticeBanner();
    renderOverview();
    // Warm up offline Plotly bundle in background when user enters Benchmark view
    if (state.view === "benchmark") {
      ensurePlotlyLoaded().catch(() => {});
    }
  } catch (err) {
    state.benchmark.error = err.message || "Failed to load Benchmark suites.";
    renderBenchmarkWorkspace();
  }
}

function renderBenchmarkHeader() {
  const b = state.benchmark;
  const select = document.getElementById("benchmark-suite-select");
  const pillsEl = document.getElementById("benchmark-suite-pills");
  const runBtn = document.getElementById("benchmark-run-btn");
  const runLabel = document.getElementById("benchmark-run-btn-label");
  const suite = getSelectedSuite();

  if (select) {
    if (!b.suites.length) {
      select.innerHTML = `<option value="">No suites found</option>`;
      select.disabled = true;
    } else {
      select.innerHTML = b.suites
        .map(
          (s) =>
            `<option value="${escapeHtml(s.id)}" ${s.id === suite?.id ? "selected" : ""}>${escapeHtml(s.name)} (${escapeHtml(s.filename)})</option>`
        )
        .join("");
      select.disabled = b.running;
    }
  }

  if (pillsEl) {
    if (suite) {
      const selectedIndices = getSelectedSlotIndices(suite);
      const slotPillText =
        selectedIndices.length < suite.slots_count
          ? `${selectedIndices.length}/${suite.slots_count} slots`
          : `${suite.slots_count} slots`;
      pillsEl.innerHTML = `
        <span class="header-status-pill">${suite.prompts_count} prompts</span>
        <span class="header-status-pill">${slotPillText}</span>
        <span class="header-status-pill">${suite.resolution}px · Seed ${suite.seed}</span>
      `;
    } else {
      pillsEl.innerHTML = "";
    }
  }

  if (runBtn) {
    runBtn.disabled = b.running || !suite;
    runBtn.classList.toggle("is-loading", b.running);
  }
  if (runLabel) {
    runLabel.textContent = b.running ? "Running…" : "Run Benchmark";
  }
}

function renderNoticeBanner() {
  const banner = document.getElementById("benchmark-notice-banner");
  if (!banner) return;
  const b = state.benchmark;

  if (b.error) {
    banner.hidden = false;
    banner.className = "compare-notice notice-error";
    banner.innerHTML = `
      <span class="compare-notice-text">${escapeHtml(b.error)}</span>
      <div class="compare-notice-actions">
        <button id="benchmark-notice-workers-btn" class="ghost-btn-sm" type="button">Worker Pool</button>
      </div>
    `;
    banner.querySelector("#benchmark-notice-workers-btn")?.addEventListener("click", onOpenWorkerModal);
    return;
  }

  if (b.loaded && !b.executionAvailable && b.unavailableReason) {
    banner.hidden = false;
    banner.className = "compare-notice";
    banner.innerHTML = `
      <span class="compare-notice-text">${escapeHtml(b.unavailableReason)}</span>
      <div class="compare-notice-actions">
        <button id="benchmark-notice-workers-btn" class="ghost-btn-sm" type="button">Open Worker Pool</button>
      </div>
    `;
    banner.querySelector("#benchmark-notice-workers-btn")?.addEventListener("click", onOpenWorkerModal);
    return;
  }

  banner.hidden = true;
  banner.innerHTML = "";
}

function renderProgressStrip() {
  const b = state.benchmark;
  const card = document.getElementById("benchmark-progress");
  const statusEl = document.getElementById("benchmark-progress-status");
  const pctEl = document.getElementById("benchmark-progress-pct");
  const barEl = document.getElementById("benchmark-progress-bar");
  if (!card) return;

  const showProgress = b.running || b.completedCells > 0;
  card.hidden = !showProgress;
  if (!showProgress) return;

  const total = Math.max(1, b.totalCells);
  const done = Math.min(total, b.completedCells);
  const pct = Math.round((done / total) * 100);

  if (pctEl) pctEl.textContent = `${pct}% (${done}/${total})`;
  if (barEl) {
    barEl.style.width = `${pct}%`;
    barEl.classList.toggle("is-complete", !b.running && done >= total);
  }

  if (statusEl) {
    if (b.running) {
      const nextIdx = Math.min(done, total - 1);
      const totalSlots = Math.max(1, b.totalSlots);
      const currentPrompt = Math.floor(nextIdx / totalSlots) + 1;
      const currentSlot = (nextIdx % totalSlots) + 1;
      statusEl.textContent = `Running · Prompt ${currentPrompt}/${b.totalPrompts} · Slot ${currentSlot}/${b.totalSlots}`;
    } else if (b.savedRun && b.partial) {
      statusEl.textContent = `Partial · ${done}/${total} cells · Saved Run ${b.savedRun.run_id}`;
    } else if (b.savedRun) {
      statusEl.textContent = `Completed · ${b.totalPrompts} prompts × ${b.totalSlots} slots · Saved Run ${b.savedRun.run_id}`;
    } else {
      statusEl.textContent = `Finished ${done}/${total} cells`;
    }
  }
}

function renderOverview() {
  const overview = document.getElementById("benchmark-overview");
  const results = document.getElementById("benchmark-results");
  if (!overview || !results) return;

  const b = state.benchmark;
  const hasResults = b.cells.length > 0 || b.aggregates.length > 0;
  overview.hidden = hasResults;
  results.hidden = !hasResults;
  if (hasResults) return;

  const suite = getSelectedSuite();
  const savedBenchmarks = state.allRuns.filter((r) => r.kind === "benchmark");

  if (!suite) {
    overview.innerHTML = `
      <div class="empty-state-card">
        <div class="empty-state-title">No Benchmark Suites Found</div>
        <div class="empty-state-body">
          Add a declarative Benchmark YAML file (such as <code>configs/benchmark_styles.yaml</code>) and reload.
        </div>
      </div>
    `;
    return;
  }

  const selectedIndices = getSelectedSlotIndices(suite);
  const selectedSet = new Set(selectedIndices);
  const selectedCount = selectedIndices.length;
  const selectedCells = suite.prompts_count * selectedCount;
  const isSubset = selectedCount < suite.slots_count;

  const slotCardsHtml = suite.slots
    .map((slot, idx) => {
      const color = SLOT_COLORS[idx % SLOT_COLORS.length];
      const isSelected = selectedSet.has(idx);
      const spec = slot.adapters?.length
        ? slot.adapters.map((a) => `${a.adapter_id} @ ${a.strength}`).join(" + ")
        : `${slot.base_model_id} (base only)`;
      return `
        <button
          id="benchmark-slot-toggle-${idx}"
          class="benchmark-slot-item benchmark-slot-toggle ${isSelected ? "is-selected" : ""}"
          type="button"
          data-benchmark-slot-index="${idx}"
          aria-pressed="${isSelected ? "true" : "false"}"
        >
          <span class="benchmark-color-dot" style="background:${color}"></span>
          <div class="benchmark-slot-item-text">
            <div class="slot-output-label">${escapeHtml(slot.label)}</div>
            <div class="slot-output-sub mono">${escapeHtml(spec)}</div>
          </div>
          <span class="benchmark-slot-check" aria-hidden="true">${isSelected ? "✓" : ""}</span>
        </button>
      `;
    })
    .join("");

  const promptRowsHtml = suite.prompts
    .map(
      (p, idx) => `
      <div class="benchmark-prompt-row">
        <span class="mono benchmark-prompt-idx">${String(idx + 1).padStart(2, "0")}</span>
        <span class="badge badge-subtle">${escapeHtml(p.category || "general")}</span>
        <span class="benchmark-prompt-text">${escapeHtml(p.prompt)}</span>
      </div>
    `
    )
    .join("");

  const savedRunsHtml = savedBenchmarks.length
    ? `
      <div class="info-card">
        <div class="benchmark-table-header" style="padding:0;border:none;">
          <div>
            <div class="info-card-title">Recent Saved Benchmarks (${savedBenchmarks.length})</div>
            <div class="section-hint">Click any persisted Benchmark Run to inspect tables &amp; artifacts in Runs Gallery</div>
          </div>
        </div>
        <div class="worker-endpoint-list">
          ${savedBenchmarks
            .slice(0, 6)
            .map(
              (run) => `
              <button
                class="worker-endpoint-row benchmark-saved-row"
                type="button"
                data-inspect-run-id="${escapeHtml(run.run_id)}"
                data-inspect-run-origin="${escapeHtml(run.origin)}"
              >
                <div class="worker-row-main">
                  <div class="worker-row-title-line">
                    <span class="run-kind-dot kind-benchmark"></span>
                    <span class="slot-output-label">${escapeHtml(run.title)}</span>
                    <span class="badge ${run.origin === "showcase" ? "badge-showcase" : "badge-local"}">${run.origin === "showcase" ? "Showcase" : "Local"}</span>
                  </div>
                  <div class="slot-output-sub">${escapeHtml(run.prompt || run.run_id)} · ${escapeHtml(formatShortTimestamp(run.created_at))}</div>
                </div>
                <span class="section-hint mono">Inspect →</span>
              </button>
            `
            )
            .join("")}
        </div>
      </div>
    `
    : "";

  overview.innerHTML = `
    <div class="workspace-intro-card">
      <div>
        <h2 class="workspace-intro-title">${escapeHtml(suite.name)}</h2>
        <p class="workspace-intro-desc">
          Evaluate CLIP text-image alignment against target style centroid similarity across
          <strong>${suite.prompts_count} fixed prompts</strong> and
          <strong>${selectedCount}${isSubset ? ` of ${suite.slots_count}` : ""} Slot${selectedCount === 1 ? "" : "s"}</strong>
          under a locked seed (<code>${suite.seed}</code>). Every completed Benchmark saves PNGs,
          <code>scores.csv</code>, and <code>scores.json</code> into Runs Gallery.
        </p>
      </div>
      <div class="chip-row">
        <span class="param-chip">Mode <strong>${escapeHtml(b.mode)}</strong></span>
        <span class="param-chip">Cells <strong>${selectedCells}</strong></span>
        <span class="param-chip">Steps <strong>${suite.steps}</strong></span>
        <span class="param-chip">CFG <strong>${suite.guidance_scale}</strong></span>
        <span class="param-chip">Res <strong>${suite.resolution}px</strong></span>
      </div>
    </div>

    <div class="card-grid-2">
      <div class="info-card">
        <div class="benchmark-card-head-row">
          <div class="info-card-title">Benchmark Slots (${selectedCount}/${suite.slots_count})</div>
          ${
            isSubset
              ? `<button id="benchmark-select-all-slots" class="ghost-btn-sm" type="button">Select All</button>`
              : ""
          }
        </div>
        <p class="info-card-desc">Click Slots to include or exclude them; evaluated on identical seeds per prompt.</p>
        <div class="benchmark-slot-list">${slotCardsHtml}</div>
      </div>

      <div class="info-card">
        <div class="info-card-title">Fixed Prompt Suite (${suite.prompts_count})</div>
        <p class="info-card-desc">Loaded from <code>${escapeHtml(suite.filename || suite.path)}</code>.</p>
        <div class="benchmark-prompt-list">${promptRowsHtml}</div>
      </div>
    </div>

    ${savedRunsHtml}
  `;

  overview.querySelectorAll("[data-benchmark-slot-index]").forEach((btn) => {
    btn.addEventListener("click", () => {
      toggleBenchmarkSlot(suite, Number(btn.dataset.benchmarkSlotIndex));
    });
  });

  overview.querySelector("#benchmark-select-all-slots")?.addEventListener("click", () => {
    setSelectedSlotIndices(
      suite,
      suite.slots.map((_, idx) => idx)
    );
    renderBenchmarkHeader();
    renderOverview();
  });

  overview.querySelectorAll("[data-inspect-run-id]").forEach((btn) => {
    btn.addEventListener("click", () => {
      onInspectRun(btn.dataset.inspectRunId, btn.dataset.inspectRunOrigin);
    });
  });
}

export async function renderBenchmarkScatterChart(
  chartEl,
  aggregates,
  cells,
  { subtitleEl = null, titleEl = null, mode = "bars" } = {}
) {
  if (!chartEl || !Array.isArray(aggregates) || !aggregates.length) return;

  const normalizedAggs = aggregates.map((agg, idx) => {
    const slotIndex = agg.slot_index ?? idx;
    const rank = agg.rank ?? idx + 1;
    const composite =
      agg.composite_score ??
      (agg.mean_clip_style != null
        ? 0.5 * (Number(agg.mean_clip_text) + Number(agg.mean_clip_style))
        : Number(agg.mean_clip_text));
    return {
      ...agg,
      slot_index: slotIndex,
      rank,
      composite_score: composite,
    };
  });
  const safeCells = Array.isArray(cells) ? cells : [];
  const hasStyle = normalizedAggs.some((a) => a.mean_clip_style != null);
  const useScatter = mode === "scatter" && hasStyle;

  if (titleEl) {
    titleEl.textContent = useScatter
      ? "Prompt vs. Style Trade-off"
      : "Prompt Accuracy vs. Style Match";
  }
  if (subtitleEl) {
    if (useScatter) {
      subtitleEl.textContent =
        "Top-right is best · Right = better prompt accuracy (CLIP Text), Up = stronger target style (CLIP Style)";
    } else if (hasStyle) {
      subtitleEl.textContent =
        "Higher is better · Compares Prompt Accuracy (blue) and Style Match (coral) per Slot, ranked #1 to last (±1 std)";
    } else {
      subtitleEl.textContent =
        "Higher is better · Mean CLIP Text-Image alignment per Slot (±1 std)";
    }
  }

  let Plotly;
  try {
    Plotly = await ensurePlotlyLoaded();
  } catch (err) {
    chartEl.innerHTML = `<div class="section-hint" style="padding:20px;">${escapeHtml(err.message)}</div>`;
    return;
  }

  const config = {
    responsive: true,
    displaylogo: false,
    modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"],
  };

  if (!useScatter) {
    // Default crystal-clear Grouped Bar Chart sorted by rank (#1 first)
    const ranked = [...normalizedAggs].sort((a, z) => a.rank - z.rank);
    const labels = ranked.map((a) => `#${a.rank} ${a.slot_label}`);
    const traces = [
      {
        type: "bar",
        name: "Prompt Accuracy (CLIP Text)",
        x: labels,
        y: ranked.map((a) => Number(a.mean_clip_text)),
        error_y: {
          type: "data",
          array: ranked.map((a) => Number(a.std_clip_text || 0)),
          visible: true,
          color: "rgba(236,238,244,0.65)",
          thickness: 1.5,
          width: 4,
        },
        text: ranked.map((a) => Number(a.mean_clip_text).toFixed(3)),
        textposition: "outside",
        textfont: { family: "JetBrains Mono, ui-monospace, monospace", size: 11, color: "#93c5fd" },
        marker: { color: "#60a5fa", line: { width: 0 } },
        hovertemplate:
          "<b>%{x}</b><br>Prompt Accuracy (CLIP Text): %{y:.4f} ± %{error_y.array:.4f}<extra></extra>",
      },
    ];

    if (hasStyle) {
      traces.push({
        type: "bar",
        name: "Style Match (CLIP Style)",
        x: labels,
        y: ranked.map((a) => Number(a.mean_clip_style ?? 0)),
        error_y: {
          type: "data",
          array: ranked.map((a) => Number(a.std_clip_style ?? 0)),
          visible: true,
          color: "rgba(236,238,244,0.65)",
          thickness: 1.5,
          width: 4,
        },
        text: ranked.map((a) =>
          a.mean_clip_style == null ? "—" : Number(a.mean_clip_style).toFixed(3)
        ),
        textposition: "outside",
        textfont: { family: "JetBrains Mono, ui-monospace, monospace", size: 11, color: "#fca5a5" },
        marker: { color: "#e27878", line: { width: 0 } },
        hovertemplate:
          "<b>%{x}</b><br>Style Match (CLIP Style): %{y:.4f} ± %{error_y.array:.4f}<extra></extra>",
      });
    }

    const maxBar = Math.max(
      ...ranked.map((a) => Number(a.mean_clip_text) + Number(a.std_clip_text || 0)),
      ...ranked.map((a) => Number(a.mean_clip_style ?? 0) + Number(a.std_clip_style ?? 0)),
      0.5
    );

    const layout = {
      barmode: "group",
      bargap: 0.28,
      bargroupgap: 0.12,
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "#111318",
      font: {
        family: "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
        size: 12,
        color: "#eceef4",
      },
      margin: { l: 58, r: 24, t: 54, b: 56 },
      xaxis: {
        tickfont: { size: 12, color: "#eceef4" },
        gridcolor: "rgba(255,255,255,0.04)",
      },
      yaxis: {
        title: { text: "CLIP Cosine Score (higher = better)", standoff: 10, font: { color: "#a1a8b8", size: 12 } },
        range: [0, Math.min(1.0, maxBar * 1.2)],
        gridcolor: "rgba(255,255,255,0.08)",
        zerolinecolor: "rgba(255,255,255,0.16)",
        tickfont: { family: "JetBrains Mono, ui-monospace, monospace", size: 11, color: "#a1a8b8" },
      },
      legend: {
        orientation: "h",
        x: 0,
        y: 1.15,
        xanchor: "left",
        yanchor: "bottom",
        bgcolor: "rgba(0,0,0,0)",
        font: { size: 12, color: "#eceef4" },
      },
      hoverlabel: {
        bgcolor: "#14171e",
        bordercolor: "rgba(255,255,255,0.16)",
        font: { color: "#eceef4", size: 12 },
      },
    };

    Plotly.react(chartEl, traces, layout, config);
    return;
  }

  // Optional 2D Trade-off Scatter view with direct point labels & clear "Best" corner cue
  const traces = [];
  const sortedBySlotIdx = [...normalizedAggs].sort((a, z) => a.slot_index - z.slot_index);

  sortedBySlotIdx.forEach((agg) => {
    const color = SLOT_COLORS[agg.slot_index % SLOT_COLORS.length];
    const slotCells = safeCells.filter((c) => {
      if (c.clip_style_score == null) return false;
      if (c.slot_index != null) return c.slot_index === agg.slot_index;
      return c.slot_label === agg.slot_label;
    });

    if (slotCells.length) {
      traces.push({
        type: "scatter",
        mode: "markers",
        name: `${agg.slot_label} (prompts)`,
        legendgroup: String(agg.slot_index),
        showlegend: false,
        x: slotCells.map((c) => c.clip_text_score),
        y: slotCells.map((c) => c.clip_style_score),
        text: slotCells.map((c) => `${c.slot_label} · ${c.prompt_id}`),
        hovertemplate:
          "<b>%{text}</b><br>Prompt Accuracy: %{x:.4f}<br>Style Match: %{y:.4f}<extra></extra>",
        marker: {
          size: 6,
          color,
          opacity: 0.28,
          line: { width: 1, color: "rgba(255,255,255,0.2)" },
        },
      });
    }

    traces.push({
      type: "scatter",
      mode: "markers+text",
      name: `#${agg.rank} ${agg.slot_label} (n=${agg.sample_count})`,
      legendgroup: String(agg.slot_index),
      x: [agg.mean_clip_text],
      y: [agg.mean_clip_style],
      text: [`#${agg.rank} ${agg.slot_label}`],
      textposition: "top center",
      textfont: { size: 11, color: "#eceef4" },
      customdata: [
        [
          agg.slot_label,
          agg.rank,
          agg.sample_count,
          agg.std_clip_text,
          agg.std_clip_style ?? 0,
          agg.composite_score,
        ],
      ],
      hovertemplate:
        "<b>#%{customdata[1]} %{customdata[0]}</b> (n=%{customdata[2]})<br>" +
        "Prompt Accuracy: %{x:.4f} ± %{customdata[3]:.4f}<br>" +
        "Style Match: %{y:.4f} ± %{customdata[4]:.4f}<br>" +
        "Composite: %{customdata[5]:.4f}<extra></extra>",
      marker: {
        size: 14,
        color,
        line: { width: 2, color: "#0c0d10" },
      },
    });
  });

  const allX = [
    ...safeCells.map((c) => c.clip_text_score),
    ...normalizedAggs.map((a) => a.mean_clip_text),
  ];
  const allY = [
    ...safeCells.filter((c) => c.clip_style_score != null).map((c) => c.clip_style_score),
    ...normalizedAggs.filter((a) => a.mean_clip_style != null).map((a) => a.mean_clip_style),
  ];
  const minX = Math.min(...allX);
  const maxX = Math.max(...allX);
  const minY = Math.min(...allY);
  const maxY = Math.max(...allY);
  const padX = Math.max(0.025, (maxX - minX) * 0.25);
  const padY = Math.max(0.04, (maxY - minY) * 0.25);

  const layout = {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "#111318",
    font: {
      family: "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
      size: 12,
      color: "#eceef4",
    },
    margin: { l: 68, r: 28, t: 56, b: 56 },
    xaxis: {
      title: { text: "Prompt Accuracy (CLIP Text · right = better)", standoff: 12, font: { color: "#a1a8b8", size: 12 } },
      range: [Math.max(-1, minX - padX), Math.min(1, maxX + padX)],
      gridcolor: "rgba(255,255,255,0.08)",
      zerolinecolor: "rgba(255,255,255,0.14)",
      tickfont: { family: "JetBrains Mono, ui-monospace, monospace", size: 11, color: "#a1a8b8" },
    },
    yaxis: {
      title: { text: "Style Match (CLIP Style · up = better)", standoff: 12, font: { color: "#a1a8b8", size: 12 } },
      range: [Math.max(-1, minY - padY), Math.min(1, maxY + padY)],
      gridcolor: "rgba(255,255,255,0.08)",
      zerolinecolor: "rgba(255,255,255,0.14)",
      tickfont: { family: "JetBrains Mono, ui-monospace, monospace", size: 11, color: "#a1a8b8" },
    },
    annotations: [
      {
        xref: "paper",
        yref: "paper",
        x: 0.99,
        y: 0.98,
        xanchor: "right",
        yanchor: "top",
        text: "↗ Best (Accurate + Styled)",
        showarrow: false,
        font: { size: 11, color: "#4ade80" },
        bgcolor: "rgba(17, 19, 24, 0.85)",
        bordercolor: "rgba(74, 222, 128, 0.3)",
        borderwidth: 1,
        borderpad: 4,
      },
    ],
    legend: {
      orientation: "h",
      x: 0,
      y: 1.15,
      xanchor: "left",
      yanchor: "bottom",
      groupclick: "togglegroup",
      bgcolor: "rgba(0,0,0,0)",
      font: { size: 11.5, color: "#eceef4" },
    },
    hoverlabel: {
      bgcolor: "#14171e",
      bordercolor: "rgba(255,255,255,0.16)",
      font: { color: "#eceef4", size: 12 },
    },
  };

  Plotly.react(chartEl, traces, layout, config);
}

async function renderPlotlyChart() {
  const chartEl = document.getElementById("benchmark-plotly-chart");
  const badgesEl = document.getElementById("benchmark-chart-badges");
  const titleEl = document.getElementById("benchmark-chart-title");
  const subtitleEl = document.getElementById("benchmark-chart-subtitle");
  if (!chartEl) return;

  const b = state.benchmark;
  const aggregates = b.aggregates || [];
  if (!aggregates.length) return;

  const sampleN = aggregates[0]?.sample_count ?? 0;
  if (badgesEl) {
    badgesEl.innerHTML = `
      <span class="param-chip">n = <strong>${sampleN}</strong> prompts/slot</span>
      <span class="param-chip">Scorer <strong>${escapeHtml(b.scorerModel || "CLIP")}</strong></span>
    `;
  }

  await renderBenchmarkScatterChart(chartEl, aggregates, b.cells || [], {
    subtitleEl,
    titleEl,
    mode: chartViewMode,
  });
}

function renderRankingTable() {
  const table = document.getElementById("benchmark-ranking-table");
  const metaEl = document.getElementById("benchmark-ranking-meta");
  const linksEl = document.getElementById("benchmark-export-links");
  const b = state.benchmark;

  if (metaEl) {
    const suiteName = b.activeSuite?.name || getSelectedSuite()?.name || "";
    metaEl.textContent = suiteName
      ? `Suite: ${suiteName} · Ranked by balanced alignment + style composite`
      : "";
  }

  if (linksEl) {
    const links = [];
    const benchDetail = b.savedRun?.benchmark;
    if (benchDetail?.table_csv_url) {
      links.push(
        `<a id="benchmark-csv-link" class="artifact-link" href="${escapeHtml(benchDetail.table_csv_url)}" target="_blank" rel="noopener">scores.csv</a>`
      );
    }
    if (benchDetail?.table_json_url) {
      links.push(
        `<a id="benchmark-json-link" class="artifact-link" href="${escapeHtml(benchDetail.table_json_url)}" target="_blank" rel="noopener">scores.json</a>`
      );
    }
    if (b.savedRun) {
      links.push(
        `<button id="benchmark-inspect-saved-btn" class="ghost-btn-sm" type="button">Inspect Run</button>`
      );
    }
    if (!b.running) {
      links.push(
        `<button id="benchmark-change-slots-btn" class="ghost-btn-sm" type="button">Change Slots</button>`
      );
    }
    linksEl.innerHTML = links.join("");
    linksEl.querySelector("#benchmark-inspect-saved-btn")?.addEventListener("click", () => {
      if (b.savedRun) {
        onInspectRun(b.savedRun.run_id, b.savedRun.origin || "local");
      }
    });
    linksEl.querySelector("#benchmark-change-slots-btn")?.addEventListener("click", () => {
      b.cells = [];
      b.aggregates = [];
      b.savedRun = null;
      b.partial = false;
      b.completedCells = 0;
      b.error = null;
      b.errorIsUnavailableNotice = false;
      renderBenchmarkWorkspace();
    });
  }

  if (!table) return;
  const aggs = b.aggregates || [];
  table.innerHTML = `
    <thead>
      <tr>
        <th>Rank</th>
        <th>Slot</th>
        <th class="num">n</th>
        <th class="num">CLIP Text (mean ± std)</th>
        <th class="num">CLIP Style (mean ± std)</th>
        <th class="num">Composite</th>
        <th class="num">Text Range</th>
      </tr>
    </thead>
    <tbody>
      ${aggs
        .map((agg) => {
          const color = SLOT_COLORS[agg.slot_index % SLOT_COLORS.length];
          const textRange = `${Number(agg.min_clip_text).toFixed(3)}–${Number(agg.max_clip_text).toFixed(3)}`;
          return `
            <tr class="${agg.rank === 1 ? "benchmark-rank-top" : ""}">
              <td><span class="benchmark-rank-badge ${agg.rank === 1 ? "is-first" : ""}">#${agg.rank}</span></td>
              <td>
                <span class="benchmark-slot-cell">
                  <span class="benchmark-color-dot" style="background:${color}"></span>
                  <span>${escapeHtml(agg.slot_label)}</span>
                </span>
              </td>
              <td class="num">${escapeHtml(agg.sample_count)}</td>
              <td class="num">${escapeHtml(agg.clip_text_display)}</td>
              <td class="num">${escapeHtml(agg.clip_style_display)}</td>
              <td class="num"><strong>${Number(agg.composite_score).toFixed(4)}</strong></td>
              <td class="num" style="color:var(--text-muted);">${escapeHtml(textRange)}</td>
            </tr>
          `;
        })
        .join("")}
    </tbody>
  `;
}

function renderPerPromptTable() {
  const table = document.getElementById("benchmark-per-prompt-table");
  const countEl = document.getElementById("benchmark-cells-count");
  const b = state.benchmark;
  const cells = b.cells || [];

  if (countEl) {
    countEl.textContent = `${cells.length} cell${cells.length === 1 ? "" : "s"}`;
  }
  if (!table) return;

  const lightboxItems = [];
  const rowsHtml = cells
    .map((cell) => {
      const imgUrl = cell.image_url || cell.image_data_url || null;
      const caption = `${cell.slot_label} · ${cell.prompt_id} · Text ${Number(cell.clip_text_score).toFixed(4)}${cell.clip_style_score != null ? ` · Style ${Number(cell.clip_style_score).toFixed(4)}` : ""}`;
      const lbIdx = imgUrl ? lightboxItems.push({ url: imgUrl, caption }) - 1 : -1;
      const totalSec = (Number(cell.generation_seconds) || 0) + (Number(cell.scoring_seconds) || 0);
      const color = SLOT_COLORS[cell.slot_index % SLOT_COLORS.length];

      return `
        <tr>
          <td class="benchmark-thumb-cell">
            ${
              imgUrl
                ? `<button class="benchmark-thumb-btn" type="button" data-bench-lb="${lbIdx}" title="Zoom ${escapeHtml(cell.slot_label)} · ${escapeHtml(cell.prompt_id)}">
                     <img src="${escapeHtml(imgUrl)}" alt="${escapeHtml(caption)}" loading="lazy" />
                   </button>`
                : `<span class="section-hint">—</span>`
            }
          </td>
          <td>
            <div class="benchmark-prompt-cell-id mono">${escapeHtml(cell.prompt_id)}</div>
            <div class="benchmark-prompt-cell-text">${escapeHtml(cell.prompt)}</div>
          </td>
          <td>
            <span class="benchmark-slot-cell">
              <span class="benchmark-color-dot" style="background:${color}"></span>
              <span>${escapeHtml(cell.slot_label)}</span>
            </span>
          </td>
          <td class="num">${Number(cell.clip_text_score).toFixed(4)}</td>
          <td class="num">${cell.clip_style_score == null ? "—" : Number(cell.clip_style_score).toFixed(4)}</td>
          <td class="num" style="color:var(--text-muted);">${totalSec.toFixed(2)}s</td>
        </tr>
      `;
    })
    .join("");

  table.innerHTML = `
    <thead>
      <tr>
        <th>Preview</th>
        <th>Prompt</th>
        <th>Slot</th>
        <th class="num">CLIP Text</th>
        <th class="num">CLIP Style</th>
        <th class="num">Latency</th>
      </tr>
    </thead>
    <tbody>${rowsHtml}</tbody>
  `;

  table.querySelectorAll("[data-bench-lb]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.benchLb);
      openLightbox(lightboxItems, idx);
    });
  });
}

export function renderBenchmarkWorkspace() {
  renderBenchmarkHeader();
  renderNoticeBanner();
  renderProgressStrip();
  renderOverview();
  if (state.benchmark.cells.length > 0 || state.benchmark.aggregates.length > 0) {
    renderRankingTable();
    renderPerPromptTable();
    renderPlotlyChart();
  }
}

export async function startBenchmarkRun() {
  const b = state.benchmark;
  if (b.running) return;
  const suite = getSelectedSuite();
  if (!suite) {
    showToast("Select a valid Benchmark suite first.");
    return;
  }

  // Avoid triggering an expected HTTP 503 console error when execution is unavailable
  const hasRemoteWorkers =
    (state.workerPool?.total_workers ?? 0) > 0 || (state.workerStatus?.active_workers ?? 0) > 0;
  if (!b.executionAvailable && state.mode !== "mock" && !hasRemoteWorkers) {
    b.error = null;
    if (!b.unavailableReason) {
      b.unavailableReason =
        "Live CLIP Benchmarks are unavailable in Local CPU mode with no remote Workers. " +
        "Attach a remote GPU Worker in Worker Pool or launch with 'daedalus ui --mock'.";
    }
    renderNoticeBanner();
    showToast("Attach a remote GPU Worker in Worker Pool or launch with --mock.");
    return;
  }

  const selectedIndices = getSelectedSlotIndices(suite);
  const selectedSlotCount = selectedIndices.length;
  const selectedTotalCells = suite.prompts_count * selectedSlotCount;

  b.running = true;
  b.partial = false;
  b.error = null;
  b.errorIsUnavailableNotice = false;
  b.cells = [];
  b.aggregates = [];
  b.savedRun = null;
  b.activeSuite = suite;
  b.totalPrompts = suite.prompts_count;
  b.totalSlots = selectedSlotCount;
  b.totalCells = selectedTotalCells;
  b.completedCells = 0;
  b.scorerModel = "";
  renderBenchmarkWorkspace();

  try {
    // Ensure offline Plotly is loaded before first chart render
    await ensurePlotlyLoaded();

    await streamBenchmarkRun(
      {
        suite_id: suite.id,
        selected_slot_indices: selectedIndices,
      },
      {
        onEvent: (ev) => {
          if (ev.event === "benchmark_started") {
            b.activeSuite = ev.suite || suite;
            b.mode = ev.mode || b.mode;
            b.scorerModel = ev.scorer_model || "";
            b.totalPrompts = ev.total_prompts ?? suite.prompts_count;
            b.totalSlots = ev.total_slots ?? suite.slots_count;
            b.totalCells = ev.total_cells ?? suite.total_cells;
            renderBenchmarkWorkspace();
          } else if (ev.event === "worker_failover") {
            showToast(
              `Worker failover: ${ev.from_worker_label} → ${ev.to_worker_label}`
            );
          } else if (ev.event === "cell_completed") {
            b.completedCells = ev.completed_cells ?? b.cells.length + 1;
            b.totalCells = ev.total_cells ?? b.totalCells;
            b.scorerModel = ev.scorer_model || b.scorerModel;
            b.cells.push(ev);
            if (Array.isArray(ev.partial_aggregates)) {
              b.aggregates = ev.partial_aggregates;
            }
            renderProgressStrip();
            renderOverview();
            renderRankingTable();
            renderPerPromptTable();
            // Redraw chart once per completed prompt row (or at completion) to stay silky-smooth
            const isRowEnd = b.completedCells % Math.max(1, b.totalSlots) === 0;
            if (isRowEnd || b.completedCells === b.totalCells) {
              renderPlotlyChart();
            }
          } else if (ev.event === "benchmark_saved") {
            const isPartial = Boolean(ev.partial);
            b.running = false;
            b.partial = isPartial;
            b.savedRun = ev.run || null;
            b.scorerModel = ev.scorer_model || b.scorerModel;
            if (Array.isArray(ev.aggregates)) {
              b.aggregates = ev.aggregates;
            }
            // Swap transient data URLs for persisted Run asset URLs when available
            const savedRows = ev.run?.benchmark?.rows || [];
            savedRows.forEach((row, idx) => {
              if (b.cells[idx] && row.image_url) {
                b.cells[idx].image_url = row.image_url;
              }
            });
            renderBenchmarkWorkspace();
            if (!isPartial) {
              showToast(`Saved CLIP Benchmark Run: ${ev.run_id}`);
            }
          } else if (ev.event === "error") {
            b.running = false;
            const completedCount = ev.completed_cells ?? b.cells.length;
            const totalCount = ev.total_cells ?? b.totalCells;
            const savedRunId = ev.saved_run_id || b.savedRun?.run_id;
            const partialSaved = Boolean(ev.partial_saved || (completedCount > 0 && savedRunId));
            b.partial = partialSaved;
            b.errorIsUnavailableNotice = false;
            const baseDetail = ev.detail || "Benchmark execution failed.";
            b.error = partialSaved
              ? `${baseDetail} · ${completedCount}/${totalCount} completed cells saved to Runs Gallery (${savedRunId}).`
              : baseDetail;
            renderBenchmarkWorkspace();
            showToast(
              partialSaved
                ? `Benchmark interrupted — ${completedCount}/${totalCount} cells saved (${savedRunId}).`
                : b.error
            );
          }
        },
      }
    );

    if (b.savedRun) {
      await onBenchmarkSaved();
    }
    await onWorkerPoolChanged();
  } catch (err) {
    b.running = false;
    b.error = err.detail || err.message || "Benchmark request failed.";
    renderBenchmarkWorkspace();
    showToast(b.error);
  }
}

export function bindBenchmarkEvents() {
  document.getElementById("benchmark-suite-select")?.addEventListener("change", (evt) => {
    state.benchmark.selectedSuiteId = evt.target.value;
    state.benchmark.error = null;
    if (!state.benchmark.running) {
      state.benchmark.cells = [];
      state.benchmark.aggregates = [];
      state.benchmark.savedRun = null;
      state.benchmark.partial = false;
      state.benchmark.completedCells = 0;
    }
    renderBenchmarkWorkspace();
  });

  document.getElementById("benchmark-run-btn")?.addEventListener("click", () => {
    startBenchmarkRun();
  });

  document.getElementById("benchmark-open-gallery-btn")?.addEventListener("click", () => {
    window.dispatchEvent(
      new CustomEvent("daedalus:open-gallery-filter", { detail: { kind: "benchmark" } })
    );
  });

  document.getElementById("benchmark-chart-mode")?.addEventListener("click", (evt) => {
    const btn = evt.target.closest("[data-chart-mode]");
    if (!btn) return;
    const nextMode = btn.dataset.chartMode === "scatter" ? "scatter" : "bars";
    if (nextMode === chartViewMode) return;
    chartViewMode = nextMode;
    document.querySelectorAll("#benchmark-chart-mode [data-chart-mode]").forEach((el) => {
      const active = el.dataset.chartMode === chartViewMode;
      el.classList.toggle("is-active", active);
      el.setAttribute("aria-pressed", String(active));
    });
    renderPlotlyChart();
  });

  window.addEventListener("resize", () => {
    resizeBenchmarkChart();
  });
}
