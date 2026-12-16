/**
 * Quantitative CLIP Benchmark Studio Workspace:
 * - Declarative suite selector, per-suite Slot subset picker, & Auto trigger words toggle
 * - Live NDJSON streaming per-prompt / per-Slot progress
 * - 100% offline Plotly Alignment-vs-Style Trade-off chart (`benchmark-chart.js`)
 * - Ranked Slot summary table (n, mean ± std, composite, CSV/JSON export links)
 * - Per-Prompt breakdown with clickable Lightbox thumbnails
 */

import { fetchBenchmarkSuites, streamBenchmarkRun } from "./api.js";
import {
  ensurePlotlyLoaded,
  renderBenchmarkScatterChart,
  resizeChartElement,
} from "./benchmark-chart.js";
import {
  buildBenchmarkRequestPayload,
  createBenchmarkRunState,
  getSelectedSlotIndices as getSuiteSelectedSlotIndices,
  reduceBenchmarkStreamEvent,
  selectAllSuiteSlots,
  SLOT_COLORS,
  toggleSuiteSlotSelection,
} from "./benchmark-model.js";
import {
  emit,
  escapeHtml,
  EVENTS,
  formatShortTimestamp,
  hasConfiguredRemoteWorkers,
  hasHealthyRemoteWorkers,
  on,
  showToast,
  state,
} from "./state.js";
import {
  createLightboxRegistry,
  renderNoticeBanner as renderSharedNoticeBanner,
  resolveBenchmarkNoticeState,
} from "./ui-helpers.js";
import { openLightbox } from "./workspaces.js";

export { ensurePlotlyLoaded, renderBenchmarkScatterChart };

let chartViewMode = "bars";

function getSelectedSuite() {
  const b = state.benchmark;
  if (!b.suites.length) return null;
  return b.suites.find((s) => s.id === b.selectedSuiteId) || b.suites[0];
}

function getSelectedSlotIndices(suite) {
  return getSuiteSelectedSlotIndices(suite, state.benchmark.selectedSlotIndicesBySuite);
}

function toggleBenchmarkSlot(suite, slotIndex) {
  if (!suite || state.benchmark.running) return;
  const result = toggleSuiteSlotSelection(
    suite,
    slotIndex,
    state.benchmark.selectedSlotIndicesBySuite
  );
  if (!result.changed) {
    if (result.reason) showToast(result.reason);
    return;
  }
  state.benchmark.selectedSlotIndicesBySuite = result.selectedSlotIndicesBySuite;
  renderBenchmarkHeader();
  renderOverview();
}

export function resizeBenchmarkChart() {
  if (state.view !== "benchmark") return;
  resizeChartElement(document.getElementById("benchmark-plotly-chart"));
}

export function handleBenchmarkWorkerPoolUpdated() {
  const b = state.benchmark;
  const hasHealthy = hasHealthyRemoteWorkers();
  const hasConfigured = hasConfiguredRemoteWorkers();
  if (hasHealthy) {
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
  } else if (!hasConfigured && state.mode === "local") {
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
  const triggerToggle = document.getElementById("benchmark-trigger-words");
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

  if (triggerToggle) {
    triggerToggle.checked = b.applyTriggerWords !== false;
    triggerToggle.disabled = Boolean(b.running);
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
  const noticeState = resolveBenchmarkNoticeState(state.benchmark);
  if (!noticeState) {
    renderSharedNoticeBanner(banner, null);
    return;
  }
  renderSharedNoticeBanner(banner, {
    kind: noticeState.kind,
    text: noticeState.text,
    actions: [
      {
        id: "benchmark-notice-workers-btn",
        label: noticeState.workerActionLabel,
        onClick: () => emit(EVENTS.OPEN_WORKER_MODAL),
      },
    ],
  });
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
    const res = selectAllSuiteSlots(suite, state.benchmark.selectedSlotIndicesBySuite);
    state.benchmark.selectedSlotIndicesBySuite = res.selectedSlotIndicesBySuite;
    renderBenchmarkHeader();
    renderOverview();
  });

  overview.querySelectorAll("[data-inspect-run-id]").forEach((btn) => {
    btn.addEventListener("click", () => {
      emit(EVENTS.LOAD_RUN, {
        runId: btn.dataset.inspectRunId,
        origin: btn.dataset.inspectRunOrigin,
      });
    });
  });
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
        emit(EVENTS.LOAD_RUN, {
          runId: b.savedRun.run_id,
          origin: b.savedRun.origin || "local",
        });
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

  const lightbox = createLightboxRegistry();
  const rowsHtml = cells
    .map((cell) => {
      const imgUrl = cell.image_url || cell.image_data_url || null;
      const caption = `${cell.slot_label} · ${cell.prompt_id} · Text ${Number(cell.clip_text_score).toFixed(4)}${cell.clip_style_score != null ? ` · Style ${Number(cell.clip_style_score).toFixed(4)}` : ""}`;
      const lbIdx = lightbox.register(imgUrl, caption);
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
      openLightbox(lightbox.items, idx);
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
  if (!b.executionAvailable && state.mode !== "mock" && !hasConfiguredRemoteWorkers()) {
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
  state.benchmark = createBenchmarkRunState(suite, selectedIndices, state.benchmark);
  renderBenchmarkWorkspace();

  try {
    // Ensure offline Plotly is loaded before first chart render
    await ensurePlotlyLoaded();

    const payload = buildBenchmarkRequestPayload({
      suiteId: suite.id,
      selectedSlotIndices: selectedIndices,
      applyTriggerWords: state.benchmark.applyTriggerWords,
    });

    await streamBenchmarkRun(payload, {
      onEvent: (ev) => {
        const reduced = reduceBenchmarkStreamEvent(state.benchmark, ev, { fallbackSuite: suite });
        state.benchmark = reduced.state;

        if (reduced.shouldRenderAll) {
          renderBenchmarkWorkspace();
        } else if (reduced.shouldRenderProgressAndTables) {
          renderProgressStrip();
          renderOverview();
          renderRankingTable();
          renderPerPromptTable();
          if (reduced.shouldRedrawChart) {
            renderPlotlyChart();
          }
        }
        if (reduced.toast) {
          showToast(reduced.toast);
        }
      },
    });

    if (state.benchmark.savedRun) {
      emit(EVENTS.RUN_SAVED, { run: state.benchmark.savedRun });
    }
    emit(EVENTS.WORKERS_REFRESH_REQUESTED);
  } catch (err) {
    state.benchmark.running = false;
    state.benchmark.error = err.detail || err.message || "Benchmark request failed.";
    renderBenchmarkWorkspace();
    showToast(state.benchmark.error);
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

  document.getElementById("benchmark-trigger-words")?.addEventListener("change", (evt) => {
    state.benchmark.applyTriggerWords = Boolean(evt.target.checked);
  });

  document.getElementById("benchmark-run-btn")?.addEventListener("click", () => {
    startBenchmarkRun();
  });

  document.getElementById("benchmark-open-gallery-btn")?.addEventListener("click", () => {
    emit(EVENTS.NAVIGATE_VIEW, { view: "gallery", filterKind: "benchmark" });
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

  on(EVENTS.WORKERS_CHANGED, handleBenchmarkWorkerPoolUpdated);
  on(EVENTS.RUNS_UPDATED, () => {
    if (!state.benchmark.cells.length && !state.benchmark.running) {
      renderBenchmarkWorkspace();
    }
  });
}
