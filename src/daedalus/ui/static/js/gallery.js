/**
 * Runs Gallery Workspace:
 * - Visual Midjourney/Ideogram-inspired Run Grid with origin/kind/search filtering
 * - Rich Run Inspector (Slot images + Lightbox, wide Denoising Strips, CLIP Benchmark tables,
 *   collapsible Manifest JSON, and Reload into Compare)
 */

import { fetchRunDetail, fetchRuns } from "./api.js";
import { reloadRunIntoCompare } from "./compare.js";
import { emit, escapeHtml, EVENTS, formatShortTimestamp, on, showToast, state } from "./state.js";
import { openLightbox } from "./workspaces.js";

export async function refreshGalleryRuns({ keepInspector = false } = {}) {
  const { origin, kind, search } = state.galleryFilters;
  const payload = await fetchRuns({ origin, kind, search });
  state.filteredRuns = payload.runs || [];

  // Also keep global unfiltered list fresh when refreshing
  if (origin === "all" && kind === "all" && !search.trim()) {
    state.allRuns = state.filteredRuns;
    state.counts.total_runs = payload.total_count ?? state.allRuns.length;
    state.counts.local_runs = payload.local_count ?? 0;
    state.counts.showcase_runs = payload.showcase_count ?? 0;
  } else {
    const allPayload = await fetchRuns();
    state.allRuns = allPayload.runs || [];
    state.counts.total_runs = allPayload.total_count ?? state.allRuns.length;
    state.counts.local_runs = allPayload.local_count ?? 0;
    state.counts.showcase_runs = allPayload.showcase_count ?? 0;
  }

  emit(EVENTS.RUNS_UPDATED, state.allRuns);

  if (!keepInspector) {
    closeRunInspector();
  }
  renderGalleryGrid();
}

export function renderGalleryGrid() {
  const grid = document.getElementById("gallery-grid");
  const countEl = document.getElementById("gallery-count-status");
  if (!grid) return;

  const runs = state.filteredRuns;
  if (countEl) {
    const c = state.counts;
    countEl.textContent = `Showing ${runs.length} of ${c.total_runs} Runs · ${c.local_runs} Local · ${c.showcase_runs} Showcase`;
  }

  if (!runs.length) {
    grid.innerHTML = `
      <div class="empty-state-card" style="grid-column: 1 / -1;">
        <div class="empty-state-title">No Runs match these filters</div>
        <div class="empty-state-body">
          Adjust Origin, Kind, or Search filters — or run a Comparison, Benchmark, or Scratch DDPM sample.
        </div>
        <button id="gallery-clear-filters-btn" class="ghost-btn" type="button">Clear Filters</button>
      </div>
    `;
    grid.querySelector("#gallery-clear-filters-btn")?.addEventListener("click", () => {
      resetGalleryFilters();
    });
    return;
  }

  grid.innerHTML = runs
    .map((run) => {
      const originLabel = run.origin === "showcase" ? "Showcase" : "Local";
      const originBadgeClass = run.origin === "showcase" ? "badge-showcase" : "badge-local";
      const kindBadgeClass = `badge-kind-${run.kind}`;
      const urls = run.preview_urls || [];

      let mediaInner = `<div class="run-card-placeholder">No preview image</div>`;
      if (urls.length >= 2) {
        mediaInner = `
          <div class="run-card-diptych">
            <img src="${escapeHtml(urls[0])}" alt="${escapeHtml(run.title)} slot 1" loading="lazy" />
            <img src="${escapeHtml(urls[1])}" alt="${escapeHtml(run.title)} slot 2" loading="lazy" />
          </div>
        `;
      } else if (urls.length === 1) {
        mediaInner = `
          <div class="run-card-single">
            <img src="${escapeHtml(urls[0])}" alt="${escapeHtml(run.title)}" loading="lazy" />
          </div>
        `;
      }

      const extraTags = [];
      if (run.has_strips) extraTags.push("Strip");
      if (run.has_benchmark) extraTags.push("CLIP");
      if (run.blind_enabled) extraTags.push(run.blind_revealed ? "Blind Revealed" : "Blind");

      return `
        <button
          class="run-card"
          type="button"
          role="listitem"
          data-run-id="${escapeHtml(run.run_id)}"
          data-run-origin="${escapeHtml(run.origin)}"
        >
          <div class="run-card-media">
            ${mediaInner}
          </div>
          <div class="run-card-body">
            <div class="run-card-badges">
              <span class="badge ${originBadgeClass}">${originLabel}</span>
              <span class="badge ${kindBadgeClass}">${escapeHtml(run.kind.toUpperCase())}</span>
            </div>
            <div class="run-card-title">${escapeHtml(run.title)}</div>
            <div class="run-card-prompt">${escapeHtml(run.prompt || "No prompt recorded")}</div>
            <div class="run-card-footer">
              <span>${run.slots_count} slot${run.slots_count === 1 ? "" : "s"}${extraTags.length ? ` · ${escapeHtml(extraTags.join(" · "))}` : ""}</span>
              <span>${escapeHtml(formatShortTimestamp(run.created_at))}</span>
            </div>
          </div>
        </button>
      `;
    })
    .join("");

  grid.querySelectorAll(".run-card").forEach((card) => {
    card.addEventListener("click", () => {
      openRunInspector(card.dataset.runId, card.dataset.runOrigin);
    });
  });
}

export async function openRunInspector(runId, origin = null) {
  try {
    const detail = await fetchRunDetail(runId, origin);
    state.selectedRun = detail;
    renderRunInspector(detail);

    const gridView = document.getElementById("gallery-grid-view");
    const inspector = document.getElementById("run-inspector");
    if (gridView) gridView.hidden = true;
    if (inspector) inspector.hidden = false;

    emit(EVENTS.RUNS_UPDATED, state.allRuns);
    document.getElementById("workspace-canvas")?.scrollTo({ top: 0, behavior: "instant" });
  } catch (err) {
    showToast(`Could not load Run: ${err.message}`);
  }
}

export function closeRunInspector() {
  state.selectedRun = null;
  const gridView = document.getElementById("gallery-grid-view");
  const inspector = document.getElementById("run-inspector");
  if (gridView) gridView.hidden = false;
  if (inspector) inspector.hidden = true;
  emit(EVENTS.RUNS_UPDATED, state.allRuns);
}

function renderRunInspector(detail) {
  const headerBlock = document.getElementById("inspector-header-block");
  const reloadBtn = document.getElementById("gallery-reload-btn");
  const slotGrid = document.getElementById("run-slot-grid");
  const stripsSection = document.getElementById("run-strips-section");
  const outputsTitleEl = document.getElementById("run-outputs-title");
  const stripsRoot = document.getElementById("run-strips");
  const benchSection = document.getElementById("run-benchmark-section");
  const benchSuite = document.getElementById("run-benchmark-suite");
  const benchLinks = document.getElementById("run-benchmark-links");
  const benchBars = document.getElementById("run-benchmark-bars");
  const benchSummaryTable = document.getElementById("run-benchmark-summary-table");
  const benchDetailTable = document.getElementById("run-benchmark-detail-table");
  const manifestDetails = document.getElementById("run-manifest-details");
  const manifestIdEl = document.getElementById("run-manifest-id");
  const manifestPre = document.getElementById("run-manifest-pre");

  const p = detail.parameters;
  if (reloadBtn) {
    reloadBtn.hidden = detail.kind === "ddpm";
  }
  const originLabel = detail.origin === "showcase" ? "Showcase" : "Local";
  const originClass = detail.origin === "showcase" ? "badge-showcase" : "badge-local";

  let blindBadge = "";
  if (detail.blind_state?.enabled) {
    const text =
      detail.blind_state.revealed && detail.blind_state.winner_anonymous_label
        ? `Blind Revealed · Winner: ${detail.blind_state.winner_anonymous_label}`
        : detail.blind_state.revealed
          ? "Blind Revealed"
          : "Blind Active";
    blindBadge = `<span class="badge badge-blind">${escapeHtml(text)}</span>`;
  }

  if (headerBlock) {
    headerBlock.innerHTML = `
      <div class="inspector-title-row">
        <h1 class="inspector-title">${escapeHtml(detail.title)}</h1>
        <div class="chip-row">
          <span class="badge ${originClass}">${originLabel}</span>
          <span class="badge badge-kind-${escapeHtml(detail.kind)}">${escapeHtml(detail.kind.toUpperCase())}</span>
          <span class="badge badge-subtle">${escapeHtml(p.execution_mode)}</span>
          ${blindBadge}
        </div>
      </div>
      <p class="inspector-prompt">${escapeHtml(p.prompt || "(No prompt recorded)")}</p>
      ${
        p.negative_prompt
          ? `<div class="inspector-neg-prompt"><span class="mono">Negative:</span> ${escapeHtml(p.negative_prompt)}</div>`
          : ""
      }
      <div class="chip-row">
        <span class="param-chip">Seed <strong>${escapeHtml(p.seed)}</strong></span>
        <span class="param-chip">Steps <strong>${escapeHtml(p.steps)}</strong></span>
        <span class="param-chip">CFG <strong>${escapeHtml(p.guidance_scale)}</strong></span>
        <span class="param-chip">Resolution <strong>${escapeHtml(p.resolution)}px</strong></span>
        <span class="param-chip">Strip <strong>${p.capture_strip ? "On" : "Off"}</strong></span>
        <span class="param-chip">Slots <strong>${detail.slots.length}</strong></span>
        <span class="param-chip">Created <strong>${escapeHtml(formatShortTimestamp(detail.created_at))}</strong></span>
      </div>
    `;
  }

  // Lightbox items combine slot/benchmark images then denoising strips
  const lightboxItems = [];
  const lightboxIndexByUrl = new Map();
  const registerLightboxItem = (url, caption) => {
    if (!url) return -1;
    if (lightboxIndexByUrl.has(url)) return lightboxIndexByUrl.get(url);
    const idx = lightboxItems.push({ url, caption }) - 1;
    lightboxIndexByUrl.set(url, idx);
    return idx;
  };

  const benchRows = Array.isArray(detail.benchmark?.rows) ? detail.benchmark.rows : [];
  const hasBenchmarkMatrix =
    detail.kind === "benchmark" && benchRows.some((row) => Boolean(row.image_url));

  if (slotGrid) {
    if (hasBenchmarkMatrix) {
      const promptOrder = [];
      const promptGroups = new Map();
      for (const row of benchRows) {
        const key = row.prompt_id || row.prompt || "prompt";
        if (!promptGroups.has(key)) {
          const group = { prompt_id: row.prompt_id || key, prompt: row.prompt || "", rows: [] };
          promptGroups.set(key, group);
          promptOrder.push(group);
        }
        promptGroups.get(key).rows.push(row);
      }

      const imageCount = benchRows.filter((r) => Boolean(r.image_url)).length;
      if (outputsTitleEl) {
        outputsTitleEl.textContent = `Benchmark Outputs · ${promptOrder.length} prompt${promptOrder.length === 1 ? "" : "s"} × ${detail.slots.length} slot${detail.slots.length === 1 ? "" : "s"} (${imageCount} images)`;
      }
      slotGrid.classList.add("is-benchmark-matrix");
      slotGrid.innerHTML = promptOrder
        .map((group) => {
          const cardsHtml = group.rows
            .map((row) => {
              const styleStr =
                row.clip_style_score == null
                  ? ""
                  : ` · Style ${Number(row.clip_style_score).toFixed(4)}`;
              const caption = `${row.slot_label} · ${group.prompt_id} · Text ${Number(row.clip_text_score).toFixed(4)}${styleStr}`;
              const lbIndex = registerLightboxItem(row.image_url, caption);
              return `
                <div class="slot-output-card">
                  ${
                    row.image_url
                      ? `
                        <button class="slot-image-trigger" type="button" data-lb-index="${lbIndex}">
                          <img src="${escapeHtml(row.image_url)}" alt="${escapeHtml(caption)}" loading="lazy" />
                          <span class="slot-zoom-hint">Zoom</span>
                        </button>
                      `
                      : `<div class="slot-image-trigger"><div class="run-card-placeholder">Image missing</div></div>`
                  }
                  <div class="slot-output-meta">
                    <div class="slot-output-title-row">
                      <span class="slot-output-label">${escapeHtml(row.slot_label)}</span>
                    </div>
                    <div class="slot-score-pills mono">
                      <span class="slot-score-pill">Text <strong>${Number(row.clip_text_score).toFixed(4)}</strong></span>
                      ${
                        row.clip_style_score != null
                          ? `<span class="slot-score-pill is-style">Style <strong>${Number(row.clip_style_score).toFixed(4)}</strong></span>`
                          : ""
                      }
                    </div>
                  </div>
                </div>
              `;
            })
            .join("");

          return `
            <div class="bench-prompt-group" data-prompt-id="${escapeHtml(group.prompt_id)}">
              <div class="bench-prompt-group-header">
                <span class="bench-prompt-id-pill mono">${escapeHtml(group.prompt_id)}</span>
                <span class="bench-prompt-group-text">${escapeHtml(group.prompt)}</span>
              </div>
              <div class="bench-prompt-group-grid">${cardsHtml}</div>
            </div>
          `;
        })
        .join("");
    } else {
      if (outputsTitleEl) outputsTitleEl.textContent = "Slot Outputs";
      slotGrid.classList.remove("is-benchmark-matrix");
      slotGrid.innerHTML = detail.slots
        .map((slot) => {
          const lbIndex = registerLightboxItem(slot.image_url, slot.caption || slot.label);
          const specText = slot.scratch_checkpoint_id
            ? `Scratch: ${slot.scratch_checkpoint_id}`
            : slot.adapters?.length
              ? slot.adapters.map((a) => `${a.adapter_id}@${a.strength}`).join(", ")
              : slot.base_model_id || "—";

          return `
            <div class="slot-output-card">
              ${
                slot.image_url
                  ? `
                    <button class="slot-image-trigger" type="button" data-lb-index="${lbIndex}">
                      <img src="${escapeHtml(slot.image_url)}" alt="${escapeHtml(slot.caption || slot.label)}" />
                      <span class="slot-zoom-hint">Zoom</span>
                    </button>
                  `
                  : `<div class="slot-image-trigger"><div class="run-card-placeholder">Image missing</div></div>`
              }
              <div class="slot-output-meta">
                <div class="slot-output-title-row">
                  <span class="slot-output-label">${escapeHtml(slot.label)}</span>
                  <span class="slot-output-timing">${slot.elapsed_seconds != null ? `${Number(slot.elapsed_seconds).toFixed(1)}s` : ""}</span>
                </div>
                <div class="slot-output-sub">${escapeHtml(specText)}${slot.worker_label ? ` · ${escapeHtml(slot.worker_label)}` : ""}</div>
              </div>
            </div>
          `;
        })
        .join("");
    }
  }

  // Denoising Progression Strips
  if (stripsSection && stripsRoot) {
    if (detail.has_strips && detail.strips?.length) {
      stripsSection.hidden = false;
      stripsRoot.innerHTML = detail.strips
        .map((strip) => {
          const lbIndex = registerLightboxItem(strip.strip_url, strip.caption);
          return `
            <div class="strip-card">
              <div class="strip-caption">${escapeHtml(strip.caption)}</div>
              <button class="strip-image-btn" type="button" data-lb-index="${lbIndex}" title="Open denoising strip in Lightbox">
                <img src="${escapeHtml(strip.strip_url)}" alt="${escapeHtml(strip.caption)}" />
              </button>
            </div>
          `;
        })
        .join("");
    } else {
      stripsSection.hidden = true;
      stripsRoot.innerHTML = "";
    }
  }

  // Benchmark CLIP section
  if (benchSection) {
    const bench = detail.benchmark;
    if (detail.has_benchmark && bench) {
      benchSection.hidden = false;
      if (benchSuite) benchSuite.textContent = `Suite: ${bench.suite_name}`;
      if (benchLinks) {
        const links = [];
        if (bench.table_csv_url) {
          links.push(
            `<a class="artifact-link" href="${escapeHtml(bench.table_csv_url)}" target="_blank" rel="noopener">scores.csv</a>`
          );
        }
        if (bench.table_json_url) {
          links.push(
            `<a class="artifact-link" href="${escapeHtml(bench.table_json_url)}" target="_blank" rel="noopener">scores.json</a>`
          );
        }
        benchLinks.innerHTML = links.join("");
      }

      if (benchBars) {
        benchBars.innerHTML = (bench.slot_summaries || [])
          .map((s) => {
            const textPct = Math.max(0, Math.min(100, s.mean_clip_text * 100));
            const stylePct =
              s.mean_clip_style != null ? Math.max(0, Math.min(100, s.mean_clip_style * 100)) : 0;
            return `
              <div class="bench-bar-card">
                <div class="bench-bar-slot">${escapeHtml(s.slot_label)}</div>
                <div class="bench-metric-row">
                  <div class="bench-metric-label">
                    <span>CLIP Text</span>
                    <span>${escapeHtml(s.clip_text_display)}</span>
                  </div>
                  <div class="bench-track"><div class="bench-fill-text" style="width:${textPct.toFixed(1)}%"></div></div>
                </div>
                ${
                  s.mean_clip_style != null
                    ? `
                      <div class="bench-metric-row">
                        <div class="bench-metric-label">
                          <span>CLIP Style</span>
                          <span>${escapeHtml(s.clip_style_display)}</span>
                        </div>
                        <div class="bench-track"><div class="bench-fill-style" style="width:${stylePct.toFixed(1)}%"></div></div>
                      </div>
                    `
                    : ""
                }
              </div>
            `;
          })
          .join("");
      }

      if (benchSummaryTable) {
        benchSummaryTable.innerHTML = `
          <thead>
            <tr>
              <th>Slot</th>
              <th>CLIP Text (mean ± std)</th>
              <th>CLIP Style (mean ± std)</th>
              <th>Samples (n)</th>
            </tr>
          </thead>
          <tbody>
            ${(bench.slot_summaries || [])
              .map(
                (s) => `
                <tr>
                  <td>${escapeHtml(s.slot_label)}</td>
                  <td class="num">${escapeHtml(s.clip_text_display)}</td>
                  <td class="num">${escapeHtml(s.clip_style_display)}</td>
                  <td class="num">${escapeHtml(s.sample_count)}</td>
                </tr>
              `
              )
              .join("")}
          </tbody>
        `;
      }

      if (benchDetailTable) {
        benchDetailTable.innerHTML = `
          <thead>
            <tr>
              <th>Preview</th>
              <th>Prompt ID</th>
              <th>Slot</th>
              <th>CLIP Text</th>
              <th>CLIP Style</th>
              <th>Prompt</th>
            </tr>
          </thead>
          <tbody>
            ${(bench.rows || [])
              .map((row) => {
                const styleStr =
                  row.clip_style_score == null
                    ? ""
                    : ` · Style ${Number(row.clip_style_score).toFixed(4)}`;
                const caption = `${row.slot_label} · ${row.prompt_id} · Text ${Number(row.clip_text_score).toFixed(4)}${styleStr}`;
                const lbIndex = registerLightboxItem(row.image_url, caption);
                return `
                  <tr>
                    <td class="benchmark-thumb-cell">
                      ${
                        row.image_url
                          ? `<button class="benchmark-thumb-btn" type="button" data-lb-index="${lbIndex}" title="Zoom ${escapeHtml(row.slot_label)} · ${escapeHtml(row.prompt_id)}">
                               <img src="${escapeHtml(row.image_url)}" alt="${escapeHtml(caption)}" loading="lazy" />
                             </button>`
                          : `<span class="section-hint">—</span>`
                      }
                    </td>
                    <td class="num">${escapeHtml(row.prompt_id)}</td>
                    <td>${escapeHtml(row.slot_label)}</td>
                    <td class="num">${Number(row.clip_text_score).toFixed(4)}</td>
                    <td class="num">${row.clip_style_score == null ? "—" : Number(row.clip_style_score).toFixed(4)}</td>
                    <td>${escapeHtml(row.prompt)}</td>
                  </tr>
                `;
              })
              .join("")}
          </tbody>
        `;
      }
    } else {
      benchSection.hidden = true;
    }
  }

  // Bind Lightbox triggers across slot matrix, denoising strips, and per-prompt table thumbnails
  document
    .querySelectorAll("#run-inspector [data-lb-index]")
    .forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.lbIndex);
        if (idx >= 0) openLightbox(lightboxItems, idx);
      });
    });

  // Manifest JSON (collapsed by default)
  if (manifestDetails) manifestDetails.open = false;
  if (manifestIdEl) manifestIdEl.textContent = detail.run_id;
  if (manifestPre) manifestPre.textContent = detail.manifest_json || "{}";
}

export function syncGalleryFilterControls() {
  document
    .querySelectorAll("#gallery-origin-filter .seg-btn")
    .forEach((btn) =>
      btn.classList.toggle("is-active", btn.dataset.origin === state.galleryFilters.origin)
    );
  document
    .querySelectorAll("#gallery-kind-filter .seg-btn")
    .forEach((btn) =>
      btn.classList.toggle("is-active", btn.dataset.kind === state.galleryFilters.kind)
    );
  const searchEl = document.getElementById("gallery-search");
  if (searchEl && searchEl.value !== state.galleryFilters.search) {
    searchEl.value = state.galleryFilters.search;
  }
}

export async function resetGalleryFilters() {
  state.galleryFilters.origin = "all";
  state.galleryFilters.kind = "all";
  state.galleryFilters.search = "";
  syncGalleryFilterControls();
  await refreshGalleryRuns();
}

export function bindGalleryEvents() {
  document.querySelectorAll("#gallery-origin-filter .seg-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.galleryFilters.origin = btn.dataset.origin || "all";
      syncGalleryFilterControls();
      await refreshGalleryRuns();
    });
  });

  document.querySelectorAll("#gallery-kind-filter .seg-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.galleryFilters.kind = btn.dataset.kind || "all";
      syncGalleryFilterControls();
      await refreshGalleryRuns();
    });
  });

  let searchTimer = null;
  document.getElementById("gallery-search")?.addEventListener("input", (evt) => {
    state.galleryFilters.search = evt.target.value;
    window.clearTimeout(searchTimer);
    searchTimer = window.setTimeout(() => {
      refreshGalleryRuns();
    }, 160);
  });

  document.getElementById("gallery-refresh-btn")?.addEventListener("click", async () => {
    await refreshGalleryRuns();
    showToast(`Refreshed Runs from disk (${state.counts.total_runs} total).`);
  });

  document.getElementById("inspector-back-btn")?.addEventListener("click", closeRunInspector);

  document.getElementById("gallery-reload-btn")?.addEventListener("click", () => {
    if (!state.selectedRun || state.selectedRun.kind === "ddpm") return;
    reloadRunIntoCompare(state.selectedRun);
    emit(EVENTS.NAVIGATE_VIEW, { view: "compare" });
    showToast(`Reloaded "${state.selectedRun.title}" into Compare.`);
  });

  document.getElementById("copy-manifest-btn")?.addEventListener("click", async () => {
    const json = state.selectedRun?.manifest_json;
    if (!json) return;
    try {
      await navigator.clipboard.writeText(json);
      showToast("Copied manifest JSON to clipboard.");
    } catch {
      showToast("Manifest JSON ready to copy from preview.");
    }
  });

  on(EVENTS.RUN_SAVED, async () => {
    try {
      await refreshGalleryRuns({ keepInspector: true });
    } catch {
      // Non-fatal; sidebar refreshes on next gallery visit
    }
  });
}
