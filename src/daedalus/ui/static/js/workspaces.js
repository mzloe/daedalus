/**
 * Benchmark & Scratch DDPM workspace shells, Worker Pool Modal, and Lightbox.
 */

import { escapeHtml, showToast, state } from "./state.js";

/* ============================================================================
 * LIGHTBOX MODAL
 * ========================================================================== */

export function openLightbox(items, startIndex = 0) {
  if (!items || !items.length) return;
  state.lightbox.items = items;
  state.lightbox.index = Math.max(0, Math.min(startIndex, items.length - 1));
  renderLightbox();
  const modal = document.getElementById("lightbox-modal");
  if (modal) modal.hidden = false;
}

export function closeLightbox() {
  const modal = document.getElementById("lightbox-modal");
  if (modal) modal.hidden = true;
}

export function stepLightbox(delta) {
  const count = state.lightbox.items.length;
  if (!count) return;
  state.lightbox.index = (state.lightbox.index + delta + count) % count;
  renderLightbox();
}

function renderLightbox() {
  const item = state.lightbox.items[state.lightbox.index];
  if (!item) return;
  const img = document.getElementById("lightbox-img");
  const caption = document.getElementById("lightbox-caption");
  const counter = document.getElementById("lightbox-counter");
  const prevBtn = document.getElementById("lightbox-prev");
  const nextBtn = document.getElementById("lightbox-next");

  if (img) {
    img.src = item.url;
    img.alt = item.caption || "Preview image";
  }
  if (caption) caption.textContent = item.caption || "";
  if (counter) counter.textContent = `${state.lightbox.index + 1} / ${state.lightbox.items.length}`;
  const multi = state.lightbox.items.length > 1;
  if (prevBtn) prevBtn.hidden = !multi;
  if (nextBtn) nextBtn.hidden = !multi;
}

export function bindLightboxEvents() {
  const modal = document.getElementById("lightbox-modal");
  const closeBtn = document.getElementById("lightbox-close");
  const prevBtn = document.getElementById("lightbox-prev");
  const nextBtn = document.getElementById("lightbox-next");

  closeBtn?.addEventListener("click", closeLightbox);
  prevBtn?.addEventListener("click", () => stepLightbox(-1));
  nextBtn?.addEventListener("click", () => stepLightbox(1));
  modal?.addEventListener("click", (evt) => {
    if (evt.target === modal) closeLightbox();
  });
}

/* ============================================================================
 * WORKER POOL MODAL
 * ========================================================================== */

export function renderWorkerStatusButton() {
  const labelEl = document.getElementById("worker-status-label");
  const dotEl = document.getElementById("worker-status-dot");
  const btnEl = document.getElementById("worker-status-btn");
  const ws = state.workerStatus;

  if (labelEl) labelEl.textContent = ws.label;
  if (dotEl) dotEl.className = `status-dot status-${ws.kind}`;
  if (btnEl) btnEl.title = ws.detail;
}

export function openWorkerModal() {
  const modal = document.getElementById("worker-modal");
  const body = document.getElementById("worker-modal-body");
  if (!modal || !body) return;

  const ws = state.workerStatus;
  body.innerHTML = `
    <div class="worker-summary-banner">
      <div>
        <div class="info-card-title">${escapeHtml(ws.label)} Mode</div>
        <div class="section-hint">${escapeHtml(ws.detail)}</div>
      </div>
      <span class="status-dot status-${escapeHtml(ws.kind)}"></span>
    </div>

    <div class="field-block">
      <span class="field-label">Configured Endpoints</span>
      <div id="worker-endpoints-list" class="worker-endpoint-list">
        <div class="worker-endpoint-row">
          <div>
            <div class="slot-output-label">Local Studio Process</div>
            <div class="slot-output-sub">mode=${escapeHtml(state.mode)} · Runs Gallery &amp; Scratch DDPM offline-ready</div>
          </div>
          <span class="badge badge-kind-ddpm">Active</span>
        </div>
      </div>
    </div>

    <div class="field-block">
      <span class="field-label">Attach Remote Colab GPU Worker (Ticket #7)</span>
      <div class="field-grid-2">
        <input id="worker-url-input" class="field-input mono" type="url" placeholder="https://xxxx.trycloudflare.com" />
        <input id="worker-token-input" class="field-input mono" type="password" placeholder="Per-session bearer token" />
      </div>
      <div class="popover-footer-actions" style="border-top:none;padding-top:4px;">
        <span class="section-hint">Per-Slot HTTP dispatch &amp; health polling mount at <code>/api/workers</code>.</span>
        <button id="worker-test-btn" class="ghost-btn-sm" type="button">Test Endpoint</button>
      </div>
    </div>
  `;

  body.querySelector("#worker-test-btn")?.addEventListener("click", () => {
    const urlVal = body.querySelector("#worker-url-input")?.value?.trim();
    if (!urlVal) {
      showToast("Enter a Colab Worker URL to test once Ticket #7 is enabled.");
      return;
    }
    showToast(`Worker endpoint registration (${urlVal}) activates in Ticket #7.`);
  });

  modal.hidden = false;
}

export function closeWorkerModal() {
  const modal = document.getElementById("worker-modal");
  if (modal) modal.hidden = true;
}

export function bindWorkerModalEvents() {
  document.getElementById("worker-status-btn")?.addEventListener("click", openWorkerModal);
  document.getElementById("worker-modal-close")?.addEventListener("click", closeWorkerModal);
  const modal = document.getElementById("worker-modal");
  modal?.addEventListener("click", (evt) => {
    if (evt.target === modal) closeWorkerModal();
  });
}

/* ============================================================================
 * BENCHMARK & SCRATCH DDPM WORKSPACE SHELLS
 * ========================================================================== */

export function renderBenchmarkWorkspace() {
  const root = document.getElementById("benchmark-workspace");
  if (!root) return;

  const benchRuns = state.allRuns.filter((r) => r.kind === "benchmark");
  const adapters = state.registry.style_adapters || [];

  root.innerHTML = `
    <div class="workspace-intro-card">
      <div>
        <h2 class="workspace-intro-title">Quantitative CLIP Benchmark Suite</h2>
        <p class="workspace-intro-desc">
          Measure prompt alignment (CLIP text-image cosine) against style similarity to precomputed
          dataset centroids across fixed prompt suites. Every completed Benchmark persists images,
          CSV/JSON score tables, and aggregate <code>mean ± std</code> statistics directly into Runs Gallery.
        </p>
      </div>
      <div class="chip-row">
        <span class="param-chip">Mode <strong>${escapeHtml(state.mode)}</strong></span>
        <span class="param-chip">Saved Benchmarks <strong>${benchRuns.length}</strong></span>
        <span class="param-chip">API Hook <strong>/api/benchmark</strong></span>
      </div>
    </div>

    <div class="card-grid-2">
      <div class="info-card">
        <div class="info-card-title">Registered Style Centroids</div>
        <p class="info-card-desc">Style Adapters configured with CLIP centroid targets in <code>configs/registry.yaml</code>.</p>
        <div class="worker-endpoint-list">
          ${
            adapters.length
              ? adapters
                  .map(
                    (a) => `
                  <div class="worker-endpoint-row">
                    <div>
                      <div class="slot-output-label">${escapeHtml(a.name)}</div>
                      <div class="slot-output-sub">${escapeHtml(a.centroid_path || "No centroid configured")}</div>
                    </div>
                    <span class="badge badge-subtle">w=${escapeHtml(a.default_strength)}</span>
                  </div>
                `
                  )
                  .join("")
              : `<div class="section-hint">No Style Adapters registered.</div>`
          }
        </div>
      </div>

      <div class="info-card">
        <div class="info-card-title">Live Suite Execution (Ticket #8)</div>
        <p class="info-card-desc">
          Select a declarative YAML prompt suite (e.g. <code>configs/benchmark_styles.yaml</code>),
          compare Base vs. LoRA strengths under a locked seed, and plot the style-vs-alignment Pareto frontier.
        </p>
        <div style="margin-top:auto;">
          <button id="benchmark-open-gallery-btn" class="ghost-btn" type="button">
            Inspect Saved Benchmarks in Gallery
          </button>
        </div>
      </div>
    </div>
  `;

  root.querySelector("#benchmark-open-gallery-btn")?.addEventListener("click", () => {
    window.dispatchEvent(
      new CustomEvent("daedalus:open-gallery-filter", { detail: { kind: "benchmark" } })
    );
  });
}

export function renderDdpmWorkspace() {
  const root = document.getElementById("ddpm-workspace");
  const headerPill = document.getElementById("header-ddpm-pill");
  if (!root) return;

  const checkpoints = state.registry.scratch_checkpoints || [];
  if (headerPill) {
    headerPill.textContent = `Local CPU · ${checkpoints.length} Scratch Checkpoint${checkpoints.length === 1 ? "" : "s"}`;
  }

  root.innerHTML = `
    <div class="workspace-intro-card">
      <div>
        <h2 class="workspace-intro-title">Stage 1 From-Scratch DDPM / DDIM Sampler</h2>
        <p class="workspace-intro-desc">
          Inspect and sample from from-scratch PyTorch diffusion checkpoints trained on Fashion-MNIST
          and Pixel Sprites. Runs completely offline on local CPU with fast DDIM sampling and denoising strips.
        </p>
      </div>
      <div class="chip-row">
        <span class="param-chip">Checkpoints <strong>${checkpoints.length}</strong></span>
        <span class="param-chip">API Hook <strong>/api/ddpm</strong></span>
      </div>
    </div>

    <div class="card-grid-2">
      ${
        checkpoints.length
          ? checkpoints
              .map(
                (ckpt) => `
              <div class="info-card">
                <div class="slot-output-title-row">
                  <div class="info-card-title">${escapeHtml(ckpt.name)}</div>
                  <span class="badge badge-kind-ddpm">Epoch ${escapeHtml(ckpt.epoch)}</span>
                </div>
                <p class="info-card-desc">${escapeHtml(ckpt.description || "From-scratch DDPM checkpoint.")}</p>
                <div class="chip-row">
                  <span class="param-chip">Dataset <strong>${escapeHtml(ckpt.dataset)}</strong></span>
                  <span class="param-chip">Schedule <strong>${escapeHtml(ckpt.noise_schedule)}</strong></span>
                  <span class="param-chip">Shape <strong>${escapeHtml(ckpt.in_channels)}×${escapeHtml(ckpt.image_size)}×${escapeHtml(ckpt.image_size)}</strong></span>
                  <span class="param-chip">T <strong>${escapeHtml(ckpt.timesteps)}</strong></span>
                </div>
                <div class="slot-output-sub">${escapeHtml(ckpt.source_kind)}: ${escapeHtml(ckpt.source_location)}</div>
              </div>
            `
              )
              .join("")
          : `<div class="empty-state-card"><div class="empty-state-title">No Scratch Checkpoints Registered</div></div>`
      }
    </div>

    <div class="info-card">
      <div class="slot-output-title-row">
        <div>
          <div class="info-card-title">Interactive DDIM Sampling Controls (Ticket #5)</div>
          <p class="info-card-desc">
            Epoch comparison, DDIM step count slider, and live CPU strip generation wire directly into this workspace in Ticket #5.
          </p>
        </div>
        <button id="ddpm-open-gallery-btn" class="ghost-btn" type="button">
          View Saved DDPM Runs
        </button>
      </div>
    </div>
  `;

  root.querySelector("#ddpm-open-gallery-btn")?.addEventListener("click", () => {
    window.dispatchEvent(
      new CustomEvent("daedalus:open-gallery-filter", { detail: { kind: "ddpm" } })
    );
  });
}
