/**
 * Benchmark & Scratch DDPM workspace shells, Worker Pool Modal, and Lightbox.
 */

import {
  activateWorker,
  addWorker,
  fetchWorkers,
  removeWorker,
  testWorker,
} from "./api.js";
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
 * WORKER POOL MODAL (Live /api/workers CRUD + Health Probing + Failover State)
 * ========================================================================== */

let workerModalFeedback = null; // { kind: "error" | "success" | "info", text: string }
let workerFormDraft = { label: "", url: "", token: "" };
let workerActionBusy = false;
let onWorkerPoolUpdated = () => {};

export function configureWorkerPoolCallbacks({ poolUpdated } = {}) {
  if (poolUpdated) onWorkerPoolUpdated = poolUpdated;
}

export function applyWorkerPoolPayload(payload, { preserveDraft = true, notify = true } = {}) {
  if (!payload) return;
  if (payload.worker_status) {
    state.workerStatus = payload.worker_status;
  }
  state.workerPool = {
    active_worker_id: payload.active_worker_id ?? null,
    total_workers: payload.total_workers ?? (payload.workers ? payload.workers.length : 0),
    healthy_workers: payload.healthy_workers ?? 0,
    workers: Array.isArray(payload.workers) ? payload.workers : [],
  };
  renderWorkerStatusButton();

  const modal = document.getElementById("worker-modal");
  if (modal && !modal.hidden) {
    renderWorkerModalBody({ preserveDraft });
  }
  if (notify) {
    onWorkerPoolUpdated();
  }
}

export async function refreshWorkerPool() {
  try {
    const payload = await fetchWorkers();
    applyWorkerPoolPayload(payload);
    return payload;
  } catch {
    return null;
  }
}

export function renderWorkerStatusButton() {
  const labelEl = document.getElementById("worker-status-label");
  const dotEl = document.getElementById("worker-status-dot");
  const btnEl = document.getElementById("worker-status-btn");
  const ws = state.workerStatus;

  if (labelEl) labelEl.textContent = ws.label;
  if (dotEl) dotEl.className = `status-dot status-${ws.kind}`;
  if (btnEl) btnEl.title = ws.detail;

  // Keep workspace header compute indicator buttons synchronized across Compare & Benchmark
  ["compare-compute-btn", "benchmark-compute-btn"].forEach((id) => {
    const el = document.getElementById(id);
    if (!el) return;
    const dot = el.querySelector(".status-dot");
    const lbl = el.querySelector(".header-compute-label");
    if (dot) dot.className = `status-dot status-${ws.kind}`;
    if (lbl) {
      if (ws.kind === "connected") {
        lbl.textContent = `Remote Worker (${ws.active_workers || 1})`;
      } else if (ws.kind === "mock") {
        lbl.textContent = "Mock Mode";
      } else if (ws.kind === "degraded") {
        lbl.textContent = "Workers Offline";
      } else if (ws.kind === "local_gpu") {
        lbl.textContent = "Local GPU";
      } else {
        lbl.textContent = "Local CPU · Connect Worker";
      }
    }
    el.title = ws.detail;
  });
}

function _formatWorkerHealthSummary(worker) {
  const health = worker.health;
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

function renderWorkerModalBody({ preserveDraft = true } = {}) {
  const body = document.getElementById("worker-modal-body");
  if (!body) return;

  // Preserve in-progress form values across background refreshes unless explicitly cleared
  if (preserveDraft) {
    const existingUrl = body.querySelector("#worker-url-input");
    const existingToken = body.querySelector("#worker-token-input");
    const existingLabel = body.querySelector("#worker-label-input");
    if (existingUrl) workerFormDraft.url = existingUrl.value;
    if (existingToken) workerFormDraft.token = existingToken.value;
    if (existingLabel) workerFormDraft.label = existingLabel.value;
  }

  const ws = state.workerStatus;
  const workers = state.workerPool?.workers || [];
  const totalWorkers = workers.length;
  const healthyWorkers = state.workerPool?.healthy_workers ?? 0;

  let endpointsHtml = "";
  if (totalWorkers === 0) {
    endpointsHtml = `
      <div class="worker-endpoint-row">
        <div class="worker-row-main">
          <div class="worker-row-title-line">
            <span class="status-dot status-${escapeHtml(ws.kind)}" aria-hidden="true"></span>
            <span class="slot-output-label">Local Studio Process</span>
            <span class="badge badge-kind-ddpm">${escapeHtml(state.mode.toUpperCase())}</span>
          </div>
          <div class="slot-output-sub">
            Runs Gallery &amp; Scratch DDPM offline-ready · Attach 1+ remote Workers below for SDXL
          </div>
        </div>
      </div>
    `;
  } else {
    endpointsHtml = workers
      .map((worker) => {
        const info = _formatWorkerHealthSummary(worker);
        const dotClass = info.healthy ? "status-connected" : "status-degraded";
        const rowClass = [
          "worker-endpoint-row",
          worker.is_active ? "is-active" : "",
          !info.healthy ? "is-unhealthy" : "",
        ]
          .filter(Boolean)
          .join(" ");

        return `
          <div
            class="${rowClass}"
            data-worker-id="${escapeHtml(worker.worker_id)}"
            data-worker-healthy="${String(info.healthy)}"
            data-worker-active="${String(Boolean(worker.is_active))}"
          >
            <div class="worker-row-main">
              <div class="worker-row-title-line">
                <span class="status-dot ${dotClass}" aria-hidden="true"></span>
                <span class="slot-output-label">${escapeHtml(worker.label)}</span>
                ${
                  worker.is_active
                    ? `<span class="badge badge-worker-primary">Primary</span>`
                    : `<span class="badge badge-subtle">Standby</span>`
                }
                ${
                  info.healthy
                    ? `<span class="badge badge-kind-ddpm">Healthy</span>`
                    : `<span class="badge badge-worker-unhealthy">Offline</span>`
                }
              </div>
              <div class="slot-output-sub worker-row-url" title="${escapeHtml(worker.url)}">
                ${escapeHtml(worker.url)} · Token ${escapeHtml(worker.token_preview || "••••")}
              </div>
              <div class="worker-row-health ${info.healthy ? "is-ok" : "is-err"}">
                ${escapeHtml(info.text)}
              </div>
            </div>
            <div class="worker-row-actions">
              ${
                worker.is_active
                  ? ""
                  : `<button
                      id="worker-activate-${escapeHtml(worker.worker_id)}"
                      class="ghost-btn-sm"
                      type="button"
                      data-worker-activate="${escapeHtml(worker.worker_id)}"
                      ${workerActionBusy ? "disabled" : ""}
                    >Use</button>`
              }
              <button
                id="worker-test-${escapeHtml(worker.worker_id)}"
                class="ghost-btn-sm"
                type="button"
                data-worker-test="${escapeHtml(worker.worker_id)}"
                ${workerActionBusy ? "disabled" : ""}
              >Test</button>
              <button
                id="worker-remove-${escapeHtml(worker.worker_id)}"
                class="danger-btn-sm"
                type="button"
                data-worker-remove="${escapeHtml(worker.worker_id)}"
                ${workerActionBusy ? "disabled" : ""}
              >Remove</button>
            </div>
          </div>
        `;
      })
      .join("");
  }

  const feedbackHtml = workerModalFeedback
    ? `<div id="worker-form-feedback" class="worker-form-feedback is-${escapeHtml(workerModalFeedback.kind)}" role="status">${escapeHtml(workerModalFeedback.text)}</div>`
    : `<div id="worker-form-feedback" class="worker-form-feedback" hidden role="status"></div>`;

  body.innerHTML = `
    <div id="worker-summary-banner" class="worker-summary-banner">
      <div class="worker-summary-text">
        <div class="info-card-title">${escapeHtml(ws.label)}</div>
        <div class="section-hint">${escapeHtml(ws.detail)}</div>
      </div>
      <div class="worker-summary-right">
        ${
          totalWorkers > 0
            ? `<span class="mono value-pill">${healthyWorkers}/${totalWorkers} online</span>`
            : ""
        }
        <span class="status-dot status-${escapeHtml(ws.kind)}"></span>
      </div>
    </div>

    <div class="field-block">
      <div class="field-label-row">
        <span>Configured Workers</span>
        <span class="section-hint">${totalWorkers > 1 ? "Automatic failover enabled" : "Add a 2nd Worker for automatic failover"}</span>
      </div>
      <div id="worker-endpoints-list" class="worker-endpoint-list">
        ${endpointsHtml}
      </div>
    </div>

    <form id="worker-add-form" class="field-block worker-add-form" novalidate>
      <div class="field-label-row">
        <span>Attach Remote GPU Worker</span>
        <span class="section-hint mono">Per-Slot HTTP · No SSE</span>
      </div>
      <div class="worker-form-grid">
        <input
          id="worker-url-input"
          class="field-input mono"
          type="url"
          placeholder="https://xxxx.trycloudflare.com"
          value="${escapeHtml(workerFormDraft.url)}"
          autocomplete="off"
          required
        />
        <input
          id="worker-token-input"
          class="field-input mono"
          type="password"
          placeholder="Per-session bearer token"
          value="${escapeHtml(workerFormDraft.token)}"
          autocomplete="off"
          required
        />
        <input
          id="worker-label-input"
          class="field-input"
          type="text"
          placeholder="Optional label (e.g. Remote GPU Worker #1)"
          value="${escapeHtml(workerFormDraft.label)}"
          autocomplete="off"
        />
      </div>
      ${feedbackHtml}
      <div class="popover-footer-actions" style="border-top:none;padding-top:2px;">
        <span class="section-hint">Run <code>notebooks/colab_worker_tunnel.ipynb</code> or <code>daedalus worker</code>.</span>
        <button id="worker-add-btn" class="primary-btn worker-add-btn" type="submit" ${workerActionBusy ? "disabled" : ""}>
          ${workerActionBusy ? "Checking…" : "Add & Test Worker"}
        </button>
      </div>
    </form>
  `;

  // Bind add form submission
  body.querySelector("#worker-add-form")?.addEventListener("submit", async (evt) => {
    evt.preventDefault();
    if (workerActionBusy) return;
    const urlVal = body.querySelector("#worker-url-input")?.value?.trim() || "";
    const tokenVal = body.querySelector("#worker-token-input")?.value?.trim() || "";
    const labelVal = body.querySelector("#worker-label-input")?.value?.trim() || "";
    workerFormDraft = { label: labelVal, url: urlVal, token: tokenVal };

    if (!urlVal || !tokenVal) {
      workerModalFeedback = {
        kind: "error",
        text: "Both Worker URL and bearer token are required.",
      };
      renderWorkerModalBody();
      return;
    }

    // Validate http:// or https:// URL client-side to avoid noisy HTTP 400 console errors
    let parsedUrl = null;
    if (/^https?:\/\//i.test(urlVal) && !/\s/.test(urlVal)) {
      try {
        parsedUrl = new URL(urlVal);
      } catch {
        parsedUrl = null;
      }
    }
    if (!parsedUrl || !parsedUrl.hostname || parsedUrl.search || parsedUrl.hash) {
      workerModalFeedback = {
        kind: "error",
        text: "Worker URL must be a valid http:// or https:// base URL (e.g. https://xxxx.trycloudflare.com).",
      };
      renderWorkerModalBody();
      return;
    }

    workerActionBusy = true;
    workerModalFeedback = null;
    renderWorkerModalBody();
    try {
      const resp = await addWorker({ url: urlVal, token: tokenVal, label: labelVal });
      workerFormDraft = { label: "", url: "", token: "" };
      const added = resp.worker;
      if (added?.health?.healthy) {
        workerModalFeedback = {
          kind: "success",
          text: `Connected to ${added.label} (${Math.round(added.health.latency_ms ?? 0)}ms).`,
        };
        showToast(`Added healthy Worker: ${added.label}`);
      } else {
        workerModalFeedback = {
          kind: "error",
          text: `Added ${added?.label || urlVal}, but health check failed: ${added?.health?.error || "unreachable"}`,
        };
        showToast(`Worker added (currently offline): ${added?.label || urlVal}`);
      }
      workerActionBusy = false;
      applyWorkerPoolPayload(resp, { preserveDraft: false });
    } catch (err) {
      workerActionBusy = false;
      workerModalFeedback = {
        kind: "error",
        text: err.detail || err.message || "Could not add Worker.",
      };
      renderWorkerModalBody();
    }
  });

  // Bind per-Worker Test buttons
  body.querySelectorAll("[data-worker-test]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (workerActionBusy) return;
      const workerId = btn.dataset.workerTest;
      if (!workerId) return;
      workerActionBusy = true;
      renderWorkerModalBody();
      try {
        const resp = await testWorker(workerId);
        const w = resp.worker;
        workerModalFeedback = w?.health?.healthy
          ? {
              kind: "success",
              text: `${w.label} healthy (${Math.round(w.health.latency_ms ?? 0)}ms).`,
            }
          : {
              kind: "error",
              text: `${w?.label || workerId} unhealthy: ${w?.health?.error || "unreachable"}`,
            };
        workerActionBusy = false;
        applyWorkerPoolPayload(resp);
      } catch (err) {
        workerActionBusy = false;
        workerModalFeedback = { kind: "error", text: err.detail || err.message };
        renderWorkerModalBody();
      }
    });
  });

  // Bind per-Worker Activate ("Use") buttons
  body.querySelectorAll("[data-worker-activate]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (workerActionBusy) return;
      const workerId = btn.dataset.workerActivate;
      if (!workerId) return;
      workerActionBusy = true;
      renderWorkerModalBody();
      try {
        const resp = await activateWorker(workerId);
        const w = resp.worker;
        workerModalFeedback = {
          kind: "success",
          text: `Switched primary Worker to ${w?.label || workerId}.`,
        };
        showToast(`Primary Worker: ${w?.label || workerId}`);
        workerActionBusy = false;
        applyWorkerPoolPayload(resp);
      } catch (err) {
        workerActionBusy = false;
        workerModalFeedback = { kind: "error", text: err.detail || err.message };
        renderWorkerModalBody();
      }
    });
  });

  // Bind per-Worker Remove buttons
  body.querySelectorAll("[data-worker-remove]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (workerActionBusy) return;
      const workerId = btn.dataset.workerRemove;
      if (!workerId) return;
      workerActionBusy = true;
      renderWorkerModalBody();
      try {
        const resp = await removeWorker(workerId);
        workerModalFeedback = {
          kind: "info",
          text:
            resp.total_workers === 0
              ? "Worker removed — reverted to local Studio mode."
              : "Worker removed from pool.",
        };
        showToast("Removed Worker from pool.");
        workerActionBusy = false;
        applyWorkerPoolPayload(resp);
      } catch (err) {
        workerActionBusy = false;
        workerModalFeedback = { kind: "error", text: err.detail || err.message };
        renderWorkerModalBody();
      }
    });
  });
}

export function openWorkerModal() {
  const modal = document.getElementById("worker-modal");
  if (!modal) return;
  workerModalFeedback = null;
  workerFormDraft = { label: "", url: "", token: "" };
  modal.hidden = false;
  renderWorkerModalBody({ preserveDraft: false });
  refreshWorkerPool();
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
