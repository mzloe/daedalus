/**
 * Scratch DDPM Workspace (Stage 1):
 * - Slim top header checkpoint selector pills (2-4 selectable Scratch Checkpoints)
 * - Main visual canvas with checkpoint overview, live side-by-side DDIM output grids,
 *   and wide non-clipped denoising progression strips (clickable for Lightbox zoom)
 * - Bottom-docked Odysseus-style control bar (shared seed + dice, DDIM steps, grid size,
 *   denoising strip toggle, Sample Checkpoints CTA)
 */

import { fetchDdpmCheckpoints, runDdpmComparison } from "./api.js";
import { escapeHtml, showToast, state } from "./state.js";
import { openLightbox } from "./workspaces.js";

let onDdpmRunCreated = async () => {};
let onInspectRun = async () => {};
let onOpenWorkerModal = () => {};
let onWorkerPoolChanged = async () => {};
let onCheckpointsUpdated = () => {};

export function configureDdpmCallbacks({
  runCreated,
  inspectRun,
  openWorkerModal,
  workerPoolChanged,
  checkpointsUpdated,
}) {
  if (runCreated) onDdpmRunCreated = runCreated;
  if (inspectRun) onInspectRun = inspectRun;
  if (openWorkerModal) onOpenWorkerModal = openWorkerModal;
  if (workerPoolChanged) onWorkerPoolChanged = workerPoolChanged;
  if (checkpointsUpdated) onCheckpointsUpdated = checkpointsUpdated;
}

function isWorkerConnected() {
  return (
    (state.workerPool?.healthy_workers ?? 0) > 0 ||
    Boolean(state.ddpm.workerConnected)
  );
}

function isCheckpointReadyForTarget(ckpt, target = state.ddpm.computeTarget) {
  if (!ckpt) return false;
  if (target === "remote") {
    return Boolean(ckpt.remote_available) && isWorkerConnected();
  }
  return Boolean(ckpt.available);
}

function getAvailableCheckpoints(target = state.ddpm.computeTarget) {
  return (state.ddpm.checkpoints || []).filter((c) => isCheckpointReadyForTarget(c, target));
}

function getVisibleCheckpoints() {
  return (state.ddpm.checkpoints || []).filter(
    (c) => Boolean(c.available) || Boolean(c.remote_available)
  );
}

function getUnavailablePlaceholderCheckpoints() {
  return (state.ddpm.checkpoints || []).filter(
    (c) => !c.available && !c.remote_available
  );
}

function reconcileTargetAndSelection() {
  const localReady = getAvailableCheckpoints("cpu");
  const remoteReady = getAvailableCheckpoints("remote");

  // Auto-prefer Remote Worker when connected and fewer than 2 local .pt files exist
  if (!state.ddpm.userSelectedTarget) {
    if (remoteReady.length >= 2 && localReady.length < 2) {
      state.ddpm.computeTarget = "remote";
    } else if (state.ddpm.computeTarget === "remote" && !isWorkerConnected() && localReady.length > 0) {
      state.ddpm.computeTarget = "cpu";
    }
  } else if (state.ddpm.computeTarget === "remote" && !isWorkerConnected() && localReady.length >= 2) {
    state.ddpm.computeTarget = "cpu";
    state.ddpm.userSelectedTarget = false;
  }

  const available = getAvailableCheckpoints();
  const availableIds = new Set(available.map((c) => c.id));
  state.ddpm.selectedIds = state.ddpm.selectedIds.filter((id) => availableIds.has(id));

  // Auto-select first 1-2 ready checkpoints when user hasn't picked any yet
  if (state.ddpm.selectedIds.length === 0 && available.length >= 1) {
    state.ddpm.selectedIds = available
      .slice(0, Math.min(2, available.length))
      .map((c) => c.id);
  }
}

export function handleDdpmWorkerPoolUpdated() {
  state.ddpm.workerConnected = (state.workerPool?.healthy_workers ?? 0) > 0;
  reconcileTargetAndSelection();
  if (state.ddpm.loaded && !state.ddpm.running) {
    loadDdpmCheckpoints();
  } else {
    renderDdpmWorkspace();
  }
}

export async function loadDdpmCheckpoints({ showNotice = false } = {}) {
  try {
    const payload = await fetchDdpmCheckpoints();
    state.ddpm.checkpoints = payload.checkpoints || [];
    state.ddpm.workerConnected = Boolean(payload.worker_connected);
    state.ddpm.loaded = true;
    state.ddpm.error = null;
    reconcileTargetAndSelection();
    renderDdpmWorkspace();
    onCheckpointsUpdated();
    if (showNotice) {
      const readyCount = getAvailableCheckpoints().length;
      const targetLabel = state.ddpm.computeTarget === "remote" ? "Remote Worker" : "Local CPU";
      showToast(
        `Found ${readyCount} Scratch Checkpoint${readyCount === 1 ? "" : "s"} ready for ${targetLabel}.`
      );
    }
  } catch (err) {
    // Fall back gracefully to bootstrap registry entries if endpoint unavailable
    if (!state.ddpm.checkpoints.length && state.registry.scratch_checkpoints?.length) {
      state.ddpm.checkpoints = state.registry.scratch_checkpoints.map((sc) => ({
        ...sc,
        base_channels: 64,
        available: false,
        remote_available: sc.source_kind === "huggingface" || sc.source_kind === "gdrive",
        loss: null,
      }));
    }
    state.ddpm.error = err.message;
    renderDdpmWorkspace();
    onCheckpointsUpdated();
  }
}

function toggleCheckpointSelection(ckptId) {
  const ckpt = state.ddpm.checkpoints.find((c) => c.id === ckptId);
  if (!ckpt) return;
  const ready = isCheckpointReadyForTarget(ckpt);
  if (!ready) {
    if (state.ddpm.computeTarget === "remote") {
      if (!isWorkerConnected()) {
        showToast("Connect a remote GPU Worker in Worker Pool first, or switch Compute to Local CPU.");
        onOpenWorkerModal();
      } else {
        showToast(
          `"${ckpt.name}" is local-only and not registered in configs/registry.yaml. Switch Compute to Local CPU to sample it.`
        );
      }
      return;
    }
    if (ckpt.remote_available && isWorkerConnected()) {
      // Smoothly switch to Remote Worker and select this HF checkpoint instead of blocking
      state.ddpm.computeTarget = "remote";
      state.ddpm.userSelectedTarget = true;
      reconcileTargetAndSelection();
      if (!state.ddpm.selectedIds.includes(ckptId) && state.ddpm.selectedIds.length < 4) {
        state.ddpm.selectedIds = [...state.ddpm.selectedIds, ckptId];
      }
      renderDdpmWorkspace();
      showToast(`Switched Compute to Remote Worker for "${ckpt.name}".`);
      return;
    }
    if (ckpt.remote_available) {
      showToast(
        `"${ckpt.name}" is hosted on Hugging Face. Attach a Remote GPU Worker in Worker Pool to sample it.`
      );
      onOpenWorkerModal();
      return;
    }
    showToast(
      `"${ckpt.name}" is not on local disk yet. Train it locally with 'daedalus ddpm train' first.`
    );
    return;
  }

  const idx = state.ddpm.selectedIds.indexOf(ckptId);
  if (idx >= 0) {
    state.ddpm.selectedIds = state.ddpm.selectedIds.filter((id) => id !== ckptId);
  } else {
    if (state.ddpm.selectedIds.length >= 4) {
      showToast("Select at most 4 Scratch Checkpoints for a side-by-side comparison.");
      return;
    }
    state.ddpm.selectedIds = [...state.ddpm.selectedIds, ckptId];
  }
  renderDdpmHeader();
  renderDdpmControls();
  renderDdpmCanvas();
}

function renderDdpmHeader() {
  const bar = document.getElementById("ddpm-checkpoint-bar");
  const pill = document.getElementById("header-ddpm-pill");
  const visibleCheckpoints = getVisibleCheckpoints();
  const available = getAvailableCheckpoints();

  if (pill) {
    const isRemote = state.ddpm.computeTarget === "remote";
    const modeLabel = isRemote ? "Remote Worker" : "Local CPU";
    const dot = pill.querySelector(".status-dot");
    const lbl = pill.querySelector(".header-compute-label");
    if (dot) {
      dot.className = `status-dot ${isRemote && isWorkerConnected() ? "status-connected" : "status-local_cpu"}`;
    }
    const text = `${modeLabel} · ${available.length} ready`;
    if (lbl) lbl.textContent = text;
    else pill.textContent = text;
  }
  if (!bar) return;

  if (!visibleCheckpoints.length) {
    bar.innerHTML = `<span class="header-subtle-pill">No ready or hosted Scratch Checkpoints</span>`;
    return;
  }

  bar.innerHTML = visibleCheckpoints
    .map((ckpt) => {
      const selectedIdx = state.ddpm.selectedIds.indexOf(ckpt.id);
      const isSelected = selectedIdx >= 0;
      const isReady = isCheckpointReadyForTarget(ckpt);
      const availClass = isReady ? "is-available" : "is-unavailable";
      const selClass = isSelected ? "is-selected" : "";
      const badgeText = isSelected ? `#${selectedIdx + 1}` : `E${ckpt.epoch}`;
      const titleText = isReady
        ? `${ckpt.name} · ${ckpt.in_channels}x${ckpt.image_size}x${ckpt.image_size} · ${ckpt.noise_schedule} (click to ${isSelected ? "deselect" : "select"})`
        : `${ckpt.name} · Not ready for ${state.ddpm.computeTarget === "remote" ? "Remote Worker" : "Local CPU"} (${ckpt.source_kind}: ${ckpt.source_location})`;

      const shortName = ckpt.name
        .replace(" Cosine ", " · ")
        .replace(" Linear ", " · ")
        .replace("(Epoch ", "E")
        .replace(")", "");
      return `
        <button
          class="slot-pill ddpm-ckpt-pill ${availClass} ${selClass}"
          type="button"
          role="listitem"
          data-ddpm-ckpt-id="${escapeHtml(ckpt.id)}"
          aria-pressed="${isSelected ? "true" : "false"}"
          title="${escapeHtml(titleText)}"
        >
          <span class="ddpm-pill-dot" aria-hidden="true"></span>
          <span class="slot-pill-index">${escapeHtml(badgeText)}</span>
          <span class="ddpm-pill-name">${escapeHtml(shortName)}</span>
        </button>
      `;
    })
    .join("");

  bar.querySelectorAll(".ddpm-ckpt-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      toggleCheckpointSelection(btn.dataset.ddpmCkptId);
    });
  });
}

function renderDdpmControls() {
  const seedInput = document.getElementById("ddpm-seed");
  const stepsInput = document.getElementById("ddpm-steps");
  const stepsVal = document.getElementById("ddpm-steps-value");
  const stripToggle = document.getElementById("ddpm-capture-strip");
  const countEl = document.getElementById("ddpm-selected-count");
  const statusEl = document.getElementById("ddpm-run-status");
  const runBtn = document.getElementById("ddpm-run-btn");
  const runBtnLabel = document.getElementById("ddpm-run-btn-label");
  const resetBtn = document.getElementById("ddpm-reset-btn");

  if (seedInput && document.activeElement !== seedInput) {
    seedInput.value = String(state.ddpm.seed);
  }
  if (stepsInput) stepsInput.value = String(state.ddpm.ddimSteps);
  if (stepsVal) stepsVal.textContent = String(state.ddpm.ddimSteps);
  if (stripToggle) stripToggle.checked = Boolean(state.ddpm.captureStrip);

  document.querySelectorAll("#ddpm-grid-size .seg-btn").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.grid === state.ddpm.gridSize);
  });

  document.querySelectorAll("#ddpm-compute-target .seg-btn").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.target === state.ddpm.computeTarget);
  });

  const isRemote = state.ddpm.computeTarget === "remote";
  const targetLabel = isRemote ? "Remote Worker" : "Local CPU";
  const selCount = state.ddpm.selectedIds.length;
  const availCount = getAvailableCheckpoints().length;
  if (countEl) {
    countEl.textContent = `${selCount} / 4 selected`;
  }

  const canRun = !state.ddpm.running && selCount >= 1 && selCount <= 4;
  if (runBtn) {
    runBtn.disabled = !canRun;
    runBtn.classList.toggle("is-loading", state.ddpm.running);
    runBtn.title = canRun
      ? `Run deterministic ${targetLabel} DDIM (${state.ddpm.ddimSteps} steps) across ${selCount} Scratch Checkpoint${selCount === 1 ? "" : "s"}`
      : isRemote && !isWorkerConnected()
        ? "Connect a remote GPU Worker in Worker Pool first, or switch Compute to Local CPU"
        : availCount < 1
          ? "Need at least 1 ready Scratch Checkpoint for this compute target"
          : "Select 1 to 4 ready Scratch Checkpoints";
  }
  if (runBtnLabel) {
    runBtnLabel.textContent = state.ddpm.running
      ? isRemote
        ? "Sampling on Worker…"
        : "Sampling on CPU…"
      : selCount === 1
        ? "Sample Checkpoint"
        : "Compare Checkpoints";
  }
  if (statusEl) {
    if (state.ddpm.running) {
      statusEl.textContent = `Running ${state.ddpm.ddimSteps}-step DDIM on ${targetLabel} across ${selCount} checkpoint${selCount === 1 ? "" : "s"} (seed ${state.ddpm.seed})…`;
    } else if (isRemote && !isWorkerConnected()) {
      statusEl.textContent =
        "No Remote Worker connected — open Worker Pool to attach a Colab GPU Worker, or switch to Local CPU";
    } else if (availCount < 1) {
      statusEl.textContent = isRemote
        ? "No remotely hosted Scratch Checkpoints available for Worker sampling"
        : "No local .pt files on disk — switch Compute to Remote Worker or run `daedalus ddpm train`";
    } else if (selCount < 1) {
      statusEl.textContent = `Select 1–4 ready Scratch Checkpoints above (${targetLabel})`;
    } else {
      statusEl.textContent = `Ready (${targetLabel}) · Shared seed ${state.ddpm.seed} · ${state.ddpm.gridSize} grid · saves Run automatically`;
    }
  }
  if (resetBtn) {
    resetBtn.hidden = !state.ddpm.lastRun;
  }
}

function buildLightboxItemsFromRun(run) {
  const items = [];
  (run.slots || []).forEach((s) => {
    if (s.image_url) {
      items.push({ url: s.image_url, caption: s.caption || s.label });
    }
  });
  (run.strips || []).forEach((st) => {
    if (st.strip_url) {
      items.push({ url: st.strip_url, caption: st.caption || st.label });
    }
  });
  return items;
}

function renderRunResultsHtml(run) {
  const slots = run.slots || [];
  const strips = run.strips || [];
  const p = run.parameters || {};
  const extra = p.extra || {};
  const totalElapsed = slots.reduce((acc, s) => acc + (Number(s.elapsed_seconds) || 0), 0);

  const isRemoteRun = p.execution_mode === "remote" || extra.compute_target === "remote";
  const timeChipLabel = isRemoteRun ? "Worker Time" : "CPU Time";

  return `
    <div id="ddpm-run-header" class="ddpm-run-header" data-ddpm-run-id="${escapeHtml(run.run_id)}">
      <div class="ddpm-run-header-left">
        <div class="ddpm-run-title-row">
          <span class="badge badge-kind-ddpm">SAVED RUN</span>
          <h2 class="ddpm-run-title">${escapeHtml(run.title)}</h2>
        </div>
        <div class="chip-row">
          <span class="param-chip">Seed <strong>${escapeHtml(p.seed)}</strong></span>
          <span class="param-chip">DDIM <strong>${escapeHtml(p.steps)} steps</strong></span>
          <span class="param-chip">Grid <strong>${escapeHtml(extra.grid_size || "2x2")}</strong></span>
          <span class="param-chip">Schedule <strong>${escapeHtml(extra.noise_schedule || "cosine")}</strong></span>
          <span class="param-chip">${timeChipLabel} <strong>${totalElapsed.toFixed(2)}s</strong></span>
        </div>
      </div>
      <div class="ddpm-run-header-actions">
        <span class="mono ddpm-run-id-tag">${escapeHtml(run.run_id)}</span>
        <button id="ddpm-inspect-run-btn" class="ghost-btn-sm" type="button">
          Inspect in Gallery
        </button>
      </div>
    </div>

    <div class="inspector-section">
      <div class="section-heading">
        <h2>Scratch Checkpoint Outputs</h2>
        <span class="section-hint">Shared initial noise (Seed ${escapeHtml(p.seed)}) · Click any grid to zoom</span>
      </div>
      <div id="ddpm-results-grid" class="ddpm-results-grid" style="--ddpm-cols: ${Math.min(slots.length, 4)};">
        ${slots
          .map(
            (slot, idx) => `
          <article class="slot-output-card ddpm-slot-card" data-slot-index="${slot.slot_index}">
            <button
              class="slot-image-trigger ddpm-grid-trigger"
              type="button"
              data-ddpm-lb-index="${idx}"
              title="Open ${escapeHtml(slot.label)} in Lightbox"
            >
              <img
                class="pixel-crisp"
                src="${escapeHtml(slot.image_url || "")}"
                alt="${escapeHtml(slot.label)} DDIM output grid"
              />
              <span class="slot-zoom-hint">Zoom</span>
            </button>
            <div class="slot-output-meta">
              <div class="slot-output-title-row">
                <span class="slot-output-label">${escapeHtml(slot.label)}</span>
                <span class="slot-output-timing">${
                  slot.elapsed_seconds != null
                    ? `${Number(slot.elapsed_seconds).toFixed(2)}s · ${escapeHtml(slot.worker_label || (isRemoteRun ? "Worker" : "CPU"))}`
                    : ""
                }</span>
              </div>
              <div class="slot-output-sub">${escapeHtml(slot.scratch_checkpoint_id || "Scratch Checkpoint")}</div>
            </div>
          </article>
        `
          )
          .join("")}
      </div>
    </div>

    ${
      strips.length
        ? `
      <div id="ddpm-strips-section" class="inspector-section">
        <div class="section-heading">
          <h2>Denoising Progression Strips</h2>
          <span class="section-hint">Noise (t=999) → final image (t=0) across evenly spaced DDIM steps · Click to zoom</span>
        </div>
        <div id="ddpm-strips" class="run-strips">
          ${strips
            .map(
              (strip, sIdx) => `
            <div class="strip-card ddpm-strip-card">
              <div class="strip-caption">${escapeHtml(strip.caption || strip.label)}</div>
              <button
                class="strip-image-btn ddpm-strip-trigger"
                type="button"
                data-ddpm-lb-index="${slots.length + sIdx}"
                title="Open denoising strip in Lightbox"
              >
                <img
                  src="${escapeHtml(strip.strip_url)}"
                  alt="${escapeHtml(strip.caption || strip.label)}"
                />
              </button>
            </div>
          `
            )
            .join("")}
        </div>
      </div>
    `
        : ""
    }
  `;
}

function renderCheckpointOverviewHtml() {
  const visibleCheckpoints = getVisibleCheckpoints();
  const unavailableCheckpoints = getUnavailablePlaceholderCheckpoints();
  const available = getAvailableCheckpoints();

  const isRemote = state.ddpm.computeTarget === "remote";
  const workerReady = isWorkerConnected();
  const missingHintHtml =
    available.length < 1
      ? `
      <div id="ddpm-empty-hint" class="ddpm-hint-banner">
        <div>
          <div class="info-card-title">${
            isRemote && !workerReady
              ? "Connect a Remote GPU Worker for instant Scratch DDPM sampling"
              : "Sample Hugging Face checkpoints on Remote GPU or train locally on CPU"
          }</div>
          <p class="info-card-desc">
            ${
              isRemote && !workerReady
                ? "Hosted Hugging Face Scratch Checkpoints can be sampled directly on a Colab GPU Worker without downloading `.pt` files locally."
                : "No local <code>.pt</code> files were found on disk yet. Attach a Remote GPU Worker to sample the hosted Pixel Sprites checkpoints below, or run a fast local CPU smoke train:"
            }
          </p>
          <pre class="ddpm-cli-hint mono">daedalus ddpm train --config configs/ddpm_fashion_mnist.yaml --synthetic --epochs 2 --base-channels 16 --max-batches 2</pre>
        </div>
      </div>
    `
      : "";

  const errorBannerHtml = state.ddpm.error
    ? `<div class="ddpm-error-banner">${escapeHtml(state.ddpm.error)}</div>`
    : "";

  const unavailableHtml = unavailableCheckpoints.length
    ? `
      <details id="ddpm-unavailable-details" class="manifest-details ddpm-unavailable-details">
        <summary class="manifest-summary">
          <span>${unavailableCheckpoints.length} local-only checkpoint${unavailableCheckpoints.length === 1 ? "" : "s"} not yet trained on this machine</span>
          <span class="mono manifest-id-tag">Optional</span>
        </summary>
        <div class="ddpm-unavailable-list">
          ${unavailableCheckpoints
            .map(
              (ckpt) => `
            <div class="ddpm-unavailable-row">
              <div>
                <div class="ddpm-unavailable-name">${escapeHtml(ckpt.name)}</div>
                <div class="slot-output-sub mono">${escapeHtml(ckpt.source_location)} · ${escapeHtml(ckpt.in_channels)}×${escapeHtml(ckpt.image_size)}×${escapeHtml(ckpt.image_size)} ${escapeHtml(ckpt.noise_schedule)}</div>
              </div>
              <span class="badge badge-subtle">Train locally to enable</span>
            </div>
          `
            )
            .join("")}
        </div>
      </details>
    `
    : "";

  return `
    <div class="ddpm-overview-header">
      <div>
        <h2 class="ddpm-overview-title">Stage 1 From-Scratch DDPM / DDIM Lab</h2>
        <p class="ddpm-overview-desc">
          Select 1 to 4 <strong>Scratch Checkpoints</strong> to sample side-by-side on <strong>${isRemote ? "Remote GPU Worker" : "Local CPU"}</strong> from a shared Gaussian seed and inspect how pure noise denoises into images.
        </p>
      </div>
      <div class="chip-row">
        <span class="param-chip">Compute <strong>${isRemote ? "Remote Worker" : "Local CPU"}</strong></span>
        <span class="param-chip">Ready <strong>${available.length}</strong></span>
        <span class="param-chip">Hosted / Local <strong>${visibleCheckpoints.length}</strong></span>
        <span class="param-chip">Sampler <strong>DDIM (η=0)</strong></span>
      </div>
    </div>

    ${errorBannerHtml}
    ${missingHintHtml}

    <div id="ddpm-checkpoint-cards" class="ddpm-checkpoint-cards">
      ${
        visibleCheckpoints.length
          ? visibleCheckpoints
              .map((ckpt) => {
                const selectedIdx = state.ddpm.selectedIds.indexOf(ckpt.id);
                const isSelected = selectedIdx >= 0;
                const isReady = isCheckpointReadyForTarget(ckpt);
                let statusBadge;
                if (isReady) {
                  if (isSelected) {
                    statusBadge = `<span class="badge badge-kind-ddpm">Selected #${selectedIdx + 1}</span>`;
                  } else if (ckpt.available && ckpt.remote_available && workerReady) {
                    statusBadge = `<span class="badge badge-local">Disk + Worker</span>`;
                  } else if (isRemote) {
                    statusBadge = `<span class="badge badge-local">Ready on Worker</span>`;
                  } else {
                    statusBadge = `<span class="badge badge-local">Ready on Disk</span>`;
                  }
                } else if (ckpt.remote_available) {
                  statusBadge = `<span class="badge badge-subtle">${workerReady ? "Use Remote Worker" : "HF · Connect Worker"}</span>`;
                } else {
                  statusBadge = `<span class="badge badge-subtle">Local CPU Only</span>`;
                }
                return `
                  <button
                    class="info-card ddpm-ckpt-card ${isReady ? "is-available" : "is-unavailable"} ${isSelected ? "is-selected" : ""}"
                    type="button"
                    data-ddpm-card-id="${escapeHtml(ckpt.id)}"
                    aria-pressed="${isSelected ? "true" : "false"}"
                  >
                    <div class="slot-output-title-row">
                      <div class="info-card-title">${escapeHtml(ckpt.name)}</div>
                      ${statusBadge}
                    </div>
                    <p class="info-card-desc">${escapeHtml(ckpt.description || "From-scratch DDPM Scratch Checkpoint.")}</p>
                    <div class="chip-row">
                      <span class="param-chip">Epoch <strong>${escapeHtml(ckpt.epoch)}</strong></span>
                      <span class="param-chip">Dataset <strong>${escapeHtml(ckpt.dataset)}</strong></span>
                      <span class="param-chip">Schedule <strong>${escapeHtml(ckpt.noise_schedule)}</strong></span>
                      <span class="param-chip">Shape <strong>${escapeHtml(ckpt.in_channels)}×${escapeHtml(ckpt.image_size)}×${escapeHtml(ckpt.image_size)}</strong></span>
                      ${
                        ckpt.loss != null
                          ? `<span class="param-chip">Loss <strong>${Number(ckpt.loss).toFixed(4)}</strong></span>`
                          : ""
                      }
                    </div>
                    <div class="slot-output-sub ddpm-ckpt-path">${escapeHtml(ckpt.source_location)}</div>
                  </button>
                `;
              })
              .join("")
          : `
            <div class="empty-state-card" style="grid-column: 1 / -1;">
              <div class="empty-state-title">No Ready Scratch Checkpoints Yet</div>
              <div class="empty-state-body">Train a model with <code>daedalus ddpm train</code> or attach a Remote GPU Worker for Hugging Face checkpoints.</div>
            </div>
          `
      }
    </div>
    ${unavailableHtml}
  `;
}

function renderDdpmCanvas() {
  const body = document.getElementById("ddpm-canvas-body");
  if (!body) return;

  if (state.ddpm.lastRun) {
    body.innerHTML = renderRunResultsHtml(state.ddpm.lastRun);
    const lbItems = buildLightboxItemsFromRun(state.ddpm.lastRun);
    body.querySelectorAll("[data-ddpm-lb-index]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number.parseInt(btn.dataset.ddpmLbIndex || "0", 10);
        openLightbox(lbItems, idx);
      });
    });
    body.querySelector("#ddpm-inspect-run-btn")?.addEventListener("click", () => {
      if (state.ddpm.lastRun) {
        onInspectRun(state.ddpm.lastRun.run_id, state.ddpm.lastRun.origin || "local");
      }
    });
    return;
  }

  body.innerHTML = renderCheckpointOverviewHtml();
  body.querySelectorAll(".ddpm-ckpt-card").forEach((card) => {
    card.addEventListener("click", () => {
      toggleCheckpointSelection(card.dataset.ddpmCardId);
    });
  });
}

export function renderDdpmWorkspace() {
  renderDdpmHeader();
  renderDdpmControls();
  renderDdpmCanvas();
}

async function handleRunSampling() {
  if (state.ddpm.running) return;
  if (state.ddpm.selectedIds.length < 1) {
    showToast("Select 1 to 4 ready Scratch Checkpoints before sampling.");
    return;
  }

  state.ddpm.running = true;
  state.ddpm.error = null;
  renderDdpmControls();

  try {
    const runDetail = await runDdpmComparison({
      checkpointIds: state.ddpm.selectedIds,
      seed: state.ddpm.seed,
      ddimSteps: state.ddpm.ddimSteps,
      gridSize: state.ddpm.gridSize,
      captureStrip: state.ddpm.captureStrip,
      executionTarget: state.ddpm.computeTarget,
    });
    state.ddpm.lastRun = runDetail;
    state.ddpm.running = false;
    renderDdpmWorkspace();
    showToast(`Saved DDPM Run '${runDetail.title}' (${runDetail.slots?.length || 0} checkpoints).`);
    await onDdpmRunCreated(runDetail);
    if (state.ddpm.computeTarget === "remote") {
      await onWorkerPoolChanged();
    }
  } catch (err) {
    state.ddpm.running = false;
    state.ddpm.error = err.message;
    renderDdpmWorkspace();
    showToast(`DDPM sampling failed: ${err.message}`);
  }
}

export function bindDdpmEvents() {
  const seedInput = document.getElementById("ddpm-seed");
  seedInput?.addEventListener("input", () => {
    const parsed = Number.parseInt(seedInput.value, 10);
    if (!Number.isNaN(parsed) && parsed >= 0) {
      state.ddpm.seed = Math.min(parsed, 2147483647);
      renderDdpmControls();
    }
  });

  document.getElementById("ddpm-seed-random")?.addEventListener("click", () => {
    state.ddpm.seed = Math.floor(Math.random() * 999999) + 1;
    renderDdpmControls();
  });

  const stepsInput = document.getElementById("ddpm-steps");
  stepsInput?.addEventListener("input", () => {
    const parsed = Number.parseInt(stepsInput.value, 10);
    if (!Number.isNaN(parsed)) {
      state.ddpm.ddimSteps = parsed;
      renderDdpmControls();
    }
  });

  document.querySelectorAll("#ddpm-grid-size .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.ddpm.gridSize = btn.dataset.grid || "2x2";
      renderDdpmControls();
    });
  });

  document.querySelectorAll("#ddpm-compute-target .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.target === "remote" ? "remote" : "cpu";
      if (target === "remote" && !isWorkerConnected()) {
        showToast("Connect a Remote GPU Worker in Worker Pool to sample DDPM on GPU.");
        onOpenWorkerModal();
        return;
      }
      state.ddpm.computeTarget = target;
      state.ddpm.userSelectedTarget = true;
      reconcileTargetAndSelection();
      renderDdpmWorkspace();
    });
  });

  const stripToggle = document.getElementById("ddpm-capture-strip");
  stripToggle?.addEventListener("change", () => {
    state.ddpm.captureStrip = Boolean(stripToggle.checked);
    renderDdpmControls();
  });

  document.getElementById("ddpm-run-btn")?.addEventListener("click", () => {
    handleRunSampling();
  });

  document.getElementById("ddpm-reset-btn")?.addEventListener("click", () => {
    state.ddpm.lastRun = null;
    renderDdpmWorkspace();
  });

  document.getElementById("ddpm-refresh-ckpts-btn")?.addEventListener("click", () => {
    loadDdpmCheckpoints({ showNotice: true });
  });

  document.getElementById("ddpm-open-gallery-btn")?.addEventListener("click", () => {
    window.dispatchEvent(
      new CustomEvent("daedalus:open-gallery-filter", { detail: { kind: "ddpm" } })
    );
  });
}
