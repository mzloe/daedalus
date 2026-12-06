import assert from "node:assert/strict";
import test from "node:test";

import {
  evaluateCompareGuard,
  evaluateDdpmGenerateGuard,
  evaluateDdpmRunState,
  evaluateSdxlGenerateGuard,
  formatAnonymousSlotLabel,
  formatCheckpointShortName,
  formatComposerParamsSummary,
  formatHeaderComputeLabel,
  formatSlotLabel,
  formatWorkerHealthSummary,
  isCheckpointReadyForTarget,
  resolveBenchmarkNoticeState,
  resolveDdpmComputeTarget,
  resolveGenerateComputeTarget,
  resolveRemoteDotStatus,
} from "../../src/daedalus/ui/static/js/ui-helpers.js";

const SAMPLE_REGISTRY = {
  base_models: [
    { id: "sdxl-base-1.0", name: "Stable Diffusion XL 1.0", architecture: "sdxl" },
    { id: "custom-base", name: "Custom Diffusion", architecture: "custom" },
  ],
  style_adapters: [
    { id: "pokemon-lora", name: "Pokemon Sprites Style Adapter", base_model_id: "sdxl-base-1.0" },
    { id: "lol-splash", name: "League of Legends Splash", base_model_id: "sdxl-base-1.0" },
    { id: "anime-style", name: "Anime Cel Shading", base_model_id: "sdxl-base-1.0" },
  ],
};

test("formatCheckpointShortName compacts schedule and epoch cleanly", () => {
  assert.equal(
    formatCheckpointShortName("Pixel Sprites Cosine (Epoch 100)"),
    "Pixel Sprites · E100"
  );
  assert.equal(
    formatCheckpointShortName("Fashion MNIST Linear (Epoch 20)"),
    "Fashion MNIST · E20"
  );
  assert.equal(formatCheckpointShortName("", "Scratch DDPM"), "Scratch DDPM");
});

test("formatSlotLabel handles bare base models, single adapters, and 2-adapter blends", () => {
  assert.equal(formatSlotLabel("sdxl-base-1.0", [], SAMPLE_REGISTRY), "SDXL Base");
  assert.equal(
    formatSlotLabel("sdxl-base-1.0", [], SAMPLE_REGISTRY, { sdxlBaseLabel: "SDXL 1.0 Base" }),
    "SDXL 1.0 Base"
  );
  assert.equal(formatSlotLabel("custom-base", [], SAMPLE_REGISTRY), "Custom Diffusion");
  assert.equal(
    formatSlotLabel("missing-base", [], SAMPLE_REGISTRY, { missingBaseLabel: "SDXL Base" }),
    "SDXL Base"
  );
  assert.equal(
    formatSlotLabel("sdxl-base-1.0", [{ adapter_id: "pokemon-lora", strength: 0.8 }], SAMPLE_REGISTRY),
    "Pokemon · 0.8"
  );
  assert.equal(
    formatSlotLabel(
      "sdxl-base-1.0",
      [
        { adapter_id: "lol-splash", strength: 0.65 },
        { adapter_id: "anime-style", strength: 0.5 },
      ],
      SAMPLE_REGISTRY
    ),
    "LoL Splash · 0.65 + Anime · 0.5"
  );
});

test("formatAnonymousSlotLabel maps indices to Model A..Z and numeric fallback", () => {
  assert.equal(formatAnonymousSlotLabel(0), "Model A");
  assert.equal(formatAnonymousSlotLabel(1), "Model B");
  assert.equal(formatAnonymousSlotLabel(25), "Model Z");
  assert.equal(formatAnonymousSlotLabel(26), "Model 27");
});

test("formatComposerParamsSummary formats resolution, steps, seed, and optional strip", () => {
  assert.equal(
    formatComposerParamsSummary({ resolution: 768, steps: 25, seed: 42, capture_strip: false }),
    "768px · 25 steps · Seed 42"
  );
  assert.equal(
    formatComposerParamsSummary({ resolution: 1024, steps: 30, seed: 7, capture_strip: true }),
    "1024px · 30 steps · Seed 7 · Strip"
  );
});

test("formatHeaderComputeLabel and resolveRemoteDotStatus cover all worker states", () => {
  assert.equal(
    formatHeaderComputeLabel({ kind: "connected", active_workers: 2 }),
    "Remote Worker (2)"
  );
  assert.equal(formatHeaderComputeLabel({ kind: "mock" }), "Mock Mode");
  assert.equal(formatHeaderComputeLabel({ kind: "degraded" }), "Workers Offline");
  assert.equal(formatHeaderComputeLabel({ kind: "local_gpu" }), "Local GPU");
  assert.equal(formatHeaderComputeLabel({ kind: "local_cpu" }), "Local CPU · Connect Worker");

  assert.equal(
    resolveRemoteDotStatus({ hasHealthyWorkers: true, hasConfiguredWorkers: true }),
    "status-connected"
  );
  assert.equal(
    resolveRemoteDotStatus({ hasHealthyWorkers: false, hasConfiguredWorkers: true }),
    "status-degraded"
  );
  assert.equal(
    resolveRemoteDotStatus({ hasHealthyWorkers: false, hasConfiguredWorkers: false }),
    "status-idle"
  );
});

test("formatWorkerHealthSummary formats unprobed, healthy, and unhealthy workers", () => {
  assert.deepEqual(formatWorkerHealthSummary({}), {
    healthy: false,
    text: "Not probed yet",
    modeTag: null,
  });
  assert.deepEqual(
    formatWorkerHealthSummary({
      health: { healthy: true, mode: "gpu", loaded_base_model: "sdxl-base-1.0", latency_ms: 42.6 },
    }),
    {
      healthy: true,
      text: "GPU · sdxl-base-1.0 · 43ms",
      modeTag: "gpu",
    }
  );
  assert.deepEqual(
    formatWorkerHealthSummary({
      health: { healthy: false, mode: "gpu", error: "Connection refused" },
    }),
    {
      healthy: false,
      text: "Connection refused",
      modeTag: "gpu",
    }
  );
});

test("resolveGenerateComputeTarget follows automatic and user-selected compute rules", () => {
  // Auto-prefers remote when healthy worker exists
  assert.deepEqual(
    resolveGenerateComputeTarget({
      currentTarget: "cpu",
      userSelectedTarget: false,
      modelKind: "sdxl",
      hasHealthyWorkers: true,
      hasConfiguredWorkers: true,
    }),
    { computeTarget: "remote", userSelectedTarget: false }
  );

  // Auto-selects remote for remote-only DDPM checkpoint even before worker connects
  assert.deepEqual(
    resolveGenerateComputeTarget({
      currentTarget: "cpu",
      userSelectedTarget: false,
      modelKind: "ddpm",
      selectedCheckpoint: { available: false, remote_available: true },
      hasHealthyWorkers: false,
      hasConfiguredWorkers: false,
    }),
    { computeTarget: "remote", userSelectedTarget: false }
  );

  // Keeps explicit user CPU override even when healthy worker exists
  assert.deepEqual(
    resolveGenerateComputeTarget({
      currentTarget: "cpu",
      userSelectedTarget: true,
      modelKind: "ddpm",
      hasHealthyWorkers: true,
      hasConfiguredWorkers: true,
    }),
    { computeTarget: "cpu", userSelectedTarget: true }
  );

  // Reverts explicit remote selection to cpu when all workers are removed
  assert.deepEqual(
    resolveGenerateComputeTarget({
      currentTarget: "remote",
      userSelectedTarget: true,
      modelKind: "sdxl",
      hasHealthyWorkers: false,
      hasConfiguredWorkers: false,
    }),
    { computeTarget: "cpu", userSelectedTarget: false }
  );
});

test("resolveDdpmComputeTarget prefers remote when >=2 remote and <2 local checkpoints ready", () => {
  const remoteOnly = [
    { id: "hf-1", available: false, remote_available: true },
    { id: "hf-2", available: false, remote_available: true },
  ];
  assert.equal(isCheckpointReadyForTarget(remoteOnly[0], "remote", true), true);
  assert.equal(isCheckpointReadyForTarget(remoteOnly[0], "remote", false), false);
  assert.equal(isCheckpointReadyForTarget(remoteOnly[0], "cpu", true), false);

  assert.deepEqual(
    resolveDdpmComputeTarget({
      currentTarget: "cpu",
      userSelectedTarget: false,
      checkpoints: remoteOnly,
      hasHealthyWorkers: true,
    }),
    { computeTarget: "remote", userSelectedTarget: false }
  );

  // Falls back to CPU when worker drops and >=2 local checkpoints exist
  const localAndRemote = [
    { id: "loc-1", available: true, remote_available: true },
    { id: "loc-2", available: true, remote_available: true },
  ];
  assert.deepEqual(
    resolveDdpmComputeTarget({
      currentTarget: "remote",
      userSelectedTarget: true,
      checkpoints: localAndRemote,
      hasHealthyWorkers: false,
    }),
    { computeTarget: "cpu", userSelectedTarget: false }
  );
});

test("evaluateSdxlGenerateGuard guards CPU and missing-worker states cleanly", () => {
  assert.equal(
    evaluateSdxlGenerateGuard({ mode: "mock", computeTarget: "cpu", hasConfiguredWorkers: false }),
    null
  );
  assert.equal(
    evaluateSdxlGenerateGuard({
      mode: "local",
      computeTarget: "remote",
      hasConfiguredWorkers: true,
    }),
    null
  );

  const cpuWithWorker = evaluateSdxlGenerateGuard({
    mode: "local",
    computeTarget: "cpu",
    hasConfiguredWorkers: true,
  });
  assert.equal(cpuWithWorker.kind, "warning");
  assert.equal(cpuWithWorker.showSwitchToRemote, true);
  assert.equal(cpuWithWorker.showWorkerAction, false);
  assert.equal(cpuWithWorker.isUnavailableNotice, true);

  const remoteWithoutWorker = evaluateSdxlGenerateGuard({
    mode: "local",
    computeTarget: "remote",
    hasConfiguredWorkers: false,
  });
  assert.equal(remoteWithoutWorker.kind, "warning");
  assert.equal(remoteWithoutWorker.showWorkerAction, true);
});

test("evaluateDdpmGenerateGuard validates checkpoint availability against compute target", () => {
  const hfOnly = { name: "Pixel Sprites E100", available: false, remote_available: true };
  const localOnly = { name: "Local Smoke E2", available: true, remote_available: false };

  // Remote selected without healthy worker
  const noWorker = evaluateDdpmGenerateGuard({
    checkpoint: hfOnly,
    computeTarget: "remote",
    hasHealthyWorkers: false,
  });
  assert.equal(noWorker.showWorkerAction, true);

  // CPU selected for HF-only checkpoint while worker IS healthy -> offers switch to remote
  const switchRemote = evaluateDdpmGenerateGuard({
    checkpoint: hfOnly,
    computeTarget: "cpu",
    hasHealthyWorkers: true,
  });
  assert.equal(switchRemote.showSwitchToRemote, true);
  assert.equal(switchRemote.showWorkerAction, false);

  // Remote selected for local-only checkpoint
  const localOnlyNotice = evaluateDdpmGenerateGuard({
    checkpoint: localOnly,
    computeTarget: "remote",
    hasHealthyWorkers: true,
  });
  assert.match(localOnlyNotice.title, /local-only/);

  // Valid combinations return null
  assert.equal(
    evaluateDdpmGenerateGuard({
      checkpoint: hfOnly,
      computeTarget: "remote",
      hasHealthyWorkers: true,
    }),
    null
  );
  assert.equal(
    evaluateDdpmGenerateGuard({
      checkpoint: localOnly,
      computeTarget: "cpu",
      hasHealthyWorkers: false,
    }),
    null
  );
});

test("evaluateCompareGuard enforces 2-slot minimum and remote/mock availability", () => {
  const tooFew = evaluateCompareGuard({ mode: "mock", slotCount: 1, hasConfiguredWorkers: false });
  assert.equal(tooFew.kind, "error");
  assert.match(tooFew.title, /At least 2 Slots/);

  const offline = evaluateCompareGuard({
    mode: "local",
    slotCount: 2,
    hasConfiguredWorkers: false,
  });
  assert.equal(offline.kind, "warning");
  assert.equal(offline.showWorkerAction, true);
  assert.equal(offline.isUnavailableNotice, true);

  assert.equal(
    evaluateCompareGuard({ mode: "mock", slotCount: 2, hasConfiguredWorkers: false }),
    null
  );
  assert.equal(
    evaluateCompareGuard({ mode: "local", slotCount: 3, hasConfiguredWorkers: true }),
    null
  );
});

test("evaluateDdpmRunState computes button enabled state, labels, and disabled reasons", () => {
  const singleReady = evaluateDdpmRunState({
    running: false,
    selectedCount: 1,
    availableCount: 2,
    computeTarget: "cpu",
    hasHealthyWorkers: false,
    ddimSteps: 50,
    seed: 42,
    gridSize: "2x2",
  });
  assert.equal(singleReady.canRun, true);
  assert.equal(singleReady.runLabel, "Sample Checkpoint");
  assert.match(singleReady.statusText, /Ready \(Local CPU\)/);

  const multiRunning = evaluateDdpmRunState({
    running: true,
    selectedCount: 2,
    availableCount: 2,
    computeTarget: "remote",
    hasHealthyWorkers: true,
    ddimSteps: 25,
    seed: 7,
    gridSize: "4x4",
  });
  assert.equal(multiRunning.canRun, false);
  assert.equal(multiRunning.runLabel, "Sampling on Worker…");
  assert.match(multiRunning.statusText, /25-step DDIM on Remote Worker/);

  const remoteOffline = evaluateDdpmRunState({
    running: false,
    selectedCount: 0,
    availableCount: 0,
    computeTarget: "remote",
    hasHealthyWorkers: false,
  });
  assert.equal(remoteOffline.canRun, false);
  assert.equal(remoteOffline.runLabel, "Compare Checkpoints");
  assert.match(remoteOffline.runTitle, /Connect a remote GPU Worker/);
  assert.match(remoteOffline.statusText, /No Remote Worker connected/);
});

test("resolveBenchmarkNoticeState prioritizes errors over unavailable notice", () => {
  assert.deepEqual(
    resolveBenchmarkNoticeState({
      error: "Suite failed",
      loaded: true,
      executionAvailable: false,
      unavailableReason: "Offline",
    }),
    { kind: "error", text: "Suite failed", workerActionLabel: "Worker Pool" }
  );

  assert.deepEqual(
    resolveBenchmarkNoticeState({
      error: null,
      loaded: true,
      executionAvailable: false,
      unavailableReason: "Attach a Worker",
    }),
    { kind: null, text: "Attach a Worker", workerActionLabel: "Open Worker Pool" }
  );

  assert.equal(
    resolveBenchmarkNoticeState({
      error: null,
      loaded: true,
      executionAvailable: true,
      unavailableReason: null,
    }),
    null
  );
});
