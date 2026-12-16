import assert from "node:assert/strict";
import test from "node:test";

import {
  createLightboxRegistry,
  evaluateCompareGuard,
  evaluateDdpmGenerateGuard,
  evaluateDdpmRunState,
  evaluateSdxlGenerateGuard,
  filterSidebarRuns,
  formatAnonymousSlotLabel,
  formatCheckpointShortName,
  formatComposerParamsSummary,
  formatHeaderComputeLabel,
  formatSlotLabel,
  formatWorkerHealthSummary,
  getSlotTriggerWords,
  isCheckpointReadyForTarget,
  renderDenoisingStripsHtml,
  resolveBenchmarkNoticeState,
  resolveDdpmComputeTarget,
  resolveGenerateComputeTarget,
  resolveRemoteDotStatus,
  slotHasTriggerWords,
} from "../../src/daedalus/ui/static/js/ui-helpers.js";

const SAMPLE_REGISTRY = {
  base_models: [
    { id: "sdxl-base-1.0", name: "Stable Diffusion XL 1.0", architecture: "sdxl" },
    { id: "custom-base", name: "Custom Diffusion", architecture: "custom" },
  ],
  style_adapters: [
    {
      id: "pokemon-lora",
      name: "Pokemon Sprites Style Adapter",
      base_model_id: "sdxl-base-1.0",
      trigger_word: "pkmn_sprite",
    },
    {
      id: "lol-splash",
      name: "League of Legends Splash",
      base_model_id: "sdxl-base-1.0",
      trigger_word: "lol_splash_art",
    },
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
  assert.equal(
    formatComposerParamsSummary({
      resolution: 768,
      steps: 25,
      seed: 42,
      capture_strip: false,
      apply_trigger_words: false,
    }),
    "768px · 25 steps · Seed 42 · Triggers off"
  );
});

test("slotHasTriggerWords, getSlotTriggerWords, and formatSlotLabel handle trigger-word state", () => {
  assert.equal(
    slotHasTriggerWords([{ adapter_id: "lol-splash", strength: 0.8 }], SAMPLE_REGISTRY),
    true
  );
  assert.equal(
    slotHasTriggerWords([{ adapter_id: "lol-splash", strength: 0 }], SAMPLE_REGISTRY),
    false
  );
  assert.equal(
    slotHasTriggerWords([{ adapter_id: "anime-style", strength: 0.8 }], SAMPLE_REGISTRY),
    false
  );
  assert.deepEqual(
    getSlotTriggerWords(
      [
        { adapter_id: "pokemon-lora", strength: 0.5 },
        { adapter_id: "lol-splash", strength: 0.8 },
      ],
      SAMPLE_REGISTRY
    ),
    ["lol_splash_art", "pkmn_sprite"]
  );
  // Case-insensitive dedup mirrors backend apply_slot_trigger_words
  assert.deepEqual(
    getSlotTriggerWords(
      [
        { adapter_id: "a1", strength: 0.9 },
        { adapter_id: "a2", strength: 0.4 },
      ],
      {
        style_adapters: [
          { id: "a1", trigger_word: "Pokemon Style" },
          { id: "a2", trigger_word: "pokemon style" },
        ],
      }
    ),
    ["Pokemon Style"]
  );
  assert.equal(
    formatSlotLabel("sdxl-base-1.0", [{ adapter_id: "lol-splash", strength: 0.8 }], SAMPLE_REGISTRY, {
      applyTriggerWords: false,
    }),
    "LoL Splash · 0.8 (no trigger)"
  );
  // Adapter with no trigger word does not append (no trigger)
  assert.equal(
    formatSlotLabel(
      "sdxl-base-1.0",
      [{ adapter_id: "anime-style", strength: 0.8 }],
      SAMPLE_REGISTRY,
      { applyTriggerWords: false }
    ),
    "Anime · 0.8"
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

test("createLightboxRegistry registers items sequentially and supports URL deduplication", () => {
  const plain = createLightboxRegistry();
  assert.equal(plain.register("", "ignored"), -1);
  assert.equal(plain.register("/a.png", "First"), 0);
  assert.equal(plain.register("/a.png", "Duplicate allowed"), 1);
  assert.equal(plain.size, 2);
  assert.deepEqual(plain.items, [
    { url: "/a.png", caption: "First" },
    { url: "/a.png", caption: "Duplicate allowed" },
  ]);

  const dedup = createLightboxRegistry({ deduplicateByUrl: true });
  assert.equal(dedup.register("/a.png", "First"), 0);
  assert.equal(dedup.register("/b.png", "Second"), 1);
  assert.equal(dedup.register("/a.png", "Again"), 0);
  assert.equal(dedup.getIndex("/b.png"), 1);
  assert.equal(dedup.getIndex("/missing.png"), -1);
  assert.equal(dedup.size, 2);
});

test("renderDenoisingStripsHtml renders section, cards-only, and escaped markup cleanly", () => {
  assert.equal(renderDenoisingStripsHtml([]), "");
  assert.equal(renderDenoisingStripsHtml([{ url: "" }]), "");

  const fullHtml = renderDenoisingStripsHtml(
    [
      {
        url: "/strips/s0.png",
        caption: 'Model A <script>"x"</script>',
        dataIndex: 3,
      },
    ],
    {
      sectionId: "compare-strips-section",
      listId: "compare-strips-list",
      title: "Denoising Progression Strips",
      hint: "t=1000 → t=0",
      dataAttr: "data-arena-lb",
    }
  );
  assert.match(fullHtml, /id="compare-strips-section"/);
  assert.match(fullHtml, /id="compare-strips-list"/);
  assert.match(fullHtml, /data-arena-lb="3"/);
  assert.match(fullHtml, /&lt;script&gt;&quot;x&quot;&lt;\/script&gt;/);
  assert.doesNotMatch(fullHtml, /<script>/);

  const cardsOnly = renderDenoisingStripsHtml(
    [{ url: "/strips/g0.png", caption: "Strip 0", dataIndex: 5 }],
    { includeSection: false, dataAttr: "data-lb-index" }
  );
  assert.doesNotMatch(cardsOnly, /section-heading/);
  assert.match(cardsOnly, /data-lb-index="5"/);

  const singleWithId = renderDenoisingStripsHtml(
    [{ url: "/strips/one.png", caption: "Single", buttonId: "generate-strip-btn", dataIndex: 1 }],
    { sectionId: "generate-strips-section", wrapList: false, dataAttr: "data-gen-lb" }
  );
  assert.match(singleWithId, /id="generate-strips-section"/);
  assert.match(singleWithId, /id="generate-strip-btn"/);
  assert.doesNotMatch(singleWithId, /class="run-strips"/);
});

test("filterSidebarRuns matches title, prompt, kind, origin, and run_id case-insensitively", () => {
  const runs = [
    {
      run_id: "20261201_fox",
      title: "Flame Fox",
      prompt: "a flame-tailed fox at twilight",
      kind: "comparison",
      origin: "showcase",
    },
    {
      run_id: "20261202_clip",
      title: "Style Tradeoff",
      prompt: "Suite: style-tradeoff",
      kind: "benchmark",
      origin: "local",
    },
    {
      run_id: "20261203_ddpm",
      title: "Fashion-MNIST E15",
      prompt: "Unconditional DDIM",
      kind: "ddpm",
      origin: "local",
    },
  ];

  assert.equal(filterSidebarRuns(runs, "").length, 3);
  assert.equal(filterSidebarRuns(runs, "", { limit: 2 }).length, 2);
  assert.deepEqual(
    filterSidebarRuns(runs, "TWILIGHT").map((r) => r.run_id),
    ["20261201_fox"]
  );
  assert.deepEqual(
    filterSidebarRuns(runs, "benchmark").map((r) => r.run_id),
    ["20261202_clip"]
  );
  assert.deepEqual(
    filterSidebarRuns(runs, "showcase").map((r) => r.run_id),
    ["20261201_fox"]
  );
  assert.deepEqual(
    filterSidebarRuns(runs, "20261203_DDPM").map((r) => r.run_id),
    ["20261203_ddpm"]
  );
  assert.deepEqual(filterSidebarRuns(runs, "nonexistent-query"), []);
});
