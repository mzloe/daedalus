import assert from "node:assert/strict";
import test from "node:test";

import {
  addSlot,
  applyBlindReveal,
  applyBlindTie,
  applyBlindVote,
  buildComparisonRequestPayload,
  buildReloadedCompareState,
  getVisibleSlotPresentation,
  MAX_COMPARISON_SLOTS,
  recomputeSlotLabels,
  reconcileBlindStateFromServer,
  reduceCompareStreamEvent,
  removeSlot,
  resolveSlotEffectiveTriggerWords,
  setSlotTriggerWords,
  shuffleSlots,
  updateSlot,
} from "../../src/daedalus/ui/static/js/compare-model.js";

const REGISTRY = {
  base_models: [
    { id: "sdxl-base-1.0", name: "Stable Diffusion XL 1.0", architecture: "sdxl" },
    { id: "alt-base", name: "Alt Base", architecture: "custom" },
  ],
  style_adapters: [
    {
      id: "lol-splash",
      name: "League of Legends Splash",
      base_model_id: "sdxl-base-1.0",
      default_strength: 0.8,
      trigger_word: "lol_splash_art",
    },
    {
      id: "pokemon-lora",
      name: "Pokemon Sprites Style Adapter",
      base_model_id: "sdxl-base-1.0",
      default_strength: 0.85,
      trigger_word: "pkmn_sprite",
    },
    {
      id: "anime-style",
      name: "Anime Cel Shading",
      base_model_id: "sdxl-base-1.0",
      default_strength: 0.75,
      trigger_word: null,
    },
  ],
};

function makeInitialSlots() {
  return [
    {
      slot_index: 0,
      base_model_id: "sdxl-base-1.0",
      adapters: [],
      apply_trigger_words: null,
      label: "SDXL Base",
    },
    {
      slot_index: 1,
      base_model_id: "sdxl-base-1.0",
      adapters: [{ adapter_id: "lol-splash", strength: 0.8 }],
      apply_trigger_words: null,
      label: "LoL Splash · 0.8",
    },
  ];
}

test("slot mutations: addSlot, removeSlot, updateSlot, and shuffleSlots maintain invariants", () => {
  const initial = makeInitialSlots();

  // addSlot picks next unused compatible adapter
  const added1 = addSlot(initial, REGISTRY);
  assert.equal(added1.ok, true);
  assert.equal(added1.slots.length, 3);
  assert.equal(added1.addedSlot.slot_index, 2);
  assert.equal(added1.addedSlot.adapters[0].adapter_id, "pokemon-lora");
  assert.equal(added1.addedSlot.apply_trigger_words, null);

  // addSlot enforces MAX_COMPARISON_SLOTS
  let cur = added1.slots;
  while (cur.length < MAX_COMPARISON_SLOTS) {
    const res = addSlot(cur, REGISTRY);
    assert.equal(res.ok, true);
    cur = res.slots;
  }
  const overMax = addSlot(cur, REGISTRY);
  assert.equal(overMax.ok, false);
  assert.match(overMax.reason, /Maximum 6 Slots/);

  // removeSlot enforces 2-slot minimum and adjusts editingSlotIndex
  const blockedRemove = removeSlot(initial, 0, { editingSlotIndex: 1 });
  assert.equal(blockedRemove.ok, false);

  const removedEarlier = removeSlot(added1.slots, 0, { editingSlotIndex: 2 });
  assert.equal(removedEarlier.ok, true);
  assert.equal(removedEarlier.slots.length, 2);
  assert.equal(removedEarlier.editingSlotIndex, 1);
  assert.deepEqual(
    removedEarlier.slots.map((s) => s.slot_index),
    [0, 1]
  );

  const removedEditing = removeSlot(added1.slots, 1, { editingSlotIndex: 1 });
  assert.equal(removedEditing.ok, true);
  assert.equal(removedEditing.editingSlotIndex, null);

  // updateSlot filters invalid/duplicate adapters and clamps strength
  const updated = updateSlot(
    initial,
    0,
    {
      base_model_id: "sdxl-base-1.0",
      adapters: [
        { adapter_id: "lol-splash", strength: 1.5 },
        { adapter_id: "lol-splash", strength: 0.4 },
        { adapter_id: "unknown-adapter", strength: 0.5 },
        { adapter_id: "pokemon-lora", strength: -0.2 },
      ],
    },
    REGISTRY
  );
  assert.deepEqual(updated[0].adapters, [
    { adapter_id: "lol-splash", strength: 1 },
    { adapter_id: "pokemon-lora", strength: 0 },
  ]);
  assert.equal(updated[0].label, "LoL Splash · 1 + Pokemon · 0");

  // shuffleSlots reorders deterministically and re-indexes
  const shuffled = shuffleSlots(added1.slots, () => 0);
  assert.deepEqual(
    shuffled.map((s) => s.slot_index),
    [0, 1, 2]
  );
  assert.equal(shuffled[2].label, "SDXL Base");
});

test("per-Slot trigger-word overrides support side-by-side triggers ON vs OFF on same seed", () => {
  const twoLolSlots = [
    {
      slot_index: 0,
      base_model_id: "sdxl-base-1.0",
      adapters: [{ adapter_id: "lol-splash", strength: 0.8 }],
      apply_trigger_words: null,
      label: "LoL Splash · 0.8",
    },
    {
      slot_index: 1,
      base_model_id: "sdxl-base-1.0",
      adapters: [{ adapter_id: "lol-splash", strength: 0.8 }],
      apply_trigger_words: null,
      label: "LoL Splash · 0.8",
    },
  ];

  // Override Slot 1 to triggers OFF while Run-wide is ON
  const overridden = setSlotTriggerWords(twoLolSlots, 1, false, REGISTRY, {
    defaultApplyTriggerWords: true,
  });
  assert.equal(overridden[0].apply_trigger_words, null);
  assert.equal(overridden[1].apply_trigger_words, false);
  assert.equal(resolveSlotEffectiveTriggerWords(overridden[0], true), true);
  assert.equal(resolveSlotEffectiveTriggerWords(overridden[1], true), false);
  assert.equal(overridden[0].label, "LoL Splash · 0.8");
  assert.equal(overridden[1].label, "LoL Splash · 0.8 (no trigger)");

  // Request payload carries both Run-wide and per-Slot trigger settings
  const payload = buildComparisonRequestPayload(
    {
      prompt: "  crystal dragon  ",
      negative_prompt: "blurry",
      seed: 42,
      steps: 25,
      guidance_scale: 7.5,
      resolution: 768,
      capture_strip: false,
      apply_trigger_words: true,
      blind_mode: true,
    },
    overridden
  );
  assert.equal(payload.prompt, "crystal dragon");
  assert.equal(payload.apply_trigger_words, true);
  assert.equal(payload.slots[0].apply_trigger_words, null);
  assert.equal(payload.slots[1].apply_trigger_words, false);

  // Flipping Run-wide to OFF updates inheriting Slot 0 while keeping explicit override on Slot 1
  const slot1On = setSlotTriggerWords(twoLolSlots, 1, true, REGISTRY, {
    defaultApplyTriggerWords: false,
  });
  const recomputed = recomputeSlotLabels(slot1On, REGISTRY, false);
  assert.equal(recomputed[0].label, "LoL Splash · 0.8 (no trigger)");
  assert.equal(recomputed[1].label, "LoL Splash · 0.8");
});

test("buildReloadedCompareState pads 1-Slot Partial Runs to 2 Slots and restores trigger overrides + Blind Mode", () => {
  const partialRunDetail = {
    run_id: "2026-04-01_partial",
    title: "Partial Run",
    origin: "local",
    created_at: "2026-04-01T00:00:00Z",
    reloaded_params: {
      prompt: "storm mage",
      negative_prompt: "blurry",
      seed: 123,
      steps: 80, // clamped to 50
      guidance_scale: 20, // clamped to 15
      resolution: 1024,
      capture_strip: true,
      apply_trigger_words: true,
      slots: [
        {
          slot_index: 0,
          label: "LoL Splash · 0.8 (no trigger)",
          base_model_id: "sdxl-base-1.0",
          adapters: [{ adapter_id: "lol-splash", strength: 0.8 }],
          apply_trigger_words: false,
        },
      ],
    },
    slots: [
      {
        slot_index: 0,
        label: "LoL Splash · 0.8 (no trigger)",
        image_url: "/api/runs/2026-04-01_partial/assets/slot_0.png",
        base_model_id: "sdxl-base-1.0",
        adapters: [{ adapter_id: "lol-splash", strength: 0.8 }],
        apply_trigger_words: false,
      },
    ],
    blind_state: {
      enabled: true,
      display_order: [0],
      anonymous_labels: ["Model A"],
      revealed: false,
      winner_slot_index: null,
      winner_anonymous_label: null,
      tie: false,
    },
  };

  const reloaded = buildReloadedCompareState(partialRunDetail, REGISTRY);
  assert.equal(reloaded.params.steps, 50);
  assert.equal(reloaded.params.guidance_scale, 15);
  assert.equal(reloaded.params.resolution, 1024);
  assert.equal(reloaded.params.apply_trigger_words, true);
  assert.equal(reloaded.params.blind_mode, true);

  // Padded from 1 Slot to 2 Slots with next unused adapter
  assert.equal(reloaded.slots.length, 2);
  assert.equal(reloaded.slots[0].apply_trigger_words, false);
  assert.equal(reloaded.slots[1].adapters[0].adapter_id, "pokemon-lora");
  assert.equal(reloaded.slots[1].apply_trigger_words, null);

  assert.equal(reloaded.activeComparison.blindEnabled, true);
  assert.equal(reloaded.activeComparison.revealed, false);
  assert.equal(reloaded.activeComparison.slots[0].apply_trigger_words, false);
});

test("reduceCompareStreamEvent handles all 6 NDJSON events without mutating input or leaking Blind identities", () => {
  const planEvent = {
    event: "plan",
    plan: {
      title: "Dragon Arena",
      prompt: "dragon knight",
      seed: 42,
      steps: 25,
      guidance_scale: 7.5,
      resolution: 768,
      capture_strip: true,
      apply_trigger_words: true,
      mode: "remote",
      slots: [
        {
          slot_index: 0,
          label: "LoL Splash · 0.8",
          base_model_id: "sdxl-base-1.0",
          adapters: [{ adapter_id: "lol-splash", strength: 0.8 }],
          apply_trigger_words: true,
        },
        {
          slot_index: 1,
          label: "LoL Splash · 0.8 (no trigger)",
          base_model_id: "sdxl-base-1.0",
          adapters: [{ adapter_id: "lol-splash", strength: 0.8 }],
          apply_trigger_words: false,
        },
        {
          slot_index: 2,
          label: "SDXL Base",
          base_model_id: "sdxl-base-1.0",
          adapters: [],
          apply_trigger_words: true,
        },
      ],
      blind_state: {
        enabled: true,
        display_order: [1, 2, 0],
        anonymous_labels: ["Model A", "Model B", "Model C"],
        revealed: false,
      },
    },
  };

  // 1. plan
  const step1 = reduceCompareStreamEvent(null, planEvent, {
    mode: "local",
    nowIso: () => "2026-04-01T12:00:00.000Z",
  });
  assert.equal(step1.render, true);
  assert.equal(step1.comparison.status, "running");
  assert.equal(step1.comparison.blindEnabled, true);
  assert.equal(step1.comparison.revealed, false);
  assert.equal(step1.comparison.slots.length, 3);
  assert.equal(step1.comparison.slots[1].apply_trigger_words, false);

  // 2. slot_started (slot 0)
  const step2 = reduceCompareStreamEvent(step1.comparison, {
    event: "slot_started",
    slot_index: 0,
    total_slots: 3,
  });
  assert.equal(step1.comparison.slots[0].status, "queued"); // immutable
  assert.equal(step2.comparison.slots[0].status, "generating");

  // 3. worker_failover on slot 0 (which is Model C in displayOrder [1, 2, 0]) -> MUST NOT leak "Slot 1" or "LoL Splash"
  const step3 = reduceCompareStreamEvent(step2.comparison, {
    event: "worker_failover",
    slot_index: 0,
    from_worker_label: "Worker #1",
    to_worker_label: "Worker #2",
    reason: "timeout",
  });
  assert.equal(step3.effects.refreshWorkers, true);
  assert.match(step3.notice.detail, /Model C/);
  assert.doesNotMatch(step3.notice.detail, /LoL Splash|Slot 1|trigger/);

  // 4. slot_completed (slot 0)
  const step4 = reduceCompareStreamEvent(step3.comparison, {
    event: "slot_completed",
    slot_index: 0,
    image_data_url: "data:image/png;base64,AAA",
    strip_data_url: "data:image/png;base64,STRIP0",
    elapsed_seconds: 3.4,
    worker_label: "Worker #2",
  });
  assert.equal(step4.comparison.slots[0].status, "done");
  assert.equal(step4.comparison.slots[0].image_url, "data:image/png;base64,AAA");
  assert.equal(step4.comparison.slots[0].strip_url, "data:image/png;base64,STRIP0");

  // Start slot 1, then emit partial run_saved + error (pool exhaustion mid-run)
  const step4b = reduceCompareStreamEvent(step4.comparison, {
    event: "slot_started",
    slot_index: 1,
    total_slots: 3,
  });

  // 5. run_saved (partial)
  const step5 = reduceCompareStreamEvent(step4b.comparison, {
    event: "run_saved",
    run_id: "run-partial-1",
    partial: true,
    completed_slots: 1,
    total_slots: 3,
    run: {
      run_id: "run-partial-1",
      title: "[Partial] Dragon Arena",
      origin: "local",
      created_at: "2026-04-01T12:00:10Z",
      slots: [
        {
          slot_index: 0,
          label: "LoL Splash · 0.8",
          caption: "LoL Splash · 0.8",
          image_url: "/api/runs/run-partial-1/assets/slot_0.png",
          strip_url: "/api/runs/run-partial-1/assets/strip_0.png",
          elapsed_seconds: 3.4,
          worker_label: "Worker #2",
          apply_trigger_words: true,
        },
      ],
    },
  });
  assert.equal(step5.comparison.sourceRunId, "run-partial-1");
  assert.equal(step5.comparison.partial, true);
  assert.equal(step5.comparison.status, "partial");
  assert.equal(step5.comparison.slots[0].image_url, "/api/runs/run-partial-1/assets/slot_0.png");
  assert.equal(step5.effects.runSaved.run_id, "run-partial-1");
  assert.equal(step5.toast, null); // partial toast comes from error event

  // 6. error on slot 1 (Model A) -> slot 0 stays done, slot 1 errors, slot 2 skipped; no Blind identity leak
  const step6 = reduceCompareStreamEvent(
    step5.comparison,
    {
      event: "error",
      detail: "Worker #2 crashed",
      failed_slot_index: 1,
      completed_slots: 1,
      total_slots: 3,
      saved_run_id: "run-partial-1",
      partial_saved: true,
    },
    { mode: "remote" }
  );
  assert.equal(step6.comparison.status, "partial");
  assert.equal(step6.comparison.slots[0].status, "done");
  assert.equal(step6.comparison.slots[1].status, "error");
  assert.equal(step6.comparison.slots[1].error, "Worker #2 crashed");
  assert.equal(step6.comparison.slots[2].status, "error");
  assert.equal(step6.comparison.slots[2].error, "Skipped after interruption");
  assert.match(step6.notice.title, /Model A failed — 1\/3 completed Slot saved/);
  assert.doesNotMatch(step6.notice.title, /LoL Splash|no trigger/);
  assert.match(step6.notice.detail, /run-partial-1/);
  assert.equal(step6.notice.showWorkerAction, true);
});

test("Blind Mode masking, vote, tie, reveal, and server reconciliation work end-to-end", () => {
  const baseComparison = {
    sourceRunId: "run-blind-9",
    sourceOrigin: "local",
    status: "completed",
    blindEnabled: true,
    revealed: false,
    winnerIndex: null,
    winnerLabel: null,
    tieSelected: false,
    displayOrder: [1, 0],
    anonymousLabels: ["Model A", "Model B"],
    slots: [
      {
        slot_index: 0,
        label: "LoL Splash · 0.8",
        base_model_id: "sdxl-base-1.0",
        adapters: [{ adapter_id: "lol-splash", strength: 0.8 }],
        apply_trigger_words: true,
        image_url: "/img/0.png",
        status: "done",
      },
      {
        slot_index: 1,
        label: "LoL Splash · 0.8 (no trigger)",
        base_model_id: "sdxl-base-1.0",
        adapters: [{ adapter_id: "lol-splash", strength: 0.8 }],
        apply_trigger_words: false,
        image_url: "/img/1.png",
        status: "done",
      },
    ],
  };

  // Masked presentation hides real labels, adapter specs, AND trigger-word status
  const maskedA = getVisibleSlotPresentation(baseComparison, baseComparison.slots[1], 0);
  assert.equal(maskedA.isBlindMasked, true);
  assert.equal(maskedA.title, "Model A");
  assert.equal(maskedA.specSummary, null);
  assert.equal(maskedA.triggerStatusText, null);
  assert.equal(maskedA.lightboxCaption, "Model A");
  assert.equal(maskedA.stripCaption, "Model A · Denoising progression");

  // Cannot vote while running
  const runningBlocked = applyBlindVote({ ...baseComparison, status: "running" }, { slotIndex: 1 });
  assert.equal(runningBlocked.changed, false);

  // Vote for Model A (slot 1)
  const voted = applyBlindVote(baseComparison, { slotIndex: 1 });
  assert.equal(voted.changed, true);
  assert.equal(voted.comparison.winnerIndex, 1);
  assert.equal(voted.comparison.winnerLabel, "Model A");
  assert.equal(voted.comparison.revealed, false);
  assert.deepEqual(voted.payload, {
    winner_anonymous_label: "Model A",
    winner_slot_index: 1,
  });

  // Switch to Tie
  const tied = applyBlindTie(voted.comparison);
  assert.equal(tied.changed, true);
  assert.equal(tied.comparison.winnerIndex, null);
  assert.equal(tied.comparison.winnerLabel, null);
  assert.equal(tied.comparison.tieSelected, true);
  assert.deepEqual(tied.payload, { tie: true });

  // Reveal after Tie
  const revealedTie = applyBlindReveal(tied.comparison);
  assert.equal(revealedTie.changed, true);
  assert.equal(revealedTie.comparison.revealed, true);
  assert.deepEqual(revealedTie.payload, { reveal: true, tie: true });

  // Reveal after Vote preserves winner_anonymous_label
  const revealedVote = applyBlindReveal(voted.comparison);
  assert.equal(revealedVote.changed, true);
  assert.deepEqual(revealedVote.payload, { reveal: true, winner_anonymous_label: "Model A" });

  // Revealed presentation uncovers true label, adapter spec, trigger-off status, and winner
  const revealedA = getVisibleSlotPresentation(
    revealedVote.comparison,
    revealedVote.comparison.slots[1],
    0
  );
  assert.equal(revealedA.isBlindMasked, false);
  assert.equal(revealedA.title, "LoL Splash · 0.8 (no trigger)");
  assert.equal(revealedA.triggerStatusText, "Triggers off");
  assert.match(revealedA.specSummary, /lol-splash @ 0\.8 · triggers off/);
  assert.equal(revealedA.isWinner, true);

  // Cannot vote/tie/reveal again once revealed
  assert.equal(applyBlindVote(revealedVote.comparison, { slotIndex: 0 }).changed, false);
  assert.equal(applyBlindTie(revealedVote.comparison).changed, false);
  assert.equal(applyBlindReveal(revealedVote.comparison).changed, false);

  // Reconcile from server payload
  const reconciled = reconcileBlindStateFromServer(baseComparison, {
    revealed: true,
    winner_slot_index: 0,
    winner_anonymous_label: "Model B",
    tie: false,
  });
  assert.equal(reconciled.revealed, true);
  assert.equal(reconciled.winnerIndex, 0);
  assert.equal(reconciled.winnerLabel, "Model B");
  assert.equal(reconciled.tieSelected, false);
});
