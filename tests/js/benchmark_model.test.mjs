import assert from "node:assert/strict";
import test from "node:test";

import {
  buildBenchmarkChartSpec,
  buildBenchmarkRequestPayload,
  createBenchmarkRunState,
  getSelectedSlotIndices,
  reduceBenchmarkStreamEvent,
  selectAllSuiteSlots,
  toggleSuiteSlotSelection,
} from "../../src/daedalus/ui/static/js/benchmark-model.js";

const SAMPLE_SUITE = {
  id: "styles_v1",
  name: "Style Adapter Benchmark",
  prompts_count: 2,
  slots_count: 3,
  total_cells: 6,
  slots: [
    { label: "SDXL Base", base_model_id: "sdxl-base-1.0", adapters: [] },
    { label: "LoL Splash · 0.8", base_model_id: "sdxl-base-1.0", adapters: [{ adapter_id: "lol", strength: 0.8 }] },
    { label: "Pokemon · 0.8", base_model_id: "sdxl-base-1.0", adapters: [{ adapter_id: "pkmn", strength: 0.8 }] },
  ],
};

test("Slot subset selection enforces >= 1 Slot, deduplicates, sorts, and restores all", () => {
  // Defaults to all slots
  assert.deepEqual(getSelectedSlotIndices(SAMPLE_SUITE, {}), [0, 1, 2]);

  // Sanitizes invalid/duplicate stored indices
  assert.deepEqual(
    getSelectedSlotIndices(SAMPLE_SUITE, { styles_v1: [2, 2, -1, 99, 0] }),
    [0, 2]
  );
  // Empty stored array falls back to all slots
  assert.deepEqual(getSelectedSlotIndices(SAMPLE_SUITE, { styles_v1: [] }), [0, 1, 2]);

  // Toggle off Slot 1 -> [0, 2]
  const t1 = toggleSuiteSlotSelection(SAMPLE_SUITE, 1, {});
  assert.equal(t1.changed, true);
  assert.deepEqual(t1.selectedIndices, [0, 2]);

  // Toggle off Slot 2 -> [0]
  const t2 = toggleSuiteSlotSelection(SAMPLE_SUITE, 2, t1.selectedSlotIndicesBySuite);
  assert.equal(t2.changed, true);
  assert.deepEqual(t2.selectedIndices, [0]);

  // Attempting to deselect the last remaining slot is blocked
  const blocked = toggleSuiteSlotSelection(SAMPLE_SUITE, 0, t2.selectedSlotIndicesBySuite);
  assert.equal(blocked.changed, false);
  assert.deepEqual(blocked.selectedIndices, [0]);
  assert.match(blocked.reason, /at least 1 Slot/);

  // Toggle Slot 1 back on -> sorted [0, 1]
  const t3 = toggleSuiteSlotSelection(SAMPLE_SUITE, 1, t2.selectedSlotIndicesBySuite);
  assert.equal(t3.changed, true);
  assert.deepEqual(t3.selectedIndices, [0, 1]);

  // Select All restores [0, 1, 2]
  const all = selectAllSuiteSlots(SAMPLE_SUITE, t3.selectedSlotIndicesBySuite);
  assert.deepEqual(all.selectedIndices, [0, 1, 2]);

  // Request payload forwards apply_trigger_words cleanly
  assert.deepEqual(
    buildBenchmarkRequestPayload({
      suiteId: "styles_v1",
      selectedSlotIndices: [0, 2],
      applyTriggerWords: false,
    }),
    {
      suite_id: "styles_v1",
      selected_slot_indices: [0, 2],
      apply_trigger_words: false,
    }
  );
});

test("reduceBenchmarkStreamEvent reduces all 5 Benchmark NDJSON events and swaps data URLs for persisted asset URLs", () => {
  const startState = createBenchmarkRunState(SAMPLE_SUITE, [0, 1], {
    applyTriggerWords: false,
    mode: "local",
  });
  assert.equal(startState.running, true);
  assert.equal(startState.totalSlots, 2);
  assert.equal(startState.totalCells, 4);
  assert.equal(startState.applyTriggerWords, false);

  // 1. benchmark_started
  const s1 = reduceBenchmarkStreamEvent(
    startState,
    {
      event: "benchmark_started",
      suite: SAMPLE_SUITE,
      mode: "remote",
      scorer_model: "ViT-B-32",
      total_prompts: 2,
      total_slots: 2,
      total_cells: 4,
    },
    { fallbackSuite: SAMPLE_SUITE }
  );
  assert.equal(s1.shouldRenderAll, true);
  assert.equal(s1.state.scorerModel, "ViT-B-32");
  assert.equal(s1.state.mode, "remote");

  // 2. worker_failover
  const s2 = reduceBenchmarkStreamEvent(s1.state, {
    event: "worker_failover",
    from_worker_label: "Worker #1",
    to_worker_label: "Worker #2",
  });
  assert.match(s2.toast, /Worker #1 → Worker #2/);
  assert.equal(s2.shouldRenderAll, false);

  // 3. cell_completed (cell 1 of 4 -> mid-row, no chart redraw yet)
  const s3 = reduceBenchmarkStreamEvent(s2.state, {
    event: "cell_completed",
    prompt_id: "p1",
    slot_index: 0,
    slot_label: "SDXL Base",
    clip_text_score: 0.31,
    clip_style_score: 0.42,
    completed_cells: 1,
    total_cells: 4,
    total_slots: 2,
    image_data_url: "data:image/png;base64,TEMP1",
    partial_aggregates: [{ slot_index: 0, slot_label: "SDXL Base", mean_clip_text: 0.31 }],
  });
  assert.equal(s3.shouldRenderProgressAndTables, true);
  assert.equal(s3.shouldRedrawChart, false);
  assert.equal(s2.state.cells.length, 0); // immutable
  assert.equal(s3.state.cells.length, 1);

  // 3b. cell_completed (cell 2 of 4 -> row end, triggers chart redraw)
  const s4 = reduceBenchmarkStreamEvent(s3.state, {
    event: "cell_completed",
    prompt_id: "p1",
    slot_index: 1,
    slot_label: "LoL Splash · 0.8",
    clip_text_score: 0.29,
    clip_style_score: 0.68,
    completed_cells: 2,
    total_cells: 4,
    total_slots: 2,
    image_data_url: "data:image/png;base64,TEMP2",
    partial_aggregates: [
      { slot_index: 1, slot_label: "LoL Splash · 0.8", mean_clip_text: 0.29, mean_clip_style: 0.68 },
      { slot_index: 0, slot_label: "SDXL Base", mean_clip_text: 0.31, mean_clip_style: 0.42 },
    ],
  });
  assert.equal(s4.shouldRedrawChart, true);
  assert.equal(s4.state.completedCells, 2);

  // 4. benchmark_saved replaces transient data URLs with persisted Run asset URLs (keyed by slot_label)
  const s5 = reduceBenchmarkStreamEvent(s4.state, {
    event: "benchmark_saved",
    run_id: "bench-42",
    partial: false,
    scorer_model: "ViT-B-32",
    aggregates: s4.state.aggregates,
    run: {
      run_id: "bench-42",
      benchmark: {
        rows: [
          // Intentionally reversed order to prove slot_label key lookup beats positional fallback
          {
            prompt_id: "p1",
            slot_label: "LoL Splash · 0.8",
            image_url: "/api/runs/bench-42/assets/p1_s1.png",
          },
          {
            prompt_id: "p1",
            slot_label: "SDXL Base",
            image_url: "/api/runs/bench-42/assets/p1_s0.png",
          },
        ],
      },
    },
  });
  assert.equal(s5.state.running, false);
  assert.equal(s5.state.partial, false);
  assert.equal(s5.state.cells[0].image_url, "/api/runs/bench-42/assets/p1_s0.png");
  assert.equal(s5.state.cells[1].image_url, "/api/runs/bench-42/assets/p1_s1.png");
  assert.match(s5.toast, /bench-42/);

  // 5. error with partial_saved surfaces completed cells & saved Run ID
  const sErr = reduceBenchmarkStreamEvent(s4.state, {
    event: "error",
    detail: "Remote GPU disconnected",
    completed_cells: 2,
    total_cells: 4,
    saved_run_id: "bench-partial-7",
    partial_saved: true,
  });
  assert.equal(sErr.state.running, false);
  assert.equal(sErr.state.partial, true);
  assert.match(sErr.state.error, /2\/4 completed cells saved.*bench-partial-7/);
  assert.match(sErr.toast, /bench-partial-7/);
});

test("buildBenchmarkChartSpec builds grouped bar and 2D trade-off scatter Plotly specs purely", () => {
  assert.equal(buildBenchmarkChartSpec([], []), null);

  const aggsWithStyle = [
    {
      slot_index: 0,
      slot_label: "SDXL Base",
      rank: 2,
      sample_count: 2,
      mean_clip_text: 0.32,
      std_clip_text: 0.02,
      mean_clip_style: 0.45,
      std_clip_style: 0.03,
    },
    {
      slot_index: 1,
      slot_label: "LoL Splash · 0.8",
      rank: 1,
      sample_count: 2,
      mean_clip_text: 0.30,
      std_clip_text: 0.01,
      mean_clip_style: 0.72,
      std_clip_style: 0.02,
    },
  ];
  const cells = [
    { prompt_id: "p1", slot_index: 0, slot_label: "SDXL Base", clip_text_score: 0.31, clip_style_score: 0.44 },
    { prompt_id: "p2", slot_index: 0, slot_label: "SDXL Base", clip_text_score: 0.33, clip_style_score: 0.46 },
    { prompt_id: "p1", slot_index: 1, slot_label: "LoL Splash · 0.8", clip_text_score: 0.29, clip_style_score: 0.71 },
    { prompt_id: "p2", slot_index: 1, slot_label: "LoL Splash · 0.8", clip_text_score: 0.31, clip_style_score: 0.73 },
  ];

  // Grouped bars mode sorted by rank (#1 first)
  const barsSpec = buildBenchmarkChartSpec(aggsWithStyle, cells, { mode: "bars" });
  assert.equal(barsSpec.mode, "bars");
  assert.equal(barsSpec.hasStyle, true);
  assert.equal(barsSpec.traces.length, 2);
  assert.deepEqual(barsSpec.traces[0].x, ["#1 LoL Splash · 0.8", "#2 SDXL Base"]);
  assert.equal(barsSpec.layout.barmode, "group");

  // 2D Trade-off scatter mode includes per-prompt markers + labeled aggregate markers + Best cue
  const scatterSpec = buildBenchmarkChartSpec(aggsWithStyle, cells, { mode: "scatter" });
  assert.equal(scatterSpec.mode, "scatter");
  assert.equal(scatterSpec.traces.length, 4); // 2 slots × (prompt markers + mean marker)
  assert.equal(scatterSpec.layout.annotations.length, 1);
  assert.match(scatterSpec.layout.annotations[0].text, /Best/);

  // Text-only aggregates: 1 bar trace, and scatter mode gracefully falls back to bars
  const textOnlyAggs = [
    {
      slot_index: 0,
      slot_label: "SDXL Base",
      rank: 1,
      sample_count: 2,
      mean_clip_text: 0.34,
      std_clip_text: 0.01,
      mean_clip_style: null,
    },
  ];
  const textOnlySpec = buildBenchmarkChartSpec(textOnlyAggs, [], { mode: "scatter" });
  assert.equal(textOnlySpec.mode, "bars");
  assert.equal(textOnlySpec.hasStyle, false);
  assert.equal(textOnlySpec.traces.length, 1);
});
