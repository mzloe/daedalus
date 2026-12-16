/**
 * Pure zero-DOM Benchmark state model, Slot subset selector, NDJSON stream reducer,
 * and Plotly chart specification builder.
 *
 * Touches zero DOM globals (`document`/`window`) so `node --test` can import and
 * verify every rule and chart spec directly.
 */

export const SLOT_COLORS = Object.freeze([
  "#7aa7f7", // Sky blue (often Base)
  "#e27878", // Warm coral
  "#4ade80", // Emerald
  "#f5b95e", // Amber
  "#c084fc", // Violet
  "#38bdf8", // Cyan
]);

/* ============================================================================
 * PER-SUITE SLOT SUBSET SELECTION (ENFORCING >= 1 SLOT)
 * ========================================================================== */

export function getSelectedSlotIndices(suite, selectedSlotIndicesBySuite = {}) {
  if (!suite || !Array.isArray(suite.slots) || !suite.slots.length) return [];
  const allIndices = suite.slots.map((_, idx) => idx);
  const stored = selectedSlotIndicesBySuite?.[suite.id];
  if (!Array.isArray(stored)) {
    return allIndices;
  }
  const valid = [...new Set(stored)]
    .filter((idx) => Number.isInteger(idx) && idx >= 0 && idx < suite.slots.length)
    .sort((a, z) => a - z);
  return valid.length ? valid : allIndices;
}

export function toggleSuiteSlotSelection(suite, slotIndex, selectedSlotIndicesBySuite = {}) {
  if (!suite || !Array.isArray(suite.slots) || !suite.slots.length) {
    return {
      changed: false,
      selectedIndices: [],
      selectedSlotIndicesBySuite: { ...(selectedSlotIndicesBySuite || {}) },
      reason: "No Benchmark suite selected.",
    };
  }
  if (!Number.isInteger(slotIndex) || slotIndex < 0 || slotIndex >= suite.slots.length) {
    const current = getSelectedSlotIndices(suite, selectedSlotIndicesBySuite);
    return {
      changed: false,
      selectedIndices: current,
      selectedSlotIndicesBySuite: { ...(selectedSlotIndicesBySuite || {}) },
      reason: "Invalid Slot index.",
    };
  }

  const current = getSelectedSlotIndices(suite, selectedSlotIndicesBySuite);
  let nextIndices;
  if (current.includes(slotIndex)) {
    if (current.length <= 1) {
      return {
        changed: false,
        selectedIndices: current,
        selectedSlotIndicesBySuite: { ...(selectedSlotIndicesBySuite || {}) },
        reason: "Keep at least 1 Slot selected for Benchmark.",
      };
    }
    nextIndices = current.filter((idx) => idx !== slotIndex);
  } else {
    nextIndices = [...new Set([...current, slotIndex])].sort((a, z) => a - z);
  }

  return {
    changed: true,
    selectedIndices: nextIndices,
    selectedSlotIndicesBySuite: {
      ...(selectedSlotIndicesBySuite || {}),
      [suite.id]: nextIndices,
    },
    reason: null,
  };
}

export function selectAllSuiteSlots(suite, selectedSlotIndicesBySuite = {}) {
  if (!suite || !Array.isArray(suite.slots) || !suite.slots.length) {
    return {
      selectedIndices: [],
      selectedSlotIndicesBySuite: { ...(selectedSlotIndicesBySuite || {}) },
    };
  }
  const allIndices = suite.slots.map((_, idx) => idx);
  return {
    selectedIndices: allIndices,
    selectedSlotIndicesBySuite: {
      ...(selectedSlotIndicesBySuite || {}),
      [suite.id]: allIndices,
    },
  };
}

export function buildBenchmarkRequestPayload({
  suiteId,
  selectedSlotIndices,
  applyTriggerWords = true,
}) {
  return {
    suite_id: suiteId,
    selected_slot_indices: Array.isArray(selectedSlotIndices) ? [...selectedSlotIndices] : null,
    apply_trigger_words: applyTriggerWords !== false,
  };
}

/* ============================================================================
 * BENCHMARK NDJSON STREAM REDUCER
 * ========================================================================== */

export function createBenchmarkRunState(suite, selectedIndices, prevState = {}) {
  const slotCount = Array.isArray(selectedIndices) ? selectedIndices.length : suite?.slots_count || 0;
  const promptCount = suite?.prompts_count || 0;
  return {
    ...prevState,
    running: true,
    partial: false,
    error: null,
    errorIsUnavailableNotice: false,
    cells: [],
    aggregates: [],
    savedRun: null,
    activeSuite: suite || null,
    totalPrompts: promptCount,
    totalSlots: slotCount,
    totalCells: promptCount * slotCount,
    completedCells: 0,
    scorerModel: "",
  };
}

function hydrateCellsWithPersistedUrls(cells, savedRows) {
  if (!Array.isArray(savedRows) || !savedRows.length) return cells;

  const byKey = new Map();
  for (const row of savedRows) {
    if (row?.prompt_id != null && row?.slot_index != null && row.image_url) {
      byKey.set(`${row.prompt_id}::${row.slot_index}`, row.image_url);
    }
  }

  return cells.map((cell, idx) => {
    const keyedUrl =
      cell?.prompt_id != null && cell?.slot_index != null
        ? byKey.get(`${cell.prompt_id}::${cell.slot_index}`)
        : null;
    const fallbackUrl = savedRows[idx]?.image_url || null;
    const persistedUrl = keyedUrl || fallbackUrl;
    if (!persistedUrl) return cell;
    return {
      ...cell,
      image_url: persistedUrl,
    };
  });
}

export function reduceBenchmarkStreamEvent(benchState, ev, { fallbackSuite = null } = {}) {
  const noOp = {
    state: benchState,
    toast: null,
    shouldRenderAll: false,
    shouldRenderProgressAndTables: false,
    shouldRedrawChart: false,
  };

  if (!benchState || !ev || !ev.event) return noOp;

  if (ev.event === "benchmark_started") {
    const suite = ev.suite || fallbackSuite || benchState.activeSuite;
    return {
      state: {
        ...benchState,
        activeSuite: suite,
        mode: ev.mode || benchState.mode,
        scorerModel: ev.scorer_model || "",
        totalPrompts: ev.total_prompts ?? suite?.prompts_count ?? benchState.totalPrompts,
        totalSlots: ev.total_slots ?? suite?.slots_count ?? benchState.totalSlots,
        totalCells: ev.total_cells ?? suite?.total_cells ?? benchState.totalCells,
      },
      toast: null,
      shouldRenderAll: true,
      shouldRenderProgressAndTables: false,
      shouldRedrawChart: false,
    };
  }

  if (ev.event === "worker_failover") {
    return {
      state: benchState,
      toast: `Worker failover: ${ev.from_worker_label} → ${ev.to_worker_label}`,
      shouldRenderAll: false,
      shouldRenderProgressAndTables: false,
      shouldRedrawChart: false,
    };
  }

  if (ev.event === "cell_completed") {
    const nextCells = [...(benchState.cells || []), { ...ev }];
    const completedCells = ev.completed_cells ?? nextCells.length;
    const totalCells = ev.total_cells ?? benchState.totalCells;
    const totalSlots = Math.max(1, ev.total_slots ?? benchState.totalSlots ?? 1);
    const nextAggregates = Array.isArray(ev.partial_aggregates)
      ? ev.partial_aggregates
      : benchState.aggregates;
    const isRowEnd = completedCells % totalSlots === 0;
    const shouldRedrawChart = isRowEnd || completedCells === totalCells;

    return {
      state: {
        ...benchState,
        completedCells,
        totalCells,
        scorerModel: ev.scorer_model || benchState.scorerModel,
        cells: nextCells,
        aggregates: nextAggregates,
      },
      toast: null,
      shouldRenderAll: false,
      shouldRenderProgressAndTables: true,
      shouldRedrawChart,
    };
  }

  if (ev.event === "benchmark_saved") {
    const isPartial = Boolean(ev.partial);
    const savedRows = ev.run?.benchmark?.rows || [];
    const nextCells = hydrateCellsWithPersistedUrls(benchState.cells || [], savedRows);
    const nextAggregates = Array.isArray(ev.aggregates) ? ev.aggregates : benchState.aggregates;

    return {
      state: {
        ...benchState,
        running: false,
        partial: isPartial,
        savedRun: ev.run || null,
        scorerModel: ev.scorer_model || benchState.scorerModel,
        aggregates: nextAggregates,
        cells: nextCells,
      },
      toast: isPartial ? null : `Saved CLIP Benchmark Run: ${ev.run_id}`,
      shouldRenderAll: true,
      shouldRenderProgressAndTables: false,
      shouldRedrawChart: false,
    };
  }

  if (ev.event === "error") {
    const completedCount = ev.completed_cells ?? (benchState.cells || []).length;
    const totalCount = ev.total_cells ?? benchState.totalCells;
    const savedRunId = ev.saved_run_id || benchState.savedRun?.run_id;
    const partialSaved = Boolean(ev.partial_saved || (completedCount > 0 && savedRunId));
    const baseDetail = ev.detail || "Benchmark execution failed.";
    const errorMessage = partialSaved
      ? `${baseDetail} · ${completedCount}/${totalCount} completed cells saved to Runs Gallery (${savedRunId}).`
      : baseDetail;

    return {
      state: {
        ...benchState,
        running: false,
        partial: partialSaved,
        errorIsUnavailableNotice: false,
        error: errorMessage,
      },
      toast: partialSaved
        ? `Benchmark interrupted — ${completedCount}/${totalCount} cells saved (${savedRunId}).`
        : errorMessage,
      shouldRenderAll: true,
      shouldRenderProgressAndTables: false,
      shouldRedrawChart: false,
    };
  }

  return noOp;
}

/* ============================================================================
 * PURE PLOTLY CHART SPEC BUILDER (ZERO DOM)
 * ========================================================================== */

export function buildBenchmarkChartSpec(aggregates, cells = [], { mode = "bars" } = {}) {
  if (!Array.isArray(aggregates) || !aggregates.length) return null;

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

  const title = useScatter
    ? "Prompt vs. Style Trade-off"
    : "Prompt Accuracy vs. Style Match";

  const subtitle = useScatter
    ? "Top-right is best · Right = better prompt accuracy (CLIP Text), Up = stronger target style (CLIP Style)"
    : hasStyle
      ? "Higher is better · Compares Prompt Accuracy (blue) and Style Match (coral) per Slot, ranked #1 to last (±1 std)"
      : "Higher is better · Mean CLIP Text-Image alignment per Slot (±1 std)";

  const config = {
    responsive: true,
    displaylogo: false,
    modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"],
  };

  if (!useScatter) {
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
        title: {
          text: "CLIP Cosine Score (higher = better)",
          standoff: 10,
          font: { color: "#a1a8b8", size: 12 },
        },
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

    return { mode: "bars", hasStyle, title, subtitle, traces, layout, config };
  }

  // 2D Trade-off Scatter view with direct point labels & clear "Best" corner cue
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
      title: {
        text: "Prompt Accuracy (CLIP Text · right = better)",
        standoff: 12,
        font: { color: "#a1a8b8", size: 12 },
      },
      range: [Math.max(-1, minX - padX), Math.min(1, maxX + padX)],
      gridcolor: "rgba(255,255,255,0.08)",
      zerolinecolor: "rgba(255,255,255,0.14)",
      tickfont: { family: "JetBrains Mono, ui-monospace, monospace", size: 11, color: "#a1a8b8" },
    },
    yaxis: {
      title: {
        text: "Style Match (CLIP Style · up = better)",
        standoff: 12,
        font: { color: "#a1a8b8", size: 12 },
      },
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

  return { mode: "scatter", hasStyle, title, subtitle, traces, layout, config };
}
