/**
 * Offline Plotly script loader and DOM chart mount for the Benchmark workspace.
 * Consumes pure trace & layout specifications from `benchmark-model.js`.
 */

import { buildBenchmarkChartSpec } from "./benchmark-model.js";
import { escapeHtml } from "./state.js";

export const PLOTLY_VENDOR_URL = "/api/vendor/plotly.min.js";

let plotlyLoadPromise = null;

export function ensurePlotlyLoaded() {
  if (window.Plotly) {
    return Promise.resolve(window.Plotly);
  }
  if (plotlyLoadPromise) {
    return plotlyLoadPromise;
  }
  plotlyLoadPromise = new Promise((resolve, reject) => {
    const existing = document.querySelector(`script[data-vendor="plotly"]`);
    if (existing) {
      existing.addEventListener("load", () => resolve(window.Plotly), { once: true });
      existing.addEventListener(
        "error",
        () => reject(new Error("Failed to load offline Plotly bundle.")),
        { once: true }
      );
      return;
    }
    const script = document.createElement("script");
    script.src = PLOTLY_VENDOR_URL;
    script.async = true;
    script.dataset.vendor = "plotly";
    script.onload = () => {
      if (window.Plotly) {
        resolve(window.Plotly);
      } else {
        reject(new Error("Offline Plotly bundle loaded without window.Plotly."));
      }
    };
    script.onerror = () => {
      plotlyLoadPromise = null;
      reject(new Error("Failed to load /api/vendor/plotly.min.js."));
    };
    document.head.appendChild(script);
  });
  return plotlyLoadPromise;
}

export async function renderBenchmarkScatterChart(
  chartEl,
  aggregates,
  cells,
  { subtitleEl = null, titleEl = null, mode = "bars" } = {}
) {
  if (!chartEl) return;
  const spec = buildBenchmarkChartSpec(aggregates, cells, { mode });
  if (!spec) return;

  if (titleEl) {
    titleEl.textContent = spec.title;
  }
  if (subtitleEl) {
    subtitleEl.textContent = spec.subtitle;
  }

  let Plotly;
  try {
    Plotly = await ensurePlotlyLoaded();
  } catch (err) {
    chartEl.innerHTML = `<div class="section-hint" style="padding:20px;">${escapeHtml(err.message)}</div>`;
    return;
  }

  Plotly.react(chartEl, spec.traces, spec.layout, spec.config);
}

export function resizeChartElement(chartEl) {
  if (!window.Plotly || !chartEl) return;
  if (chartEl.classList.contains("js-plotly-plot")) {
    window.Plotly.Plots.resize(chartEl);
  }
}
