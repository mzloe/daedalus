"""Benchmark tab 30/70 studio scaffold (CLIP scoring & charts wire in Ticket #8)."""

from __future__ import annotations

import gradio as gr

from daedalus.ui.records import StudioConfig


def build_benchmark_tab(config: StudioConfig) -> None:
    """Build the Benchmark tab scaffold with 30/70 layout and collapsed Advanced Settings."""
    with gr.Row(elem_classes=["daedalus-studio-row"], elem_id="benchmark-layout"):
        with gr.Column(scale=3, elem_classes=["daedalus-rail"], elem_id="benchmark-control-rail"):
            gr.Textbox(
                label="Benchmark Suite Config",
                value="configs/benchmark_styles.yaml",
                elem_id="benchmark-suite-path",
            )
            gr.Button(
                "Run CLIP Benchmark",
                variant="primary",
                elem_id="benchmark-run-btn",
            )
            with gr.Accordion(
                "Advanced Settings",
                open=False,
                elem_id="benchmark-advanced-accordion",
            ):
                gr.Number(
                    label="Seed Override",
                    value=2026,
                    precision=0,
                    elem_id="benchmark-seed",
                )
                gr.Radio(
                    label="Execution Mode",
                    choices=["mock", "remote", "gpu"],
                    value="mock" if config.mode in ("mock", "local") else config.mode,
                    elem_id="benchmark-mode",
                )

        with gr.Column(
            scale=7,
            elem_classes=["daedalus-canvas"],
            elem_id="benchmark-visual-canvas",
        ):
            gr.HTML(
                """
<div class="daedalus-placeholder-card">
  <div class="daedalus-placeholder-title">Quantitative CLIP Benchmark Workspace</div>
  <div class="daedalus-placeholder-body">
    Evaluates selected <strong>Slots</strong> across a fixed prompt suite using CLIP text-image
    alignment and CLIP style centroid similarity (ADR-0002). Saved Benchmark tables can already
    be inspected offline inside <strong>Runs Gallery</strong>; live suite execution and Plotly
    trade-off charts plug in here in Ticket #8.
  </div>
</div>
""".strip(),
                elem_id="benchmark-canvas-placeholder",
            )
