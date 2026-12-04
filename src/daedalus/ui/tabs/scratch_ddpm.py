"""Scratch DDPM live CPU lab tab scaffold (DDIM sampling wires in Ticket #5)."""

from __future__ import annotations

import gradio as gr

from daedalus.registry import Registry


def build_scratch_ddpm_tab(registry: Registry) -> None:
    """Build the Scratch DDPM tab with checkpoint selectors and 30/70 studio split."""
    ckpt_choices = [
        f"{c.name} ({c.id} · {c.in_channels}ch {c.image_size}px)"
        for c in registry.scratch_checkpoints
    ]

    with gr.Row(elem_classes=["daedalus-studio-row"], elem_id="ddpm-layout"):
        with gr.Column(scale=3, elem_classes=["daedalus-rail"], elem_id="ddpm-control-rail"):
            gr.Dropdown(
                label="Scratch Checkpoints (Compare 2-4)",
                choices=ckpt_choices,
                value=ckpt_choices[:2],
                multiselect=True,
                elem_id="ddpm-checkpoint-select",
            )
            gr.Button(
                "Sample on Local CPU (DDIM)",
                variant="primary",
                elem_id="ddpm-sample-btn",
            )
            with gr.Accordion(
                "Advanced Settings",
                open=False,
                elem_id="ddpm-advanced-accordion",
            ):
                gr.Slider(
                    label="DDIM Sampling Steps",
                    minimum=10,
                    maximum=200,
                    step=5,
                    value=50,
                    elem_id="ddpm-steps",
                )
                gr.Number(
                    label="Shared Seed",
                    value=42,
                    precision=0,
                    elem_id="ddpm-seed",
                )
                gr.Checkbox(
                    label="Capture Denoising Progression Strip",
                    value=True,
                    elem_id="ddpm-capture-strip",
                )

        with gr.Column(scale=7, elem_classes=["daedalus-canvas"], elem_id="ddpm-visual-canvas"):
            gr.HTML(
                """
<div class="daedalus-placeholder-card">
  <div class="daedalus-placeholder-title">From-Scratch 32x32 DDPM CPU Lab</div>
  <div class="daedalus-placeholder-body">
    Compares <strong>Scratch Checkpoints</strong> across training epochs from a shared seed using
    deterministic 50-step DDIM sampling directly on laptop CPU, alongside intermediate denoising
    strips. Live PyTorch DDPM sampling plugs in here in Ticket #5.
  </div>
</div>
""".strip(),
                elem_id="ddpm-canvas-placeholder",
            )
