"""Compare tab 30/70 studio scaffold (live execution & Blind Mode wire in Ticket #6)."""

from __future__ import annotations

from dataclasses import dataclass

import gradio as gr

from daedalus.registry import Registry
from daedalus.ui.presenter import resolve_worker_status
from daedalus.ui.records import StudioConfig


@dataclass(frozen=True)
class CompareControls:
    """Interactive controls on the Compare tab (also targeted by Runs Gallery parameter reload)."""

    prompt: gr.Textbox
    negative_prompt: gr.Textbox
    seed: gr.Number
    steps: gr.Slider
    guidance_scale: gr.Slider
    resolution: gr.Radio
    capture_strip: gr.Checkbox
    blind_mode: gr.Checkbox
    run_button: gr.Button


def build_compare_tab(config: StudioConfig, registry: Registry) -> CompareControls:
    """Build the Compare tab following ADR-0004 (30% left rail, 70% right canvas)."""
    status = resolve_worker_status(config.mode)
    base_choices = [f"{m.name} ({m.id})" for m in registry.base_models] or ["sdxl-base-1.0"]
    adapter_choices = [
        f"{a.name} ({a.id})" for a in registry.style_adapters
    ]

    with gr.Row(elem_classes=["daedalus-studio-row"], elem_id="compare-layout"):
        with gr.Column(scale=3, elem_classes=["daedalus-rail"], elem_id="compare-control-rail"):
            prompt = gr.Textbox(
                label="Prompt",
                placeholder="Describe the scene shared across every Comparison Slot...",
                lines=3,
                elem_id="compare-prompt",
            )
            gr.Dropdown(
                label="Base Model",
                choices=base_choices,
                value=base_choices[0],
                elem_id="compare-base-model",
            )
            gr.Dropdown(
                label="Style Adapters (Slots)",
                choices=adapter_choices,
                value=adapter_choices[:2],
                multiselect=True,
                elem_id="compare-style-adapters",
            )
            blind_mode = gr.Checkbox(
                label="Blind Mode (randomize order & mask labels until Reveal)",
                value=False,
                elem_id="compare-blind-mode",
            )
            run_button = gr.Button(
                "Run Comparison",
                variant="primary",
                elem_id="compare-run-btn",
            )
            with gr.Accordion(
                "Advanced Settings",
                open=False,
                elem_id="compare-advanced-accordion",
            ):
                negative_prompt = gr.Textbox(
                    label="Negative Prompt",
                    value="blurry, watermark, low contrast, deformed",
                    lines=2,
                    elem_id="compare-negative-prompt",
                )
                seed = gr.Number(
                    label="Locked Seed",
                    value=2026,
                    precision=0,
                    elem_id="compare-seed",
                )
                steps = gr.Slider(
                    label="Inference Steps",
                    minimum=4,
                    maximum=50,
                    step=1,
                    value=25,
                    elem_id="compare-steps",
                )
                guidance_scale = gr.Slider(
                    label="Guidance Scale (CFG)",
                    minimum=1.0,
                    maximum=15.0,
                    step=0.5,
                    value=7.5,
                    elem_id="compare-guidance-scale",
                )
                resolution = gr.Radio(
                    label="Resolution Preset",
                    choices=["768px (Fast Preview)", "1024px (High-Res)"],
                    value="1024px (High-Res)",
                    elem_id="compare-resolution",
                )
                capture_strip = gr.Checkbox(
                    label="Capture intermediate denoising strip",
                    value=False,
                    elem_id="compare-capture-strip",
                )

        with gr.Column(scale=7, elem_classes=["daedalus-canvas"], elem_id="compare-visual-canvas"):
            gr.HTML(
                f"""
<div class="daedalus-placeholder-card">
  <div class="daedalus-placeholder-title">Side-by-Side Comparison Canvas</div>
  <div class="daedalus-placeholder-body">
    Active execution mode: <strong>{status.label}</strong>.
    All <strong>Slots</strong> share the locked seed, prompt, steps, CFG scale, and resolution
    configured on the left rail. Use <strong>Runs Gallery</strong> to inspect saved Comparisons
    offline and reload their parameters directly into these controls. Live per-Slot streaming
    and Odysseus-style Blind Mode reveal wire into this canvas in Ticket #6.
  </div>
</div>
""".strip(),
                elem_id="compare-canvas-placeholder",
            )

    return CompareControls(
        prompt=prompt,
        negative_prompt=negative_prompt,
        seed=seed,
        steps=steps,
        guidance_scale=guidance_scale,
        resolution=resolution,
        capture_strip=capture_strip,
        blind_mode=blind_mode,
        run_button=run_button,
    )
