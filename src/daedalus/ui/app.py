"""Top-level Daedalus Studio Gradio Blocks assembler and launcher."""

from __future__ import annotations

import gradio as gr

from daedalus.registry import Registry, load_registry
from daedalus.runs import list_runs
from daedalus.ui.records import StudioConfig
from daedalus.ui.tabs import (
    build_benchmark_tab,
    build_compare_tab,
    build_runs_gallery_tab,
    build_scratch_ddpm_tab,
    build_studio_header,
)
from daedalus.ui.theme import FORCE_DARK_JS, STUDIO_CSS, build_studio_theme


def build_studio_app(config: StudioConfig, registry: Registry) -> gr.Blocks:
    """Assemble the Daedalus dark-slate Studio Gradio Blocks application."""
    initial_runs = list_runs(runs_dir=config.runs_dir, showcase_dir=config.showcase_dir)
    showcase_count = sum(1 for r in initial_runs if r.origin == "showcase")

    with gr.Blocks(
        title="Daedalus Studio",
        fill_width=True,
        analytics_enabled=False,
    ) as demo:
        reloaded_params_state = gr.State(value=None)

        build_studio_header(
            config,
            registry,
            runs_count=len(initial_runs),
            showcase_count=showcase_count,
        )

        with gr.Tabs(elem_id="studio-tabs", selected="compare"):
            with gr.Tab("Compare", id="compare", elem_id="tab-compare"):
                compare_controls = build_compare_tab(config, registry)

            with gr.Tab("Benchmark", id="benchmark", elem_id="tab-benchmark"):
                build_benchmark_tab(config)

            with gr.Tab("Scratch DDPM", id="scratch-ddpm", elem_id="tab-scratch-ddpm"):
                build_scratch_ddpm_tab(registry)

            with gr.Tab("Runs Gallery", id="runs-gallery", elem_id="tab-runs-gallery"):
                build_runs_gallery_tab(
                    config,
                    compare_controls=compare_controls,
                    reloaded_params_state=reloaded_params_state,
                )

    assert isinstance(demo, gr.Blocks)
    return demo


def launch_studio(config: StudioConfig) -> None:
    """Validate registry, assemble Daedalus Studio, and start the local Gradio server."""
    registry = load_registry(config.registry_path)
    demo = build_studio_app(config, registry)

    allowed_paths = [
        str(config.runs_dir.resolve()),
        str(config.showcase_dir.resolve()),
    ]
    demo.launch(
        server_name=config.host,
        server_port=config.port,
        theme=build_studio_theme(),
        css=STUDIO_CSS,
        js=FORCE_DARK_JS,
        allowed_paths=allowed_paths,
        footer_links=[],
        app_kwargs={
            "telemetry": {
                "tracing": False,
                "metrics": False,
                "logs": False,
                "operation_spans": False,
            }
        },
        show_error=True,
        inbrowser=False,
    )
