"""Compact top Studio header bar and collapsible Worker Pool drawer."""

from __future__ import annotations

from dataclasses import dataclass

import gradio as gr

from daedalus.registry import Registry
from daedalus.ui.presenter import render_header_html, resolve_worker_status
from daedalus.ui.records import StudioConfig


@dataclass(frozen=True)
class HeaderComponents:
    """Handles exposed by the top Worker Pool status header for live updates."""

    status_banner: gr.HTML
    worker_pool_accordion: gr.Accordion
    worker_url_input: gr.Textbox
    worker_token_input: gr.Textbox
    worker_connect_btn: gr.Button


def build_studio_header(
    config: StudioConfig,
    registry: Registry,
    *,
    runs_count: int,
    showcase_count: int,
) -> HeaderComponents:
    """Build the compact top Studio header bar with Worker Pool status pill."""
    status = resolve_worker_status(config.mode)
    header_html = render_header_html(
        status,
        runs_count=runs_count,
        showcase_count=showcase_count,
        base_model_count=len(registry.base_models),
        adapter_count=len(registry.style_adapters),
        checkpoint_count=len(registry.scratch_checkpoints),
    )

    status_banner = gr.HTML(value=header_html, elem_id="studio-header")

    with gr.Accordion(
        "Worker Pool Connection (Remote Colab / Kaggle GPU)",
        open=False,
        elem_id="header-worker-pool-accordion",
    ) as worker_pool_accordion:
        with gr.Row():
            worker_url_input = gr.Textbox(
                label="Worker URL",
                placeholder="https://<random>.trycloudflare.com",
                elem_id="header-worker-url",
                scale=5,
            )
            worker_token_input = gr.Textbox(
                label="Bearer Token",
                placeholder="Paste per-session token from Colab launcher",
                type="password",
                elem_id="header-worker-token",
                scale=4,
            )
            worker_connect_btn = gr.Button(
                "Add Worker",
                variant="secondary",
                elem_id="header-worker-connect-btn",
                scale=1,
            )
        gr.Markdown(
            "_Tip: Launch `daedalus worker` inside the Colab/Kaggle launcher notebook behind a "
            "Cloudflare Quick Tunnel, then paste its ephemeral URL and token here. "
            "Live remote failover wiring lands in Ticket #7._",
            elem_id="header-worker-hint",
        )

    return HeaderComponents(
        status_banner=status_banner,
        worker_pool_accordion=worker_pool_accordion,
        worker_url_input=worker_url_input,
        worker_token_input=worker_token_input,
        worker_connect_btn=worker_connect_btn,
    )
