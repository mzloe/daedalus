"""Offline Runs Gallery tab: list, filter, preview images/strips/scores, and reload parameters."""

from __future__ import annotations

from typing import Any, Literal, cast

import gradio as gr

from daedalus.runs import RunRecord, filter_runs, list_runs
from daedalus.ui.presenter import (
    BENCHMARK_DETAIL_HEADERS,
    BENCHMARK_SUMMARY_HEADERS,
    build_gallery_preview,
    build_run_choices,
    extract_reloaded_params,
    find_run_by_key,
    render_reloaded_params_html,
    resolution_to_preset_label,
    run_record_key,
)
from daedalus.ui.records import ReloadedRunParams, StudioConfig
from daedalus.ui.tabs.compare import CompareControls

OriginFilter = Literal["all", "local", "showcase"]
KindFilter = Literal["all", "comparison", "benchmark", "ddpm"]


def _load_filtered_runs(
    config: StudioConfig,
    *,
    origin: str = "all",
    kind: str = "all",
    query: str = "",
) -> tuple[RunRecord, ...]:
    all_runs = list_runs(runs_dir=config.runs_dir, showcase_dir=config.showcase_dir)
    origin_lit = cast(OriginFilter, origin if origin in ("all", "local", "showcase") else "all")
    kind_lit = cast(
        KindFilter,
        kind if kind in ("all", "comparison", "benchmark", "ddpm") else "all",
    )
    return filter_runs(all_runs, origin=origin_lit, kind=kind_lit, query=query)


def _preview_outputs_for_record(record: RunRecord | None) -> tuple[Any, ...]:
    preview = build_gallery_preview(record)
    return (
        preview.header_html,
        preview.meta_html,
        list(preview.slot_gallery_items),
        gr.update(value=list(preview.strip_gallery_items), visible=preview.has_strips),
        gr.update(visible=preview.has_benchmark),
        [list(row) for row in preview.benchmark_summary_rows],
        [list(row) for row in preview.benchmark_detail_rows],
        preview.details_markdown,
        preview.manifest_json,
    )


def _format_count_status(filtered: tuple[RunRecord, ...], total: tuple[RunRecord, ...]) -> str:
    local_count = sum(1 for r in filtered if r.origin == "local")
    showcase_count = sum(1 for r in filtered if r.origin == "showcase")
    return (
        f'<div class="daedalus-count-status">'
        f"Showing <strong>{len(filtered)}</strong> of <strong>{len(total)}</strong> Runs "
        f"({local_count} Local · {showcase_count} Showcase)"
        f"</div>"
    )


def build_runs_gallery_tab(
    config: StudioConfig,
    *,
    compare_controls: CompareControls,
    reloaded_params_state: gr.State,
) -> None:
    """Build the fully interactive offline Runs Gallery tab."""
    all_initial = list_runs(runs_dir=config.runs_dir, showcase_dir=config.showcase_dir)
    initial_runs = all_initial
    initial_choices = build_run_choices(initial_runs)
    initial_key = run_record_key(initial_runs[0]) if initial_runs else None
    initial_record = initial_runs[0] if initial_runs else None
    initial_preview = build_gallery_preview(initial_record)

    with gr.Row(elem_classes=["daedalus-studio-row"], elem_id="gallery-layout"):
        # Left 30% control rail
        with gr.Column(scale=3, elem_classes=["daedalus-rail"], elem_id="gallery-control-rail"):
            with gr.Row():
                origin_filter = gr.Radio(
                    label="Source",
                    choices=[("All", "all"), ("Local", "local"), ("Showcase", "showcase")],
                    value="all",
                    elem_id="gallery-filter-origin",
                )
            kind_filter = gr.Radio(
                label="Run Kind",
                choices=[
                    ("All", "all"),
                    ("Comparison", "comparison"),
                    ("Benchmark", "benchmark"),
                    ("DDPM", "ddpm"),
                ],
                value="all",
                elem_id="gallery-filter-kind",
            )
            search_query = gr.Textbox(
                label="Search Runs",
                placeholder="Filter by title, prompt, slot, or run ID...",
                value="",
                elem_id="gallery-filter-search",
            )
            with gr.Row():
                refresh_btn = gr.Button(
                    "Refresh Runs",
                    variant="secondary",
                    elem_id="gallery-refresh-btn",
                )
                reload_btn = gr.Button(
                    "Reload Parameters",
                    variant="primary",
                    elem_id="gallery-reload-params-btn",
                )

            count_status = gr.HTML(
                value=_format_count_status(initial_runs, all_initial),
                elem_id="gallery-count-status",
            )

            run_selector = gr.Dropdown(
                label="Saved Runs (Newest First)",
                choices=initial_choices,
                value=initial_key,
                interactive=True,
                elem_id="gallery-run-select",
            )

            run_meta_html = gr.HTML(
                value=initial_preview.meta_html,
                elem_id="gallery-run-meta",
            )

            reloaded_panel = gr.HTML(
                value=render_reloaded_params_html(None),
                elem_id="gallery-reloaded-panel",
            )

        # Right 70% visual canvas
        with gr.Column(scale=7, elem_classes=["daedalus-canvas"], elem_id="gallery-visual-canvas"):
            canvas_header = gr.HTML(
                value=initial_preview.header_html,
                elem_id="gallery-canvas-header",
            )

            slot_gallery = gr.Gallery(
                label="Slot Outputs",
                value=list(initial_preview.slot_gallery_items),
                columns=2,
                object_fit="contain",
                height="auto",
                elem_id="gallery-slot-images",
            )

            strip_gallery = gr.Gallery(
                label="Denoising Progression Strips",
                value=list(initial_preview.strip_gallery_items),
                columns=2,
                object_fit="contain",
                height="auto",
                visible=initial_preview.has_strips,
                elem_id="gallery-denoising-strips",
            )

            with gr.Column(
                visible=initial_preview.has_benchmark,
                elem_id="gallery-benchmark-section",
            ) as benchmark_section:
                benchmark_summary_table = gr.Dataframe(
                    label="Benchmark Slot Summary (CLIP Alignment & Style Similarity)",
                    headers=BENCHMARK_SUMMARY_HEADERS,
                    value=[list(row) for row in initial_preview.benchmark_summary_rows],
                    interactive=False,
                    wrap=True,
                    column_widths=["28%", "28%", "28%", "16%"],
                    elem_id="gallery-benchmark-summary-table",
                )
                benchmark_detail_table = gr.Dataframe(
                    label="Per-Prompt Benchmark Scores",
                    headers=BENCHMARK_DETAIL_HEADERS,
                    value=[list(row) for row in initial_preview.benchmark_detail_rows],
                    interactive=False,
                    wrap=True,
                    column_widths=["14%", "18%", "11%", "11%", "46%"],
                    elem_id="gallery-benchmark-detail-table",
                )

            with gr.Accordion(
                "Run Details, Blind Mode & Manifest JSON",
                open=False,
                elem_id="gallery-manifest-accordion",
            ):
                details_md = gr.Markdown(
                    value=initial_preview.details_markdown,
                    elem_id="gallery-details-markdown",
                )
                manifest_code = gr.Code(
                    label="manifest.json",
                    language="json",
                    value=initial_preview.manifest_json,
                    interactive=False,
                    lines=14,
                    elem_id="gallery-manifest-json",
                )

    preview_outputs = [
        canvas_header,
        run_meta_html,
        slot_gallery,
        strip_gallery,
        benchmark_section,
        benchmark_summary_table,
        benchmark_detail_table,
        details_md,
        manifest_code,
    ]

    def _apply_filter(
        origin: str,
        kind: str,
        query: str,
        current_key: str | None,
        *,
        prefer_newest: bool,
    ) -> tuple[Any, ...]:
        all_runs = list_runs(runs_dir=config.runs_dir, showcase_dir=config.showcase_dir)
        origin_lit = cast(OriginFilter, origin if origin in ("all", "local", "showcase") else "all")
        kind_lit = cast(
            KindFilter,
            kind if kind in ("all", "comparison", "benchmark", "ddpm") else "all",
        )
        filtered = filter_runs(all_runs, origin=origin_lit, kind=kind_lit, query=query)
        choices = build_run_choices(filtered)
        selected = None if prefer_newest else find_run_by_key(filtered, current_key)
        if selected is None and filtered:
            selected = filtered[0]
        next_key = run_record_key(selected) if selected is not None else None
        return (
            _format_count_status(filtered, all_runs),
            gr.update(choices=choices, value=next_key),
            *_preview_outputs_for_record(selected),
        )

    def _on_filter(
        origin: str,
        kind: str,
        query: str,
        current_key: str | None,
    ) -> tuple[Any, ...]:
        return _apply_filter(origin, kind, query, current_key, prefer_newest=False)

    def _on_refresh(
        origin: str,
        kind: str,
        query: str,
        current_key: str | None,
    ) -> tuple[Any, ...]:
        return _apply_filter(origin, kind, query, current_key, prefer_newest=True)

    def _on_select_run(
        selected_key: str | None,
        origin: str,
        kind: str,
        query: str,
    ) -> tuple[Any, ...]:
        filtered = _load_filtered_runs(config, origin=origin, kind=kind, query=query)
        record = find_run_by_key(filtered, selected_key)
        return _preview_outputs_for_record(record)

    def _on_reload_params(
        selected_key: str | None,
        origin: str,
        kind: str,
        query: str,
        previous_state: ReloadedRunParams | None,
    ) -> tuple[Any, ...]:
        filtered = _load_filtered_runs(config, origin=origin, kind=kind, query=query)
        record = find_run_by_key(filtered, selected_key)
        if record is None:
            return (
                previous_state,
                render_reloaded_params_html(previous_state),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
            )
        reloaded = extract_reloaded_params(record)
        return (
            reloaded,
            render_reloaded_params_html(reloaded),
            reloaded.prompt,
            reloaded.negative_prompt,
            reloaded.seed,
            reloaded.steps,
            reloaded.guidance_scale,
            resolution_to_preset_label(reloaded.resolution),
            reloaded.capture_strip,
        )

    filter_inputs = [origin_filter, kind_filter, search_query, run_selector]
    filter_outputs = [count_status, run_selector, *preview_outputs]

    origin_filter.change(_on_filter, inputs=filter_inputs, outputs=filter_outputs)
    kind_filter.change(_on_filter, inputs=filter_inputs, outputs=filter_outputs)
    search_query.submit(_on_filter, inputs=filter_inputs, outputs=filter_outputs)
    search_query.change(_on_filter, inputs=filter_inputs, outputs=filter_outputs)
    refresh_btn.click(_on_refresh, inputs=filter_inputs, outputs=filter_outputs)

    run_selector.change(
        _on_select_run,
        inputs=[run_selector, origin_filter, kind_filter, search_query],
        outputs=preview_outputs,
    )

    reload_btn.click(
        _on_reload_params,
        inputs=[run_selector, origin_filter, kind_filter, search_query, reloaded_params_state],
        outputs=[
            reloaded_params_state,
            reloaded_panel,
            compare_controls.prompt,
            compare_controls.negative_prompt,
            compare_controls.seed,
            compare_controls.steps,
            compare_controls.guidance_scale,
            compare_controls.resolution,
            compare_controls.capture_strip,
        ],
    )
