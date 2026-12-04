"""Pure presentation and formatting functions for the Daedalus Studio UI."""

from __future__ import annotations

import html
import json
from collections.abc import Sequence

from daedalus.runs import (
    RunRecord,
    RunSlotOutput,
    manifest_to_dict,
    resolve_run_asset,
)
from daedalus.ui.records import (
    ExecutionMode,
    ReloadedRunParams,
    RunGalleryPreview,
    WorkerPoolStatus,
)

BENCHMARK_SUMMARY_HEADERS: list[str] = [
    "Slot",
    "CLIP Text (mean ± std)",
    "CLIP Style (mean ± std)",
    "Samples (n)",
]

BENCHMARK_DETAIL_HEADERS: list[str] = [
    "Prompt ID",
    "Slot",
    "CLIP Text",
    "CLIP Style",
    "Prompt",
]


def resolve_worker_status(mode: ExecutionMode) -> WorkerPoolStatus:
    """Map the active CLI execution mode to its compact header status pill."""
    if mode == "mock":
        return WorkerPoolStatus(
            kind="mock",
            label="Mock",
            detail="Deterministic zero-GPU mode active — instant local feedback",
            active_workers=0,
        )
    if mode == "remote":
        return WorkerPoolStatus(
            kind="connected",
            label="Connected",
            detail="Remote GPU Worker Pool configured for per-Slot HTTP dispatch",
            active_workers=1,
        )
    if mode == "gpu":
        return WorkerPoolStatus(
            kind="local_gpu",
            label="Local GPU",
            detail="Local CUDA execution selected",
            active_workers=1,
        )
    return WorkerPoolStatus(
        kind="local_cpu",
        label="Local CPU",
        detail=(
            "Offline-ready - Scratch DDPM & Runs Gallery active; "
            "connect a Colab Worker for SDXL"
        ),
        active_workers=0,
    )


def render_header_html(
    status: WorkerPoolStatus,
    *,
    runs_count: int,
    showcase_count: int,
    base_model_count: int,
    adapter_count: int,
    checkpoint_count: int,
) -> str:
    """Render the compact top Studio header bar with Worker Pool status pill."""
    pill_class = f"daedalus-pill daedalus-pill-{status.kind}"
    safe_label = html.escape(status.label)
    safe_detail = html.escape(status.detail)
    return f"""
<div class="daedalus-header-bar">
  <div class="daedalus-brand">
    <span class="daedalus-brand-mark">◈</span>
    <div>
      <div class="daedalus-brand-title">Daedalus Studio</div>
      <div class="daedalus-brand-sub">
        2D Diffusion Training, Comparison &amp; Benchmark Workbench
      </div>
    </div>
  </div>
  <div class="daedalus-header-right">
    <div class="daedalus-header-counts" title="Loaded registry &amp; persisted runs">
      <span>{base_model_count} Base</span>
      <span class="daedalus-sep">·</span>
      <span>{adapter_count} Adapters</span>
      <span class="daedalus-sep">·</span>
      <span>{checkpoint_count} Scratch</span>
      <span class="daedalus-sep">·</span>
      <span>{runs_count} Runs ({showcase_count} Showcase)</span>
    </div>
    <div class="{pill_class}" title="{safe_detail}" data-worker-status="{status.kind}">
      <span class="daedalus-pill-dot"></span>
      <span>{safe_label}</span>
    </div>
  </div>
</div>
""".strip()


def format_run_choice_label(record: RunRecord) -> str:
    """Format a RunRecord into a concise, scannable selector label."""
    origin_tag = "Showcase" if record.origin == "showcase" else "Local"
    kind_tag = record.manifest.kind.upper()
    return f"[{origin_tag}] {record.manifest.title} ({kind_tag})"


def build_run_choices(records: Sequence[RunRecord]) -> list[tuple[str, str]]:
    """Build (display_label, run_key) tuples for the Runs Gallery selector."""
    return [(format_run_choice_label(rec), run_record_key(rec)) for rec in records]


def run_record_key(record: RunRecord) -> str:
    """Return a unique, stable key identifying a Run across local and showcase directories."""
    return f"{record.origin}:{record.manifest.run_id}"


def find_run_by_key(records: Sequence[RunRecord], key: str | None) -> RunRecord | None:
    """Find the matching RunRecord by its stable run_record_key."""
    if not key:
        return None
    for rec in records:
        if run_record_key(rec) == key:
            return rec
    return None


def _format_slot_caption(slot_output: RunSlotOutput) -> str:
    slot = slot_output.slot
    parts: list[str] = [slot.label]
    if slot.scratch_checkpoint_id:
        parts.append(f"Scratch: {slot.scratch_checkpoint_id}")
    elif slot.adapters:
        adapter_str = ", ".join(f"{a.adapter_id}@{a.strength:.2f}" for a in slot.adapters)
        parts.append(adapter_str)
    elif slot.base_model_id:
        parts.append(f"Base: {slot.base_model_id}")

    if slot_output.elapsed_seconds is not None:
        parts.append(f"{slot_output.elapsed_seconds:.1f}s")
    if slot_output.error:
        parts.append(f"ERROR: {slot_output.error}")
    return " · ".join(parts)


def build_gallery_preview(record: RunRecord | None) -> RunGalleryPreview:
    """Build a pure preview view-model for a selected Run (or an empty state)."""
    if record is None:
        empty_header = """
<div class="daedalus-empty-card">
  <div class="daedalus-empty-title">No Runs Selected</div>
  <div class="daedalus-empty-body">
    No saved Runs match the current filters. Run a Comparison, Benchmark, or Scratch DDPM sample,
    or clear the active filters to inspect saved local and showcase Runs offline.
  </div>
</div>
""".strip()
        empty_meta = (
            '<div class="daedalus-meta-empty">Select a Run to inspect parameters and outputs.</div>'
        )
        return RunGalleryPreview(
            header_html=empty_header,
            meta_html=empty_meta,
            slot_gallery_items=(),
            strip_gallery_items=(),
            has_strips=False,
            benchmark_summary_rows=(),
            benchmark_detail_rows=(),
            has_benchmark=False,
            details_markdown="_No Run selected._",
            manifest_json="{}",
        )

    m = record.manifest
    p = m.parameters
    origin_cls = (
        "daedalus-badge-showcase" if record.origin == "showcase" else "daedalus-badge-local"
    )
    origin_text = "Showcase" if record.origin == "showcase" else "Local"
    safe_title = html.escape(m.title)
    safe_run_id = html.escape(m.run_id)
    safe_prompt = html.escape(p.prompt) if p.prompt else "(No prompt recorded)"
    safe_kind = html.escape(m.kind.upper())
    safe_mode = html.escape(p.execution_mode)
    safe_ts = html.escape(m.created_at)

    blind_badge = ""
    if m.blind_state is not None and m.blind_state.enabled:
        blind_label = (
            f"Blind Revealed · Winner: {html.escape(m.blind_state.winner_anonymous_label)}"
            if m.blind_state.revealed and m.blind_state.winner_anonymous_label
            else ("Blind Revealed" if m.blind_state.revealed else "Blind Active")
        )
        blind_badge = f'<span class="daedalus-badge daedalus-badge-blind">{blind_label}</span>'

    header_html = f"""
<div class="daedalus-canvas-header-card">
  <div class="daedalus-canvas-header-top">
    <h2 class="daedalus-run-title">{safe_title}</h2>
    <div class="daedalus-badge-row">
      <span class="daedalus-badge {origin_cls}">{origin_text}</span>
      <span class="daedalus-badge daedalus-badge-kind">{safe_kind}</span>
      <span class="daedalus-badge daedalus-badge-mode">{safe_mode}</span>
      {blind_badge}
    </div>
  </div>
  <div class="daedalus-run-prompt">{safe_prompt}</div>
  <div class="daedalus-param-chips">
    <span class="daedalus-chip">Seed: <strong>{p.seed}</strong></span>
    <span class="daedalus-chip">Steps: <strong>{p.steps}</strong></span>
    <span class="daedalus-chip">CFG: <strong>{p.guidance_scale:g}</strong></span>
    <span class="daedalus-chip">Res: <strong>{p.resolution}px</strong></span>
    <span class="daedalus-chip">Slots: <strong>{len(m.slots)}</strong></span>
  </div>
</div>
""".strip()

    strip_flag = "Yes" if p.capture_strip else "No"
    meta_html = f"""
<div class="daedalus-meta-card">
  <div class="daedalus-meta-row"><span>Run ID</span><code>{safe_run_id}</code></div>
  <div class="daedalus-meta-row"><span>Origin</span><span>{origin_text}</span></div>
  <div class="daedalus-meta-row"><span>Created</span><span>{safe_ts}</span></div>
  <div class="daedalus-meta-row"><span>Mode</span><span>{safe_mode}</span></div>
  <div class="daedalus-meta-row"><span>Denoising Strip</span><span>{strip_flag}</span></div>
</div>
""".strip()

    slot_items: list[tuple[str, str]] = []
    strip_items: list[tuple[str, str]] = []
    for slot_out in m.slots:
        img_path = resolve_run_asset(record, slot_out.image_relpath)
        if img_path.is_file():
            slot_items.append((str(img_path), _format_slot_caption(slot_out)))
        if slot_out.strip_relpath is not None:
            strip_path = resolve_run_asset(record, slot_out.strip_relpath)
            if strip_path.is_file():
                strip_items.append(
                    (str(strip_path), f"{slot_out.slot.label} · Denoising progression")
                )

    bench_summary_rows: list[tuple[object, ...]] = []
    bench_detail_rows: list[tuple[object, ...]] = []
    if m.benchmark is not None:
        for summary in m.benchmark.slot_summaries:
            text_val = f"{summary.mean_clip_text:.4f} ± {summary.std_clip_text:.4f}"
            if summary.mean_clip_style is not None and summary.std_clip_style is not None:
                style_val = f"{summary.mean_clip_style:.4f} ± {summary.std_clip_style:.4f}"
            else:
                style_val = "—"
            bench_summary_rows.append(
                (summary.slot_label, text_val, style_val, summary.sample_count)
            )
        for row in m.benchmark.rows:
            bench_detail_rows.append(
                (
                    row.prompt_id,
                    row.slot_label,
                    round(row.clip_text_score, 4),
                    "—" if row.clip_style_score is None else round(row.clip_style_score, 4),
                    row.prompt,
                )
            )

    details_lines = [
        f"### Run `{m.run_id}`",
        f"- **Directory:** `{record.root_dir}`",
        f"- **Prompt:** {p.prompt or '—'}",
        f"- **Negative Prompt:** {p.negative_prompt or '—'}",
    ]
    if p.extra:
        extras_str = ", ".join(f"`{k}={v}`" for k, v in p.extra)
        details_lines.append(f"- **Extra Parameters:** {extras_str}")
    if m.notes:
        details_lines.append(f"- **Notes:** {m.notes}")
    if m.slots:
        details_lines.append("\n#### Slots")
        for s_out in m.slots:
            caption = _format_slot_caption(s_out)
            details_lines.append(f"- **Slot {s_out.slot.slot_index}:** {caption}")
    if m.blind_state is not None and m.blind_state.enabled:
        bs = m.blind_state
        details_lines.append("\n#### Blind Mode")
        details_lines.append(f"- **Revealed:** `{bs.revealed}`")
        details_lines.append(f"- **Order:** `{list(bs.display_order)}`")
        details_lines.append(f"- **Anonymous Labels:** `{list(bs.anonymous_labels)}`")
        if bs.winner_anonymous_label is not None:
            details_lines.append(
                f"- **Winner Pick:** `{bs.winner_anonymous_label}` "
                f"(slot index `{bs.winner_slot_index}`)"
            )

    manifest_json = json.dumps(manifest_to_dict(m), indent=2)
    return RunGalleryPreview(
        header_html=header_html,
        meta_html=meta_html,
        slot_gallery_items=tuple(slot_items),
        strip_gallery_items=tuple(strip_items),
        has_strips=bool(strip_items),
        benchmark_summary_rows=tuple(bench_summary_rows),
        benchmark_detail_rows=tuple(bench_detail_rows),
        has_benchmark=bool(m.benchmark is not None and (bench_summary_rows or bench_detail_rows)),
        details_markdown="\n".join(details_lines),
        manifest_json=manifest_json,
    )


def extract_reloaded_params(record: RunRecord) -> ReloadedRunParams:
    """Extract immutable reloaded parameter payload from a persisted RunRecord."""
    m = record.manifest
    p = m.parameters
    return ReloadedRunParams(
        source_run_id=m.run_id,
        source_title=m.title,
        source_kind=m.kind,
        prompt=p.prompt,
        negative_prompt=p.negative_prompt,
        seed=p.seed,
        steps=p.steps,
        guidance_scale=p.guidance_scale,
        resolution=p.resolution,
        capture_strip=p.capture_strip,
        slot_labels=tuple(s.slot.label for s in m.slots),
    )


def render_reloaded_params_html(params: ReloadedRunParams | None) -> str:
    """Render the visible Reloaded Parameters inspector card."""
    if params is None:
        return """
<div class="daedalus-reloaded-card daedalus-reloaded-idle">
  <div class="daedalus-reloaded-title">Reloaded Parameters</div>
  <div class="daedalus-reloaded-empty">
    Click <strong>Reload Parameters</strong> to copy the selected Run's prompt, seed, steps,
    CFG scale, resolution, and strip toggle into active Studio state and Compare controls.
  </div>
</div>
""".strip()

    safe_title = html.escape(params.source_title)
    safe_id = html.escape(params.source_run_id)
    safe_prompt = html.escape(params.prompt) if params.prompt else "—"
    safe_neg = html.escape(params.negative_prompt) if params.negative_prompt else "—"
    safe_slots = html.escape(", ".join(params.slot_labels)) if params.slot_labels else "—"
    strip_state = "Enabled" if params.capture_strip else "Off"
    return f"""
<div class="daedalus-reloaded-card daedalus-reloaded-active" data-reloaded-run-id="{safe_id}">
  <div class="daedalus-reloaded-title">Parameters Reloaded from {safe_title}</div>
  <div class="daedalus-reloaded-sub">
    Synced to Compare controls &amp; Studio state · <code>{safe_id}</code>
  </div>
  <div class="daedalus-reloaded-grid">
    <div><span>Prompt</span><strong>{safe_prompt}</strong></div>
    <div><span>Negative</span><strong>{safe_neg}</strong></div>
    <div><span>Seed</span><strong>{params.seed}</strong></div>
    <div><span>Steps</span><strong>{params.steps}</strong></div>
    <div><span>CFG Scale</span><strong>{params.guidance_scale:g}</strong></div>
    <div><span>Resolution</span><strong>{params.resolution}px</strong></div>
    <div><span>Denoising Strip</span><strong>{strip_state}</strong></div>
    <div><span>Slots</span><strong>{safe_slots}</strong></div>
  </div>
</div>
""".strip()


def resolution_to_preset_label(resolution: int) -> str:
    """Map an integer pixel resolution to the Compare tab preset selector value."""
    if resolution <= 768:
        return "768px (Fast Preview)"
    return "1024px (High-Res)"
