"""Dark-slate studio theme, CSS layout rules, and dark-mode enforcement for Gradio 6."""

from __future__ import annotations

import gradio as gr


def build_studio_theme() -> gr.themes.Base:
    """Build the dark-slate InvokeAI/SwarmUI/Odysseus-inspired Gradio theme."""
    return gr.themes.Base(
        primary_hue=gr.themes.colors.indigo,
        secondary_hue=gr.themes.colors.sky,
        neutral_hue=gr.themes.colors.slate,
        font=("Inter", "ui-sans-serif", "system-ui", "sans-serif"),
        font_mono=("JetBrains Mono", "ui-monospace", "SFMono-Regular", "monospace"),
    ).set(
        body_background_fill="#0b0f17",
        body_background_fill_dark="#0b0f17",
        body_text_color="#e2e8f0",
        body_text_color_dark="#e2e8f0",
        body_text_color_subdued="#94a3b8",
        body_text_color_subdued_dark="#94a3b8",
        background_fill_primary="#111827",
        background_fill_primary_dark="#111827",
        background_fill_secondary="#151d2e",
        background_fill_secondary_dark="#151d2e",
        block_background_fill="#131b2b",
        block_background_fill_dark="#131b2b",
        block_border_color="#243147",
        block_border_color_dark="#243147",
        block_label_background_fill="#182235",
        block_label_background_fill_dark="#182235",
        block_label_text_color="#cbd5e1",
        block_label_text_color_dark="#cbd5e1",
        block_title_text_color="#f1f5f9",
        block_title_text_color_dark="#f1f5f9",
        border_color_primary="#26334a",
        border_color_primary_dark="#26334a",
        border_color_accent="#4f46e5",
        border_color_accent_dark="#6366f1",
        input_background_fill="#0f172a",
        input_background_fill_dark="#0f172a",
        input_border_color="#2a3954",
        input_border_color_dark="#2a3954",
        input_placeholder_color="#64748b",
        input_placeholder_color_dark="#64748b",
        button_primary_background_fill="#4f46e5",
        button_primary_background_fill_dark="#4f46e5",
        button_primary_background_fill_hover="#6366f1",
        button_primary_background_fill_hover_dark="#6366f1",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#ffffff",
        button_secondary_background_fill="#1e293b",
        button_secondary_background_fill_dark="#1e293b",
        button_secondary_background_fill_hover="#28364d",
        button_secondary_background_fill_hover_dark="#28364d",
        button_secondary_text_color="#e2e8f0",
        button_secondary_text_color_dark="#e2e8f0",
        table_even_background_fill="#111827",
        table_even_background_fill_dark="#111827",
        table_odd_background_fill="#151e30",
        table_odd_background_fill_dark="#151e30",
        table_border_color="#243147",
        table_border_color_dark="#243147",
    )


FORCE_DARK_JS = """
() => {
  document.documentElement.classList.add("dark");
  document.body.classList.add("dark");
}
"""


STUDIO_CSS = """
:root, .dark {
  color-scheme: dark;
  --daedalus-bg: #0b0f17;
  --daedalus-surface: #131b2b;
  --daedalus-surface-elevated: #1a2438;
  --daedalus-border: #243147;
  --daedalus-text: #f1f5f9;
  --daedalus-muted: #94a3b8;
  --daedalus-accent: #6366f1;
}

body, .gradio-container {
  background: var(--daedalus-bg) !important;
  color: var(--daedalus-text) !important;
  max-width: 100% !important;
  padding: 12px 18px 24px 18px !important;
}

/* Compact top Worker Pool header bar */
.daedalus-header-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 10px 16px;
  background: linear-gradient(135deg, #111827 0%, #162033 100%);
  border: 1px solid var(--daedalus-border);
  border-radius: 10px;
  margin-bottom: 6px;
}

.daedalus-brand {
  display: flex;
  align-items: center;
  gap: 12px;
}

.daedalus-brand-mark {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 34px;
  height: 34px;
  border-radius: 8px;
  background: rgba(99, 102, 241, 0.18);
  border: 1px solid rgba(99, 102, 241, 0.45);
  color: #818cf8;
  font-size: 18px;
  font-weight: 700;
}

.daedalus-brand-title {
  font-size: 16px;
  font-weight: 700;
  letter-spacing: -0.01em;
  color: #f8fafc;
  line-height: 1.2;
}

.daedalus-brand-sub {
  font-size: 12px;
  color: var(--daedalus-muted);
  line-height: 1.25;
}

.daedalus-header-right {
  display: flex;
  align-items: center;
  gap: 14px;
  flex-wrap: wrap;
}

.daedalus-header-counts {
  font-size: 12px;
  color: var(--daedalus-muted);
  display: flex;
  align-items: center;
  gap: 6px;
}

.daedalus-sep {
  color: #475569;
}

.daedalus-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 5px 12px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.01em;
  border: 1px solid transparent;
}

.daedalus-pill-dot {
  width: 8px;
  height: 8px;
  border-radius: 999px;
  display: inline-block;
}

.daedalus-pill-local_cpu {
  background: rgba(148, 163, 184, 0.14);
  border-color: rgba(148, 163, 184, 0.35);
  color: #cbd5e1;
}
.daedalus-pill-local_cpu .daedalus-pill-dot { background: #94a3b8; }

.daedalus-pill-mock {
  background: rgba(245, 158, 11, 0.14);
  border-color: rgba(245, 158, 11, 0.45);
  color: #fcd34d;
}
.daedalus-pill-mock .daedalus-pill-dot { background: #f59e0b; }

.daedalus-pill-connected, .daedalus-pill-local_gpu {
  background: rgba(16, 185, 129, 0.14);
  border-color: rgba(16, 185, 129, 0.45);
  color: #6ee7b7;
}
.daedalus-pill-connected .daedalus-pill-dot,
.daedalus-pill-local_gpu .daedalus-pill-dot { background: #10b981; }

/* 30/70 Studio two-column split */
.daedalus-studio-row {
  gap: 16px !important;
  align-items: flex-start !important;
}

.daedalus-rail {
  flex: 3 1 320px !important;
  min-width: 300px !important;
  background: var(--daedalus-surface);
  border: 1px solid var(--daedalus-border);
  border-radius: 10px;
  padding: 14px !important;
}

.daedalus-canvas {
  flex: 7 1 640px !important;
  min-width: 0 !important;
  background: var(--daedalus-surface);
  border: 1px solid var(--daedalus-border);
  border-radius: 10px;
  padding: 16px !important;
}

/* Gallery canvas header & metadata cards */
.daedalus-canvas-header-card {
  background: var(--daedalus-surface-elevated);
  border: 1px solid var(--daedalus-border);
  border-radius: 10px;
  padding: 14px 16px;
}

.daedalus-canvas-header-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  margin-bottom: 8px;
}

.daedalus-run-title {
  margin: 0 !important;
  font-size: 18px !important;
  font-weight: 700 !important;
  color: #f8fafc !important;
}

.daedalus-badge-row {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}

.daedalus-badge {
  font-size: 11px;
  font-weight: 600;
  padding: 3px 8px;
  border-radius: 6px;
  letter-spacing: 0.02em;
}

.daedalus-badge-showcase {
  background: rgba(56, 189, 248, 0.16);
  color: #7dd3fc;
  border: 1px solid rgba(56, 189, 248, 0.35);
}

.daedalus-badge-local {
  background: rgba(99, 102, 241, 0.16);
  color: #a5b4fc;
  border: 1px solid rgba(99, 102, 241, 0.35);
}

.daedalus-badge-kind {
  background: rgba(148, 163, 184, 0.14);
  color: #cbd5e1;
  border: 1px solid rgba(148, 163, 184, 0.3);
}

.daedalus-badge-mode {
  background: rgba(15, 23, 42, 0.7);
  color: #94a3b8;
  border: 1px solid #334155;
}

.daedalus-badge-blind {
  background: rgba(168, 85, 247, 0.16);
  color: #d8b4fe;
  border: 1px solid rgba(168, 85, 247, 0.4);
}

.daedalus-run-prompt {
  font-size: 14px;
  color: #e2e8f0;
  line-height: 1.5;
  margin-bottom: 10px;
}

.daedalus-param-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.daedalus-chip {
  font-size: 12px;
  color: #94a3b8;
  background: #0f172a;
  border: 1px solid #243147;
  padding: 3px 9px;
  border-radius: 6px;
}

.daedalus-chip strong {
  color: #f1f5f9;
}

.daedalus-meta-card {
  background: #0f172a;
  border: 1px solid var(--daedalus-border);
  border-radius: 8px;
  padding: 10px 12px;
  display: flex;
  flex-direction: column;
  gap: 6px;
  font-size: 12px;
}

.daedalus-meta-row {
  display: flex;
  justify-content: space-between;
  gap: 10px;
  color: var(--daedalus-muted);
}

.daedalus-meta-row > span:first-child {
  white-space: nowrap;
  flex-shrink: 0;
}

.daedalus-meta-row code, .daedalus-meta-row span:last-child {
  color: #e2e8f0;
  text-align: right;
  word-break: break-all;
}

.daedalus-reloaded-card {
  border-radius: 8px;
  padding: 11px 12px;
  border: 1px solid var(--daedalus-border);
  background: #0f172a;
  font-size: 12px;
}

.daedalus-reloaded-active {
  border-color: rgba(16, 185, 129, 0.55);
  background: rgba(16, 185, 129, 0.08);
}

.daedalus-reloaded-title {
  font-weight: 700;
  font-size: 13px;
  color: #f8fafc;
  margin-bottom: 4px;
}

.daedalus-reloaded-active .daedalus-reloaded-title {
  color: #6ee7b7;
}

.daedalus-reloaded-sub {
  font-size: 11px;
  color: var(--daedalus-muted);
  margin-bottom: 8px;
}

.daedalus-reloaded-empty {
  color: var(--daedalus-muted);
  line-height: 1.45;
}

.daedalus-reloaded-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 6px 10px;
}

.daedalus-reloaded-grid > div {
  display: flex;
  flex-direction: column;
  gap: 1px;
}

.daedalus-reloaded-grid > div:first-child,
.daedalus-reloaded-grid > div:nth-child(2),
.daedalus-reloaded-grid > div:last-child {
  grid-column: 1 / -1;
}

.daedalus-reloaded-grid span {
  font-size: 10px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: #94a3b8;
}

.daedalus-reloaded-grid strong {
  font-size: 12px;
  color: #f1f5f9;
  font-weight: 500;
  word-break: break-word;
}

.daedalus-empty-card, .daedalus-placeholder-card {
  background: #0f172a;
  border: 1px dashed #334155;
  border-radius: 10px;
  padding: 28px 24px;
  text-align: center;
}

.daedalus-empty-title, .daedalus-placeholder-title {
  font-size: 16px;
  font-weight: 600;
  color: #f1f5f9;
  margin-bottom: 8px;
}

.daedalus-empty-body, .daedalus-placeholder-body {
  font-size: 13px;
  color: var(--daedalus-muted);
  max-width: 560px;
  margin: 0 auto;
  line-height: 1.55;
}

.daedalus-meta-empty {
  font-size: 12px;
  color: var(--daedalus-muted);
  padding: 8px 4px;
}

.daedalus-count-status {
  font-size: 12px;
  color: #94a3b8;
  padding: 2px 2px 0 2px;
}

.daedalus-count-status strong {
  color: #e2e8f0;
}

/* Prevent dropdown text from colliding with chevron inside compact 30% rail */
.daedalus-rail input[role="listbox"],
.daedalus-rail .wrap-inner input {
  padding-right: 30px !important;
  text-overflow: ellipsis !important;
}

/* Remove redundant inner form border inside styled rail */
.daedalus-rail > .form {
  border: none !important;
  background: transparent !important;
  box-shadow: none !important;
}

/* Keep Gallery Slot Outputs and wide Denoising Strips cleanly visible without clipping */
#gallery-slot-images .thumbnail-item,
#gallery-slot-images button.thumbnail-item {
  aspect-ratio: 1 / 1 !important;
  max-height: 360px !important;
}

#gallery-slot-images .caption-label,
#gallery-denoising-strips .caption-label {
  background: rgba(11, 15, 23, 0.86) !important;
  color: #e2e8f0 !important;
  font-size: 12px !important;
  padding: 6px 8px !important;
}

#gallery-denoising-strips {
  min-height: 0 !important;
  height: auto !important;
}

#gallery-denoising-strips .grid-wrap {
  min-height: 0 !important;
  height: auto !important;
  padding-top: 30px !important;
  padding-bottom: 8px !important;
}

#gallery-denoising-strips .thumbnail-item,
#gallery-denoising-strips button.thumbnail-item {
  aspect-ratio: auto !important;
  height: auto !important;
  min-height: 96px !important;
  padding-bottom: 28px !important;
}

#gallery-denoising-strips img {
  width: 100% !important;
  height: auto !important;
  max-height: 150px !important;
  object-fit: contain !important;
}

/* Strip Gradio default excess spacing around HTML blocks */
#studio-header,
#gallery-canvas-header,
#gallery-run-meta,
#gallery-reloaded-panel,
#gallery-count-status {
  border: none !important;
  background: transparent !important;
  padding: 0 !important;
  box-shadow: none !important;
}

footer {
  display: none !important;
}
"""
