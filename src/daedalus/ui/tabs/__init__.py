"""Modular Gradio tab builders for Daedalus Studio."""

from daedalus.ui.tabs.benchmark import build_benchmark_tab
from daedalus.ui.tabs.compare import CompareControls, build_compare_tab
from daedalus.ui.tabs.header import HeaderComponents, build_studio_header
from daedalus.ui.tabs.runs_gallery import build_runs_gallery_tab
from daedalus.ui.tabs.scratch_ddpm import build_scratch_ddpm_tab

__all__ = [
    "CompareControls",
    "HeaderComponents",
    "build_benchmark_tab",
    "build_compare_tab",
    "build_runs_gallery_tab",
    "build_scratch_ddpm_tab",
    "build_studio_header",
]
