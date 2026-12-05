"""Domain exceptions for Stage 2 SDXL Style Adapter preparation and training."""

from __future__ import annotations


class LoraPipelineError(RuntimeError):
    """Base error raised when Stage 2 LoRA dataset, centroid, or training work fails."""


class DataDragonParseError(ValueError):
    """Raised when a Riot Data Dragon champion metadata payload is malformed."""


class SplashImageNotFoundError(LoraPipelineError):
    """Raised when Riot Data Dragon CDN returns HTTP 403/404 for an unavailable splash key."""


class MissingGpuDependenciesError(LoraPipelineError):
    """Raised when an operation requires optional `[gpu]` packages not installed locally."""

    def __init__(self, missing_packages: tuple[str, ...], *, action: str) -> None:
        self.missing_packages = missing_packages
        self.action = action
        pkg_list = ", ".join(missing_packages)
        super().__init__(
            f"Cannot {action}: missing optional GPU dependencies ({pkg_list}). "
            "Install them in a GPU environment with `uv sync --extra gpu` "
            "or `pip install -e '.[gpu]'`."
        )
