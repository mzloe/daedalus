"""Feature routers mounted into the Daedalus Studio FastAPI application."""

from daedalus.ui.routers.compare import create_compare_router

__all__ = ["create_compare_router"]
