"""Mock-backed vehicle interaction module."""

from .api import router
from .app import app

__all__ = ["app", "router"]
