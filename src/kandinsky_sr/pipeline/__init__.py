"""Standalone LU + DiT tiled super-resolution inference."""

from __future__ import annotations

from importlib.metadata import version

from .factory import load_sr_pipeline

__version__ = version("kandinsky-6-sr")

__all__ = ["load_sr_pipeline"]
