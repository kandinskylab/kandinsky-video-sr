"""Standalone LU + DiT tiled super-resolution inference."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from .factory import load_sr_pipeline

try:
    __version__ = version("kandinsky-6-sr")
except PackageNotFoundError:  # running from a source tree without an installed distribution
    __version__ = "0+unknown"

__all__ = ["load_sr_pipeline"]
