"""``kandinsky_sr.pipeline.__version__`` without installed package metadata.

What & why: the version comes from the installed distribution. Running from a
source tree (``PYTHONPATH=src``) or a vendored copy has no metadata, and the
package must still import instead of raising ``PackageNotFoundError``.
How: the package module is reloaded while ``importlib.metadata.version`` is
patched to raise, then reloaded again once the patch is undone.
Corner cases: the installed case keeps the real version.
"""

from __future__ import annotations

import importlib
import importlib.metadata

import pytest

import kandinsky_sr.pipeline as pipeline_package


def test_version_comes_from_the_installed_package() -> None:
    assert pipeline_package.__version__ == importlib.metadata.version("kandinsky-6-sr")


def test_source_tree_without_metadata_still_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(importlib.metadata, "version", missing)
            fallback = importlib.reload(pipeline_package).__version__
    finally:
        importlib.reload(pipeline_package)

    assert fallback == "0+unknown"
    assert pipeline_package.__version__ == importlib.metadata.version("kandinsky-6-sr")
