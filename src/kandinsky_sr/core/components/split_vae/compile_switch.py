"""``torch.compile`` for the tiled KVAE kernels, switchable per call.

Compiling the kernels makes every decode faster, but the first call of each
tile shape compiles for minutes. Inside ``split_compile_mode(False)`` they run
eagerly, which suits a process that upscales a single clip. Each ``SplitSRVAE``
enters the mode it was built with around its own encode and decode, so two
VAEs built with different choices in one process keep their own. Outside any
mode the kernels run compiled.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import torch


class SplitCompileState:
    """Whether the tiled KVAE kernels run compiled right now; set by :func:`split_compile_mode`."""

    enabled = True


@contextmanager
def split_compile_mode(enabled: bool) -> Iterator[None]:
    """Run the tiled KVAE kernels compiled (``True``) or eager (``False``) inside the block.

    Args:
        enabled: Whether the kernels called inside the block go through ``torch.compile``.
    """
    previous = SplitCompileState.enabled
    SplitCompileState.enabled = enabled
    try:
        yield
    finally:
        SplitCompileState.enabled = previous


def split_compile(function: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a kernel so it runs through a dynamic-shape ``torch.compile`` while compilation is enabled."""
    compiled = torch.compile(function, dynamic=True, fullgraph=False)

    @functools.wraps(function)
    def dispatch(*args: Any, **kwargs: Any) -> Any:
        return (compiled if SplitCompileState.enabled else function)(*args, **kwargs)

    return dispatch
