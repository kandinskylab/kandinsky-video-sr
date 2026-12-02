"""``torch.compile`` for the tiled KVAE kernels, switchable per process.

Compiling the kernels makes every decode faster, but the first call of each
tile shape compiles for minutes. ``set_split_compile(False)`` keeps them eager,
which suits a process that upscales a single clip. The choice is read on every
call, so it may be made after the module is imported; ``torch.compile`` itself
compiles nothing until a compiled kernel first runs.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import torch


class SplitCompileState:
    """Whether the tiled KVAE kernels run compiled; one switch for the whole process."""

    enabled = True


def set_split_compile(enabled: bool) -> None:
    """Run the tiled KVAE kernels compiled (``True``, the default) or eager (``False``)."""
    SplitCompileState.enabled = enabled


def split_compile(function: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a kernel so it runs through a dynamic-shape ``torch.compile`` while compilation is enabled."""
    compiled = torch.compile(function, dynamic=True, fullgraph=False)

    @functools.wraps(function)
    def dispatch(*args: Any, **kwargs: Any) -> Any:
        return (compiled if SplitCompileState.enabled else function)(*args, **kwargs)

    return dispatch
