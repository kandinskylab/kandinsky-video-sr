"""Find the child modules a model's ``forward`` never runs, by watching one call.

Checkpoints sometimes declare modules that inference never reaches (the x2
latent upscaler stores the x4 backbone it was initialized from). Running the
model once, typically on a ``meta``-device replica, shows which direct children
are used; the others can be freed without changing any output.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn


def called_children(model: nn.Module, run: Callable[[], object]) -> set[str]:
    """Names of ``model``'s direct children with any module running during ``run()``.

    Containers such as ``nn.ModuleList`` are iterated, never called, so a child
    counts as used when any module inside it runs. A module registered under
    several names marks every child that holds it.

    Args:
        model: The module whose children are watched.
        run: Calls ``model`` (or a method using it) once.
    """
    called: set[str] = set()

    def marker(child: str) -> Callable[..., None]:
        return lambda _module, _args: called.add(child)

    handles = [
        module.register_forward_pre_hook(marker(name.split(".")[0]))
        for name, module in model.named_modules(remove_duplicate=False)
        if name
    ]
    try:
        with torch.no_grad():
            run()
    finally:
        for handle in handles:
            handle.remove()
    return called


def unused_children(model: nn.Module, run: Callable[[], object]) -> list[str]:
    """Names of ``model``'s direct children that never run during ``run()``."""
    called = called_children(model, run)
    return [name for name, _ in model.named_children() if name not in called]
