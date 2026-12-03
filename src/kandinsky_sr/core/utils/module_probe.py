"""Find the child modules a model's ``forward`` never runs, by watching one call.

Checkpoints sometimes declare modules that inference never reaches (the x2
latent upscaler stores the x4 backbone it was initialized from). Running the
model once, typically on a ``meta``-device replica, shows which direct children
are used; the others can be freed without changing any output. Freeing is
only a memory saving, so a probe that cannot run reports nothing unused.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from loguru import logger
from torch import nn

# Small enough to cost nothing, large enough for every stage of the released
# upscaler layouts to run on ``meta``.
PROBE_FRAMES = 2
PROBE_SIZE = 8


def meta_probe_latents(in_channels: int) -> torch.Tensor:
    """A tiny ``[1, C, T, H, W]`` latent clip on ``meta`` to run a latent upscaler through without memory."""
    return torch.empty(1, in_channels, PROBE_FRAMES, PROBE_SIZE, PROBE_SIZE, device="meta")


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
    """Names of ``model``'s direct children that never run during ``run()``.

    A ``run()`` that raises (an op without a ``meta`` kernel, a CUDA-only
    attention backend, a kernel larger than the probe) reports no children, so
    the caller keeps the whole model instead of failing to load it.
    """
    try:
        called = called_children(model, run)
    except Exception as error:  # freeing is only a memory saving, never worth a failed load
        logger.warning("{}: probe forward failed, keeping every module: {}", type(model).__name__, error)
        return []
    return [name for name, _ in model.named_children() if name not in called]
