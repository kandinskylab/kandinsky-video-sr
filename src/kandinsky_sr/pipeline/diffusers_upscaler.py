"""Free the latent-upscaler weights that the Diffusers ``Kandinsky6SRLatentUpscalerBank`` never runs.

The released x2 upscaler carries the full x4-style backbone (``input_proj``,
``pre_blocks``, ...) because training initialized its x2 tail from it; its
inference path is only ``mid_input_proj -> x2_branch``. Diffusers declares the
backbone so the checkpoint loads, which keeps ~2.7 GiB of bf16 weights in memory
for nothing. The unused modules are found by running ``forward`` on a meta-device
replica of the bank, so a module becomes "used" again by itself as soon as a
future Diffusers release wires it in.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from diffusers import Kandinsky6SRLatentUpscalerBank
from torch import nn

PROBE_FRAMES = 2
PROBE_SIZE = 8


def called_children(model: nn.Module, latents: torch.Tensor) -> set[str]:
    """Names of ``model``'s direct children with any module running during ``model(latents)``.

    Containers such as ``nn.ModuleList`` are iterated, never called, so a child
    counts as used when any module inside it runs.
    """
    called: set[str] = set()

    def marker(child: str) -> Callable[..., None]:
        return lambda _module, _args: called.add(child)

    handles = [
        module.register_forward_pre_hook(marker(name.split(".")[0])) for name, module in model.named_modules() if name
    ]
    try:
        with torch.no_grad():
            model(latents)
    finally:
        for handle in handles:
            handle.remove()
    return called


def unused_children(bank: Kandinsky6SRLatentUpscalerBank) -> list[str]:
    """Qualified names of the per-scale models' children that no scale's ``forward`` calls."""
    with torch.device("meta"):
        replica = Kandinsky6SRLatentUpscalerBank.from_config(bank.config)
    probe = torch.empty(1, bank.config.in_channels, PROBE_FRAMES, PROBE_SIZE, PROBE_SIZE, device="meta")
    unused = []
    for index, model in enumerate(replica._models):
        called = called_children(model, probe)
        unused += [f"_models.{index}.{name}" for name, _ in model.named_children() if name not in called]
    return unused


def drop_unused_upscaler_modules(bank: Kandinsky6SRLatentUpscalerBank) -> list[str]:
    """Delete the bank's never-called modules in place; outputs of every scale stay bit-identical.

    Args:
        bank: The pipeline's latent-upscaler bank, before it is moved to the GPU or offloaded.

    Returns:
        The qualified names of the deleted modules (empty when nothing is left to drop).
    """
    dropped = []
    for name in unused_children(bank):
        owner, _, child = name.rpartition(".")
        model = bank.get_submodule(owner)
        if hasattr(model, child):
            delattr(model, child)
            dropped.append(name)
    return dropped
