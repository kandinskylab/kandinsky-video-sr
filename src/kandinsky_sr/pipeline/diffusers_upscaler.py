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

from functools import partial

import torch
from diffusers import Kandinsky6SRLatentUpscalerBank

from kandinsky_sr.core.utils.module_probe import meta_probe_latents, unused_children


def unused_bank_children(bank: Kandinsky6SRLatentUpscalerBank) -> list[str]:
    """Qualified names of the per-scale models' children that no scale's ``forward`` calls."""
    with torch.device("meta"):
        replica = Kandinsky6SRLatentUpscalerBank.from_config(bank.config)
    probe = meta_probe_latents(bank.config.in_channels)
    return [
        f"_models.{index}.{name}"
        for index, model in enumerate(replica._models)
        for name in unused_children(model, partial(model, probe))
    ]


def drop_unused_upscaler_modules(bank: Kandinsky6SRLatentUpscalerBank) -> list[str]:
    """Free the bank's never-called modules in place; outputs of every scale stay bit-identical.

    Each freed module is set to ``None``, as the native loader does, so the
    attribute still exists for code that only reads it. The bank no longer
    holds those weights: ``save_pretrained`` on the pruned pipeline writes a
    latent upscaler that the full ``Kandinsky6SRLatentUpscalerBank`` cannot
    load again, so save or share the original bundle instead.

    Args:
        bank: The pipeline's latent-upscaler bank, before it is moved to the GPU or offloaded.

    Returns:
        The qualified names of the freed modules (empty when nothing is left to free).
    """
    dropped = []
    for name in unused_bank_children(bank):
        owner, _, child = name.rpartition(".")
        model = bank.get_submodule(owner)
        if getattr(model, child, None) is not None:
            setattr(model, child, None)
            dropped.append(name)
    return dropped
