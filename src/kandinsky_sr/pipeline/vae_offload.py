"""KVAE registration and stage selection for native SR offload handles."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

from torch import nn

from kandinsky_sr.core.components.model.compiled_kvae import CompiledCachedCausalVAE
from kandinsky_sr.core.components.split_vae import SplitSRVAE
from kandinsky_sr.core.utils.offload import OffloadHandle


def register_vae(offload: OffloadHandle, vae: nn.Module) -> None:
    """Only module offload splits KVAE. K6 block offload stages the whole "vae" during warmup."""
    if offload.strategy == "module" and isinstance(vae, (CompiledCachedCausalVAE, SplitSRVAE)):
        model = vae.vae if isinstance(vae, SplitSRVAE) else vae
        offload.register("vae_encoder", model.encoder)
        offload.register("vae_decoder", model.decoder)
        vae.sr_offload_parts = True
    else:
        offload.register("vae", vae)


def vae_names(vae: nn.Module) -> tuple[str, ...]:
    """Custom samplers and final cleanup need every registered part."""
    if getattr(vae, "sr_offload_parts", False):
        return ("vae_encoder", "vae_decoder")
    return ("vae",)


@contextmanager
def use_vae(offload: OffloadHandle, vae: nn.Module, part: Literal["encoder", "decoder"]) -> Iterator[None]:
    """Leave manually registered VAEs and non-KVAE backends on the single-name path."""
    if not getattr(vae, "sr_offload_parts", False):
        with offload.use("vae"):
            yield
        return

    name = f"vae_{part}"
    try:
        with offload.use(name):
            yield
    finally:
        # Handles may keep the last stage resident until an explicit release.
        offload.release(name)
