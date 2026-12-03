"""Pipeline-facing wrapper around the tiled KVAE.

The SR pipeline calls ``encode`` for a ``(latent, split_list)`` tuple and
``decode`` for an object with ``.sample``. ``SplitVAE`` returns a bare tensor
from both, so this module adapts that contract.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

from kandinsky_sr.core.components.split_vae.compile_switch import split_compile_mode
from kandinsky_sr.core.components.split_vae.split_kvae import SplitVAE, build_split_kvae
from kandinsky_sr.core.components.video_kvae.cached_model import DecoderOutput


class SplitSRVAE(nn.Module):
    """``SplitVAE`` with the encode/decode contract the SR pipeline calls.

    Args:
        vae: The tiled KVAE.
        compile_kernels: Run its kernels through ``torch.compile`` (``vae_backend: split``)
            or eagerly (``vae_backend: split_eager``).
    """

    def __init__(self, vae: SplitVAE, *, compile_kernels: bool = True) -> None:
        super().__init__()
        self.vae = vae
        self.compile_kernels = compile_kernels
        self.config = vae.config
        self.decode_segment_frames = 0
        self.decode_spatial_splits = 1
        self.decode_spatial_overlap = 4

    @staticmethod
    def normalize_data(data: torch.Tensor) -> torch.Tensor:
        return SplitVAE.normalize_data(data)

    @staticmethod
    def denormalize_data(data: torch.Tensor) -> torch.Tensor:
        return SplitVAE.denormalize_data(data)

    def encode(self, x: torch.Tensor, seg_len: int = 16) -> tuple[torch.Tensor, None]:
        """Encode a batch one video at a time.

        The tiled encoder reads only sample 0. A stacked call would raise, so
        each video is encoded alone and the latents are concatenated.
        """
        del seg_len
        with split_compile_mode(self.compile_kernels):
            if x.shape[0] <= 1:
                return self.vae.encode(x), None
            latents = [self.vae.encode(x[index : index + 1]) for index in range(x.shape[0])]
        return torch.cat(latents, dim=0), None

    def decode(self, z: torch.Tensor, split_list: list[int] | None = None) -> DecoderOutput:
        del split_list
        with torch._dynamo.utils.disable_cache_limit(), split_compile_mode(self.compile_kernels):
            sample = self.vae.decode(z)
        return DecoderOutput(sample=sample)


def build_split_sr_vae(vae_conf: Any, *, compile_kernels: bool = True) -> SplitSRVAE:
    """Build the tiled KVAE from the training config's ``vae`` section.

    Args:
        vae_conf: The section with ``checkpoint_path`` (and optionally ``dtype``).
        compile_kernels: Run the tiled kernels through ``torch.compile`` (``vae_backend: split``)
            or eagerly (``vae_backend: split_eager``).
    """
    conf = SimpleNamespace(
        checkpoint_path=str(vae_conf.checkpoint_path),
        dtype=getattr(vae_conf, "dtype", "bf16"),
        decoder_backend="torch",
    )
    return SplitSRVAE(build_split_kvae(conf), compile_kernels=compile_kernels)
