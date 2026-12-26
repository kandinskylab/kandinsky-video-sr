"""Eager subset of src/kandinsky_sr/core/components/split_vae for the standalone node pack."""

import torch
from torch import nn

from ..video_kvae.cached_model import DecoderOutput
from . import split_decoder, split_kvae
from .split_kvae import SplitVAE


class SplitEagerKVAE(nn.Module):
    """Adapt tiled KVAE to the node's single-video codec API without torch.compile."""

    def __init__(self, encoder, decoder, checkpoint, *, low_vram_conv=False):
        super().__init__()
        with torch.device("meta"):
            self.vae = SplitVAE(encoder, decoder, checkpoint)
        if low_vram_conv:
            # Keep the choice local to this loader, even if a workflow uses two codecs.
            for layer in self.vae.modules():
                if isinstance(
                    layer, (split_kvae.CausalConv3D, split_decoder.CausalConv3D, split_decoder.SplitPXSUpsample)
                ):
                    layer.low_vram_conv = True

    normalize_data = staticmethod(SplitVAE.normalize_data)
    denormalize_data = staticmethod(SplitVAE.denormalize_data)

    def encode(self, pixels):
        return self.vae.encode(pixels), None

    def decode(self, latent):
        return DecoderOutput(sample=self.vae.decoder(latent))
