"""Read a Kandinsky VSR GGUF file into a transformer built with empty weights.

Shared by the Diffusers loader (:mod:`kandinsky_sr.gguf.loader`) and the native
``kandy-sr`` loader (:mod:`kandinsky_sr.gguf.native`): both models use the same
tensor names. Every quantized ``nn.Linear`` becomes a Diffusers ``GGUFLinear``
whose Q8_0 weight stays quantized in memory and is dequantized to bf16 on each call.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import gguf
import torch
from diffusers.models.model_loading_utils import load_gguf_checkpoint
from diffusers.quantizers.gguf.utils import GGUFLinear, GGUFParameter
from torch import nn

from kandinsky_sr.gguf.layout import GGUF_ARCHITECTURE, GGUF_CONFIG_KEY

COMPUTE_DTYPE = torch.bfloat16


def check_gguf_header(weights: Path, expected_config: str) -> None:
    """Refuse a file of another architecture, or one exported from a different transformer config.

    Raises:
        ValueError: If the architecture or the stored transformer config does not match.
    """
    reader = gguf.GGUFReader(weights)
    architecture = reader.get_field("general.architecture")
    if architecture is None or architecture.contents() != GGUF_ARCHITECTURE:
        raise ValueError(f"{weights} is not a Kandinsky VSR GGUF file")
    stored_config = reader.get_field(GGUF_CONFIG_KEY)
    if stored_config is None or stored_config.contents() != expected_config:
        raise ValueError(f"{weights}: the GGUF transformer config does not match the base bundle")


def gguf_linear(original: nn.Linear, weight: nn.Parameter) -> nn.Module:
    """A ``GGUFLinear`` with ``original``'s geometry holding the quantized ``weight``."""
    replacement = GGUFLinear(
        original.in_features,
        original.out_features,
        bias=original.bias is not None,
        compute_dtype=COMPUTE_DTYPE,
        device="meta",
    )
    replacement.requires_grad_(False)
    replacement.weight = weight
    return replacement


def install_quantized_weight(transformer: nn.Module, name: str, weight: nn.Parameter, shape: torch.Size) -> None:
    """Replace the linear layer owning ``name`` with a ``GGUFLinear`` holding ``weight``.

    Raises:
        ValueError: If ``name`` is not the weight of a linear layer of the dequantized ``shape``.
    """
    owner, _, attribute = name.rpartition(".")
    original = transformer.get_submodule(owner)
    if attribute != "weight" or not isinstance(original, nn.Linear) or tuple(weight.quant_shape) != tuple(shape):
        raise ValueError(f"GGUF tensor {name!r} does not match a transformer linear layer")
    transformer.set_submodule(owner, gguf_linear(original, weight))


def install_gguf_weights(model: nn.Module, weights: Path, dtype_of: Callable[[str], torch.dtype]) -> None:
    """Load every tensor of the GGUF file ``weights`` into ``model``, built with empty weights.

    Quantized tensors replace their linear layers with ``GGUFLinear``; the others
    are cast with ``dtype_of(name)`` and assigned.

    Raises:
        ValueError: If the tensor names or the quantized shapes do not match ``model``.
    """
    expected = model.state_dict()
    tensors = load_gguf_checkpoint(str(weights), return_tensors=True)
    if tensors.keys() != expected.keys():
        raise ValueError(f"{weights}: the GGUF tensor names do not match the SR transformer")
    for name, value in tensors.items():
        if isinstance(value, GGUFParameter):
            install_quantized_weight(model, name, value, expected[name].shape)
        else:
            tensors[name] = value.to(dtype_of(name))
    model.load_state_dict(tensors, strict=True, assign=True)
