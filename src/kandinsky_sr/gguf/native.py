"""Load a GGUF bundle's transformer into the native SR DiT that ``kandy-sr`` runs.

The native DiT and ``Kandinsky6SRTransformer3DModel`` share their tensor names,
so the GGUF file written for Diffusers loads here unchanged. The native DiT
keeps its unquantized parameters in float32 and computes under bf16 autocast;
the quantized linears dequantize to bf16 on each call.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch
from accelerate import init_empty_weights
from torch import nn

from kandinsky_sr.gguf.layout import transformer_config_json
from kandinsky_sr.gguf.weights import check_gguf_header, install_gguf_weights
from kandinsky_sr.pipeline.diffusers_bundle import read_component_config

NATIVE_DTYPE = torch.float32


def load_gguf_dit(build: Callable[[], nn.Module], transformer_dir: Path, weights: Path) -> nn.Module:
    """Build the native DiT with ``build`` and fill it from the GGUF file ``weights``.

    Args:
        build: Creates the DiT architecture; called under empty-weight initialization.
        transformer_dir: The GGUF bundle's ``transformer`` component (its config is checked against the file).
        weights: The bundle's GGUF transformer file.

    Returns:
        The DiT on the CPU with gradients off.

    Raises:
        ValueError: If the file belongs to another architecture or config, or its tensors do not match the DiT.
    """
    check_gguf_header(weights, transformer_config_json(read_component_config(transformer_dir)))
    # Keep buffers real: the RoPE angle tables are non-persistent and come from the config.
    with init_empty_weights(include_buffers=False):
        dit = build()
    install_gguf_weights(dit, weights, lambda _name: NATIVE_DTYPE)
    return dit.requires_grad_(False)
