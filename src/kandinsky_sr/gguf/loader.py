"""Load a Kandinsky VSR GGUF transformer into ``Kandinsky6SRTransformer3DModel`` / ``Kandinsky6SRPipeline``.

Diffusers reads GGUF only through ``from_single_file``, which the SR transformer
does not support, so the loader builds the model from the base bundle's config
and swaps every quantized ``nn.Linear`` for a Diffusers ``GGUFLinear``. The Q8_0
weights stay quantized in memory and are dequantized to bf16 on each call; the
remaining tensors get the dtypes ``from_pretrained(dtype=torch.bfloat16)`` gives them.
"""

from __future__ import annotations

from pathlib import Path

import gguf
import torch
from accelerate import init_empty_weights
from diffusers import Kandinsky6SRPipeline, Kandinsky6SRTransformer3DModel
from diffusers.models.model_loading_utils import load_gguf_checkpoint
from diffusers.quantizers.gguf.utils import GGUFLinear, GGUFParameter
from loguru import logger
from torch import nn

from kandinsky_sr.gguf.layout import (
    GGUF_ARCHITECTURE,
    GGUF_CONFIG_KEY,
    TRANSFORMER_SUBFOLDER,
    keeps_fp32,
    transformer_config_json,
)
from kandinsky_sr.pipeline.diffusers_upscaler import drop_unused_upscaler_modules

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


def load_gguf_transformer(model: str | Path, weights: str | Path) -> Kandinsky6SRTransformer3DModel:
    """Build the SR transformer of the bundle ``model`` with the weights of the GGUF file ``weights``.

    Args:
        model: Hugging Face repo id or local path of the base Diffusers bundle (supplies the config).
        weights: Local GGUF file written by :func:`kandinsky_sr.gguf.export.export_transformer_gguf`.

    Returns:
        The transformer on the CPU in eval mode; move it with the pipeline (``.to`` or model CPU offload).

    Raises:
        ValueError: If the file does not belong to this architecture or config, or its tensors do
            not match the transformer.
    """
    weights = Path(weights)
    config = Kandinsky6SRTransformer3DModel.load_config(model, subfolder=TRANSFORMER_SUBFOLDER)
    check_gguf_header(weights, transformer_config_json(config))
    # Keep buffers real: the RoPE angle tables are non-persistent and come from the config.
    with init_empty_weights(include_buffers=False):
        transformer = Kandinsky6SRTransformer3DModel.from_config(config)
    expected = transformer.state_dict()
    tensors = load_gguf_checkpoint(str(weights), return_tensors=True)
    if tensors.keys() != expected.keys():
        raise ValueError(f"{weights}: the GGUF tensor names do not match the SR transformer")
    for name, value in tensors.items():
        if isinstance(value, GGUFParameter):
            install_quantized_weight(transformer, name, value, expected[name].shape)
        else:
            tensors[name] = value.to(torch.float32 if keeps_fp32(name) else COMPUTE_DTYPE)
    transformer.load_state_dict(tensors, strict=True, assign=True)
    return transformer.requires_grad_(False).eval()


def load_gguf_pipeline(model: str | Path, weights: str | Path) -> Kandinsky6SRPipeline:
    """The bf16 ``Kandinsky6SRPipeline`` of the bundle ``model`` with the GGUF transformer from ``weights``.

    The VAE, the latent upscaler and the scheduler come from ``model``; only the
    transformer is replaced. The latent-upscaler modules that no scale runs are
    dropped (see :func:`kandinsky_sr.pipeline.diffusers_upscaler.drop_unused_upscaler_modules`).
    The pipeline stays on the CPU like ``from_pretrained``.

    Args:
        model: Hugging Face repo id or local path of the Diffusers bundle.
        weights: Local GGUF transformer file.

    Returns:
        The pipeline, ready for ``.to("cuda")`` or ``enable_model_cpu_offload()``.
    """
    transformer = load_gguf_transformer(model, weights)
    pipeline = Kandinsky6SRPipeline.from_pretrained(model, transformer=transformer, dtype=COMPUTE_DTYPE)
    dropped = drop_unused_upscaler_modules(pipeline.latent_upscaler)
    logger.info("Dropped {} latent-upscaler modules that forward never calls", len(dropped))
    return pipeline
