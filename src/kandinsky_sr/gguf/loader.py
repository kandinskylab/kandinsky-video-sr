"""Load a Kandinsky VSR GGUF transformer into ``Kandinsky6SRTransformer3DModel`` / ``Kandinsky6SRPipeline``.

Diffusers reads GGUF only through ``from_single_file``, which the SR transformer
does not support, so the loader builds the model from the base bundle's config
and swaps every quantized ``nn.Linear`` for a Diffusers ``GGUFLinear``. The Q8_0
weights stay quantized in memory and are dequantized to bf16 on each call; the
remaining tensors get the dtypes ``from_pretrained(dtype=torch.bfloat16)`` gives them.
"""

from __future__ import annotations

from pathlib import Path

import torch
from accelerate import init_empty_weights
from diffusers import Kandinsky6SRPipeline, Kandinsky6SRTransformer3DModel
from loguru import logger

from kandinsky_sr.gguf.layout import TRANSFORMER_SUBFOLDER, keeps_fp32, transformer_config_json
from kandinsky_sr.gguf.weights import COMPUTE_DTYPE, check_gguf_header, install_gguf_weights
from kandinsky_sr.pipeline.diffusers_upscaler import drop_unused_upscaler_modules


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
    install_gguf_weights(transformer, weights, diffusers_dtype)
    return transformer.requires_grad_(False).eval()


def diffusers_dtype(name: str) -> torch.dtype:
    """The dtype ``from_pretrained(dtype=torch.bfloat16)`` gives the unquantized tensor ``name``."""
    return torch.float32 if keeps_fp32(name) else COMPUTE_DTYPE


def load_gguf_pipeline(model: str | Path, weights: str | Path) -> Kandinsky6SRPipeline:
    """The bf16 ``Kandinsky6SRPipeline`` of the bundle ``model`` with the GGUF transformer from ``weights``.

    The VAE, the latent upscaler (if the bundle has one) and the scheduler come
    from ``model``; only the transformer is replaced. The latent-upscaler modules
    that no scale runs are dropped (see :func:`kandinsky_sr.pipeline.diffusers_upscaler.drop_unused_upscaler_modules`).
    The pipeline stays on the CPU like ``from_pretrained``.

    Args:
        model: Hugging Face repo id or local path of the Diffusers bundle.
        weights: Local GGUF transformer file.

    Returns:
        The pipeline, ready for ``.to("cuda")`` or ``enable_model_cpu_offload()``.
    """
    transformer = load_gguf_transformer(model, weights)
    pipeline = Kandinsky6SRPipeline.from_pretrained(model, transformer=transformer, dtype=COMPUTE_DTYPE)
    if pipeline.latent_upscaler is not None:
        dropped = drop_unused_upscaler_modules(pipeline.latent_upscaler)
        logger.info("Dropped {} latent-upscaler modules that forward never calls", len(dropped))
    return pipeline
