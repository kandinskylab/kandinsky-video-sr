"""What a Kandinsky VSR GGUF file holds and how it is tied to its base Diffusers bundle.

The file stores the SR transformer of a ``Kandinsky6SRPipeline`` bundle: every
``nn.Linear`` weight of the transformer blocks as Q8_0, everything else
losslessly as F32. The modules Diffusers keeps in float32
(``Kandinsky6SRTransformer3DModel._keep_in_fp32_modules``) are never quantized.
The transformer config is written into the file, so a loader can refuse a GGUF
paired with a bundle of another architecture.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from diffusers import Kandinsky6SRTransformer3DModel
from torch import nn

GGUF_ARCHITECTURE = "kandinsky-vsr"
GGUF_CONFIG_KEY = f"{GGUF_ARCHITECTURE}.transformer_config"
TRANSFORMER_SUBFOLDER = "transformer"
BLOCKS_PREFIX = "visual_transformer_blocks."
WEIGHTS_NAME = "diffusion_pytorch_model.safetensors"
WEIGHTS_INDEX_NAME = f"{WEIGHTS_NAME}.index.json"


def transformer_config_json(config: dict[str, Any]) -> str:
    """Serialize a transformer config without the Diffusers bookkeeping keys, in a canonical key order."""
    return json.dumps({key: value for key, value in config.items() if not key.startswith("_")}, sort_keys=True)


def keeps_fp32(name: str) -> bool:
    """Whether Diffusers keeps the parameter ``name`` in float32, matching its own module-name test."""
    parts = name.split(".")
    return any(module in parts for module in Kandinsky6SRTransformer3DModel._keep_in_fp32_modules)


def quantizable_weights(transformer: nn.Module) -> set[str]:
    """Names of the transformer-block ``nn.Linear`` weights that are stored as Q8_0."""
    return {
        f"{name}.weight"
        for name, module in transformer.named_modules()
        if isinstance(module, nn.Linear) and name.startswith(BLOCKS_PREFIX) and not keeps_fp32(name)
    }


def transformer_shards(bundle: Path) -> list[Path]:
    """The safetensors files of the bundle's transformer, single-file or sharded."""
    root = bundle / TRANSFORMER_SUBFOLDER
    index = root / WEIGHTS_INDEX_NAME
    if index.is_file():
        return [root / name for name in sorted(set(json.loads(index.read_text())["weight_map"].values()))]
    return [root / WEIGHTS_NAME]
