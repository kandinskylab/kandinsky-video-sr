"""A GGUF bundle loaded by the native ``kandy-sr`` loaders (``kandinsky_sr.gguf.native``).

What & why: the GGUF repo is a Diffusers bundle whose ``transformer/`` keeps
only ``config.json`` and whose quantized weights sit in one root ``*.gguf``.
The native DiT must recognize that layout, load the file into the same tensor
names as the safetensors bundle — block linears quantized, everything else
bit-exact in the native float32 — and refuse ambiguous or mismatched files.

How: a tiny seeded transformer with a config both the Diffusers and the native
DiT accept, saved as a bf16 bundle, exported with the real exporter and loaded
back through ``load_dit_weights`` on the CPU; nothing is mocked.

Corner cases: RoPE buffers are non-persistent and must not end up on ``meta``;
a bf16 bundle keeps the safetensors path; two GGUF files in one bundle; a
``transformer/config.json`` that no longer matches the file.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import torch
from diffusers import Kandinsky6SRTransformer3DModel
from diffusers.quantizers.gguf.utils import GGUFLinear, dequantize_gguf_tensor
from omegaconf import OmegaConf
from safetensors.torch import save_file

from kandinsky_sr.gguf.export import export_transformer_gguf
from kandinsky_sr.pipeline.components import load_dit_weights
from kandinsky_sr.pipeline.diffusers_bundle import MODEL_INDEX, is_component_dir, transformer_gguf

from .test_gguf import Q8_0_RELATIVE_TOLERANCE

# Released-style keys (use_text, visual_cond, instruct_type, ...) that the
# Diffusers class ignores and the native DiT needs to build the same layout.
NATIVE_PARAMS: dict[str, Any] = {
    "in_visual_dim": 4,
    "out_visual_dim": 8,
    "time_dim": 32,
    "model_dim": 64,
    "ff_dim": 128,
    "num_visual_blocks": 2,
    "num_text_blocks": 2,
    "in_text_dim": 32,
    "in_text_dim2": 16,
    "axes_dims": [16, 8, 8],
    "patch_size": [1, 1, 1],
    "use_text": False,
    "visual_cond": True,
    "instruct_type": "hybrid_anchor",
    "attention_params": {512: {"type": "flash", "window": 3}},
}
GGUF_NAME = "tiny-Q8_0.gguf"


def write_transformer_config(directory: Path) -> None:
    """``transformer/config.json`` as a bundle stores it."""
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(json.dumps(NATIVE_PARAMS))


@pytest.fixture
def bf16_bundle(tmp_path: Path) -> Path:
    """A bundle root whose ``transformer/`` holds the seeded tiny transformer in bf16."""
    torch.manual_seed(0)
    model = Kandinsky6SRTransformer3DModel.from_config(NATIVE_PARAMS).to(torch.bfloat16)
    root = tmp_path / "bf16"
    write_transformer_config(root / "transformer")
    save_file(model.state_dict(), str(root / "transformer" / "diffusion_pytorch_model.safetensors"))
    (root / MODEL_INDEX).write_text("{}")
    return root


@pytest.fixture
def gguf_bundle(bf16_bundle: Path, tmp_path: Path) -> Path:
    """The same model as a GGUF bundle: config-only ``transformer/`` and the root GGUF file."""
    root = tmp_path / "gguf"
    write_transformer_config(root / "transformer")
    (root / MODEL_INDEX).write_text("{}")
    export_transformer_gguf(bf16_bundle, root / GGUF_NAME)
    return root


def load(bundle: Path) -> torch.nn.Module:
    """The native DiT of ``bundle`` as ``load_dit`` builds it, on the CPU."""
    conf = OmegaConf.create({"dit": {"params": NATIVE_PARAMS}})
    return load_dit_weights(conf, str(bundle / "transformer"), "cpu")


def test_the_gguf_transformer_component_is_recognized(gguf_bundle: Path, bf16_bundle: Path) -> None:
    assert transformer_gguf(gguf_bundle / "transformer") == gguf_bundle / GGUF_NAME
    assert is_component_dir(gguf_bundle / "transformer")
    assert transformer_gguf(bf16_bundle / "transformer") is None


def test_gguf_dit_matches_the_safetensors_dit(gguf_bundle: Path, bf16_bundle: Path) -> None:
    reference = dict(load(bf16_bundle).named_parameters())
    loaded = load(gguf_bundle)

    quantized = 0
    for name, parameter in loaded.named_parameters():
        owner = loaded.get_submodule(name.rpartition(".")[0])
        if isinstance(owner, GGUFLinear) and name.endswith(".weight"):
            quantized += 1
            weight = dequantize_gguf_tensor(parameter).to(torch.float32)
            expected = reference[name]
            assert torch.linalg.norm(weight - expected) <= Q8_0_RELATIVE_TOLERANCE * torch.linalg.norm(expected)
        else:
            assert parameter.dtype == torch.float32, name
            torch.testing.assert_close(parameter, reference[name], rtol=0, atol=0)
    assert quantized > 0
    assert not any(tensor.is_meta for tensor in [*loaded.parameters(), *loaded.buffers()])
    assert not loaded.training


def test_several_gguf_files_are_refused_only_at_load(gguf_bundle: Path) -> None:
    shutil.copy(gguf_bundle / GGUF_NAME, gguf_bundle / "other-Q8_0.gguf")

    assert is_component_dir(gguf_bundle / "transformer")
    with pytest.raises(ValueError, match="several GGUF files"):
        transformer_gguf(gguf_bundle / "transformer")


def test_a_sharded_safetensors_transformer_wins_over_a_root_gguf(gguf_bundle: Path) -> None:
    (gguf_bundle / "transformer" / "diffusion_pytorch_model.safetensors.index.json").write_text("{}")

    assert transformer_gguf(gguf_bundle / "transformer") is None


def test_a_gguf_of_another_config_is_refused(gguf_bundle: Path) -> None:
    config = gguf_bundle / "transformer" / "config.json"
    config.write_text(json.dumps({**NATIVE_PARAMS, "visual_cond": False}))

    with pytest.raises(ValueError, match="config does not match"):
        load(gguf_bundle)
