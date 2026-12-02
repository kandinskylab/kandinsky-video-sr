"""GGUF Q8_0 export and loading of the SR transformer (``kandinsky_sr.gguf``).

What & why: the GGUF file must reproduce the bf16 Diffusers transformer — block
linears quantized, every other tensor bit-exact in the dtype
``from_pretrained(dtype=torch.bfloat16)`` gives it — and must refuse to pair
with a bundle of another architecture or config.

How: a tiny ``Kandinsky6SRTransformer3DModel`` saved as a bundle's
``transformer/`` folder, exported and loaded back for real (``gguf`` +
Diffusers' GGUF layers on the CPU); nothing is mocked.

Corner cases: the fp32-kept modules (time embeddings, pooled bias, output
modulation) stay unquantized while the block modulation is quantized; non-block
linears stay unquantized; a config or architecture mismatch; a missing
quantizable weight; an existing or non-``.gguf`` output path; a bundle without
a latent upscaler (``from_pretrained`` stubbed, the transformer loaded for real).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import gguf
import pytest
import torch
from diffusers import Kandinsky6SRTransformer3DModel
from diffusers.quantizers.gguf.utils import GGUFLinear, dequantize_gguf_tensor
from safetensors.torch import load_file, save_file

from kandinsky_sr.gguf import loader as gguf_loader
from kandinsky_sr.gguf.export import export_transformer_gguf, main
from kandinsky_sr.gguf.layout import GGUF_CONFIG_KEY, WEIGHTS_NAME
from kandinsky_sr.gguf.loader import load_gguf_pipeline, load_gguf_transformer

TINY_CONFIG = {
    "in_visual_dim": 4,
    "out_visual_dim": 8,
    "time_dim": 32,
    "model_dim": 64,
    "ff_dim": 128,
    "num_visual_blocks": 2,
    "axes_dims": (16, 8, 8),
}
FP32_KEPT = ("time_embeddings.", "pooled_bias", "out_layer.modulation.")
Q8_0_RELATIVE_TOLERANCE = 1e-2


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    """A bundle directory whose ``transformer/`` holds a seeded tiny SR transformer saved in bf16."""
    torch.manual_seed(0)
    model = Kandinsky6SRTransformer3DModel(**TINY_CONFIG).to(torch.bfloat16)
    root = tmp_path / "bundle"
    model.save_pretrained(root / "transformer")
    return root


@pytest.fixture
def gguf_file(bundle: Path, tmp_path: Path) -> Path:
    """The tiny bundle's transformer exported to GGUF."""
    output = tmp_path / "tiny-Q8_0.gguf"
    export_transformer_gguf(bundle, output)
    return output


def reference_transformer(bundle: Path) -> Kandinsky6SRTransformer3DModel:
    """The transformer as the bf16 Diffusers pipeline loads it."""
    return Kandinsky6SRTransformer3DModel.from_pretrained(bundle, subfolder="transformer", dtype=torch.bfloat16)


def test_export_quantizes_only_block_linears(gguf_file: Path) -> None:
    types = {tensor.name: tensor.tensor_type for tensor in gguf.GGUFReader(gguf_file).tensors}
    quantized = {name for name, kind in types.items() if kind == gguf.GGMLQuantizationType.Q8_0}

    assert "visual_transformer_blocks.0.self_attention.to_query.weight" in quantized
    assert "visual_transformer_blocks.1.feed_forward.net.2.weight" in quantized
    assert "visual_transformer_blocks.0.visual_modulation.out_layer.weight" in quantized
    assert all(name.startswith("visual_transformer_blocks.") and name.endswith(".weight") for name in quantized)
    assert not any(name.startswith(FP32_KEPT) for name in quantized)
    assert {types[name] for name in types.keys() - quantized} == {gguf.GGMLQuantizationType.F32}


def test_loaded_transformer_matches_the_bf16_reference(bundle: Path, gguf_file: Path) -> None:
    reference = dict(reference_transformer(bundle).named_parameters())
    loaded = load_gguf_transformer(bundle, gguf_file)

    for name, parameter in loaded.named_parameters():
        owner = loaded.get_submodule(name.rpartition(".")[0])
        if isinstance(owner, GGUFLinear) and name.endswith(".weight"):
            weight = dequantize_gguf_tensor(parameter).to(torch.float32)
            expected = reference[name].float()
            assert torch.linalg.norm(weight - expected) <= Q8_0_RELATIVE_TOLERANCE * torch.linalg.norm(expected)
        else:
            assert parameter.dtype == reference[name].dtype, name
            torch.testing.assert_close(parameter, reference[name], rtol=0, atol=0)
    assert not any(parameter.is_meta for parameter in loaded.parameters())


def test_gguf_forward_tracks_the_bf16_reference(bundle: Path, gguf_file: Path) -> None:
    reference = reference_transformer(bundle).eval()
    loaded = load_gguf_transformer(bundle, gguf_file)
    generator = torch.Generator().manual_seed(1)
    channels = 2 * TINY_CONFIG["in_visual_dim"] + 1
    hidden_states = torch.randn(1, 1, 8, 8, channels, generator=generator).to(torch.bfloat16)
    timestep = torch.tensor([500.0])

    with torch.inference_mode():
        expected = reference(hidden_states, timestep).sample.float()
        actual = loaded(hidden_states, timestep).sample.float()

    assert actual.shape == expected.shape
    assert torch.linalg.norm(actual - expected) <= 5e-2 * torch.linalg.norm(expected)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        (GGUF_CONFIG_KEY, json.dumps({"model_dim": 1}), "config does not match"),
        ("general.architecture", "flux", "not a Kandinsky VSR GGUF file"),
    ],
)
def test_loader_refuses_a_foreign_file(bundle: Path, tmp_path: Path, field: str, value: str, message: str) -> None:
    path = tmp_path / "foreign.gguf"
    writer = gguf.GGUFWriter(path, "kandinsky-vsr" if field != "general.architecture" else value)
    if field == GGUF_CONFIG_KEY:
        writer.add_string(field, value)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    with pytest.raises(ValueError, match=message):
        load_gguf_transformer(bundle, path)


def test_export_refuses_a_bundle_without_block_weights(bundle: Path, tmp_path: Path) -> None:
    weights = bundle / "transformer" / WEIGHTS_NAME
    state = load_file(weights)
    del state["visual_transformer_blocks.1.feed_forward.net.0.proj.weight"]
    save_file(state, weights)
    output = tmp_path / "broken.gguf"

    with pytest.raises(ValueError, match="lack"):
        export_transformer_gguf(bundle, output)
    assert not output.exists()


@pytest.mark.parametrize("name", ["exists.gguf", "weights.safetensors"])
def test_cli_refuses_bad_output_paths(bundle: Path, tmp_path: Path, name: str) -> None:
    output = tmp_path / name
    if name.startswith("exists"):
        output.write_bytes(b"")

    with pytest.raises(ValueError, match="--output"):
        main(bundle, output)


def test_pipeline_without_a_latent_upscaler_loads(
    bundle: Path, gguf_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def from_pretrained(_model: Path, transformer: object, dtype: torch.dtype) -> SimpleNamespace:
        del dtype
        return SimpleNamespace(transformer=transformer, latent_upscaler=None)

    monkeypatch.setattr(gguf_loader.Kandinsky6SRPipeline, "from_pretrained", from_pretrained)

    pipeline = load_gguf_pipeline(bundle, gguf_file)

    assert pipeline.latent_upscaler is None
    assert isinstance(pipeline.transformer, Kandinsky6SRTransformer3DModel)
