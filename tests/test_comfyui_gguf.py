"""The standalone ComfyUI loader reads a real Q8_0 file on CPU."""

import importlib
import json

import gguf
import pytest
import torch
from diffusers.models.model_loading_utils import load_gguf_checkpoint
from diffusers.quantizers.gguf.utils import dequantize_gguf_tensor

from kandinsky6_vsr.bundle_sampling import read_bundle_sampling
from kandinsky6_vsr.gguf_weights import GGUFLinear, load_gguf_weights

from .conftest import COMFYUI_PACK_DIR, PIFLOW_SHIFT

BUNDLE = "Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF"
WEIGHT = "block.feed_forward.net.0.proj.weight"


@pytest.fixture
def checkpoint(tmp_path):
    transformer = tmp_path / "transformer"
    transformer.mkdir()
    (transformer / "config.json").write_text('{"model_dim": 64, "_class_name": "Ignored"}')
    path = tmp_path / "test.gguf"
    writer = gguf.GGUFWriter(path, "kandinsky-vsr")
    writer.add_string("kandinsky-vsr.transformer_config", json.dumps({"model_dim": 64}))
    weight = torch.linspace(-1, 1, 192).reshape(3, 64)
    quantization = gguf.GGMLQuantizationType.Q8_0
    writer.add_tensor(WEIGHT, gguf.quantize(weight.numpy(), quantization), raw_dtype=quantization)
    writer.add_tensor("block.feed_forward.net.0.proj.bias", torch.arange(3).float().numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def tiny_model(width=64):
    model = torch.nn.Module()
    model.block = torch.nn.Module()
    model.block.feed_forward = torch.nn.Module()
    model.block.feed_forward.in_layer = GGUFLinear(width, 3)
    return model.requires_grad_(False)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_comfy_quantized_projection_matches_reference(checkpoint, dtype):
    model = tiny_model()
    load_gguf_weights(model, checkpoint, checkpoint.parent / "transformer", torch.bfloat16)
    layer = model.block.feed_forward.in_layer
    assert layer.weight.dtype == torch.uint8
    assert layer.bias.dtype == torch.bfloat16
    packed = load_gguf_checkpoint(str(checkpoint), return_tensors=True)[WEIGHT]
    expected = dequantize_gguf_tensor(packed).to(dtype)
    x = torch.eye(64, dtype=dtype)
    torch.testing.assert_close(
        layer(x), torch.nn.functional.linear(x, expected, torch.arange(3).to(dtype)), rtol=0, atol=0
    )
    assert layer.weight.dtype == torch.uint8


def test_comfy_gguf_validates_bundle_and_shapes(checkpoint):
    transformer = checkpoint.parent / "transformer"
    with pytest.raises(ValueError, match="unexpected shape"):
        load_gguf_weights(tiny_model(32), checkpoint, transformer, torch.bfloat16)
    with pytest.raises(ValueError, match="tensor names"):
        load_gguf_weights(torch.nn.Identity(), checkpoint, transformer, torch.bfloat16)
    (transformer / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="metadata"):
        load_gguf_weights(tiny_model(), checkpoint, transformer, torch.bfloat16)


def test_comfy_download_plans_are_independent():
    pytest.importorskip("aiohttp")
    model_plan = importlib.import_module("model_downloads").model_plan
    workflows = COMFYUI_PACK_DIR / "example_workflows"
    default = model_plan(workflows)
    quantized = model_plan(workflows, "gguf")
    assert all(item["repo_id"].endswith("-Diffusers") for item in default)
    assert all(item["repo_id"] == f"kandinskylab/{BUNDLE}" for item in quantized)
    files = {item["filename"] for item in quantized}
    assert files == {item["filename"] for item in default} - {"transformer/diffusion_pytorch_model.safetensors"} | {
        "Kandinsky-6.0-VSR-2.0-distilled2steps-Q8_0.gguf"
    }
    assert all(item["name"] == f"{BUNDLE}/{item['filename']}" for item in quantized)


def test_gguf_template_has_low_memory_settings():
    workflow = next((COMFYUI_PACK_DIR / "example_workflows").glob("* GGUF.json"))
    assert workflow.with_suffix(".jpg").is_file()
    graph = json.loads(workflow.read_text())
    widgets = {node["type"]: node["widgets_values"] for node in graph["nodes"]}
    assert "UNETLoader" not in widgets
    assert widgets["Kandinsky6SRGGUFLoader"][0].endswith("-Q8_0.gguf")
    assert widgets["Kandinsky6SRVAELoader"][1:] == ["split_eager", True]
    assert widgets["Kandinsky6VSRUpscale"][-2:] == [True, True]
    note = next(node for node in graph["nodes"] if node["type"] == "MarkdownNote")
    assert graph["extra"]["kandinsky6_variant"] == note["properties"]["kandinsky6_variant"] == "gguf"


@pytest.mark.parametrize("variant", ["gguf", "diffusers"])
def test_download_repairs_configs_beside_selected_weights(tmp_path, make_bundle, monkeypatch, variant):
    pytest.importorskip("aiohttp")
    downloads = importlib.import_module("model_downloads")
    source = make_bundle()
    models = tmp_path / "models"
    default = models / "diffusion_models"
    extra = tmp_path / "extra"
    roots = {"diffusion_models": [extra, default]}
    plan = downloads.model_plan(COMFYUI_PACK_DIR / "example_workflows", variant)
    # A previous download left JSON files in the default folder. ComfyUI
    # resolves the transformer and KVAE from the first configured folder.
    for entry in plan:
        path = default / entry["name"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"existing")
        if not entry["name"].endswith(".json") and not entry["filename"].startswith("latent_upscaler/"):
            weight = extra / entry["name"]
            weight.parent.mkdir(parents=True, exist_ok=True)
            weight.write_bytes(b"selected")

    missing = {item["filename"] for item in plan if not downloads.existing_model(item, models, roots)}
    expected = {"transformer/config.json", "scheduler/scheduler_config.json", "model_index.json", "vae/config.json"}
    assert missing == expected

    def download(*, filename, local_dir, **_kwargs):
        assert filename in expected
        local_dir.mkdir(parents=True, exist_ok=True)
        target = local_dir / "download"
        target.write_bytes((source / filename).read_bytes())
        return target

    monkeypatch.setattr(downloads, "hf_hub_download", download)
    for entry in plan:
        downloads.download_model(entry, models, roots)
        assert downloads.download_model(entry, models, roots) == "reused"
        assert (default / entry["name"]).read_bytes() == b"existing"

    bundle = extra / plan[0]["name"].split("/")[0]
    assert read_bundle_sampling(bundle / "transformer")["shift"] == PIFLOW_SHIFT
    assert (bundle / "vae/config.json").is_file()
    assert not (bundle / "latent_upscaler").exists()


def test_download_rejects_config_symlink_outside_weight_root(tmp_path):
    pytest.importorskip("aiohttp")
    downloads = importlib.import_module("model_downloads")
    plan = downloads.model_plan(COMFYUI_PACK_DIR / "example_workflows", "gguf")
    weight = next(item for item in plan if item["name"].endswith(".gguf"))
    config = next(item for item in plan if item["filename"] == "transformer/config.json")
    extra = tmp_path / "extra"
    path = extra / weight["name"]
    path.parent.mkdir(parents=True)
    path.write_bytes(b"gguf")
    (path.parent / "transformer").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="outside"):
        downloads.download_model(config, tmp_path / "models", {"diffusion_models": [extra]})
