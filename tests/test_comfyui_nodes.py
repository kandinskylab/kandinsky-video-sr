"""Contracts of the native ComfyUI SR package, not the removed pipeline adapter.

Metadata checks run in the ordinary Python test environment. Set COMFYUI_PATH
to a compatible ComfyUI checkout to also run the real node contracts on CPU;
no GPU, model weights, fake Comfy modules or core patches are needed.
"""

# ruff: noqa: PLR2004 - exact released widget values, shapes and frame budgets

from __future__ import annotations

import importlib
import json
import os
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from .conftest import COMFYUI_PACK_DIR, PIFLOW_GRID_POINTS, PIFLOW_SHIFT, WEIGHTS_NAME, BundleFactory

WORKFLOW = COMFYUI_PACK_DIR / "example_workflows" / "Kandinsky 6.0 Video Super Resolution.json"
BUNDLE = "Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers"


@pytest.fixture
def workflow():
    return json.loads(WORKFLOW.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def native():
    comfy_path = os.environ.get("COMFYUI_PATH")
    if not comfy_path:
        pytest.skip("Set COMFYUI_PATH to run native ComfyUI contracts on CPU.")
    assert (Path(comfy_path) / "comfy").is_dir(), "COMFYUI_PATH must point to a ComfyUI checkout"
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(comfy_path)
        cli_args = importlib.import_module("comfy.cli_args")
        patch.setattr(cli_args.args, "cpu", True)
        yield SimpleNamespace(
            nodes=importlib.import_module("kandinsky6_vsr.nodes"),
            register=importlib.import_module("kandinsky6_vsr.register"),
            supported=importlib.import_module("kandinsky6_vsr.supported_model"),
            contract=importlib.import_module("kandinsky6_vsr.sr_contract"),
            detection=importlib.import_module("comfy.model_detection"),
            sd=importlib.import_module("comfy.sd"),
            bundle_sampling=importlib.import_module("kandinsky6_vsr.bundle_sampling"),
            models=importlib.import_module("comfy.supported_models"),
            motion=importlib.import_module(
                "kandinsky6_vsr.runtime.core.components.latent_upscaler.model.motion_correspondence"
            ),
            distributed=importlib.import_module(
                "kandinsky6_vsr.runtime.core.components.video_kvae.ctx.utils_distributed"
            ),
        )


def test_package_metadata_uses_the_public_sr_identity():
    metadata = tomllib.loads((COMFYUI_PACK_DIR / "pyproject.toml").read_text())
    assert metadata["project"]["name"] == "kandinsky6-sr"
    assert metadata["tool"]["comfy"]["PublisherId"] == "kandinskylab"
    assert metadata["tool"]["comfy"]["DisplayName"] == "Kandinsky6 SR"
    assert metadata["project"]["urls"]["Repository"] == "https://github.com/kandinskylab/kandinsky-video-sr"
    assert metadata["project"]["urls"]["Documentation"].endswith("kandinsky-video-sr/tree/main/comfyui")
    assert "kandinsky-6-sr" not in metadata["project"]["dependencies"]


def test_workflow_uses_native_loaders_and_distilled_diffusers_bundle(workflow):
    widgets = {node["type"]: node.get("widgets_values") for node in workflow["nodes"]}
    assert widgets["UNETLoader"] == [f"{BUNDLE}/transformer/diffusion_pytorch_model.safetensors", "default"]
    assert widgets["Kandinsky6SRVAELoader"] == [f"{BUNDLE}/vae/diffusion_pytorch_model.safetensors"]
    assert widgets["Kandinsky6LatentUpscalerLoader"] == [
        f"{BUNDLE}/latent_upscaler/diffusion_pytorch_model.safetensors",
        "2x",
    ]
    assert widgets["Kandinsky6VSRUpscale"] == [42, "fixed", 5, 1, "2x", 0.2, 24.0, "none", True]


def test_workflow_has_preview_and_correct_registry_identity(workflow):
    assert WORKFLOW.with_suffix(".jpg").is_file()
    assert workflow["extra"]["name"] == "Kandinsky 6.0 Video Super Resolution"
    native_types = {"Kandinsky6SRVAELoader", "Kandinsky6LatentUpscalerLoader", "Kandinsky6VSRUpscale"}
    nodes = [node for node in workflow["nodes"] if node["type"] in native_types]
    assert len(nodes) == len(native_types)
    assert all(node["properties"]["cnr_id"] == "kandinsky6-sr" for node in nodes)


def test_development_tests_are_outside_the_comfy_package():
    assert not (COMFYUI_PACK_DIR / "tests").exists()
    assert "tests/" in (COMFYUI_PACK_DIR / ".comfyignore").read_text().splitlines()


def test_comfy_images_roundtrip_layout_range_and_alpha(native):
    images = torch.tensor([[[[0.0, 0.5, 1.0, 0.25]]]])
    video = native.nodes.comfy_images_to_tchw_uint8(images)
    assert video.shape == (1, 3, 1, 1)
    assert video.dtype == torch.uint8
    assert video.flatten().tolist() == [0, 128, 255]
    restored = native.nodes.sr_frames_to_comfy_images(video.permute(1, 0, 2, 3))
    assert restored.shape == (1, 1, 1, 3)
    assert restored.dtype == torch.float32
    torch.testing.assert_close(restored.flatten(), torch.tensor([0.0, 128 / 255, 1.0]))


def test_comfy_image_conversion_clamps_out_of_range_values(native):
    video = native.nodes.comfy_images_to_tchw_uint8(torch.tensor([[[[-1.0, 0.0, 2.0]]]]))
    assert video.flatten().tolist() == [0, 0, 255]


@pytest.mark.parametrize(("frames", "fps", "expected_frames"), [(150, 48.0, 73), (400, 24.0, 361)])
def test_source_clip_resampling_and_frame_budget(native, frames, fps, expected_frames):
    video, output_fps = native.nodes.resample_to_target_fps(torch.zeros(frames, 3, 8, 8, dtype=torch.uint8), fps)
    clip = native.nodes.clip_to_aligned_frames(video)
    assert output_fps == 24
    assert clip.shape[0] == expected_frames


def test_source_clip_rejects_empty_video(native):
    with pytest.raises(ValueError, match="no readable frames"):
        native.nodes.clip_to_aligned_frames(torch.zeros(0, 3, 8, 8, dtype=torch.uint8))


def test_audio_is_trimmed_without_mutating_input(native):
    audio = {"waveform": torch.zeros(1, 2, 44100 * 10), "sample_rate": 44100}
    trimmed = native.nodes.trim_comfy_audio(audio, num_frames=121, fps=24)
    assert trimmed["waveform"].shape == (1, 2, round(121 / 24 * 44100))
    assert trimmed["sample_rate"] == 44100
    assert audio["waveform"].shape[-1] == 44100 * 10
    assert native.nodes.trim_comfy_audio(None, num_frames=121, fps=24) is None


@pytest.mark.parametrize("folder", ["kandinsky6_sr", "diffusion_models"])
def test_model_files_resolve_through_comfy_paths(native, monkeypatch, tmp_path, folder):
    checkpoint = tmp_path / "diffusion_pytorch_model.safetensors"
    checkpoint.touch()
    monkeypatch.setattr(
        native.nodes.folder_paths, "get_full_path", lambda name, _: str(checkpoint) if name == folder else None
    )
    assert native.nodes._resolve_model_file("bundle/vae/diffusion_pytorch_model.safetensors", "KVAE") == checkpoint


@pytest.mark.parametrize("name", ["", "missing.safetensors", "kandinskylab/model"])
def test_missing_models_fail_without_delegating_to_hf_pipeline(native, monkeypatch, name):
    monkeypatch.setattr(native.nodes.folder_paths, "get_full_path", lambda *_: None)
    with pytest.raises(FileNotFoundError, match="Download the Diffusers|not found in ComfyUI"):
        native.nodes._resolve_model_file(name, "KVAE")


def test_native_socket_contract_and_nabla_default(native):
    inputs = native.nodes.Kandinsky6VSRUpscale.INPUT_TYPES()
    assert inputs["required"]["sr_model"][0] == "MODEL"
    assert inputs["required"]["sr_vae"] == ("K6_SR_VAE",)
    assert inputs["optional"]["latent_upscaler"][0] == "K6_LATENT_UPSCALER"
    assert inputs["optional"]["audio"] == ("AUDIO",)
    assert inputs["optional"]["use_nabla"][1]["default"] is True
    assert native.nodes.Kandinsky6VSRUpscale.RETURN_TYPES == ("IMAGE", "FLOAT", "AUDIO")
    assert native.nodes.CATEGORY == "Kandinsky6 SR"


def test_each_stage_uses_comfy_model_management(native):
    run = object.__new__(native.nodes._SRRun)
    run.memory = {"dit": 123, "vae": 456, "latent_upscaler": 789}
    patcher = object()
    for stage, memory in run.memory.items():
        with mock.patch.object(native.nodes.mm, "load_models_gpu") as load_models:
            run._load(patcher, stage)
        load_models.assert_called_once_with([patcher], memory_required=memory)


@pytest.mark.parametrize(
    ("options", "disabled"), [({}, False), ({"use_nabla": True}, False), ({"use_nabla": False}, True)]
)
def test_nabla_choice_is_scoped_to_a_patcher_clone(native, options, disabled):
    model = torch.nn.Module()
    model.diffusion_model = SimpleNamespace(n_grid=1)
    model.model_config = SimpleNamespace(unet_config={"image_model": "kandinsky6_sr"})
    patcher_type = native.nodes.comfy.model_patcher.ModelPatcher
    original = patcher_type(model, torch.device("cpu"), torch.device("cpu"))
    original.model_options["transformer_options"]["foreign_option"] = "preserved"
    clone = original.clone()
    with (
        mock.patch.object(original, "clone", return_value=clone),
        mock.patch.object(native.nodes, "comfy_images_to_tchw_uint8", side_effect=InterruptedError("test stop")),
        pytest.raises(InterruptedError, match="test stop"),
    ):
        native.nodes.Kandinsky6VSRUpscale().upscale(original, None, None, 42, 5, 1, **options)
    assert clone.model_options["transformer_options"]["k6_vsr_disable_nabla"] is disabled
    assert clone.model_options["transformer_options"]["foreign_option"] == "preserved"
    assert "k6_vsr_disable_nabla" not in original.model_options["transformer_options"]


def test_disabled_nabla_does_not_warm_or_compile_kernels(native, make_bundle: BundleFactory):
    patcher = SimpleNamespace(
        model=SimpleNamespace(diffusion_model=SimpleNamespace(n_grid=1), get_dtype_inference=lambda: torch.float32),
        model_options={"transformer_options": {"k6_vsr_disable_nabla": True}},
        load_device=torch.device("cpu"),
    )
    native.bundle_sampling.attach_bundle_sampling(patcher, make_bundle("flow_matching") / "transformer" / WEIGHTS_NAME)
    run = native.nodes._SRRun(patcher, None, None, {}, None)
    with mock.patch.object(native.nodes, "warmup_nabla") as warmup:
        assert run.tiles([], None, seed=42, num_steps=5, tiles_batch_size=1) == []
    warmup.assert_not_called()


def test_registration_is_idempotent_and_preserves_foreign_models(native):
    foreign = mock.Mock(return_value={"foreign": True})
    with (
        mock.patch.object(native.models, "models", []),
        mock.patch.object(native.detection, "detect_unet_config", foreign),
    ):
        native.register.register()
        installed = native.detection.detect_unet_config
        native.register.register()
        assert native.detection.detect_unet_config is installed
        assert native.models.models == [native.supported.Kandinsky6SR]
        assert installed({}, "") == {"foreign": True}


def _patcher_with_dit(image_model="kandinsky6_sr", **attributes):
    return SimpleNamespace(
        model=SimpleNamespace(
            diffusion_model=SimpleNamespace(**attributes),
            model_config=SimpleNamespace(unet_config={"image_model": image_model}),
        )
    )


def test_diffusion_model_loader_reads_sampling_from_the_bundle(native, make_bundle: BundleFactory):
    patcher = _patcher_with_dit(n_grid=PIFLOW_GRID_POINTS)
    weights = make_bundle("piflow") / "transformer" / WEIGHTS_NAME
    with mock.patch.object(native.sd, "load_diffusion_model", mock.Mock(return_value=patcher)):
        native.register.register()
        installed = native.sd.load_diffusion_model
        native.register.register()
        assert native.sd.load_diffusion_model is installed
        assert installed(str(weights), model_options={}) is patcher
    assert native.bundle_sampling.bundle_sampling(patcher)["shift"] == PIFLOW_SHIFT


def test_diffusion_model_loader_leaves_foreign_models_alone(native, tmp_path):
    foreign = SimpleNamespace(model=SimpleNamespace(diffusion_model=torch.nn.Identity()))
    with mock.patch.object(native.sd, "load_diffusion_model", mock.Mock(return_value=foreign)):
        native.register.register()
        assert native.sd.load_diffusion_model(str(tmp_path / "other.safetensors")) is foreign
    assert not hasattr(foreign.model.diffusion_model, "k6_sr_sampling")


def test_diffusion_model_loader_leaves_other_kandinsky6_dits_alone(native, make_bundle: BundleFactory):
    # The Kandinsky 6 text-to-video DiT (kandinsky6 node pack) has ``n_grid`` too, and its Diffusers bundle has no
    # ``sr_params``: reading SR sampling settings from it used to fail the whole load with KeyError.
    other = _patcher_with_dit(image_model="kandinsky6", n_grid=PIFLOW_GRID_POINTS)
    transformer_dir = make_bundle("piflow", name="Kandinsky-6.0-Lite-Diffusers") / "transformer"
    config = json.loads((transformer_dir / "config.json").read_text(encoding="utf-8"))
    del config["sr_params"]
    (transformer_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    weights = transformer_dir / WEIGHTS_NAME
    with mock.patch.object(native.sd, "load_diffusion_model", mock.Mock(return_value=other)):
        native.register.register()
        assert native.sd.load_diffusion_model(str(weights), model_options={}) is other
    assert not hasattr(other.model.diffusion_model, "k6_sr_sampling")


def test_upscale_node_rejects_other_kandinsky6_dits(native):
    other = _patcher_with_dit(image_model="kandinsky6", n_grid=PIFLOW_GRID_POINTS)
    with pytest.raises(ValueError, match="not a Kandinsky6 SR diffusion model"):
        native.nodes.Kandinsky6VSRUpscale().upscale(other, None, None, 42, 5, 1)


@pytest.mark.parametrize("n_grid", [1, 10])
def test_dit_detection_distinguishes_regular_and_distilled_models(native, n_grid):
    config = native.contract.DIT_CONFIG
    model_dim, time_dim = config["model_dim"], config["time_dim"]
    state = {
        "pooled_bias": torch.empty(time_dim, device="meta"),
        "visual_embeddings.in_layer.weight": torch.empty(model_dim, 2 * config["in_visual_dim"] + 1, device="meta"),
        "out_layer.out_layer.weight": torch.empty(config["out_visual_dim"] * n_grid, model_dim, device="meta"),
    }
    for index in range(config["num_visual_blocks"]):
        prefix = f"visual_transformer_blocks.{index}."
        state[prefix + "visual_modulation.out_layer.weight"] = torch.empty(6 * model_dim, time_dim, device="meta")
        state[prefix + "feed_forward.in_layer.weight"] = torch.empty(config["ff_dim"], model_dim, device="meta")
        state[prefix + "self_attention.query_norm.weight"] = torch.empty(sum(config["axes_dims"]), device="meta")
    assert native.register.detect_sr_dit(state, "") == {"image_model": "kandinsky6_sr", "n_grid": n_grid}


def test_vae_loader_builds_eager_codec_without_compiling(native, monkeypatch, tmp_path):
    checkpoint = tmp_path / "vae.safetensors"
    checkpoint.touch()
    architecture = SimpleNamespace(
        encoder_params={"z_channels": 64}, decoder_params={"z_channels": 64}, scaling_factor=0.910344004631042
    )
    module = torch.nn.Linear(1, 1)
    module.init_from_ckpt = mock.Mock()
    patcher = object()
    monkeypatch.setattr(native.nodes, "_resolve_model_file", lambda *_: checkpoint)
    monkeypatch.setattr(native.nodes, "_diffusers_config", lambda _: {"spatial_factor": 16, "temporal_factor": 4})
    monkeypatch.setattr(native.nodes, "kvae_architecture", lambda _: architecture)
    monkeypatch.setattr(native.nodes, "_patcher", lambda *_: patcher)
    monkeypatch.setattr(native.nodes, "_weight_dtype", lambda _: torch.float32)
    with (
        mock.patch.object(native.nodes, "CachedCausalVAE", return_value=module) as constructor,
        mock.patch.object(torch, "compile", side_effect=AssertionError("KVAE must stay eager")) as compile_model,
    ):
        (loaded,) = native.nodes.Kandinsky6SRVAELoader().load_vae("vae.safetensors")
    assert constructor.call_args.kwargs["encoder_conf"]["z_channels"] == 64
    module.init_from_ckpt.assert_called_once_with(str(checkpoint))
    assert loaded.module is module
    assert loaded.patcher is loaded.decoder_patcher is patcher
    assert loaded.scaling_factor == architecture.scaling_factor
    assert not module.training
    assert all(not parameter.requires_grad for parameter in module.parameters())
    compile_model.assert_not_called()


@pytest.mark.parametrize("frames", [1, 2, 5, 9, 31])
def test_eager_vae_keeps_default_temporal_decode_segments(native, monkeypatch, frames):
    chunks = []

    class IdentityDecoder(torch.nn.Module):
        def forward(self, chunk, cache):
            chunks.append(chunk.shape[2])
            return chunk

    codec = object.__new__(native.nodes.CachedCausalVAE)
    torch.nn.Module.__init__(codec)
    codec.conf = {"enc": {"temporal_compress_times": 4}}
    codec.decoder = IdentityDecoder()
    monkeypatch.setattr(codec, "make_empty_cache", lambda _: {})
    monkeypatch.setenv("KVAE_COMPILE", "1")
    monkeypatch.setenv("KVAE_DECODE_SEG", "32")
    latent = torch.arange(frames * 4, dtype=torch.float32).reshape(1, 1, frames, 2, 2)
    with mock.patch.object(torch, "compile", side_effect=AssertionError("KVAE must stay eager")):
        decoded = codec.decode(latent).sample
    expected = [4] * ((frames - 1) // 4)
    if (frames - 1) % 4:
        expected.append((frames - 1) % 4)
    if expected:
        expected[0] += 1
    else:
        expected = [1]
    assert chunks == expected
    torch.testing.assert_close(decoded, latent, rtol=0, atol=0)


@pytest.mark.parametrize("available", [False, True])
def test_optional_natten_import_requires_fused_kernels(native, monkeypatch, available):
    backend = SimpleNamespace(HAS_LIBNATTEN=available)
    monkeypatch.setitem(sys.modules, "natten", backend)
    if available:
        assert native.motion.load_natten() is backend
    else:
        with pytest.raises(RuntimeError, match="fused libnatten kernels are unavailable"):
            native.motion.load_natten()


def test_missing_natten_has_an_actionable_error(native, monkeypatch):
    monkeypatch.setitem(sys.modules, "natten", None)
    with pytest.raises(RuntimeError, match="natten package is not installed"):
        native.motion.load_natten()


def test_single_device_context_parallel_remains_a_noop(native, monkeypatch):
    monkeypatch.setattr(native.distributed, "get_context_parallel_world_size", lambda: 1)
    image = torch.randn(1, 3, 9, 8, 8)
    assert native.distributed._conv_gather(image, dim=2, kernel_size=3) is image
    assert native.distributed._conv_split(image, dim=2, kernel_size=3) is image


@pytest.mark.parametrize("low_vram_conv", [False, True])
def test_split_eager_loader_uses_bundle_and_preserves_old_defaults(native, monkeypatch, tmp_path, low_vram_conv):
    nodes = native.nodes
    options = nodes.Kandinsky6SRVAELoader.INPUT_TYPES()["optional"]["vae_backend"]
    assert options[0] == ["eager", "split_eager"]
    assert options[1]["default"] == "eager"
    assert nodes.Kandinsky6SRVAELoader.INPUT_TYPES()["optional"]["low_vram_conv"][1]["default"] is False
    with pytest.raises(ValueError, match="split_eager"):
        nodes.Kandinsky6SRVAELoader().load_vae("unused", low_vram_conv=True)
    assert nodes.Kandinsky6VSRUpscale.INPUT_TYPES()["optional"]["module_offload"][1]["default"] is False
    path = tmp_path / "diffusion_pytorch_model.safetensors"
    path.touch()
    arch = SimpleNamespace(encoder_params={"z_channels": 64}, decoder_params={"z_channels": 64}, scaling_factor=0.91)
    monkeypatch.setattr(nodes, "_resolve_model_file", lambda *_: path)
    monkeypatch.setattr(nodes, "_diffusers_config", lambda _: {"spatial_factor": 16, "temporal_factor": 4})
    monkeypatch.setattr(nodes, "kvae_architecture", lambda _: arch)
    codec = torch.nn.Module()
    codec.vae = torch.nn.Module()
    codec.vae.encoder = torch.nn.Linear(1, 1)
    codec.vae.decoder = torch.nn.Linear(1, 1)
    monkeypatch.setattr(nodes, "_patcher", lambda model, *_: SimpleNamespace(model=model))
    with (
        mock.patch.object(torch, "compile", side_effect=AssertionError("unexpected compile")),
        mock.patch("kandinsky6_vsr.runtime.core.components.split_vae.SplitEagerKVAE", return_value=codec) as build,
    ):
        options = {"low_vram_conv": True} if low_vram_conv else {}
        (loaded,) = nodes.Kandinsky6SRVAELoader().load_vae(path.name, "split_eager", **options)
    build.assert_called_once_with(arch.encoder_params, arch.decoder_params, str(path), low_vram_conv=low_vram_conv)
    assert loaded.patcher.model is codec.vae.encoder
    assert loaded.decoder_patcher.model is codec.vae.decoder
    assert loaded.scaling_factor == arch.scaling_factor
    assert not loaded.module.training


@pytest.mark.parametrize("with_lu", [False, True])
@pytest.mark.parametrize("offload", [False, True])
@pytest.mark.parametrize("split", [False, True])
def test_module_offload_is_scoped_to_sr_stages(native, monkeypatch, with_lu, offload, split):
    nodes = native.nodes
    device = torch.device("cpu")

    def patcher(name):
        return SimpleNamespace(name=name, load_device=device, offload_device=device, loaded_size=lambda: 0)

    model = patcher("dit")
    model.model = SimpleNamespace(diffusion_model=None, get_dtype_inference=lambda: torch.float32)
    model.model_options = {"transformer_options": {"k6_vsr_disable_nabla": True}}
    vae = nodes.K6SRVAE(None, patcher("encoder"), patcher("decoder") if split else None)
    # A previous workflow may have left both halves resident.
    vae.patcher.loaded_size = vae.decoder_patcher.loaded_size = lambda: 1
    lu = SimpleNamespace(patcher=patcher("lu")) if with_lu else None
    events = []

    def unload(p, *, unload_additional_models):
        assert not unload_additional_models
        events.append(p.name)

    monkeypatch.setattr(nodes.mm, "unload_model_and_clones", unload, raising=False)
    monkeypatch.setattr(nodes.mm, "unload_all_models", mock.Mock(side_effect=AssertionError("global unload")))
    monkeypatch.setattr(nodes.sampling, "sampling_settings", lambda _: {"lq_noise_scale": 0.1, "lq_noise_type": "ddpm"})
    monkeypatch.setattr(nodes.sampling, "sample", lambda _, x, *_args: x)
    run = nodes._SRRun(model, vae, lu, {"dit": 1}, None, module_offload=offload)
    resident = ["encoder", "decoder"] if split else ["encoder"]
    assert events == (resident if offload else [])
    events.clear()
    monkeypatch.setattr(run, "decode", lambda x, _: x)
    out = run.tiles([1, 2], lambda _: torch.zeros(1, 1), seed=42, num_steps=2, tiles_batch_size=1)
    assert len(out) == 2
    stages = ["lu" if with_lu else "encoder", "dit", "decoder" if split else "encoder"]
    assert events == (stages * 2 if offload else [])
    with pytest.raises(InterruptedError), run.stage(model):
        raise InterruptedError
    assert events[-1:] == (["dit"] if offload else [])


@pytest.mark.parametrize("channels", [256, 512])
def test_comfy_split_temporal_assets_match_native_kvae(channels):
    filename = f"t4hw16ch{channels}"
    assets = COMFYUI_PACK_DIR / "kandinsky6_vsr/runtime/core/components/split_vae/assets"
    original = COMFYUI_PACK_DIR.parent / "src/kandinsky_sr/core/components/split_vae/assets"
    assert (assets / f"{filename}.pt").read_bytes() == (original / f"{filename}.pt").read_bytes()
    actual = json.loads((assets / f"{filename}.json").read_text())
    reference = json.loads((original / f"{filename}.json").read_text())
    for key in ("source_weights_sha256", "source_weights_bf16_sha256"):
        assert actual[key] == reference[key]


@pytest.mark.parametrize("low_vram_conv", [False, True])
def test_comfy_split_eager_roundtrip_without_compile(low_vram_conv):
    with mock.patch.object(torch, "compile", side_effect=AssertionError("unexpected compile")):
        split = importlib.import_module("kandinsky6_vsr.runtime.core.components.split_vae")
        params = dict(
            ch=16, ch_mult=(0.125, 1, 2, 4, 8), z_channels=8, temporal_compress_start_level=1, padding_mode="zeros"
        )
        with mock.patch.object(split.SplitVAE, "init_from_ckpt"):
            codec = split.SplitEagerKVAE(
                params, dict(params, out_ch=3, norm_type="rms_norm"), "unused", low_vram_conv=low_vram_conv
            )
        assert codec.vae.encoder.conv_in.low_vram_conv is low_vram_conv
        assert codec.vae.decoder.conv_out.low_vram_conv is low_vram_conv
        assert codec.vae.decoder.up[1].upsample.low_vram_conv is low_vram_conv
        codec.to_empty(device="cpu")
        for p in codec.parameters():
            torch.nn.init.uniform_(p, -0.02, 0.02)
        with torch.inference_mode():
            pixels = torch.randn(1, 3, 9, 32, 48)
            latent, segments = codec.encode(pixels)
            assert segments is None
            assert latent.shape == (1, 8, 3, 2, 3)
            decoded = codec.decode(latent).sample
            assert decoded.shape == pixels.shape
            assert torch.isfinite(decoded).all()


def test_low_vram_decoder_preserves_spatial_context_on_uneven_tiles(monkeypatch):
    decoder = importlib.import_module("kandinsky6_vsr.runtime.core.components.split_vae.split_decoder")
    model = decoder.SplitDecoder3D(
        ch=4, ch_mult=(1, 1, 2, 2, 2), z_channels=4, out_ch=3, norm_type="rms_norm", padding_mode="zeros"
    )
    x = torch.randn(1, 8, 3, 13, 17)
    z = torch.randn(1, 4, 3, 4, 5)
    original = x.clone()
    with torch.inference_mode(), mock.patch.object(model, "piece_3a", wraps=model.piece_3a) as tiles:
        model.conv_out.low_vram_conv = True
        expected = model.piece_3(x, z)
        assert tiles.call_count == 8
        monkeypatch.setattr(decoder, "_LARGE_DECODE_BYTES", 0)
        tiles.reset_mock()
        actual = model.piece_3(x, z)
        assert tiles.call_count == 16
        model.conv_out.low_vram_conv = False
        tiles.reset_mock()
        model.piece_3(x, z)
        assert tiles.call_count == 8
    torch.testing.assert_close(actual, expected)
    assert torch.equal(original, x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton encoder kernel requires CUDA")
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("channels", [16, 128, 256, 1024])
def test_split_encoder_fused_norm_matches_reference(channels, bias):
    pytest.importorskip("triton")
    split = importlib.import_module("kandinsky6_vsr.runtime.core.components.split_vae.split_kvae")
    norm = split.SplittedRMSNorm(channels, bias=bias).to(device="cuda", dtype=torch.bfloat16)
    generator = torch.Generator(device="cuda").manual_seed(42)
    with torch.inference_mode():
        x = torch.randn(1, channels, 3, 7, 18, device="cuda", dtype=torch.bfloat16, generator=generator)
        x = x.contiguous(memory_format=torch.channels_last_3d)[..., ::2]
        x[:, :, 0, 0, 0] = 0
        norm.gamma.uniform_(-1, 1, generator=generator)
        if bias:
            norm.bias.uniform_(-1, 1, generator=generator)
        original = x.clone()
        ref = torch.nn.functional.normalize(x, dim=1, eps=norm.eps) * norm.scale * norm.gamma
        if bias:
            ref = ref + norm.bias
        expected = torch.nn.functional.silu(ref)
        actual = norm.normalize(x)
        assert actual.is_contiguous(memory_format=torch.channels_last_3d)
        torch.testing.assert_close(x, original, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=0.016, atol=0.008)


@pytest.mark.parametrize("module", ["split_kvae", "split_decoder"])
@pytest.mark.parametrize("stride,frames", [(1, 1), (1, 2), (1, 15), (2, 18), (2, 19)])
@pytest.mark.parametrize("padding", ["zeros", "replicate"])
def test_split_conv_preserves_context_at_every_boundary(monkeypatch, module, stride, frames, padding):
    package = "kandinsky6_vsr.runtime.core.components.split_vae"
    ops = importlib.import_module(f"{package}.causal_conv")
    layer = importlib.import_module(f"{package}.{module}").CausalConv3D(
        3, 5, 3, stride=(stride, 1, 1), padding_mode=padding
    )
    x = torch.randn(2, 3, frames, 6, 14)[..., ::2]
    original = x.clone()
    monkeypatch.setattr(ops, "block_frames", lambda _: 4)
    with torch.inference_mode():
        expected = layer(x)
        layer.low_vram_conv = True
        with mock.patch.object(layer.conv, "forward", wraps=layer.conv.forward) as calls:
            actual = layer(x)
        if frames > 2:
            assert calls.call_count > 2
            assert all(call.args[0].size(2) <= 3 + 3 * stride for call in calls.call_args_list)
    torch.testing.assert_close(actual, expected)
    assert torch.equal(original, x)
    assert actual.is_contiguous(memory_format=torch.channels_last_3d)


def test_split_spatial_upsample_matches_whole_clip(monkeypatch):
    decoder = importlib.import_module("kandinsky6_vsr.runtime.core.components.split_vae.split_decoder")
    layer = decoder.SplitPXSUpsample(4, False, padding_mode="zeros")
    x = torch.randn(1, 4, 9, 4, 7)
    original = x.clone()
    monkeypatch.setattr(decoder, "block_frames", lambda _: 4)
    with torch.inference_mode():
        expected = layer(x)
        layer.low_vram_conv = True
        actual = layer(x)
    torch.testing.assert_close(actual, expected)
    assert torch.equal(original, x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton decoder kernel requires CUDA")
@pytest.mark.parametrize("out_channels", [16, 32])
def test_split_decoder_reuse_preserves_shortcut(out_channels):
    pytest.importorskip("triton")
    decoder = importlib.import_module("kandinsky6_vsr.runtime.core.components.split_vae.split_decoder")
    layer = decoder.SplitResnetBlock3D(32, out_channels, zq_ch=8, padding_mode="zeros").to("cuda", torch.bfloat16)
    with torch.inference_mode():
        x = torch.randn(1, 32, 9, 8, 8, device="cuda", dtype=torch.bfloat16).contiguous(
            memory_format=torch.channels_last_3d
        )
        z = torch.randn(1, 8, 3, 2, 2, device="cuda", dtype=torch.bfloat16)
        original = x.clone()
        expected = layer(x, z)
        layer.conv1.low_vram_conv = True
        assert torch.equal(layer(x, z), expected)
        assert torch.equal(x, original)
        assert torch.equal(layer(x, z, reuse_input=True), expected)
        if out_channels == 32:
            assert torch.equal(x, original)


@pytest.mark.parametrize("frames", [1, 2, 11])
def test_split_decoder_accumulates_only_into_projected_shortcut(monkeypatch, frames):
    package = "kandinsky6_vsr.runtime.core.components.split_vae"
    decoder = importlib.import_module(f"{package}.split_decoder")
    monkeypatch.setattr(importlib.import_module(f"{package}.causal_conv"), "block_frames", lambda _: 4)
    layer = decoder.CausalConv3D(4, 4, 3)
    x = torch.randn(1, 4, frames, 6, 8)
    original = x.clone()
    residual = torch.randn_like(x).contiguous(memory_format=torch.channels_last_3d)
    with torch.inference_mode():
        expected = layer(x) + residual
        layer.low_vram_conv = True
        actual = layer(x, residual=residual)
    assert actual.data_ptr() == residual.data_ptr()
    torch.testing.assert_close(actual, expected)
    assert torch.equal(x, original)


def test_comfy_gguf_discovery_is_separate(native, monkeypatch, tmp_path):
    nodes = native.nodes
    paths = nodes.folder_paths
    monkeypatch.setitem(paths.folder_names_and_paths, nodes._GGUF_FOLDER, ([str(tmp_path)], {".gguf"}))
    monkeypatch.setitem(paths.folder_names_and_paths, "diffusion_models", ([str(tmp_path)], {".safetensors"}))
    monkeypatch.setattr(paths, "filename_list_cache", {})
    (tmp_path / "weights.gguf").touch()
    (tmp_path / "weights.safetensors").touch()
    loader = nodes.NODE_CLASS_MAPPINGS["Kandinsky6SRGGUFLoader"]
    assert loader.INPUT_TYPES()["required"]["gguf_name"][0] == ["weights.gguf"]
    assert paths.get_filename_list("diffusion_models") == ["weights.safetensors"]
    assert loader.RETURN_TYPES == ("MODEL",)
    with pytest.raises(FileNotFoundError, match="transformer"):
        loader().load_model("weights.gguf")


@pytest.mark.parametrize("level,expected", [(-1.5, 1), (-0.5, 2), (0.25, 4), (1.5, 4)])
def test_low_vram_encoder_bounds_tiles_without_extra_recursive_cuts(monkeypatch, level, expected):
    split = importlib.import_module("kandinsky6_vsr.runtime.core.components.split_vae.split_kvae")
    monkeypatch.setattr(split, "get_n_tile_log", lambda *_: level)
    encoder = mock.Mock(ch=128)
    encoder.conv_in.low_vram_conv = True
    encoder.forward_1.return_value = 1
    encoder.forward_2.return_value = 2
    encoder.forward_4w.return_value = 4
    vae = SimpleNamespace(encoder=encoder)
    assert split.SplitVAE.encode(vae, torch.empty(1, 3, 5, 64, 96)) == expected
    encoder.conv_in.low_vram_conv = False
    baseline = 1 if level <= 0 else (2 if level <= 1 else 4)
    assert split.SplitVAE.encode(vae, torch.empty(1, 3, 5, 64, 96)) == baseline
