"""Regressions for CPU loading and non-overlapping SR residency; no GPU needed."""
# ruff: noqa: PLR2004 -- literal expected shapes/strip counts in regression tests

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from kandinsky_sr.core.algo.tiling_utils import blend_spatial_decode, spatial_decode_spans
from kandinsky_sr.core.components.model.compiled_kvae import CompiledCachedCausalVAE
from kandinsky_sr.core.components.split_vae import SplitSRVAE
from kandinsky_sr.pipeline import stages, warmup
from kandinsky_sr.pipeline.sr_pipeline import Kandinsky6SRPipeline, RunConfig
from kandinsky_sr.pipeline.vae_offload import register_vae


class StrictOffload:
    strategy = "module"

    def __init__(self):
        self.active = ()
        self.events = []
        self.registered = {}
        self.released = []

    def register(self, name, module):
        self.registered[name] = module

    def release(self, *names):
        assert not self.active
        self.released.append(names)

    @contextmanager
    def use(self, *names):
        assert not self.active, f"Nested residency: {self.active} -> {names}"
        self.active = names
        self.events.append(names)
        try:
            yield
        finally:
            self.active = ()


def _kvae(backend):
    model = CompiledCachedCausalVAE.__new__(CompiledCachedCausalVAE)
    torch.nn.Module.__init__(model)
    model.encoder = torch.nn.Identity()
    model.decoder = torch.nn.Identity()
    model.config = SimpleNamespace()
    return model if backend == "torch" else SplitSRVAE(model, compile_kernels=backend == "split")


@pytest.mark.parametrize("backend", [None, "torch", "split", "split_eager"])
@pytest.mark.parametrize("pixels", [False, True])
@pytest.mark.parametrize("fail_decode", [False, True])
def test_native_stages_never_overlap_dit_and_vae(monkeypatch, pixels, fail_decode, backend):
    offload = StrictOffload()
    vae = _kvae(backend) if backend else object()
    if backend:
        register_vae(offload, vae)
        model = vae if backend == "torch" else vae.vae
        assert offload.registered == {"vae_encoder": model.encoder, "vae_decoder": model.decoder}
    encoder = ("vae_encoder",) if backend else ("vae",)
    decoder = ("vae_decoder",) if backend else ("vae",)
    latent = torch.ones(1, 2, 2, 1)
    state = SimpleNamespace(batch_size=1, duration=1, height=2, width=2)

    def encode(*args):
        assert offload.active == encoder
        return latent

    def prepare(**kwargs):
        assert offload.active == ("dit",)
        assert kwargs["lq_latents"] is latent
        assert kwargs["n_samples"] == 1
        return state

    def text(**kwargs):
        assert offload.active == ("dit",)
        return object()

    def denoise(**kwargs):
        assert offload.active == ("dit",)
        return latent

    def decode(**kwargs):
        assert offload.active == decoder
        assert kwargs["spatial_splits"] == 2
        if fail_decode:
            raise RuntimeError("decode failed")
        return latent

    monkeypatch.setattr(stages, "_encode_lq_videos", encode)
    monkeypatch.setattr(stages, "prepare_latents", prepare)
    monkeypatch.setattr(stages, "text_encode", text)
    monkeypatch.setattr(stages, "denoise", denoise)
    monkeypatch.setattr(stages, "vae_decode", decode)
    inputs = {"lq_videos": [torch.zeros(1)]} if pixels else {"lq_latents": latent, "n_samples": 1}
    kwargs = dict(dit=object(), vae=vae, scale_factor=(1, 1, 1), offload=offload, decode_spatial_splits=2, **inputs)
    if fail_decode:
        with pytest.raises(RuntimeError, match="decode failed"):
            stages.run_stages(**kwargs)
    else:
        assert stages.run_stages(**kwargs) is latent
    assert offload.active == ()
    assert offload.events == ([encoder] if pixels else []) + [("dit",), decoder]
    if backend:
        assert offload.released == ([encoder] if pixels else []) + [decoder]


def test_offload_cleanup_on_failed_pipeline_call():
    offload = StrictOffload()
    pipe = Kandinsky6SRPipeline.__new__(Kandinsky6SRPipeline)
    pipe.offload = offload
    pipe.vae = _kvae("split_eager")
    pipe.latent_upscaler = None
    register_vae(offload, pipe.vae)
    with pytest.raises(ValueError, match="pass exactly one"):
        pipe()
    assert offload.released == [("dit", "vae_encoder", "vae_decoder")]


@pytest.mark.parametrize("separate", [False, True])
def test_latent_upscaler_finishes_before_native_or_custom_sampler(monkeypatch, separate):
    offload = StrictOffload()
    config = RunConfig(device="cpu", resolution_scale=2, num_steps=3)
    components = SimpleNamespace(
        dit=object(), vae=object(), cached_text_embeds=None, sr_params=SimpleNamespace(scheduler_scale=5)
    )
    monkeypatch.setattr(stages, "_component_params", lambda _: components.sr_params)
    monkeypatch.setattr(stages, "_generate_kwargs", lambda *args, **kwargs: kwargs)

    def prepare(chunk):
        assert offload.active == ("latent_upscaler",)
        return chunk

    def native(**kwargs):
        assert not offload.active
        assert kwargs["offload"] is offload
        assert kwargs["decode_spatial_splits"] == 2
        return torch.zeros(1, 3, 1, 2, 2)

    if separate:
        components.vae = _kvae("torch")
        register_vae(offload, components.vae)

    def custom(**kwargs):
        assert offload.active == (("dit", "vae_encoder", "vae_decoder") if separate else ("dit", "vae"))
        return torch.zeros(1, 3, 1, 2, 2)

    config.decode_spatial_splits = 2
    monkeypatch.setattr(stages, "run_stages", native)
    for sampler in [None, custom]:
        components.sampler = sampler
        result = stages._run_tile_batches(
            [torch.zeros(1, 2, 2, 1)], components, config, (1, 1, 1), stage=None, offload=offload, prepare_chunk=prepare
        )
        assert len(result) == 1
        assert not offload.active


@pytest.mark.parametrize("width,splits,overlap", [(48, 2, 4), (47, 2, 4), (48, 3, 0), (48, 3, 4)])
def test_decode_strips_have_no_gaps_or_dark_seams(width, splits, overlap):
    spans = spatial_decode_spans(width, splits, overlap)
    parts = [torch.full((1, 3, 1, 8, (end - start) * 16), 128, dtype=torch.uint8) for start, end in spans]
    decoded = blend_spatial_decode(parts, spans, width, overlap)
    assert decoded.shape[-1] == width * 16
    assert torch.all(decoded == 128)


def test_compiled_vae_warmup_only_decodes_strip_widths(monkeypatch):
    widths = []
    vae = SimpleNamespace(
        parameters=lambda: iter(()),
        decode_spatial_splits=2,
        decode_spatial_overlap=4,
        decode=lambda z: widths.append(z.shape[-1]),
    )
    components = SimpleNamespace(
        dit=SimpleNamespace(in_visual_dim=1), vae=vae, sr_params=SimpleNamespace(visual_size=[512])
    )
    monkeypatch.setattr(warmup.constants, "VAE_SPATIAL_FACTOR", 16)
    warmup.compile_vae_decode(components, "cpu", bases=[(512, 768)])
    assert widths == [28]


def test_module_offload_warms_only_decoder(monkeypatch):
    offload = StrictOffload()
    vae = _kvae("torch")
    register_vae(offload, vae)
    active = []
    vae.decode = lambda _z: active.append(offload.active)
    components = SimpleNamespace(
        dit=SimpleNamespace(in_visual_dim=1), vae=vae, sr_params=SimpleNamespace(visual_size=[512]), offload=offload
    )
    monkeypatch.setattr(warmup.constants, "VAE_SPATIAL_FACTOR", 16)
    warmup.compile_vae_decode(components, "cpu", bases=[(512, 768), (768, 512)])
    assert active == [("vae_decoder",), ("vae_decoder",)]
    assert offload.events == offload.released == [("vae_decoder",)]


def test_resident_kvae_preserves_single_registration():
    offload = StrictOffload()
    offload.strategy = "none"
    vae = _kvae("split")
    register_vae(offload, vae)
    assert offload.registered == {"vae": vae}


@pytest.mark.parametrize("backend", ["torch", "split", "split_eager"])
@pytest.mark.parametrize("outer_stage", [True, False])
def test_block_warmup_accepts_k6_and_direct_calls(monkeypatch, backend, outer_stage):
    class BlockOffload(StrictOffload):
        strategy = "block"

        @contextmanager
        def use(self, name):
            assert not torch.is_grad_enabled()
            assert name == "vae" and self.registered[name] is vae
            with super().use(name):
                yield

    offload = BlockOffload()
    vae = _kvae(backend)
    register_vae(offload, vae)
    assert offload.registered == {"vae": vae}

    # Simulate K6 binding the KVAE weights to CUDA while its stage is active.
    def parameters():
        yield SimpleNamespace(dtype=torch.bfloat16, is_cuda=bool(offload.active))

    calls = []

    def decode(_z):
        assert not torch.is_grad_enabled()
        calls.append(offload.active)

    vae.parameters = parameters
    vae.decode = decode
    pipe = SimpleNamespace(
        dit=SimpleNamespace(in_visual_dim=1), vae=vae, sr_params=SimpleNamespace(visual_size=[512]), offload=offload
    )
    monkeypatch.setattr(warmup.constants, "VAE_SPATIAL_FACTOR", 16)
    if outer_stage:
        with torch.no_grad(), pipe.offload.use("vae"):
            warmup.compile_vae_decode(pipe, "cpu", bases=[(512, 768)])
            assert offload.active == ("vae",)
    else:
        with torch.enable_grad():
            warmup.compile_vae_decode(pipe, "cpu", bases=[(512, 768)])
            assert torch.is_grad_enabled()
    assert calls == offload.events == [("vae",)]
    assert not offload.active
