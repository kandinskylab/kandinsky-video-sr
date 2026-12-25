"""Contract of the split SR VAE wrapper. Weight loading stays on the GPU check."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from kandinsky_sr.core.components.split_vae import compile_switch, split_kvae
from kandinsky_sr.core.components.split_vae.adapter import SplitSRVAE
from kandinsky_sr.core.components.split_vae.split_decoder import SplitDecoder3D
from kandinsky_sr.core.components.split_vae.split_kvae import (
    DEFAULT_TEMPORAL_ASSETS,
    EffDownsampleV2,
    SplitEncoder3D,
    SplitVAE,
    _check_fitted_temporal,
    get_n_tile_log,
    read_kvae_state,
)
from kandinsky_sr.core.components.split_vae.vae_fused_norm import fused_spatial_norm

_PIXEL_MIDPOINT = 128.0


class _Inner(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(scaling_factor=0.5)
        self.weight = nn.Parameter(torch.zeros(1))

    def encode(self, x: torch.Tensor, exact: bool = True) -> torch.Tensor:
        del exact
        return x[:, :1]

    def decode(self, z: torch.Tensor, seg_len: int = 16) -> torch.Tensor:
        del seg_len
        return z + 1


def test_split_sr_vae_matches_pipeline_calls() -> None:
    vae = SplitSRVAE(_Inner())
    latent, splits = vae.encode(torch.zeros(1, 4))
    assert splits is None
    assert tuple(latent.shape) == (1, 1)
    decoded = vae.decode(torch.zeros(1, 2))
    assert tuple(decoded.sample.shape) == (1, 2)
    assert torch.equal(decoded.sample, torch.ones(1, 2))
    assert float(vae.normalize_data(torch.tensor(_PIXEL_MIDPOINT))) == 0.0
    assert float(vae.denormalize_data(torch.tensor(0.0))) == _PIXEL_MIDPOINT


def test_split_sr_vae_encodes_a_batch_one_video_at_a_time() -> None:
    seen: list[int] = []

    class _One(_Inner):
        def encode(self, x: torch.Tensor, exact: bool = True) -> torch.Tensor:
            del exact
            seen.append(int(x.shape[0]))
            if x.shape[0] != 1:
                raise AssertionError(f"expected one video, got {x.shape[0]}")
            return x[:, :1] + x.sum()

    vae = SplitSRVAE(_One())
    videos = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
    latent, splits = vae.encode(videos)
    alone = torch.cat([vae.vae.encode(videos[index : index + 1]) for index in range(2)], dim=0)
    assert splits is None
    assert seen[:2] == [1, 1]
    assert torch.equal(latent, alone)


def test_fitted_temporal_assets_ship_with_the_package() -> None:
    root = Path(__file__).resolve().parents[1]
    assets = root / "src" / "kandinsky_sr" / "core" / "components" / "split_vae" / "assets"
    assert (assets / "t4hw16ch256.pt").is_file()
    assert (assets / "t4hw16ch512.pt").is_file()
    assert (assets / "t4hw16ch256.json").is_file()
    assert (assets / "t4hw16ch512.json").is_file()


def test_large_frame_estimate_skips_the_missing_split_level() -> None:
    four_tiles = 2
    assert get_n_tile_log((121, 1440, 2560), 128, True) > four_tiles
    assert get_n_tile_log((121, 1080, 1920), 128, True) <= four_tiles


@pytest.mark.parametrize("shape", [(281, 720, 1280), (289, 720, 1280), (121, 1056, 2048), (121, 1088, 1968)])
def test_halo_can_push_tile_level_above_four(shape):
    four_tiles = 2
    assert get_n_tile_log(shape, 128, True) > four_tiles


def test_exact_untiled_boundary():
    assert get_n_tile_log((1, 8192, 8192), 128, True) == 0


@pytest.mark.parametrize("channels", [256, 512])
def test_first_frame_matches_longer_input(channels: int):
    layer = EffDownsampleV2(channels // 2, compress_time=True)
    weights = torch.load(DEFAULT_TEMPORAL_ASSETS / f"t4hw16ch{channels}.pt", map_location="cpu", weights_only=True)
    layer.temporal_conv.load_state_dict(weights)
    x = torch.randn(1, channels, 5, 4, 4, generator=torch.Generator().manual_seed(42))
    with torch.inference_mode(), compile_switch.split_compile_mode(False):
        torch.testing.assert_close(layer.temporal(x[:, :, :1]), layer.temporal(x)[:, :, :1])


def _encoder_only(ch: int) -> SplitVAE:
    model = SplitVAE.__new__(SplitVAE)
    nn.Module.__init__(model)
    model.encoder = SplitEncoder3D(
        ch=ch,
        ch_mult=(0.125, 1, 2, 4, 8),
        z_channels=8,
        temporal_compress_start_level=1,
        padding_mode="zeros",
    )
    return model.eval()


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("outer", [False, True], ids=["four_tiles", "recursive"])
def test_exact_encoder_matches_untiled_across_seams(monkeypatch, vertical, outer):
    """Force the large-video paths on a small input so a full FP64 reference fits on CPU."""
    with torch.random.fork_rng(devices=[]), torch.no_grad(), compile_switch.split_compile_mode(False):
        torch.manual_seed(42)
        model = _encoder_only(16).double()
        # An odd number of latent columns also exercises unequal halves.
        long_side = 656
        x = torch.randn(1, 3, 1, 64, long_side, dtype=torch.float64)
        if vertical:
            x = x.transpose(-2, -1).contiguous()
        expected = model.encoder.forward_1(x)
        calls = []

        def tile_level(shape, channels, exact):
            assert exact
            calls.append(shape)
            return 3 if outer and max(shape[1:]) == long_side else 2

        monkeypatch.setattr(split_kvae, "get_n_tile_log", tile_level)
        actual = model.encode(x, exact=True)
        assert len(calls) == (3 if outer else 1)
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("vertical", [False, True])
def test_default_recursive_encoder_uses_two_latent_cells_per_side(monkeypatch, vertical):
    with torch.random.fork_rng(devices=[]), torch.no_grad(), compile_switch.split_compile_mode(False):
        torch.manual_seed(42)
        model = _encoder_only(16).double()
        x = torch.randn(1, 3, 5, 64, 656, dtype=torch.float64)
        if vertical:
            x = x.transpose(-2, -1).contiguous()
        axis = -2 if vertical else -1
        # The stride-aligned midpoint is 320. Encode each half with 32 extra pixels.
        left = model.encoder.forward_1(x.narrow(axis, 0, 352))
        right = model.encoder.forward_1(x.narrow(axis, 288, 368))
        expected = torch.cat((left.narrow(axis, 0, 20), right.narrow(axis, 2, 21)), dim=axis)
        monkeypatch.setattr(split_kvae, "get_n_tile_log", lambda shape, *_: 3 if shape[1:] == x.shape[-2:] else 2)
        torch.testing.assert_close(model.encode(x), expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(
    ("shape", "tile_limit"),
    [((289, 720, 1280), 8), ((121, 1440, 2560), 8), ((361, 1088, 1920), 16), ((361, 2160, 3840), 64)],
)
def test_recursive_encoder_preserves_shape_and_tile_budget(shape, tile_limit):
    with torch.device("meta"), torch.no_grad(), compile_switch.split_compile_mode(False):
        model = _encoder_only(128)
        tile_sizes = []

        def capture_size(module, args):
            # The first full-width feature map in piece_1 is the limiting allocation.
            x = args[0]
            tile_sizes.append(model.encoder.ch * x.shape[2] * x.shape[3] * x.shape[4])

        model.encoder.down[1].block[0].register_forward_pre_hook(capture_size)
        result = model.encode(torch.empty(1, 3, *shape))
        t, h, w = shape
        single_grid_tiles = 4
        assert single_grid_tiles < len(tile_sizes) <= tile_limit
        assert max(tile_sizes) <= 2**31
        assert result.shape == (1, 8, (t - 1) // 4 + 1, h // 16, w // 16)


def test_encoder_stops_when_halo_would_repeat_input():
    with torch.device("meta"):
        model = _encoder_only(128)
        with pytest.raises(ValueError, match="Reduce the number of input frames"):
            model.encode(torch.empty(1, 3, 1201, 448, 448), exact=True)


def test_training_ckpt_keys_are_flattened(tmp_path: Path) -> None:
    path = tmp_path / "kvae.ckpt"
    weight = torch.zeros(1)
    torch.save(
        {
            "state_dict": {
                "loss.foo": weight,
                "decoder.up.0.upsample.weight": weight,
                "encoder.down.2.downsample.temporal_conv.conv.weight": weight,
                "decoder.conv_b.conv.weight": weight,
                "encoder.down.1.downsample.temporal_conv.0.conv.weight": weight,
                "regularizer.sample.temporal_conv.conv.bias": weight,
            }
        },
        path,
    )
    state = read_kvae_state(str(path))
    assert "loss.foo" not in state
    assert "decoder.up.0.upsample.weight" in state
    assert "decoder.conv_b.weight" in state
    assert "encoder.down.2.downsample.temporal_conv.conv.weight" in state
    assert "encoder.down.1.downsample.temporal_conv.0.conv.weight" in state
    assert "regularizer.sample.temporal_conv.bias" in state


def test_training_ckpt_keeps_every_decoder_parameter(tmp_path: Path):
    with torch.device("meta"):
        decoder = SplitDecoder3D(
            ch=128, ch_mult=(0.125, 1, 2, 4, 8), out_ch=3, z_channels=64, zq_ch=64, norm_type="rms_norm"
        )
    path = tmp_path / "kvae.ckpt"
    state = {"decoder." + key: tensor for key, tensor in decoder.state_dict().items()}
    assert any(".upsample." in key for key in state)
    torch.save({"state_dict": state}, path)
    loaded = read_kvae_state(str(path))
    decoder.load_state_dict({k.removeprefix("decoder."): v for k, v in loaded.items()}, strict=True)


def test_fitted_temporal_checksum_is_required(tmp_path: Path) -> None:
    fitted = tmp_path / "t4hw16ch256.pt"
    fitted.write_bytes(b"")
    source = {"encoder.down.1.downsample.temporal_conv.0.conv.weight": torch.zeros(1)}
    prefix = "encoder.down.1.downsample.temporal_conv."
    with pytest.raises(FileNotFoundError):
        _check_fitted_temporal(fitted, source, prefix)
    (tmp_path / "t4hw16ch256.json").write_text('{"source_weights_sha256": "' + ("0" * 64) + '"}\n')
    with pytest.raises(ValueError, match="do not match"):
        _check_fitted_temporal(fitted, source, prefix)


def kernel_digest(kernels: dict[str, torch.Tensor], prefix: str) -> str:
    """sha256 over the kernels' names and raw bytes, the way the fitted-asset sidecars record it."""
    digest = hashlib.sha256()
    for key in sorted(kernels):
        digest.update(key.removeprefix(prefix).encode())
        digest.update(kernels[key].contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


@pytest.mark.parametrize("stored_dtype", [torch.float32, torch.bfloat16])
def test_fitted_temporal_check_accepts_the_kernels_as_fit_or_cast_to_bf16(
    tmp_path: Path, stored_dtype: torch.dtype
) -> None:
    """A bf16 VAE release stores the fp32 kernels the assets were fit to, rounded to bf16."""
    prefix = "encoder.down.1.downsample.temporal_conv."
    fit = {f"{prefix}0.conv.weight": torch.linspace(-1, 1, 7), f"{prefix}0.conv.bias": torch.tensor([0.1, 0.3])}
    fitted = tmp_path / "t4hw16ch256.pt"
    fitted.with_suffix(".json").write_text(
        json.dumps(
            {
                "source_weights_sha256": kernel_digest(fit, prefix),
                "source_weights_bf16_sha256": kernel_digest(
                    {key: value.to(torch.bfloat16) for key, value in fit.items()}, prefix
                ),
            }
        )
    )

    _check_fitted_temporal(fitted, {key: value.to(stored_dtype) for key, value in fit.items()}, prefix)
    with pytest.raises(ValueError, match="do not match"):
        _check_fitted_temporal(fitted, {key: value.to(torch.float16) for key, value in fit.items()}, prefix)


def test_split_compile_mode_picks_the_kernel_at_call_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """The mode is read on each call, so it applies to kernels decorated at import, and is restored on exit."""
    monkeypatch.setattr(
        compile_switch.torch, "compile", lambda function, **kwargs: lambda *args: ("compiled", function(*args))
    )
    kernel = compile_switch.split_compile(lambda value: value + 1)
    expected = 2

    assert kernel(1) == ("compiled", expected)
    with compile_switch.split_compile_mode(False):
        assert kernel(1) == expected
    assert kernel(1) == ("compiled", expected)


def test_each_split_sr_vae_keeps_its_own_compile_choice() -> None:
    """Building a second VAE with another choice must not switch the first one."""
    seen: list[tuple[str, bool]] = []

    class _Recording(_Inner):
        def encode(self, x: torch.Tensor, exact: bool = True) -> torch.Tensor:
            seen.append(("encode", compile_switch.SplitCompileState.enabled))
            return super().encode(x, exact)

        def decode(self, z: torch.Tensor, seg_len: int = 16) -> torch.Tensor:
            seen.append(("decode", compile_switch.SplitCompileState.enabled))
            return super().decode(z, seg_len)

    compiled = SplitSRVAE(_Recording(), compile_kernels=True)
    eager = SplitSRVAE(_Recording(), compile_kernels=False)
    for vae in (compiled, eager, compiled):
        vae.encode(torch.zeros(1, 4))
        vae.decode(torch.zeros(1, 2))

    compiled_calls = [("encode", True), ("decode", True)]
    eager_calls = [("encode", False), ("decode", False)]
    assert seen == compiled_calls + eager_calls + compiled_calls
    assert compile_switch.SplitCompileState.enabled is True


def test_encoder_norm_keeps_autograd() -> None:
    layer = split_kvae.SplittedRMSNorm(16, bias=True)
    x = torch.randn(1, 16, 2, 3, 5, requires_grad=True)
    with compile_switch.split_compile_mode(False):
        layer.normalize(x).sum().backward()
    for tensor in (x, layer.gamma, layer.bias):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires CUDA")
@pytest.mark.parametrize("channels", [16, 128, 256, 1024])
@pytest.mark.parametrize("bias", [False, True])
def test_encoder_fused_norm_matches_pytorch(channels: int, bias: bool) -> None:
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 requires a compatible CUDA device")
    layer = split_kvae.SplittedRMSNorm(channels, bias=bias).to(device="cuda", dtype=torch.bfloat16)
    generator = torch.Generator(device="cuda").manual_seed(42)
    with torch.inference_mode(), compile_switch.split_compile_mode(False):
        x = torch.randn(1, channels, 3, 7, 18, generator=generator, device="cuda", dtype=torch.bfloat16)
        x = x.contiguous(memory_format=torch.channels_last_3d)[..., ::2]
        x[:, :, 0, 0, 0] = 0
        layer.gamma.uniform_(-1, 1, generator=generator)
        if bias:
            layer.bias.uniform_(-1, 1, generator=generator)
        original = x.clone()
        ref = nn.functional.normalize(x, dim=1, eps=layer.eps) * layer.scale * layer.gamma
        if bias:
            ref = ref + layer.bias
        expected = nn.functional.silu(ref)
        actual = layer.normalize(x)
        assert actual.is_contiguous(memory_format=torch.channels_last_3d)
        torch.testing.assert_close(x, original, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=0.016, atol=0.008)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires CUDA")
def test_decoder_norm_still_modulates_with_latents() -> None:
    gen = torch.Generator().manual_seed(42)
    x = torch.randn(1, 16, 3, 4, 6, generator=gen)
    gamma = torch.rand(16, 1, 1, 1, generator=gen)
    y = torch.randn(1, 16, 2, 2, 3, generator=gen)
    b = torch.randn(1, 16, 2, 2, 3, generator=gen)

    def norm(x, gamma, y, b):
        return fused_spatial_norm(x, gamma, None, y, b, (0, 0), (4, 6), eps=1e-5, scale=4.0, activation="silu")

    with torch.inference_mode():
        expected = norm(x, gamma, y, b)
        actual = norm(x.cuda(), gamma.cuda(), y.cuda(), b.cuda())
        torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires CUDA")
def test_only_eager_bf16_inference_uses_fused_encoder_norm(monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 requires a compatible CUDA device")
    from kandinsky_sr.core.components.split_vae import vae_fused_norm_kernel  # noqa: PLC0415 - Triton needs CUDA

    layer = split_kvae.SplittedRMSNorm(16).to(device="cuda", dtype=torch.bfloat16)
    x = torch.randn(1, 16, 2, 4, 5, device="cuda", dtype=torch.bfloat16)
    marker = torch.full_like(x, torch.nan)
    monkeypatch.setattr(vae_fused_norm_kernel, "launch_encoder_norm", lambda *_: marker)
    with compile_switch.split_compile_mode(False):
        assert layer.normalize(x).requires_grad
        with torch.inference_mode():
            assert layer.normalize(x) is marker
            assert layer.normalize(x.float()) is not marker
            with torch.autocast("cuda", dtype=torch.bfloat16):
                assert layer.normalize(x) is not marker
    with torch.inference_mode(), compile_switch.split_compile_mode(True):
        assert torch.isfinite(layer.normalize(x)).all()
