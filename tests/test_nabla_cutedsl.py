"""Geometry and mask shape of the 128-block SR NABLA."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import subprocess
import sys

import pytest
import torch

from kandinsky_sr.core.components.model import nabla_cutedsl
from kandinsky_sr.core.components.model.nabla_cutedsl import (
    ATTN_BLOCK,
    CUTEDSL_KERNEL,
    SR_LATENT_BASES,
    block_mask_from_dense,
    coarsen_mask_2x2,
    install_nabla_cutedsl,
    nabla_topcdf,
    nabla_topcdf_sum,
    sr_nabla_block_mask,
    sr_sequence_fits_cutedsl,
    topcdf_mask,
)
from kandinsky_sr.core.components.model.utils import block_mask_from_bool

_ODD_LATENT_FRAMES = (31, 61)
_ATTN_REL_L2 = 0.05
_MASK_DISAGREE = 0.01
_FLASH_MAX_ERROR = 0.02


def test_trained_bases_divide_by_128() -> None:
    for height, width in SR_LATENT_BASES:
        for frames in (1, *_ODD_LATENT_FRAMES):
            assert sr_sequence_fits_cutedsl(frames, height, width)


def test_temporal_pair_does_not_fit_odd_clip() -> None:
    for height, width in SR_LATENT_BASES:
        for frames in _ODD_LATENT_FRAMES:
            assert frames % 2 == 1
            assert (frames * height * width) % ATTN_BLOCK == 0


def test_coarsen_is_or_of_two_by_two() -> None:
    fine = torch.tensor(
        [
            [1, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 1],
            [0, 0, 0, 0],
        ],
        dtype=torch.bool,
    )
    coarse = coarsen_mask_2x2(fine)
    assert coarse.tolist() == [[True, False], [False, True]]


def test_topcdf_does_not_force_the_last_block() -> None:
    """Mass on block 0 must not open the last key block."""
    scores = torch.tensor([[0.97, 0.01, 0.01, 0.01]])
    mask = topcdf_mask(scores, threshold=0.9)
    assert bool(mask[0, 0])
    assert not bool(mask[0, -1])


def test_document_mask_blocks_the_neighboring_tile() -> None:
    """STA wider than a tile still cannot see the other tile's keys."""
    frames, height, width, dim = 2, 16, 16, 8
    tokens = frames * height * width
    query = torch.randn(1, 1, tokens, dim)
    key = torch.randn(1, 1, tokens, dim)
    seqlens = torch.tensor([0, 1, 2], dtype=torch.int32)
    mask = nabla_topcdf(query, key, (frames, height, width), sta=(11, 7, 7), seqlens=seqlens)
    blocks_per_doc = (height * width) // ATTN_BLOCK
    assert not bool(mask[..., :blocks_per_doc, blocks_per_doc:].any())
    assert not bool(mask[..., blocks_per_doc:, :blocks_per_doc].any())
    assert bool(mask[..., :blocks_per_doc, :blocks_per_doc].any())
    assert bool(mask[..., blocks_per_doc:, blocks_per_doc:].any())


def test_topcdf_mask_is_half_the_fine_grid() -> None:
    frames, height, width, dim = 1, 16, 16, 8
    tokens = frames * height * width
    query = torch.randn(1, 2, tokens, dim)
    key = torch.randn(1, 2, tokens, dim)
    shape = (frames, height, width)
    mask = nabla_topcdf(query, key, shape, threshold=0.8, sta=None)
    assert mask.shape == (1, 2, tokens // ATTN_BLOCK, tokens // ATTN_BLOCK)
    assert mask.dtype == torch.bool
    block_mask = sr_nabla_block_mask(query, key, shape, sta=None)
    assert block_mask.BLOCK_SIZE == (ATTN_BLOCK, ATTN_BLOCK)
    assert block_mask.shape[-1] == tokens


def _blocked_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Dense attention with a 128-token block mask expanded back to tokens."""
    block = query.shape[-2] // mask.shape[-1]
    token_mask = mask.repeat_interleave(block, -2).repeat_interleave(block, -1)
    scores = (query @ key.transpose(-2, -1)) * query.shape[-1] ** -0.5
    weights = torch.softmax(scores.masked_fill(~token_mask, float("-inf")), dim=-1)
    return weights @ value


def _local_block_qk(tokens: int, dim: int, scale: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Each 64-token block matches itself and its two neighbors. ``scale`` peaks the softmax."""
    prototypes = torch.nn.functional.normalize(torch.randn(tokens // 64, dim), dim=-1)
    mixed = prototypes + 0.5 * torch.roll(prototypes, 1, 0) + 0.5 * torch.roll(prototypes, -1, 0)
    query = torch.nn.functional.normalize(mixed, dim=-1).repeat_interleave(64, 0)
    key = prototypes.repeat_interleave(64, 0)
    value = torch.randn(tokens, dim)
    return query[None, None] * scale, key[None, None] * scale, value[None, None]


def test_pool128_stays_close_to_sum() -> None:
    """Attention error of the 8×16 mean-pool against softmax-at-64 then 2×2 sum."""
    torch.manual_seed(0)
    frames, height, width, dim = 4, 32, 32, 32
    tokens = frames * height * width
    query, key, value = _local_block_qk(tokens, dim, scale=8.0)
    shape = (frames, height, width)
    pooled = nabla_topcdf(query, key, shape, sta=None)
    summed = nabla_topcdf_sum(query, key, shape, sta=None)
    left = _blocked_attention(query, key, value, pooled)
    right = _blocked_attention(query, key, value, summed)
    rel = (left - right).norm() / right.norm()
    assert rel < _ATTN_REL_L2, rel.item()
    assert (pooled != summed).float().mean() < _MASK_DISAGREE


_CUDA = torch.device("cuda:0")


def missing_distribution(name: str) -> str:
    raise importlib.metadata.PackageNotFoundError(name)


def test_flash_attn_2_does_not_count_as_fa4(monkeypatch: pytest.MonkeyPatch) -> None:
    """flash-attn 2.8 installs its own flash_attn.cute without block sparsity; only flash-attn-4 enables cutedsl."""
    monkeypatch.setattr(importlib.util, "find_spec", lambda _: object())
    monkeypatch.setattr(importlib.metadata, "version", missing_distribution)
    assert not nabla_cutedsl.fa4_installed()


def test_flash_attn_4_metadata_without_module_does_not_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """Uninstalling flash-attn 2 after flash-attn-4 removes the shared flash_attn/cute files, not FA4's metadata."""
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "4.0.0b39")
    monkeypatch.setattr(importlib.util, "find_spec", lambda _: None)
    assert not nabla_cutedsl.fa4_installed()


def test_flash_attn_4_distribution_and_module_enable_cutedsl(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "4.0.0b39")
    monkeypatch.setattr(importlib.util, "find_spec", lambda _: object())
    assert nabla_cutedsl.fa4_installed()


@pytest.fixture
def isolated_compiler():
    """Keep the forced math backends from exhausting the GPU kernel's Dynamo cache."""
    torch.compiler.reset()
    yield
    torch.compiler.reset()


@pytest.mark.usefixtures("isolated_compiler")
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
@pytest.mark.parametrize("block_size", [64, 128])
def test_forced_math_backend_cannot_mix_tiles(backend: str, block_size: int) -> None:
    from kandinsky_sr.core.components.model.nn import flex  # noqa: PLC0415
    from kandinsky_sr.core.components.model.utils import nablaT_v2_doc  # noqa: PLC0415

    q = torch.zeros(1, 1, 256, 64)
    v = torch.zeros_like(q)
    v[:, :, 128:] = 1
    seq = torch.tensor([0, 1, 2], dtype=torch.int32)
    with torch.compiler.set_stance(force_backend=backend), torch.no_grad():
        if block_size == ATTN_BLOCK:
            mask = sr_nabla_block_mask(q, q, (2, 8, 16), seqlens=seq)
            options = CUTEDSL_KERNEL
        else:
            mask = nablaT_v2_doc(q, q, seq, 2, 1, 2)
            options = {"BLOCK_M": 64, "BLOCK_N": 64}
        torch.testing.assert_close(flex(q, q, v, block_mask=mask, kernel_options=options), v)
        torch.testing.assert_close(flex(q, q, v, None, mask), v)


@pytest.mark.parametrize("flag", ["TORCHDYNAMO_DISABLE", "TORCH_COMPILE_DISABLE"])
def test_dynamo_disabled_before_import_cannot_mix_tiles(flag: str) -> None:
    script = """
import torch
from kandinsky_sr.core.components.model.nn import flex
from kandinsky_sr.core.components.model import nabla_cutedsl as n

q = torch.zeros(1, 1, 256, 64)
v = torch.zeros_like(q)
v[:, :, 128:] = 1
mask = n.block_mask_from_dense(torch.eye(2, dtype=torch.bool).view(1, 1, 2, 2))
for call in (
    lambda: flex(q, q, v, None, mask),
    lambda: flex(q, q, v, block_mask=mask, kernel_options=n.CUTEDSL_KERNEL),
    lambda: flex(q, q, v, block_mask=mask),
):
    try:
        call()
    except RuntimeError as err:
        assert "requires torch.compile" in str(err), err
    else:
        raise AssertionError("uncompiled sparse attention was allowed")
"""
    subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, flag: "1", "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )


def test_torch_210_reports_fallback_reason(monkeypatch):
    monkeypatch.setattr(torch, "__version__", "2.10.0+cu128")
    backend, reason = nabla_cutedsl.select_nabla_backend("cutedsl", _CUDA)
    assert backend == "flex"
    assert "2.11" in reason


def test_cutedsl_falls_back_to_flex_without_fa4(monkeypatch) -> None:
    monkeypatch.setattr(torch, "__version__", "2.11.0+cu128")
    monkeypatch.setattr(nabla_cutedsl, "cutedsl_device_supported", lambda _: True)
    monkeypatch.setattr(nabla_cutedsl, "fa4_installed", lambda: False)
    assert nabla_cutedsl.resolve_nabla_backend("cutedsl", _CUDA) == "flex"
    assert nabla_cutedsl.resolve_nabla_backend("flex", _CUDA) == "flex"
    monkeypatch.setattr(nabla_cutedsl, "fa4_installed", lambda: True)
    assert nabla_cutedsl.resolve_nabla_backend("cutedsl", _CUDA) == "cutedsl"


@pytest.mark.parametrize(
    ("capability", "expected"),
    [((9, 0), "cutedsl"), ((8, 0), "flex"), ((8, 9), "flex"), ((10, 0), "flex"), ((12, 0), "flex")],
)
def test_cutedsl_runs_only_on_sm90(monkeypatch, capability: tuple[int, int], expected: str) -> None:
    """FA4 in the flash4 extra applies FlexAttention block sparsity on SM90; elsewhere it is unchecked or missing."""
    monkeypatch.setattr(nabla_cutedsl, "fa4_installed", lambda: True)
    monkeypatch.setattr(torch, "__version__", "2.11.0+cu128")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: capability)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "GPU")
    assert nabla_cutedsl.resolve_nabla_backend("cutedsl", _CUDA) == expected


def test_cutedsl_stays_on_flex_off_cuda(monkeypatch) -> None:
    monkeypatch.setattr(nabla_cutedsl, "fa4_installed", lambda: True)
    assert nabla_cutedsl.resolve_nabla_backend("cutedsl", torch.device("cpu")) == "flex"


def test_install_only_affects_the_target_dit() -> None:
    from kandinsky_sr.core.components.model.nn import MultiheadSelfAttention  # noqa: PLC0415

    target = torch.nn.Sequential(MultiheadSelfAttention(64, 64))
    other = MultiheadSelfAttention(64, 64)
    original = MultiheadSelfAttention.attention_flex
    install_nabla_cutedsl(target)
    install_nabla_cutedsl(target)
    assert target[0].use_cutedsl
    assert not other.use_cutedsl
    assert not MultiheadSelfAttention(64, 64).use_cutedsl
    assert MultiheadSelfAttention.attention_flex is original


def test_only_compatible_calls_on_the_selected_model_use_cutedsl(monkeypatch: pytest.MonkeyPatch) -> None:
    from kandinsky_sr.core.components.model import nn  # noqa: PLC0415

    target = nn.MultiheadSelfAttention(64, 64)
    other = nn.MultiheadSelfAttention(64, 64)
    install_nabla_cutedsl(target)
    calls = []

    def record_flash(_layer, _q, _k, v, _params):
        calls.append("cutedsl")
        return v.flatten(1)

    def record_flex(_layer, _q, _k, v, **_kwargs):
        calls.append("flex")
        return v.flatten(1)

    monkeypatch.setattr(nn, "attention_flex_cutedsl", record_flash)
    monkeypatch.setattr(nn.MultiheadSelfAttention, "attention_flex", record_flex)
    x = torch.randn(128, 64)
    rope = torch.eye(2)
    lengths = torch.tensor([0, 1])
    params = {"attention_type": "nabla", "method": "topcdf", "visual_shape": (1, 8, 16)}
    target(x, rope, lengths, params)
    other(x, rope, lengths, params)
    target(x, rope, lengths, {**params, "method": "topk"})
    target(x, rope, lengths, {**params, "visual_shape": (1, 16, 8)})
    assert calls == ["cutedsl", "flex", "flex", "flex"]


def _two_document_mask() -> torch.Tensor:
    torch.manual_seed(0)
    frames, height, width = 4, 32, 32
    query, key = (torch.randn(1, 2, frames * height * width, 32) for _ in range(2))
    seqlens = torch.tensor([0, 2, frames])
    return nabla_topcdf(query, key, (frames, height, width), sta=(11, 3, 3), seqlens=seqlens)


def test_block_mask_keeps_every_block_as_full() -> None:
    """FLASH applies block sparsity only through full blocks; partial blocks with a real mask raise in torch 2.11."""
    mask = _two_document_mask()
    block_mask = block_mask_from_dense(mask)
    assert int(block_mask.kv_num_blocks.sum()) == 0
    assert torch.equal(block_mask.full_kv_num_blocks, mask.sum(-1).to(torch.int32))
    assert torch.equal(block_mask.to_dense().bool(), mask)
    assert block_mask.sparsity() == 100.0 * (1 - mask.float().mean().item())


@pytest.mark.parametrize("block_size", [64, ATTN_BLOCK])
def test_token_mask_matches_full_blocks(block_size):
    """Eager attention evaluates mask_mod alone, including at the tile boundary."""
    grid = torch.tensor([[[[True, False], [False, True]], [[False, True], [True, False]]]])
    mask = block_mask_from_dense(grid, block_size)
    edge = torch.tensor([block_size - 1, block_size])
    for head in range(2):
        actual = mask.mask_mod(torch.tensor(0), torch.tensor(head), edge[:, None], edge[None, :])
        torch.testing.assert_close(actual, grid[0, head])


def test_flex_token_mask_broadcasts_rectangular_grid():
    """Shared causal masks and cached attention may have different Q and KV lengths."""
    grid = torch.tensor([[[[True, True, False], [False, False, True]]]])
    mask = block_mask_from_bool(grid)
    q = torch.tensor([63, 64])
    k = torch.tensor([63, 64, 128])
    actual = mask.mask_mod(torch.tensor(1), torch.tensor(3), q[:, None], k[None, :])
    torch.testing.assert_close(actual, grid[0, 0])


@pytest.mark.skipif(
    not torch.cuda.is_available() or nabla_cutedsl.resolve_nabla_backend("cutedsl", _CUDA) != "cutedsl",
    reason="needs SM90, PyTorch 2.11+ and flash-attn-4",
)
def test_flash_backend_honors_the_block_mask() -> None:
    """FlexAttention BACKEND=FLASH matches dense attention under the same block mask."""
    from kandinsky_sr.core.components.model.nn import flex  # noqa: PLC0415

    torch.manual_seed(0)
    frames, height, width, heads, dim = 4, 32, 32, 4, 64
    tokens = frames * height * width
    query, key, value = (torch.randn(1, heads, tokens, dim, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    seqlens = torch.tensor([0, 2, frames], device="cuda")
    mask = nabla_topcdf(query, key, (frames, height, width), sta=(11, 3, 3), seqlens=seqlens)
    out = flex(query, key, value, block_mask=block_mask_from_dense(mask), kernel_options=CUTEDSL_KERNEL)
    token_mask = mask.repeat_interleave(ATTN_BLOCK, -2).repeat_interleave(ATTN_BLOCK, -1)
    scores = (query.float() @ key.float().transpose(-1, -2)) * dim**-0.5
    expected = scores.masked_fill(~token_mask, float("-inf")).softmax(-1) @ value.float()
    assert (out.float() - expected).abs().max() < _FLASH_MAX_ERROR


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_masked_attention_inlines_without_graph_break(backend: str) -> None:
    """The attention call itself must preserve isolation in a single outer graph."""
    from kandinsky_sr.core.components.model.nn import flex  # noqa: PLC0415

    mask = block_mask_from_dense(torch.eye(2, dtype=torch.bool).view(1, 1, 2, 2))

    @torch.compile(backend=backend, fullgraph=True)
    def outer(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return flex(q, q, v, block_mask=mask)

    q = torch.zeros(1, 1, 256, 64)
    v = torch.zeros_like(q)
    v[:, :, 128:] = 1
    torch.testing.assert_close(outer(q, v), v)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA FlexAttention")
@pytest.mark.parametrize("backend", ["eager", "aot_eager", "inductor"])
@pytest.mark.parametrize("nabla", ["flex", "cutedsl"])
@torch.no_grad()
def test_outer_compile_keeps_packed_tiles_isolated(backend, nabla):
    from kandinsky_sr.core.components.model.nn import MultiheadSelfAttention  # noqa: PLC0415

    if nabla == "cutedsl" and nabla_cutedsl.resolve_nabla_backend(nabla, _CUDA) != nabla:
        pytest.skip("needs SM90, PyTorch 2.11+ and flash-attn-4")
    layer = MultiheadSelfAttention(64, 64).to(device=_CUDA, dtype=torch.bfloat16).eval()
    for proj in (layer.to_query, layer.to_key, layer.to_value, layer.out_layer):
        proj.weight.zero_()
        proj.bias.zero_()
    torch.nn.init.eye_(layer.to_value.weight)
    torch.nn.init.eye_(layer.out_layer.weight)
    if nabla == "cutedsl":
        install_nabla_cutedsl(layer)
    seq = torch.tensor([0, 1, 2], device=_CUDA, dtype=torch.int32)
    params = {
        "attention_type": "nabla",
        "method": "topcdf",
        "visual_shape": (2, 8, 16),
        "visual_seqlens": seq,
        "wT": 11,
        "wH": 7,
        "wW": 7,
        "P": 0.8,
        "add_sta": True,
    }
    x = torch.zeros(256, 64, device=_CUDA, dtype=torch.bfloat16)
    x[128:] = 1
    run = torch.compile(layer, backend=backend)
    out = run(x, torch.eye(2, device=_CUDA), seq, params)
    torch.testing.assert_close(out, x)
