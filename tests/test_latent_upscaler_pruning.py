"""Freeing the native latent-upscaler modules that inference never runs (``drop_unused_modules``).

What & why: the released x2 upscaler keeps the x4 backbone it was initialized
from, and the x4 upscaler its training-only 2x head; ``forward`` at the entry's
own scale never runs them, yet they hold ~2.7 GiB. Freeing them must not change
any output and must keep every module the entry uses.

How: tiny seeded ``MultiScaleUpsampler``s with the released x2 / x4 layouts
(bare stem, modulated norms, ``pxs_v2``, ``private_full`` x2 tail) on the CPU,
real forward passes before and after; nothing is mocked.

Corner cases: the ``private_full`` x2 entry still builds a view of the shared
second stage it no longer runs, so freed children must stay readable as
``None``; a second call finds nothing to free; a motion-attention upscaler
whose probe cannot run (NATTEN refuses ``meta`` with ``RuntimeError``, an SDPA
kernel larger than the probe raises ``ValueError``) keeps every module
instead of failing to load.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import nn

from kandinsky_sr.core.algo.latent_upscaler import drop_unused_modules, run_latent_upscaler
from kandinsky_sr.core.components.latent_upscaler.config import MultiScaleModelConfig
from kandinsky_sr.core.components.latent_upscaler.model.factory import build_upsampler

IN_CHANNELS = 4
X4_LAYOUT: dict[str, Any] = {
    "architecture": "multi_scale",
    "in_channels": IN_CHANNELS,
    "hidden_channels": 16,
    "stage_channels": (16, 8, 8),
    "num_pre_blocks": 2,
    "num_mid_blocks": 1,
    "num_post_blocks": 1,
    "bare_stem": True,
    "dims": 3,
    "expand_ratio": 1,
    "input_skip": False,
    "modulated_norm": True,
    "modulated_output_proj": True,
    "temporal_mix": False,
    "temporal_padding": "replicate",
    "upsample_mode": "pxs_v2",
    "upsample_padding_mode": "zeros",
    "upscale_factor": 4,
}
X2_LAYOUT: dict[str, Any] = {
    **X4_LAYOUT,
    "enable_x2_entry": True,
    "x2_adapter_blocks": 2,
    "x2_adapter_sources": (0, 1),
    "x2_finisher": "pxs_residual",
    "x2_tail_mode": "private_full",
}
LAYOUTS = {"2x": X2_LAYOUT, "4x": X4_LAYOUT}
MOTION_LAYOUTS: dict[str, dict[str, Any]] = {
    "natten": {
        **X4_LAYOUT,
        "stage_channels": None,
        "motion_attention": {
            "backend": "natten",
            "after_mid_blocks": (1,),
            "spatial_kernel_size": 3,
            "temporal_offsets": (-1, 1),
            "num_heads": 1,
        },
    },
    "sdpa_kernel_above_probe": {
        **X4_LAYOUT,
        "stage_channels": None,
        "motion_attention": {
            "backend": "sdpa",
            "after_mid_blocks": (1,),
            "spatial_kernel_size": 17,
            "temporal_offsets": (-1, 1),
            "num_heads": 1,
        },
    },
}
FREED = {
    "2x": {
        "input_proj",
        "pre_blocks",
        "upsample_1",
        "mid_blocks",
        "mid_output_head",
        "upsample_2",
        "post_blocks",
        "output_proj",
    },
    "4x": {"mid_output_head"},
}


def build(target_scale: str) -> tuple[nn.Module, MultiScaleModelConfig]:
    """A seeded upscaler in eval mode with ``target_scale`` set, and its config."""
    config = MultiScaleModelConfig(**LAYOUTS[target_scale])
    torch.manual_seed(0)
    upscaler = build_upsampler(config).eval()
    for parameter in upscaler.parameters():
        nn.init.normal_(parameter, std=0.1)
    upscaler.target_scale = target_scale
    return upscaler, config


@pytest.fixture
def latents() -> torch.Tensor:
    """A small latent clip ``[B, C, T, H, W]``."""
    return torch.randn(1, IN_CHANNELS, 3, 4, 6, generator=torch.Generator().manual_seed(1))


def upscale(upscaler: nn.Module, latents: torch.Tensor) -> torch.Tensor:
    """One upscaler call without autograd."""
    with torch.inference_mode():
        return run_latent_upscaler(upscaler, latents)


@pytest.mark.parametrize("target_scale", ["2x", "4x"])
def test_outputs_stay_bit_identical(target_scale: str, latents: torch.Tensor) -> None:
    upscaler, config = build(target_scale)
    expected = upscale(upscaler, latents)

    drop_unused_modules(upscaler, config)

    torch.testing.assert_close(upscale(upscaler, latents), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("target_scale", "options", "container"),
    [
        ("2x", {"enable_x2_entry": True}, "x2_branch"),
        ("4x", {"num_pre_blocks": 0}, "pre_blocks"),
        ("4x", {"num_mid_blocks": 0}, "mid_blocks"),
        ("4x", {"num_post_blocks": 0}, "post_blocks"),
    ],
)
def test_pruning_preserves_required_containers(
    target_scale: str, options: dict[str, Any], container: str, latents: torch.Tensor
) -> None:
    """Direct method calls and iteration over empty stages do not trigger forward hooks."""
    config = MultiScaleModelConfig(in_channels=IN_CHANNELS, hidden_channels=8, **options)
    torch.manual_seed(42)
    upscaler = build_upsampler(config).eval()
    upscaler.target_scale = target_scale
    expected = upscale(upscaler, latents)

    freed = drop_unused_modules(upscaler, config)

    assert container not in freed
    assert "mid_output_head" in freed
    torch.testing.assert_close(upscale(upscaler, latents), expected, rtol=0, atol=0)


@pytest.mark.parametrize("target_scale", ["2x", "4x"])
def test_only_modules_forward_never_runs_are_freed(target_scale: str) -> None:
    upscaler, config = build(target_scale)

    freed = drop_unused_modules(upscaler, config)

    assert set(freed) == FREED[target_scale]
    assert all(getattr(upscaler, name) is None for name in freed)
    assert not any(key.startswith(tuple(f"{name}." for name in freed)) for key in upscaler.state_dict())


def test_a_second_call_frees_nothing() -> None:
    upscaler, config = build("2x")
    drop_unused_modules(upscaler, config)

    assert drop_unused_modules(upscaler, config) == []


@pytest.mark.parametrize("layout", sorted(MOTION_LAYOUTS))
def test_an_upscaler_the_probe_cannot_run_keeps_every_module(layout: str) -> None:
    config = MultiScaleModelConfig(**MOTION_LAYOUTS[layout])
    upscaler = build_upsampler(config).eval()
    upscaler.target_scale = "4x"
    children = dict(upscaler.named_children())

    assert drop_unused_modules(upscaler, config) == []
    assert dict(upscaler.named_children()) == children
