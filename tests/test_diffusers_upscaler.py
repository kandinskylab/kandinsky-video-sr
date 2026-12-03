"""Dropping the latent-upscaler modules that ``forward`` never calls (``drop_unused_upscaler_modules``).

What & why: the released bank keeps the full x4-style backbone inside its x2
upscaler only so the checkpoint loads; ``forward`` never runs it, yet it holds
~40% of the bank's weights in memory. Dropping it must not change any output,
must keep every module some scale uses, and must keep both scales usable in turn.

How: a tiny seeded ``Kandinsky6SRLatentUpscalerBank`` on the CPU, real forward
passes before and after; nothing is mocked.

Corner cases: x2 then x4 on the same pruned bank, the x4 model's own unused
auxiliary head, freed modules staying readable as ``None``, a second call that
finds nothing left to drop.
"""

from __future__ import annotations

import pytest
import torch
from diffusers import Kandinsky6SRLatentUpscalerBank

from kandinsky_sr.pipeline.diffusers_upscaler import drop_unused_upscaler_modules

TINY_BANK = {
    "in_channels": 4,
    "stage_channels": (16, 8, 8),
    "num_pre_blocks": 2,
    "num_mid_blocks": 1,
    "num_post_blocks": 1,
    "num_x2_adapter_blocks": 1,
}
X2_BACKBONE = {
    "input_proj",
    "pre_blocks",
    "upsample_1",
    "mid_blocks",
    "mid_output_head",
    "upsample_2",
    "post_blocks",
    "output_proj",
}


@pytest.fixture
def bank() -> Kandinsky6SRLatentUpscalerBank:
    """A seeded tiny bank with the released layout: x2 at index 0, x4 at index 1."""
    torch.manual_seed(0)
    return Kandinsky6SRLatentUpscalerBank(**TINY_BANK).eval()


@pytest.fixture
def latents() -> torch.Tensor:
    """A small latent clip ``[B, C, T, H, W]``."""
    return torch.randn(1, TINY_BANK["in_channels"], 3, 4, 6, generator=torch.Generator().manual_seed(1))


def upscale(bank: Kandinsky6SRLatentUpscalerBank, latents: torch.Tensor, scale: int) -> torch.Tensor:
    """One bank call without autograd."""
    with torch.inference_mode():
        return bank(latents, scale=scale).sample


def test_outputs_stay_bit_identical_for_both_scales_in_turn(
    bank: Kandinsky6SRLatentUpscalerBank, latents: torch.Tensor
) -> None:
    expected = {scale: upscale(bank, latents, scale) for scale in (2, 4)}

    drop_unused_upscaler_modules(bank)

    for scale in (2, 4, 2):
        torch.testing.assert_close(upscale(bank, latents, scale), expected[scale], rtol=0, atol=0)


def test_only_modules_forward_never_calls_are_dropped(bank: Kandinsky6SRLatentUpscalerBank) -> None:
    dropped = drop_unused_upscaler_modules(bank)

    assert set(dropped) == {f"_models.0.{name}" for name in X2_BACKBONE} | {"_models.1.mid_output_head"}
    x2, x4 = bank._models
    assert {name for name, _ in x2.named_children()} == {"mid_input_proj", "x2_branch"}
    assert all(getattr(x2, name) is None for name in X2_BACKBONE)
    assert {"input_proj", "pre_blocks", "post_blocks", "output_proj"} <= {name for name, _ in x4.named_children()}


def test_a_second_call_drops_nothing(bank: Kandinsky6SRLatentUpscalerBank) -> None:
    drop_unused_upscaler_modules(bank)
    parameters = sum(parameter.numel() for parameter in bank.parameters())

    assert drop_unused_upscaler_modules(bank) == []
    assert sum(parameter.numel() for parameter in bank.parameters()) == parameters
