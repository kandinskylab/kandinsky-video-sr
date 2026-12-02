"""``kandy-sr`` precompiles the KVAE decode only for the compiled backends.

What & why: the eager backends (``split_eager``, the default, and ``eager``)
have no compiled graphs, so the CLI must not call ``compile_vae_decode`` for
them. ``--precompile-all-bases`` then does nothing, and the user is told so
instead of silently getting no compilation.
How: ``precompile_vae_decode`` with ``compile_vae_decode`` and the base lookup
monkeypatched; loguru warnings are collected through a temporary sink.
Corner cases: an eager backend with and without the flag; a compiled backend
with the flag (every base) and without it (only the clip's base).
"""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

from kandinsky_sr import cli as sr_cli

CLIP_BASE = (512, 512)


@pytest.fixture
def compiled(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """The ``bases`` argument of every ``compile_vae_decode`` call."""
    calls: list[object] = []
    monkeypatch.setattr(sr_cli, "compile_vae_decode", lambda _pipe, _device, bases: calls.append(bases))
    monkeypatch.setattr(sr_cli, "clip_base_resolution", lambda _pipe, _hw: CLIP_BASE)
    return calls


@pytest.fixture
def warnings() -> Iterator[list[str]]:
    """Messages logged at WARNING or above while the test runs."""
    messages: list[str] = []
    sink_id = logger.add(lambda message: messages.append(message.record["message"]), level="WARNING")
    yield messages
    logger.remove(sink_id)


def precompile(vae_backend: str, *, precompile_all_bases: bool) -> None:
    """Run the CLI precompile step for a tiny clip."""
    sr = SimpleNamespace(vae_backend=vae_backend, device="cpu")
    sr_cli.precompile_vae_decode(sr, object(), torch.zeros(3, 1, 8, 8), precompile_all_bases=precompile_all_bases)


@pytest.mark.parametrize("vae_backend", ["split_eager", "eager"])
def test_eager_backends_compile_nothing_and_say_so_for_the_flag(
    vae_backend: str, compiled: list[object], warnings: list[str]
) -> None:
    precompile(vae_backend, precompile_all_bases=False)
    assert compiled == []
    assert warnings == []

    precompile(vae_backend, precompile_all_bases=True)
    assert compiled == []
    assert len(warnings) == 1
    assert "--vae-backend split" in warnings[0]


@pytest.mark.parametrize(("precompile_all_bases", "bases"), [(False, [CLIP_BASE]), (True, None)])
def test_compiled_backends_precompile_the_requested_bases(
    precompile_all_bases: bool, bases: object, compiled: list[object], warnings: list[str]
) -> None:
    precompile("split", precompile_all_bases=precompile_all_bases)

    assert compiled == [bases]
    assert warnings == []
