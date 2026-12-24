"""Check the self-attention substitution used when exporting the SR transformer."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from kandinsky_sr.core.components.model import nn


@pytest.mark.parametrize("sparse_params", [None, {"attention_type": "nabla"}])
def test_exported_self_attention_delegates_to_processor(sparse_params):
    root = Path(__file__).parents[1] / "src/kandinsky_sr"
    template = (root / "ports/templates/diffusers/transformer_kandinsky6_sr.py.j2").read_text()
    # Extract the real substitution rules without requiring the external exporter.
    start = template.index('inline_module(\n    "kandinsky_sr/core/components/model/nn.py"')
    call = ast.parse(template[start : template.index(" }}", start)], mode="eval").body
    rules = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
    source = (root / "core/components/model/nn.py").read_text()
    for before, after in rules["replacements"].items():
        source = source.replace(before, after)
    assert "import attention_flex_cutedsl" not in source
    cls = next(node for node in ast.parse(source).body if getattr(node, "name", None) == "MultiheadSelfAttention")
    excluded = rules["exclude_methods"][cls.name]
    assert "_native_attention" in excluded
    forward = next(node for node in cls.body if getattr(node, "name", None) == "forward")
    scope = {"apply_rotary": nn.apply_rotary}
    exec(compile(ast.Module(body=[forward], type_ignores=[]), "<exported forward>", "exec"), scope)

    x = torch.randn(128, 1, 64)
    lengths = torch.tensor([0, 128])
    processor = Mock(return_value=x)
    layer = SimpleNamespace(
        get_qkv=lambda x: (x, x, x), norm_qk=lambda q, k: (q, k), processor=processor, out_layer=torch.nn.Identity()
    )
    assert scope["forward"](layer, x, torch.eye(2), lengths, sparse_params) is x
    processor.assert_called_once()
    assert processor.call_args.args[0] is layer
    assert processor.call_args.kwargs["sparse_params"] is sparse_params
