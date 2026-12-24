"""Exercise the attention classes produced by the Diffusers template."""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from diffusers.models.attention import AttentionModuleMixin
from diffusers.models.attention_dispatch import dispatch_attention_fn

from kandinsky_sr.core.components.model.nn import apply_rotary


class _ProcessorBase:
    """Defaults inherited from modeling_kandinsky6 in the external exporter."""

    _attention_backend = None
    _parallel_config = None


@pytest.fixture(scope="module")
def exported_attention():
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
    processor = template[template.index("class Kandinsky6SRAttentionProcessor") : template.index("{{ inline_module(")]
    nodes = ast.parse(processor).body
    for cls in ast.parse(source).body:
        if isinstance(cls, ast.ClassDef) and cls.name in rules["exclude_methods"]:
            excluded = rules["exclude_methods"][cls.name]
            cls.body = [node for node in cls.body if getattr(node, "name", None) not in excluded]
            nodes.append(cls)
    scope = {
        "torch": torch,
        "nn": torch.nn,
        "apply_rotary": apply_rotary,
        "AttentionModuleMixin": AttentionModuleMixin,
        "Kandinsky6AttnProcessor": _ProcessorBase,
        "dispatch_attention_fn": dispatch_attention_fn,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<exported attention>", "exec"), scope)
    return scope


@pytest.mark.parametrize("cross", [False, True])
@torch.no_grad()
def test_dense_processor_merges_heads_before_projection(exported_attention, cross):
    cls = exported_attention["MultiheadCrossAttention" if cross else "MultiheadSelfAttention"]
    layer = cls(128, 64).eval()
    # Zero queries give uniform attention within each packed sequence.
    layer.to_query.weight.zero_()
    layer.to_query.bias.zero_()
    x = torch.randn(5, 128)
    lengths = torch.tensor([0, 2, 5])
    if cross:
        values = torch.randn(7, 128)
        split = 3
        actual = layer(x, values, lengths, torch.tensor([0, split, 7]))
    else:
        values = x
        split = 2
        actual = layer(x, torch.eye(2), lengths)
    means = torch.stack([values[:split].mean(0), values[split:].mean(0)])
    expected = layer.out_layer(layer.to_value(means))
    torch.testing.assert_close(actual, expected[[0, 0, 1, 1, 1]])


def test_sparse_processor_preserves_flattened_output(exported_attention):
    layer = exported_attention["MultiheadSelfAttention"](128, 64)
    x = torch.randn(5, 128)
    params = {"attention_type": "nabla"}
    layer.attention_flex = Mock(return_value=x)
    layer.processor = Mock(wraps=layer.processor)
    actual = layer(x, torch.eye(2), torch.tensor([0, 5]), params)
    layer.processor.assert_called_once()
    layer.attention_flex.assert_called_once()
    assert layer.attention_flex.call_args.kwargs["sparse_params"] is params
    torch.testing.assert_close(actual, layer.out_layer(x))
