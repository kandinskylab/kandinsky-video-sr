"""Read the released Kandinsky VSR Q8_0 bundle without a Diffusers dependency."""

import json

import gguf
import torch
from torch import nn

from .checkpoint_keys import native_dit_state
from .runtime.pipeline.diffusers_bundle import read_component_config


class GGUFLinear(nn.Linear):
    """Keep packed Q8_0 weights on device. Materialize only the current projection."""

    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
        # The checkpoint supplies all parameters, including the unquantized projections.
        super().__init__(in_features, out_features, bias, device="meta", dtype=dtype)

    def forward(self, x):
        weight = self.weight
        if weight.dtype == torch.uint8:
            # One fp16 scale followed by 32 signed bytes. Match the reference
            # loader's fp16 multiply before casting to the projection dtype.
            blocks = weight.view(-1, 34)
            scales = blocks[:, :2].view(torch.float16)
            weight = (scales * blocks[:, 2:].view(torch.int8)).view(self.out_features, self.in_features)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return nn.functional.linear(x, weight.to(x.dtype), bias)


def load_gguf_weights(model, path, transformer_dir, dtype):
    """Validate metadata and physical tensor layout before replacing empty parameters."""
    reader = gguf.GGUFReader(path, mode="c")
    architecture = reader.get_field("general.architecture")
    if architecture is None or architecture.contents() != "kandinsky-vsr":
        raise ValueError(f"{path} is not a Kandinsky VSR GGUF file")
    config = reader.get_field("kandinsky-vsr.transformer_config")
    if config is None or config.contents() != json.dumps(read_component_config(transformer_dir), sort_keys=True):
        raise ValueError(f"{path}: GGUF metadata does not match transformer/config.json")

    tensors = native_dit_state({t.name: t for t in reader.tensors})
    expected = model.state_dict()
    if tensors.keys() != expected.keys():
        raise ValueError(f"{path}: tensor names do not match the SR transformer")
    state = {}
    packed = {}
    for name, tensor in tensors.items():
        shape = expected[name].shape
        if tuple(reversed(tensor.shape)) != tuple(shape):
            raise ValueError(f"{path}: unexpected shape for {name}, expected {tuple(shape)}")
        value = torch.from_numpy(tensor.data)
        if tensor.tensor_type == gguf.GGMLQuantizationType.Q8_0:
            owner, _, attribute = name.rpartition(".")
            if attribute != "weight" or not owner or not isinstance(model.get_submodule(owner), GGUFLinear):
                raise ValueError(f"{path}: expected a linear weight for Q8_0 tensor {name}")
            packed[name] = model.get_submodule(owner)
        elif tensor.tensor_type == gguf.GGMLQuantizationType.F32:
            value = value.to(dtype)
        else:
            raise ValueError(f"{path}: unsupported GGUF tensor type for {name}, expected Q8_0 or F32")
        state[name] = value
    # The logical dimensions were checked above. PyTorch also checks the
    # storage dimensions, which include two scale bytes per block of 32.
    for name, layer in packed.items():
        layer.weight = nn.Parameter(state[name], requires_grad=False)
        layer.weight_comfy_model_dtype = torch.uint8
    model.load_state_dict(state, strict=True, assign=True)
