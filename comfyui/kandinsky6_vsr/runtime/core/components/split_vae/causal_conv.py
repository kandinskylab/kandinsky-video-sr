"""Bound temporary Conv3d outputs without padding at temporal block boundaries."""

from torch import Tensor, nn

# Measured on 121- and 169-frame clips. Wider layers benefit from fewer cuDNN calls.
_SPLIT_THRESHOLD = 1536 << 20
_WIDE_CHANNELS = 512
_WIDE_BUDGET = 1024 << 20
_DEFAULT_BUDGET = 384 << 20


def block_frames(out: Tensor) -> int:
    """Split only large tensors, balancing the blocks to avoid tiny final calls."""
    frames = out.size(2)
    size = out.numel() * out.element_size()
    if size <= _SPLIT_THRESHOLD:
        return frames
    budget = _WIDE_BUDGET if out.size(1) >= _WIDE_CHANNELS else _DEFAULT_BUDGET
    blocks = (size + budget - 1) // budget
    # Align internal boundaries to KVAE's four-frame temporal grid.
    return 4 * ((frames + 4 * blocks - 1) // (4 * blocks))


def convolve_tail(conv: nn.Conv3d, x: Tensor, out: Tensor, *, accumulate=False) -> None:
    """Fill the frames after the padded prefix, using only views of the original input."""
    store = Tensor.add_ if accumulate else Tensor.copy_
    block = block_frames(out)
    if block >= out.size(2):
        store(out, conv(x))
        return
    stride = conv.stride[0]
    context = conv.dilation[0] * (conv.kernel_size[0] - 1)
    for start in range(0, out.size(2), block):
        stop = min(start + block, out.size(2))
        # Include the receptive field of the first frame from the original clip.
        last = (stop - 1) * stride + context + 1
        store(out[:, :, start:stop], conv(x[:, :, start * stride : last]))
