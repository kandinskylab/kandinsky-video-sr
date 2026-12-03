"""Export the SR transformer of a local ``Kandinsky6SRPipeline`` bundle to a Q8_0 GGUF file.

Usage:
    python -m kandinsky_sr.gguf.export --source <bundle-dir> --output Kandinsky-6.0-VSR-2.0-Q8_0.gguf
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import cyclopts
import gguf
import torch
from diffusers import Kandinsky6SRTransformer3DModel
from loguru import logger
from safetensors import safe_open

from kandinsky_sr.gguf.layout import (
    GGUF_ARCHITECTURE,
    GGUF_CONFIG_KEY,
    TRANSFORMER_SUBFOLDER,
    quantizable_weights,
    transformer_config_json,
    transformer_shards,
)

MATRIX_NDIM = 2
DEFAULT_NAME = "Kandinsky 6.0 VSR transformer"


def add_tensor(writer: gguf.GGUFWriter, name: str, tensor: torch.Tensor, quantize: bool) -> None:
    """Write one tensor: Q8_0 when ``quantize``, otherwise F32 (lossless for bf16 and fp32 sources)."""
    array = tensor.float().numpy()
    if not quantize:
        writer.add_tensor(name, array)
        return
    if tensor.ndim != MATRIX_NDIM or tensor.shape[1] % gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType.Q8_0][0]:
        msg = f"{name}: Q8_0 needs a 2-D weight whose rows are a multiple of 32, got {tuple(tensor.shape)}"
        raise ValueError(msg)
    quantized = gguf.quantize(array, gguf.GGMLQuantizationType.Q8_0)
    writer.add_tensor(name, quantized, raw_dtype=gguf.GGMLQuantizationType.Q8_0)


def export_transformer_gguf(source: Path, output: Path, name: str = DEFAULT_NAME) -> None:
    """Write the bundle's transformer as GGUF, atomically: ``output`` appears only once it is complete.

    Args:
        source: Local ``Kandinsky6SRPipeline`` bundle directory.
        output: Destination ``.gguf`` file; its parent directory must exist.
        name: The ``general.name`` metadata of the file.

    Raises:
        ValueError: If a block weight cannot be stored as Q8_0, or a quantizable weight is missing.
    """
    config = Kandinsky6SRTransformer3DModel.load_config(source, subfolder=TRANSFORMER_SUBFOLDER)
    with torch.device("meta"):
        quantizable = quantizable_weights(Kandinsky6SRTransformer3DModel.from_config(config))
    written: set[str] = set()
    with TemporaryDirectory(dir=output.parent) as temporary:
        path = Path(temporary) / output.name
        writer = gguf.GGUFWriter(path, GGUF_ARCHITECTURE, use_temp_file=True)
        writer.add_name(name)
        writer.add_string(GGUF_CONFIG_KEY, transformer_config_json(config))
        for shard in transformer_shards(source):
            with safe_open(shard, framework="pt", device="cpu") as state:
                keys = state.keys()
                for key in keys:
                    add_tensor(writer, key, state.get_tensor(key), quantize=key in quantizable)
                    written.add(key)
            logger.info("Converted {}", shard)
        if missing := quantizable - written:
            msg = f"{source}: the transformer weights lack {sorted(missing)[:3]} ({len(missing)} in total)"
            raise ValueError(msg)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file(progress=True)
        writer.close()
        path.replace(output)
    logger.info("Wrote {} ({} Q8_0 weights, {} tensors)", output, len(quantizable), len(written))


app = cyclopts.App(help=__doc__)


@app.default
def main(source: Path, output: Path, name: str = DEFAULT_NAME) -> None:
    """Export ``--source``'s transformer to the ``--output`` GGUF file.

    Args:
        source: Local Diffusers bundle directory (``model_index.json`` + ``transformer/``).
        output: Destination ``.gguf`` file; must not exist yet.
        name: The ``general.name`` metadata of the file.
    """
    if output.suffix.lower() != ".gguf":
        raise ValueError(f"--output must be a .gguf file, got {output}")
    if output.exists():
        raise ValueError(f"--output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    export_transformer_gguf(source, output, name)


if __name__ == "__main__":
    app()
