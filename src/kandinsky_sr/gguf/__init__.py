"""GGUF Q8_0 export and loading of the Kandinsky VSR transformer (needs the ``gguf`` extra)."""

from kandinsky_sr.gguf.layout import GGUF_ARCHITECTURE, GGUF_CONFIG_KEY
from kandinsky_sr.gguf.loader import load_gguf_pipeline, load_gguf_transformer

__all__ = ["GGUF_ARCHITECTURE", "GGUF_CONFIG_KEY", "load_gguf_pipeline", "load_gguf_transformer"]
