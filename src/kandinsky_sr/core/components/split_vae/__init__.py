"""Tiled KVAE used by ``vae_backend: split`` and ``split_eager``.

Encode and decode run through a spatially tiled KVAE, with ``torch.compile``
(``split``) or eagerly (``split_eager``).
Fitted temporal kernels live in ``assets/``.
"""

from kandinsky_sr.core.components.split_vae.adapter import SplitSRVAE, build_split_sr_vae

__all__ = ("SplitSRVAE", "build_split_sr_vae")
