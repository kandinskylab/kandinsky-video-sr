# `kandy-sr` config parameters (`sr:` section)

Schema: [`SRConfig`](../src/kandinsky_sr/pipeline/config.py). The same section works in a standalone SR YAML and inside a full k6 pipeline config.

| Parameter | Default | Description |
|---|---|---|
| `checkpoint_path` | — (required) | The SR DiT: a `Kandinsky6SRPipeline` Diffusers bundle — a Hugging Face repo id (e.g. [`kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers`](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers)) or a local copy of it — whose `transformer/` and `scheduler/` folders are read. The [GGUF bundle](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF) works the same way: its root `.gguf` file replaces the transformer weights. A native DiT checkpoint works too: a dir with `model.safetensors` + `config.yaml`, a `.safetensors`/`.pt` file, or a sharded `model/` dir. |
| `vae_path` | the bundle's `vae/` | Video KVAE. Unset = the VAE of the `checkpoint_path` bundle. Otherwise a bundle (repo id or local dir), its component (`<repo>/vae` or a local `vae/` dir), or a native KVAE: a sidecar pair (`{prefix}.yaml` + `{prefix}.safetensors` / `{prefix}.ckpt`, given as the prefix or its directory) or the `config.json` + `model.safetensors` layout of the public KVAE 2.0 checkouts. Required with a native DiT checkpoint. |
| `latent_upscaler_config` | the bundle's `latent_upscaler/` | Latent upscalers (x2 and x4). Unset = the bank of the `checkpoint_path` bundle. Otherwise a bundle (repo id or local dir), its component (`<repo>/latent_upscaler` or a local `latent_upscaler/` dir), or a native LU bank YAML (architectures + checkpoints; relative `checkpoint:` entries resolve against the YAML's directory) or the directory holding it. `"none"` disables the LU (pixel path). Required with a native DiT checkpoint. |
| `resolution_scale` | `2.25` | Total upscale factor: `2`, `4`, or `2.25` (x1.125 pixel pre-upscale + x2 tiling). |
| `num_steps` | `5` | Denoising grid points per tile (N points = N−1 steps). Ignored by π-Flow-distilled checkpoints (they run at the trained nfe). |
| `vae_backend` | `split_eager` | How the KVAE runs: `split_eager`, `split`, `eager`, `torch` or `magi`. See [KVAE backends](#kvae-backends) below. |
| `nabla` | `cutedsl` | DiT sparse self-attention. See [NABLA backend selection](#nabla-backend-selection) for requirements and fallback behavior. |
| `device` | `cuda:0` | CUDA device the pipeline runs on; `--device` overrides. |
| `seed` | `42` | Noise seed (per-tile-chunk deterministic). |
| `tiles_batch_size` | `1` | Tiles per DiT call; larger = better GPU utilisation, more peak memory. |
| `overlap` | `0.20` | Minimum overlap between neighbouring tiles as a fraction of the tile size; the grid uses the fewest tiles with uniform overlap ≥ this. |
| `decode_segment_frames` | `0` (backend default) | Pixel frames per temporal segment of the KVAE decode (`torch` backend only). Smaller segments cut decoder peak memory; `0` keeps the backend default (`KVAE_DECODE_SEG`, 16). |
| `decode_spatial_splits` | `1` | Vertical strips the KVAE decode is split into; each strip is decoded on its own and the strips are cross-faded. `1` decodes the whole tile at once; `2` roughly halves decoder peak memory. |
| `decode_spatial_overlap` | `4` | Latent columns of overlap between neighbouring decode strips (16 px per column); the cross-fade hides the strip seams. Ignored with `decode_spatial_splits: 1`. |
| `lu_load_scales` | `null` (all) | Bank entries (by `target_scale`, e.g. `["2x"]`) loaded eagerly at startup; unlisted entries lazy-load on first use. |
| `target_resolution` | `null` (raw) | Downscale the SR result to a delivery tier (`hd` / `fullhd` / `2k`) or an explicit `WxH`. |
| `target_resize_mode` | `fit` | `fit` preserves aspect exactly; `exact` resizes to the precise bucket dimensions. |
| `instruct_type_override` | `noise` | Post-load DiT `instruct_type` override (`noise` starts denoising from the LQ latent); `null` keeps the checkpoint config's value. |
| `dit_overrides` | `null` | Extra `KEY: VALUE` attribute overrides applied to the loaded DiT via `setattr`. |
| `enabled`, `mode`, `kvae_bridge`, `source_vae_path` | — | k6-embedded route only (`kandy generate` with SR); ignored by the standalone `kandy-sr` CLI. |

## NABLA backend selection

Set `sr.nabla` in YAML or pass `--nabla` to `kandy-sr from-video`. Both options use PyTorch FlexAttention.

| YAML | CLI | Tokens per block | When to use it |
|---|---|---|---|
| `nabla: cutedsl` (default) | `--nabla cutedsl` | 128 (8×16) | Recommended on H100/H200 (SM90) with PyTorch ≥ 2.11 and [FlashAttention-4](../README.md#install). |
| `nabla: flex` | `--nabla flex` | 64 (8×8) | Use on other GPUs or to match the block size used by Diffusers. No FlashAttention-4 required. |

If any CuteDSL requirement is missing, the pipeline automatically selects `flex` at load time.
To check the selection in Python, inspect `pipe.nabla_backend` and `pipe.nabla_fallback_reason`
after `load_sr_pipeline`. The reason is `None` when the requested backend was selected.

CuteDSL accelerates top-CDF NABLA on compatible 128-token grids. Other attention patterns keep their
standard implementation. In [H100 benchmarks](benchmarks.md#attention-cutedsl-and-flex), repeat runs
took 12–15% less time with `cutedsl` at the same peak VRAM. The two backends select different
sparse blocks, so their outputs can differ slightly.

### Sparse attention compilation

The CLI automatically compiles sparse NABLA attention with TorchInductor, including
when you use `split_eager` for the KVAE. If you see `Block-sparse NABLA requires torch.compile`,
unset `TORCHDYNAMO_DISABLE` and `TORCH_COMPILE_DISABLE` before starting Python.

If you compile the DiT yourself, keep the default Inductor backend for video inference.
Each NABLA backend builds its token mask from the blocks it selected. This keeps
packed tiles independent even when an outer `torch.compile` uses `eager` or `aot_eager`.
Reserve those backends for small debugging inputs because they can materialize a full
attention matrix and run out of memory.

## KVAE backends

`vae_backend` controls how the KVAE decodes each tile and whether it compiles the decoder.
Start with `split_eager` for a few clips. For repeated calls at the same resolution, `split` can
recover its compilation cost.

The table compares each backend with `split_eager`. See [H100 benchmarks](benchmarks.md#results)
for exact timings and peak memory use.

| Value | Decodes a tile | Compiled | First run | Next runs | Peak VRAM | Use it for |
|---|---|---|---|---|---|---|
| `split_eager` (default) | in pieces | no | short | fast | low, same at x2 and x4 | one or a few clips per process |
| `split` | in pieces | `torch.compile` | about 2 min longer | 2–3 s faster per clip at x2, 7–10 s at x4 | lowest, same at x2 and x4 | many clips in one process |
| `eager` | whole | no | short | about 2.4 times slower ([measured](benchmarks.md#whole-tile-eager-kvae) with GGUF) | high, grows with the tile | debugging and reference runs |
| `torch` | whole | `torch.compile` per block | long | close to `split_eager` | high, grows with the tile | `decode_spatial_splits` or `decode_segment_frames` |
| [`magi`](benchmarks.md#magicompiler-kvae) | whole | MagiCompiler static graphs | about 1.5 min longer | close to `split_eager` | nearly double at both scales | existing MagiCompiler setups with ample VRAM |

- For BF16 CUDA inference without autocast, the `split_eager` encoder fuses RMSNorm, scaling and
  SiLU in one Triton kernel. The CLI and Python API enable it automatically. Rounding can change
  pixel values slightly. The compiled `split` backend keeps the original PyTorch operations.
- `split_eager` and `split` tile the decoder themselves, so they force `decode_spatial_splits` to 1 and ignore
  `decode_segment_frames`.
- When a clip needs more than four encoder tiles, `split_eager` and `split` keep 32 input pixels on
  each side of a recursive cut. This limits repeated work but can change latents near the seam.
  For full context in low-level comparisons, call `SplitVAE.encode(x, exact=True)` (224 pixels per side at stride 16).
- `eager` and `torch` decode a tile whole, so their peak follows the tile size. `decode_spatial_splits: 2` roughly
  halves the decoder peak, at the cost of speed.
- The `kandy-sr` CLI precompiles the KVAE decode before the run for `split`, `torch` and `magi`. With `split_eager`
  and `eager` there is nothing to precompile.

Model-contract values (trained fps/frame budget, base resolutions, delivery-tier tables) are intentionally **not** configurable — they live in [`constants.py`](../src/kandinsky_sr/constants.py).
