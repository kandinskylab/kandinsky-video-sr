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
| `nabla` | `cutedsl` | Sparse self-attention. `cutedsl` mean-pools each 8×16 tile, takes top-cdf and runs FlexAttention CuteDSL at block 128; it is 12–15% faster than `flex` on H100. It needs PyTorch 2.11 or later, flash-attn-4 (the `flash4` extra) and an SM90 GPU (H100, H200); otherwise the load stays on `flex`, the block-64 NABLA that Diffusers runs. The two select different blocks, so their outputs differ slightly; see [benchmarks.md](benchmarks.md#attention-cutedsl-and-flex). |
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

Each pipeline selects its own backend. After calling `load_sr_pipeline`, check
`pipe.nabla_backend` and `pipe.nabla_fallback_reason` when recording benchmarks.
The latter is `None` if the requested backend was selected. CuteDSL accelerates
top-CDF NABLA on compatible 128-token grids. Other attention patterns keep their
standard implementation.

Keep `torch.compile` enabled for sparse attention, including with `vae_backend: split_eager`.
That setting controls KVAE compilation only. Eager FlexAttention can ignore the block
lists that isolate tiles. The check runs when a sparse mask is used, so dense
FlashAttention can still run with Dynamo disabled. For sparse attention, unset
`TORCHDYNAMO_DISABLE` and `TORCH_COMPILE_DISABLE` before starting Python and
keep the default Inductor backend. Forcing `eager` or `aot_eager` via
`torch.compiler.set_stance` also disables the required sparse kernels.

If an embedding application wraps the DiT in `torch.compile`, allow graph breaks
(the default). Sparse attention runs in its own Inductor graph so that even an
outer `backend="eager"` or `backend="aot_eager"` preserves tile boundaries.

## KVAE backends

`vae_backend` picks two things at once: whether the KVAE decodes a tile in pieces or whole, and whether its kernels
are compiled. Compilation makes every clip after the first faster, but the first call of each tile shape compiles
for minutes. Measured times for each backend are in [benchmarks.md](benchmarks.md).

| Value | Decodes a tile | Compiled | First run | Next runs | Peak VRAM | Use it for |
|---|---|---|---|---|---|---|
| `split_eager` (default) | in pieces | no | short | fast | lowest, same at x2 and x4 | one or a few clips per process |
| `split` | in pieces | `torch.compile` | about 2 min longer | 2–3 s faster per clip at x2, 7–10 s at x4 | lowest, same at x2 and x4 | many clips in one process |
| `eager` | whole | no | short | about 2.4 times slower ([measured](benchmarks.md#whole-tile-eager-kvae) with GGUF) | high, grows with the tile | debugging and reference runs |
| `torch` | whole | `torch.compile` per block | long | close to `split_eager` | high, grows with the tile | `decode_spatial_splits` or `decode_segment_frames` |
| `magi` | whole | MagiCompiler static graphs | not measured | not measured | not measured | setups with MagiCompiler installed (`magi` extra) |

- `split_eager` and `split` tile the decoder themselves, so they force `decode_spatial_splits` to 1 and ignore
  `decode_segment_frames`.
- `eager` and `torch` decode a tile whole, so their peak follows the tile size. `decode_spatial_splits: 2` roughly
  halves the decoder peak, at the cost of speed.
- The `kandy-sr` CLI precompiles the KVAE decode before the run for `split`, `torch` and `magi`. With `split_eager`
  and `eager` there is nothing to precompile.

Model-contract values (trained fps/frame budget, base resolutions, delivery-tier tables) are intentionally **not** configurable — they live in [`constants.py`](../src/kandinsky_sr/constants.py).
