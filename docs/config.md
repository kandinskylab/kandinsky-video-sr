# `kandy-sr` config parameters (`sr:` section)

Schema: [`SRConfig`](../src/kandinsky_sr/pipeline/config.py). The same section works in a standalone SR YAML and inside a full k6 pipeline config.

| Parameter | Default | Description |
|---|---|---|
| `checkpoint_path` | — (required) | The SR DiT: a `Kandinsky6SRPipeline` Diffusers bundle — a Hugging Face repo id (e.g. [`kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers`](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers)) or a local copy of it — whose `transformer/` and `scheduler/` folders are read. The [GGUF bundle](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF) works the same way: its root `.gguf` file replaces the transformer weights. A native DiT checkpoint works too: a dir with `model.safetensors` + `config.yaml`, a `.safetensors`/`.pt` file, or a sharded `model/` dir. |
| `vae_path` | the bundle's `vae/` | Video KVAE. Unset = the VAE of the `checkpoint_path` bundle. Otherwise a bundle (repo id or local dir), its component (`<repo>/vae` or a local `vae/` dir), or a native KVAE: a sidecar pair (`{prefix}.yaml` + `{prefix}.safetensors` / `{prefix}.ckpt`, given as the prefix or its directory) or the `config.json` + `model.safetensors` layout of the public KVAE 2.0 checkouts. Required with a native DiT checkpoint. |
| `latent_upscaler_config` | the bundle's `latent_upscaler/` | Latent upscalers (x2 and x4). Unset = the bank of the `checkpoint_path` bundle. Otherwise a bundle (repo id or local dir), its component (`<repo>/latent_upscaler` or a local `latent_upscaler/` dir), or a native LU bank YAML (architectures + checkpoints; relative `checkpoint:` entries resolve against the YAML's directory) or the directory holding it. `"none"` disables the LU (pixel path). Required with a native DiT checkpoint. |
| `resolution_scale` | `2.25` | Total upscale factor: `2`, `4`, or `2.25` (x1.125 pixel pre-upscale + x2 tiling). |
| `num_steps` | `5` | Denoising grid points per tile (N points = N−1 steps). Ignored by π-Flow-distilled checkpoints (they run at the trained nfe). |
| `vae_backend` | `split` | KVAE compilation backend: `split` (tiled torch.compile KVAE; encode and decode tile internally, so `decode_spatial_splits` is forced to 1), `torch` (per-block torch.compile), or `magi` (MagiCompiler, needs the `magi` extra and separate compiler installation). |
| `compile_vae` | `true` | Compile the `split` KVAE kernels (`--compile-vae` / `--no-compile-vae`). `false` keeps them eager: the first run gets about two minutes shorter, and each next run a few seconds slower. Use it to upscale a single clip; see [benchmarks.md](benchmarks.md). Needs `vae_backend: split`. |
| `nabla` | `cutedsl` | Sparse self-attention. `cutedsl` mean-pools each 8×16 tile, takes top-cdf and runs FlexAttention CuteDSL at block 128 (needs flash-attn-4). Without that package the load stays on `flex`, the block-64 NABLA. |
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

Model-contract values (trained fps/frame budget, base resolutions, delivery-tier tables) are intentionally **not** configurable — they live in [`constants.py`](../src/kandinsky_sr/constants.py).
