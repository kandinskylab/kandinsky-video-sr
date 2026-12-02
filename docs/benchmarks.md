# Benchmarks: memory, speed and first run

Kandinsky Video Super-Resolution 2.0 on one H100 80GB: the bf16 bundle
[Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers)
and the [GGUF bundle](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF), run with
`kandy-sr` and with 🧨 Diffusers.

- **First run** is what a single clip costs: model load plus the first call, which compiles. Every run started
  with empty inductor and triton caches.
- **Next runs** is one more call in the same process, after the compilation.
- **Peak VRAM** is the peak PyTorch allocation during a call.
- **Weights on GPU** is the memory the models hold between calls. For Diffusers it is the bytes of the models'
  parameters and buffers. For `kandy-sr` it is the PyTorch allocation after the warmup call, which also covers
  the few tensors the pipeline keeps on the GPU between calls.

## Results

A 5 s clip at 864×480 and 24 fps (121 frames). Output: 1728×960 at x2 and 3456×1920 at x4.

| Pipeline | Bundle | KVAE | Weights on GPU | Peak VRAM x2 / x4 | First run x2 / x4 | Next runs x2 / x4 |
|---|---|---|---:|---:|---:|---:|
| `kandy-sr` | bf16 | `split_eager` (default) | 12.75 GiB | 25.8 / 25.8 GiB | 159 / 255 s | 42.6 / 139.7 s |
| `kandy-sr` | GGUF | `split_eager` (default) | 8.87 GiB | 21.9 / 21.9 GiB | 153 / 251 s | 42.7 / 140.5 s |
| `kandy-sr` | bf16 | `split` | 12.75 GiB | 24.7 / 24.7 GiB | 276 / 362 s | 40.2 / 133.5 s |
| `kandy-sr` | GGUF | `split` | 8.87 GiB | **20.9 / 20.9 GiB** | 269 / 367 s | 39.9 / 131.9 s |
| `kandy-sr` | bf16 | `torch` | 12.75 GiB | 42.8 / 42.8 GiB | 367 / 417 s | 42.8 / 141.4 s |
| `kandy-sr` | GGUF | `torch` | 8.87 GiB | 38.9 / 38.9 GiB | 356 / 425 s | 42.6 / 142.0 s |
| Diffusers | bf16 | eager | 9.99 GiB | 32.5 / 46.8 GiB | **85 / 205 s** | 53.1 / 172.7 s |
| Diffusers | GGUF | eager | 8.76 GiB | 31.3 / 45.6 GiB | **85 / 205 s** | 53.1 / 172.9 s |
| Diffusers | bf16 | compiled decoder | 9.99 GiB | 41.7 / 48.6 GiB | 896 / 1013 s | **37.5 / 120.9 s** |
| Diffusers | GGUF | compiled decoder | 8.76 GiB | 41.8 / 48.6 GiB | 897 / 1014 s | **37.5 / 120.5 s** |

`kandy-sr` variants (the [KVAE backends](config.md#kvae-backends) are described in the config reference):

- `split_eager` is the default `vae_backend`: the tiled KVAE without compilation.
- `split` (`--vae-backend split`) is the same tiled KVAE compiled with `torch.compile`.
- `torch` (`--vae-backend torch`) is a per-block compiled KVAE that decodes each tile whole
  (`decode_spatial_splits: 1`).
- All rows run the default `nabla: flex` attention: the block-64 NABLA on FlexAttention. The rest of the DiT runs
  eagerly. `nabla: cutedsl` is compared [below](#attention-flex-and-cutedsl).
- All rows free the latent-upscaler weights that inference never uses.

Diffusers variants:

- Both run with the pipeline on the GPU and `flex` attention: NABLA at block 64 on the default FlexAttention
  backend. `compile_repeated_blocks` compiles the transformer blocks.
- The bf16 rows call `drop_unused_upscaler_modules`; the GGUF loader does it on its own.
- The compiled-decoder rows add `pipe.vae.decoder.compile()`.

### Whole-tile eager KVAE

`vae_backend: eager` decodes each tile whole without compilation. It was measured once, with the GGUF bundle and
`nabla: cutedsl`, in an earlier batch that was not run under the conditions of the tables above. The `split_eager` row
comes from the same batch, so only the two rows compare with each other:

| Bundle | KVAE | Weights on GPU | Peak VRAM x2 / x4 | First run x2 / x4 | Next runs x2 / x4 |
|---|---|---:|---:|---:|---:|
| GGUF | `eager`, `cutedsl` | 8.87 GiB | 36.3 / 36.3 GiB | 183 / 415 s | 98.2 / 327.3 s |
| GGUF | `split_eager`, `cutedsl` | 8.87 GiB | 21.9 / 21.9 GiB | 195 / 297 s | 50.7 / 155.6 s |

Each next run takes about twice as long as with `split_eager`, and the peak is 14 GiB higher, so `eager` is only a
reference for debugging the tiled KVAE.

## Reading the table

- **One clip: compile nothing you can skip.** Plain Diffusers finishes a single clip first, in 85 s at x2.
  `kandy-sr` with its default `split_eager` KVAE takes 153–159 s at x2 and 251–255 s at x4, and peaks at a third
  less VRAM at x2 and half at x4.
- **A few clips: `kandy-sr` defaults.** Each next run is 10 s faster than plain Diffusers at x2 and 32 s faster at
  x4. `kandy-sr` overtakes Diffusers in total time after about 8–9 clips at x2 and 3 clips at x4.
- **Many clips in one process: compile.** The compiled `split` KVAE saves 2–3 s per x2 clip and 6–9 s per x4 clip
  over `split_eager`, so it pays off after about 40–50 clips at x2 and 15–19 clips at x4. Compiling the Diffusers
  KVAE decoder gives the fastest runs in the table, but its first run takes 15–17 min.
- **Least VRAM: `kandy-sr` with the GGUF bundle.** It peaks at 21.9 GiB with `split_eager` and 20.9 GiB with
  `split`, the same at x2 and x4. The tiled KVAE decodes a tile in pieces, so the decode memory does not grow with
  the output size. Diffusers decodes every tile whole and keeps the full output canvas on the GPU in fp32. That puts
  its x4 peak at 45–49 GiB.
- **The GGUF bundle changes memory, not speed.** In `kandy-sr` it saves 3.9 GiB of weights, because the native DiT
  keeps its weights in fp32 and the Q8_0 blocks replace them. In Diffusers it saves 1.2 GiB. The time per run is
  the same as with bf16.

## Attention: `flex` and `cutedsl`

`kandy-sr` runs NABLA attention with `nabla: flex` by default: the block-64 NABLA, the same kernel Diffusers uses.
`nabla: cutedsl` (`--nabla cutedsl`, needs flash-attn-4) mean-pools each 8×16 tile, picks the blocks by top-cdf and
runs FlexAttention with the CuteDSL backend (`BACKEND=FLASH`) at block 128. Same clip and node as above:

| Bundle | KVAE | Next runs x2 / x4, `flex` | Next runs x2 / x4, `cutedsl` | First run x2 / x4, `flex` | First run x2 / x4, `cutedsl` |
|---|---|---:|---:|---:|---:|
| bf16 | `split_eager` | **42.6 / 139.7 s** | 47.2 / 154.8 s | 159 / 255 s | 148 / 254 s |
| GGUF | `split_eager` | **42.7 / 140.5 s** | 47.0 / 153.7 s | 153 / 251 s | 136 / 238 s |
| bf16 | `split` | **40.2 / 133.5 s** | 43.9 / 146.1 s | 276 / 362 s | 268 / 369 s |
| GGUF | `split` | **39.9 / 131.9 s** | 43.8 / 146.3 s | 269 / 367 s | 265 / 349 s |

- `flex` makes every run 9–10% faster with both bundles. Its first run is up to 17 s longer, and the peak VRAM is
  the same.
- The two kernels select different sparse blocks, so the outputs differ: `flex` matches `cutedsl` at 41.4 dB PSNR
  at x2 (38.3 dB on the worst frame), while two `cutedsl` runs agree at 53.9 dB.

## Output quality

The GGUF output matches the bf16 output at 53.2 dB PSNR at x2 and 54.3 dB at x4 in `kandy-sr` (measured with
`nabla: cutedsl` and the `split` KVAE), and at 52.5 dB and 53.8 dB in Diffusers. Two bf16 runs with the same seed
agree at 53.5 dB in Diffusers, because compiled flex attention is not bit-exact between processes. The compiled
Diffusers KVAE decoder stays within the same run-to-run noise. The `split_eager` KVAE matches `split` at 49.1 dB:
compilation fuses kernels and changes the rounding slightly. Freeing the unused latent-upscaler weights does not
change the upscaler outputs at all: they are bit-identical.

## Setup

PyTorch 2.11.0+cu128, Diffusers 0.42.0, NVIDIA driver 570.133.20, 2 sampling steps, seed 42. All runs used one
node, and at most four of them shared its 128 cores, so each compile got a full share of the CPU. Another node of
the same type ran the compiled `kandy-sr` KVAE about 3 s slower at x2, so differences of a few seconds are within
node-to-node variation. `kandy-sr` ran through the Python API (`load_sr_pipeline` and one call). The `kandy-sr` CLI
compiles the same kernels in its warmup before the call, so its first run costs about the same.
