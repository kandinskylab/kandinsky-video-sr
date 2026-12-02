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
| `kandy-sr` | bf16 | `split` (default) | 12.75 GiB | 24.7 / 24.7 GiB | 268 / 369 s | 43.9 / 146.1 s |
| `kandy-sr` | GGUF | `split` (default) | 8.87 GiB | **20.9 / 20.9 GiB** | 265 / 349 s | 43.8 / 146.3 s |
| `kandy-sr` | bf16 | `split`, `compile_vae: false` | 12.75 GiB | 25.8 / 25.8 GiB | 148 / 254 s | 47.2 / 154.8 s |
| `kandy-sr` | GGUF | `split`, `compile_vae: false` | 8.87 GiB | 21.9 / 21.9 GiB | 136 / 238 s | 47.0 / 153.7 s |
| `kandy-sr` | bf16 | `torch` | 12.75 GiB | 42.8 / 42.8 GiB | 282 / 385 s | 46.9 / 153.8 s |
| `kandy-sr` | GGUF | `torch` | 8.87 GiB | 38.9 / 38.9 GiB | 290 / 375 s | 47.4 / 155.1 s |
| Diffusers | bf16 | eager | 9.99 GiB | 32.5 / 46.8 GiB | **85 / 205 s** | 53.1 / 172.7 s |
| Diffusers | GGUF | eager | 8.76 GiB | 31.3 / 45.6 GiB | **85 / 205 s** | 53.1 / 172.9 s |
| Diffusers | bf16 | compiled decoder | 9.99 GiB | 41.7 / 48.6 GiB | 896 / 1013 s | **37.5 / 120.9 s** |
| Diffusers | GGUF | compiled decoder | 8.76 GiB | 41.8 / 48.6 GiB | 897 / 1014 s | **37.5 / 120.5 s** |

`kandy-sr` variants:

- `split` is the default `vae_backend`: a tiled, compiled KVAE.
- `compile_vae: false` (`--no-compile-vae`) runs the same tiled KVAE eagerly.
- `torch` is `--vae-backend torch`: a per-block compiled KVAE that decodes each tile whole (`decode_spatial_splits: 1`).
- All variants run the default `nabla: cutedsl` attention: NABLA mean-pools each 8×16 tile, picks the blocks by
  top-cdf and runs FlexAttention with the flash-attn-4 CuteDSL backend (`BACKEND=FLASH`) at block 128. The rest of
  the DiT runs eagerly.
- All variants free the latent-upscaler weights that inference never uses.

Diffusers variants:

- Both run with the pipeline on the GPU and `flex` attention: NABLA at block 64 on the default FlexAttention
  backend. `compile_repeated_blocks` compiles the transformer blocks.
- The bf16 rows call `drop_unused_upscaler_modules`; the GGUF loader does it on its own.
- The compiled-decoder rows add `pipe.vae.decoder.compile()`.

## Reading the table

- **One clip: compile nothing you can skip.** Plain Diffusers finishes a single clip first, in 85 s at x2.
  `kandy-sr` with `compile_vae: false` takes 136–148 s at x2 and peaks at a third less VRAM (half at x4). With the default compiled
  KVAE its first run takes 4.5 min at x2 and 6 min at x4.
- **A few clips: `kandy-sr` with `compile_vae: false`.** Each next run is 6 s faster than plain Diffusers at x2 and
  19 s faster at x4. It overtakes Diffusers in total time after about 10 clips at x2 and 3 clips at x4.
- **Many clips in one process: compile.** The compiled `kandy-sr` KVAE saves 3 s per x2 clip and 7 s per x4 clip
  over the eager one, so it pays off after about 40 clips at x2 and 17 clips at x4. Compiling the Diffusers KVAE
  decoder makes each next run 30% faster, the fastest in the table, but its first run takes 15–17 min. That pays
  off after about 50 clips at x2 and 17 clips at x4.
- **Least VRAM: `kandy-sr` with the GGUF bundle.** It peaks at 20.9 GiB, and the peak is the same at x2 and x4. The
  `split` KVAE decodes a tile in pieces, so the decode memory does not grow with the output size. Diffusers decodes
  every tile whole and keeps the full output canvas on the GPU in fp32. That puts its x4 peak at 45–49 GiB.
- **The GGUF bundle changes memory, not speed.** In `kandy-sr` it saves 3.9 GiB of weights, because the native DiT
  keeps its weights in fp32 and the Q8_0 blocks replace them. In Diffusers it saves 1.2 GiB. The time per run is
  the same as with bf16.

## Attention: `cutedsl` and `flex`

`kandy-sr` runs NABLA attention with `nabla: cutedsl` by default. `nabla: flex` (`--nabla flex`) runs the block-64
NABLA, the same kernel Diffusers uses. Same clip and node as above:

| Bundle | KVAE | Next runs x2 / x4, `cutedsl` | Next runs x2 / x4, `flex` | First run x2 / x4, `cutedsl` | First run x2 / x4, `flex` |
|---|---|---:|---:|---:|---:|
| bf16 | `split` (default) | 43.9 / 146.1 s | **40.2 / 133.5 s** | 268 / 369 s | 276 / 362 s |
| GGUF | `split` (default) | 43.8 / 146.3 s | **39.9 / 131.9 s** | 265 / 349 s | 269 / 367 s |
| bf16 | `split`, `compile_vae: false` | 47.2 / 154.8 s | **42.6 / 139.7 s** | 148 / 254 s | 159 / 255 s |
| GGUF | `split`, `compile_vae: false` | 47.0 / 153.7 s | **42.7 / 140.5 s** | 136 / 238 s | 153 / 251 s |

- `flex` makes every run 9–10% faster with both bundles. Its first run is up to 17 s longer, and the peak VRAM is
  the same.
- The two kernels select different sparse blocks, so the outputs differ: `flex` matches `cutedsl` at 41.4 dB PSNR
  at x2 (38.3 dB on the worst frame), while two `cutedsl` runs agree at 53.9 dB. PSNR does not say which one looks
  better, so the default stays `cutedsl` until a visual comparison.

## Output quality

The GGUF output matches the bf16 output at 53.2 dB PSNR at x2 and 54.3 dB at x4 in `kandy-sr`, and at 52.5 dB and
53.8 dB in Diffusers. Two bf16 runs with the same seed agree at 53.5 dB in Diffusers, because compiled flex
attention is not bit-exact between processes. The compiled KVAE decoder stays within the same run-to-run noise.
The eager `kandy-sr` KVAE (`compile_vae: false`) matches the compiled one at 49.1 dB: compilation fuses kernels and
changes the rounding slightly. Freeing the unused latent-upscaler weights does not change the upscaler outputs at
all: they are bit-identical.

## Setup

PyTorch 2.11.0+cu128, Diffusers 0.42.0, NVIDIA driver 570.133.20, 2 sampling steps, seed 42. All runs used one
node, and at most four of them shared its 128 cores, so each compile got a full share of the CPU. Another node of
the same type ran the compiled `kandy-sr` KVAE about 3 s slower at x2, so differences of a few seconds are within
node-to-node variation. `kandy-sr` ran through the Python API
(`load_sr_pipeline` and one call). The `kandy-sr` CLI compiles the same kernels in its warmup before the call, so
its first run costs about the same.
