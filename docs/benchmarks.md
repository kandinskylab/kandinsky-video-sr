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
| `kandy-sr` | bf16 | `split` (default) | 12.75 GiB | 24.7 / 24.7 GiB | 339 / 423 s | 43.9 / 146.9 s |
| `kandy-sr` | GGUF | `split` (default) | 8.87 GiB | **20.9 / 20.9 GiB** | 334 / 424 s | 43.8 / 145.6 s |
| `kandy-sr` | bf16 | `torch` | 12.75 GiB | 42.8 / 42.8 GiB | 288 / 459 s | 49.0 / 154.7 s |
| `kandy-sr` | GGUF | `torch` | 8.87 GiB | 38.9 / 38.9 GiB | 315 / 396 s | 46.8 / 153.6 s |
| Diffusers | bf16 | eager | 9.99 GiB | 32.5 / 46.8 GiB | **85 / 205 s** | 53.1 / 172.7 s |
| Diffusers | GGUF | eager | 8.76 GiB | 31.3 / 45.6 GiB | **85 / 205 s** | 53.1 / 172.9 s |
| Diffusers | bf16 | compiled decoder | 9.99 GiB | 41.7 / 48.6 GiB | 896 / 1013 s | **37.5 / 120.9 s** |
| Diffusers | GGUF | compiled decoder | 8.76 GiB | 41.8 / 48.6 GiB | 897 / 1014 s | **37.5 / 120.5 s** |

`kandy-sr` variants:

- `split` is the default `vae_backend`: a tiled, compiled KVAE.
- `torch` is `--vae-backend torch`: a per-block compiled KVAE that decodes each tile whole (`decode_spatial_splits: 1`).
- Both variants run the default `nabla: cutedsl` attention: NABLA mean-pools each 8×16 tile, picks the blocks by
  top-cdf and runs FlexAttention with the flash-attn-4 CuteDSL backend (`BACKEND=FLASH`) at block 128. The rest of
  the DiT runs eagerly.
- Both variants free the latent-upscaler weights that inference never uses.

Diffusers variants:

- Both run with the pipeline on the GPU and `flex` attention: NABLA at block 64 on the default FlexAttention
  backend. `compile_repeated_blocks` compiles the transformer blocks.
- The bf16 rows call `drop_unused_upscaler_modules`; the GGUF loader does it on its own.
- The compiled-decoder rows add `pipe.vae.decoder.compile()`.

## Reading the table

- **One clip: no extra compilation.** Plain Diffusers finishes a single clip first, in 85 s at x2. `kandy-sr`
  compiles its KVAE and attention kernels on the first call, so its first run takes 5.5–7 min.
- **Many clips in one process: compile.** Compiling the Diffusers KVAE decoder makes each next run 30% faster, but
  the first run takes 15–17 min. That pays off after about 52 clips at x2 and 16 clips at x4. `kandy-sr` is 9 s
  faster than plain Diffusers per x2 clip and 26 s per x4 clip, so it catches up after about 28 clips at x2 and
  9 at x4.
- **Least VRAM: `kandy-sr` with the GGUF bundle.** It peaks at 20.9 GiB, and the peak is the same at x2 and x4. The
  `split` KVAE decodes a tile in pieces, so the decode memory does not grow with the output size. Diffusers decodes
  every tile whole and keeps the full output canvas on the GPU in fp32. That puts its x4 peak at 45–49 GiB.
- **The GGUF bundle changes memory, not speed.** In `kandy-sr` it saves 3.9 GiB of weights, because the native DiT
  keeps its weights in fp32 and the Q8_0 blocks replace them. In Diffusers it saves 1.2 GiB. The time per run is
  the same as with bf16.

## Output quality

The GGUF output matches the bf16 output at 53.2 dB PSNR at x2 and 54.3 dB at x4 in `kandy-sr`, and at 52.5 dB and
53.8 dB in Diffusers. Two bf16 runs with the same seed agree at 53.5 dB in Diffusers, because compiled flex
attention is not bit-exact between processes. The compiled KVAE decoder stays within the same run-to-run noise.
Freeing the unused latent-upscaler weights does not change the upscaler outputs at all: they are bit-identical.

## Setup

PyTorch 2.11.0+cu128, Diffusers 0.42.0, NVIDIA driver 570.133.20, 2 sampling steps, seed 42. At most four runs
shared a 128-core node, so each compile got a full share of the CPU. `kandy-sr` ran through the Python API
(`load_sr_pipeline` and one call). The `kandy-sr` CLI compiles the same kernels in its warmup before the call, so
its first run costs about the same.
