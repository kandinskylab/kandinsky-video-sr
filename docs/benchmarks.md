# Benchmarks: memory, speed and first run

Kandinsky Video Super-Resolution 2.0 on one H100 80GB: the bf16 bundle
[Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers)
and the [GGUF bundle](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF), run with
`kandy-sr` and with 🧨 Diffusers.

- **First run** is what a single clip costs: model load plus the first call, which compiles. Every run started
  with empty inductor and triton caches.
- **Next runs** is one more call in the same process, after the compilation.
- **Peak VRAM** for `kandy-sr` is the peak PyTorch allocation during the second call, after warmup.
  This excludes the compilation peak and unused memory reserved by PyTorch.
- **Weights on GPU** is the memory the models hold between calls. For Diffusers it is the bytes of the models'
  parameters and buffers. For `kandy-sr` it is the PyTorch allocation after the warmup call, which also covers
  the few tensors the pipeline keeps on the GPU between calls.

## Results

A 5 s clip at 864×480 and 24 fps (121 frames). Output: 1728×960 at x2 and 3456×1920 at x4.

| Pipeline | Bundle | KVAE | Weights on GPU | Peak VRAM x2 / x4 | First run x2 / x4 | Next runs x2 / x4 |
|---|---|---|---:|---:|---:|---:|
| `kandy-sr` | bf16 | `split_eager` (default) | 12.75 GiB | 25.8 / 25.8 GiB | 134 / 219 s | 37.9 / 123.2 s |
| `kandy-sr` | GGUF | `split_eager` (default) | 8.87 GiB | 21.9 / 21.9 GiB | 120 / 210 s | 37.4 / 124.4 s |
| `kandy-sr` | bf16 | `split` | 12.75 GiB | 24.7 / 24.7 GiB | 249 / 331 s | **34.6** / 115.9 s |
| `kandy-sr` | GGUF | `split` | 8.87 GiB | **20.9 / 20.9 GiB** | 242 / 315 s | 35.2 / **114.0 s** |
| `kandy-sr` | bf16 | `torch` | 12.75 GiB | 42.8 / 42.8 GiB | 279 / 373 s | 37.5 / 124.8 s |
| `kandy-sr` | GGUF | `torch` | 8.87 GiB | 38.9 / 38.9 GiB | 276 / 364 s | 37.8 / 124.1 s |
| Diffusers | bf16 | eager | 9.99 GiB | 32.5 / 46.8 GiB | **85 / 205 s** | 53.1 / 172.7 s |
| Diffusers | GGUF | eager | 8.76 GiB | 31.3 / 45.6 GiB | **85 / 205 s** | 53.1 / 172.9 s |
| Diffusers | bf16 | compiled decoder | 9.99 GiB | 41.7 / 48.6 GiB | 896 / 1013 s | 37.5 / 120.9 s |
| Diffusers | GGUF | compiled decoder | 8.76 GiB | 41.8 / 48.6 GiB | 897 / 1014 s | 37.5 / 120.5 s |

`kandy-sr` variants (the [KVAE backends](config.md#kvae-backends) are described in the config reference):

- `split_eager` is the default `vae_backend`: the tiled KVAE without compilation.
- `split` (`--vae-backend split`) is the same tiled KVAE compiled with `torch.compile`.
- `torch` (`--vae-backend torch`) is a per-block compiled KVAE that decodes each tile whole
  (`decode_spatial_splits: 1`).
- All rows run the default `nabla: cutedsl` attention: NABLA at block 128 on the CuteDSL backend of FlexAttention
  (flash-attn-4). The rest of the DiT runs eagerly. `nabla: flex` is compared [below](#attention-cutedsl-and-flex).
- All rows free the latent-upscaler weights that inference never uses.

Diffusers variants:

- Both run with the pipeline on the GPU and `flex` attention: NABLA at block 64 on the default FlexAttention
  backend. `compile_repeated_blocks` compiles the transformer blocks.
- The bf16 rows call `drop_unused_upscaler_modules`; the GGUF loader does it on its own.
- The compiled-decoder rows add `pipe.vae.decoder.compile()`.

### Whole-tile eager KVAE

`vae_backend: eager` decodes each tile whole without compilation. It was measured with the GGUF bundle in the same
batch as the `kandy-sr` rows above:

| Bundle | KVAE | Weights on GPU | Peak VRAM x2 / x4 | First run x2 / x4 | Next runs x2 / x4 |
|---|---|---:|---:|---:|---:|
| GGUF | `eager` | 8.87 GiB | 36.3 / 36.3 GiB | 168 / 375 s | 89.5 / 295.8 s |
| GGUF | `split_eager` | 8.87 GiB | 21.9 / 21.9 GiB | 120 / 210 s | 37.4 / 124.4 s |

Each next run takes about 2.4 times as long as with `split_eager`, and the peak is 14 GiB higher, so `eager` is only
a reference for debugging the tiled KVAE.

### MagiCompiler KVAE

We compared MagiCompiler 1.1.0 with `split_eager` in a separate run using the same 121-frame clip,
BF16 VSR 2.0 weights and CuteDSL attention. Each scale ran on a different node, with one H100 80 GB
per backend on that node. Each process started with empty Inductor, Triton and MagiCompiler caches.

| KVAE | First run ×2 / ×4 | Next run ×2 / ×4 | Peak allocated ×2 / ×4 | Peak reserved ×2 / ×4 |
|---|---:|---:|---:|---:|
| `split_eager` | 136.2 / 203.7 s | 38.1 / 127.6 s | 25.79 / 25.79 GiB | 44.13 / 44.13 GiB |
| `magi` | 228.9 / 301.4 s | 37.6 / 126.2 s | 48.18 / 48.18 GiB | 72.65 / 72.65 GiB |

The first run includes model loading and compilation. We measured both memory peaks on the second
call. Reserved memory includes unused space in the PyTorch allocator, so the allocated peak alone
understates how much GPU memory the process can hold.

Compared with `split_eager`, `magi` added 93–98 s to the first run and used 22.39 GiB more peak
allocated memory. The second calls differed by 0.5 s at ×2 and 1.4 s at ×4. One repeat per setting
is insufficient to establish a speed advantage. Comparing the 121 output frames before video encoding
gave 50.5 dB PSNR at ×2 and 51.1 dB at ×4 between the two backends.

## Reading the table

- **One clip: compile nothing you can skip.** Plain Diffusers finishes a single clip first, in 85 s at x2.
  `kandy-sr` with its default `split_eager` KVAE takes 120–134 s at x2 and 210–219 s at x4, close to the 205 s of
  Diffusers, and peaks at a third less VRAM at x2 and half at x4.
- **A few clips: `kandy-sr` defaults.** Each next run is 15–16 s faster than plain Diffusers at x2 and 48–49 s
  faster at x4. `kandy-sr` overtakes Diffusers in total time after 4–5 clips at x2 and at the second clip at x4.
- **Many clips in one process: compile.** The compiled `split` KVAE saves 2–3 s per x2 clip and 7–10 s per x4 clip
  over `split_eager`, so it pays off after about 35–55 clips at x2 and 11–16 clips at x4. It gives the fastest runs
  in the table, ahead of the compiled Diffusers KVAE decoder, whose first run takes 15–17 min.
- **Least VRAM: `kandy-sr` with the GGUF bundle.** It peaks at 21.9 GiB with `split_eager` and 20.9 GiB with
  `split`, the same at x2 and x4. The tiled KVAE decodes a tile in pieces, so the decode memory does not grow with
  the output size. Diffusers decodes every tile whole and keeps the full output canvas on the GPU in fp32. That puts
  its x4 peak at 45–49 GiB.
- **The GGUF bundle changes memory, not speed.** In `kandy-sr` it saves 3.9 GiB of weights, because the native DiT
  keeps its weights in fp32 and the Q8_0 blocks replace them. In Diffusers it saves 1.2 GiB. The time per run is
  the same as with bf16.

## Attention: `cutedsl` and `flex`

`kandy-sr` runs NABLA attention with `nabla: cutedsl` by default: it mean-pools each 8×16 tile, picks the blocks by
top-cdf and runs FlexAttention with the CuteDSL backend (`BACKEND=FLASH`) at block 128. It needs flash-attn-4 (the
`flash4` extra) and an SM90 GPU (H100, H200). Without them `kandy-sr` runs `nabla: flex`: the block-64 NABLA, the
same kernel Diffusers uses. The flash-attn-4 forward kernels for SM80 and SM120 (A100, RTX 4090, RTX 5090) take no
block sparsity, and SM100 (B200) was not checked, so these GPUs stay on `flex`. Same clip and node as above, both
kernels measured in the same batch:

| Bundle | KVAE | Next runs x2 / x4, `cutedsl` | Next runs x2 / x4, `flex` | First run x2 / x4, `cutedsl` | First run x2 / x4, `flex` |
|---|---|---:|---:|---:|---:|
| bf16 | `split_eager` | **37.9 / 123.2 s** | 43.0 / 143.1 s | 134 / 219 s | 150 / 250 s |
| GGUF | `split_eager` | **37.4 / 124.4 s** | 42.6 / 142.5 s | 120 / 210 s | 143 / 244 s |
| bf16 | `split` | **34.6 / 115.9 s** | 40.4 / 134.3 s | 249 / 331 s | 264 / 360 s |
| GGUF | `split` | **35.2 / 114.0 s** | 40.5 / 134.7 s | 242 / 315 s | 266 / 361 s |

- `cutedsl` makes every next run 12–15% faster with both bundles, and its first run is 15–46 s shorter. The peak
  VRAM is the same.
- The two kernels select different sparse blocks, so the outputs differ: `cutedsl` matches `flex` at 43.4 dB PSNR
  at x2 (41.5 dB on the worst frame) and at 45.4 dB at x4 (43.5 dB). Two runs of the same kernel in separate
  processes give bit-identical frames.

## Output quality

The GGUF output matches the bf16 output at 52.5 dB PSNR at x2 and 54.1 dB at x4 in `kandy-sr` (`split` KVAE), and
at 52.5 dB and 53.8 dB in Diffusers. Two bf16 runs with the same seed agree at 53.5 dB in Diffusers, because compiled
flex attention is not bit-exact between processes; in `kandy-sr` two runs are bit-identical. The compiled Diffusers
KVAE decoder stays within the same run-to-run noise. The `split_eager` KVAE matches `split` at 49.4 dB at x2 and
51.8 dB at x4: compilation fuses kernels and changes the rounding slightly. Module offload does not change the
output: it is bit-identical to the run without offload. Freeing the unused latent-upscaler weights does not
change the upscaler outputs at all: they are bit-identical.

## Setup

PyTorch 2.11.0+cu128, flash-attn-4 4.0.0b39, Diffusers 0.42.0, NVIDIA driver 570.133.20, 2 sampling steps, seed 42.
The main results table uses one node with 128 CPU cores and at most four concurrent runs.
The `kandy-sr` rows come from a later batch than the Diffusers rows. The `flex` runs of that batch reproduce the
earlier `kandy-sr` `flex` measurements within 3% for the next runs, so the two batches compare. Another node of
the same type ran the compiled `kandy-sr` KVAE about 3 s slower at x2, so differences of a few seconds are within
node-to-node variation. `kandy-sr` ran through the Python API (`load_sr_pipeline` and one call). The `kandy-sr` CLI
compiles the same kernels in its warmup before the call, so its first run costs about the same.
