<div align="center">
  <a href="https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/blob/main/assets/promo.mp4">
    <img src="assets/promo_poster.png" width="100%" alt="Kandinsky Super Resolution 2.0 promo video">
  </a>
  <br>
  <a href="https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/blob/main/assets/promo.mp4"><b>▶ Watch the video</b></a>
</div>

<br>

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/Kandinsky_SR_2.0_LOGO_V2_small_second_line_white.png">
  <img src="assets/Kandinsky_SR_2.0_LOGO_V2_small_second_line_black.png" width="60%">
</picture>
</div>

<br>

<div align="center">

<a href="https://kandinskylab.ai/models/super-resolution/"><img alt="KandinskyLab" src="https://img.shields.io/badge/KandinskyLab-76E0B7?style=for-the-badge"></a>
<a href="https://arxiv.org/abs/2610.05608"><img alt="Report" src="https://img.shields.io/badge/Report-9C2731?style=for-the-badge"></a>
<a href="https://github.com/kandinskylab/kandinsky-6"><img alt="Kandinsky 6" src="https://img.shields.io/badge/Kandinsky%206-181717?style=for-the-badge&logo=github&logoColor=white"></a>
<a href="https://github.com/kandinskylab/kandinsky-image-sr"><img alt="Kandinsky ImageSR" src="https://img.shields.io/badge/Kandinsky%20ImageSR-181717?style=for-the-badge&logo=github&logoColor=white"></a>
<a href="https://huggingface.co/collections/kandinskylab/kandinsky-60-vsr"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black"></a>
<br>
<a href="https://huggingface.co/docs/diffusers/main/en/api/pipelines/kandinsky6#video-super-resolution"><img alt="Diffusers" src="https://img.shields.io/badge/Diffusers-F8D44E?style=for-the-badge"></a>
<a href="https://docs.vllm.ai/projects/vllm-omni/en/latest/api/vllm_omni/diffusion/models/kandinsky6_sr/"><img alt="vLLM-Omni" src="https://img.shields.io/badge/vLLM%20Omni-54A0F8?style=for-the-badge"></a>
<a href="https://docs.sglang.io/cookbook/diffusion/Kandinsky/Kandinsky6-SR"><img alt="SGLang" src="https://img.shields.io/badge/SGLang-C6602D?style=for-the-badge"></a>
<a href="https://haoailab.com/FastVideo/inference/kandinsky6_sr/"><img alt="FastVideo" src="https://img.shields.io/badge/FastVideo-436BF6?style=for-the-badge"></a>
<a href="https://registry.comfy.org/nodes/kandinsky6-sr"><img alt="ComfyUI" src="https://img.shields.io/badge/ComfyUI-EBF764?style=for-the-badge"></a>

</div>

# Kandinsky Video Super-Resolution

Tiled video super-resolution for the **Kandinsky 6.0 Video** pipeline: **KVAE encode → latent upscaler → DiT (tiled) → KVAE decode**, x2 / x4 / x2.25 upscale of clips up to 15 seconds (361 frames at 24 fps; the model was trained on 5-second clips). Shipped as the `kandinsky-6-sr` package (import name `kandinsky_sr`) with the `kandy-sr` CLI; the [Kandinsky 6](https://github.com/kandinskylab/kandinsky-6) pipeline embeds it for generation-then-SR.

For image enhancement and upscaling, see **Kandinsky ImageSR 2.0**.
[Demo](https://huggingface.co/spaces/kandinskylab/Kandinsky-ImageSR-2.0-Demo) · [Model](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) · [GitHub](https://github.com/kandinskylab/kandinsky-image-sr)

## 📰 News

- 2026/12/01: Released [Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF): a Q8_0 transformer and a bf16 VAE, 12.3 GB instead of 17.5 GB. It runs in [Diffusers](#gguf-q8_0) and [`kandy-sr`](#gguf-in-kandy-sr) with less VRAM, see [benchmarks](docs/benchmarks.md).
- 2026/11/26: Released **Kandinsky 6.0 VSR 2.0** — [Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers): more natural generation and a noticeably cleaner x4 upscale (SD → 2K).
- 2026/10/23: Kandinsky 6.0 and Kandinsky 6.0 VSR are available in 🧨 [Diffusers v0.42.0](https://github.com/huggingface/diffusers/releases/tag/v0.42.0) (`Kandinsky6TI2VAPipeline`, `Kandinsky6SRPipeline`, `PiflowScheduler`).
- 2026/10/06: We open-sourced [**Kandinsky 6.0**](https://github.com/kandinskylab/kandinsky-6) and **Kandinsky Video Super-Resolution**, together with the [technical report](https://arxiv.org/abs/2610.05608).

## Contents

- [Getting Started](#-getting-started)
  - [Diffusers](#diffusers)
    - [GGUF Q8_0](#gguf-q8_0)
  - [Manual setup (this repository)](#manual-setup-this-repository)
    - [Install](#1-install)
    - [Setup config](#2-setup-config)
    - [GGUF in `kandy-sr`](#gguf-in-kandy-sr)
    - [Run Inference](#3-run-inference)
- [ComfyUI](#comfyui)
- [Required Resources](#required-resources)
- [Inference Pipeline](#inference-pipeline)
- [License](#license)
- [Citation](#citation)

## 🚀 Getting Started

### Diffusers

Kandinsky 6.0 VSR ships in 🧨 Diffusers starting from v0.42.0:

```bash
pip install "diffusers>=0.42.0" transformers accelerate
```

`transformers` and `accelerate` are required: without `transformers` Diffusers exposes `Kandinsky6SRPipeline` only as a placeholder that fails on `from_pretrained`, and without `accelerate` the transformer cannot keep its fp32 modules while loading.

> [!IMPORTANT]
> With the distilled checkpoints, always pass `num_inference_steps=2`. They are distilled for exactly 2 model evaluations per tile, but `Kandinsky6SRPipeline` defaults to 4 steps (the flow-matching setting) and does not take the step count from the bundle, so leaving the argument out runs the model off its trained schedule. `kandy-sr` and the ComfyUI nodes read it from the bundle and need nothing extra.

```python
import torch
from diffusers import Kandinsky6SRPipeline
from diffusers.utils import export_to_video, load_video

torch._inductor.config.max_autotune = True  # required: lets inductor pick flex-attention tiles that fit the SR block mask

pipe = Kandinsky6SRPipeline.from_pretrained(
    "kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers", dtype=torch.bfloat16
)
pipe.enable_model_cpu_offload()
pipe.transformer.set_attention_backend("flex")
pipe.transformer.compile_repeated_blocks(fullgraph=True)

video = load_video("lq.mp4")  # -> list[PIL.Image.Image], 1 + 4k frames (e.g. 121)
output = pipe(
    video=video,
    resolution_scale=2.25,  # 2, 2.25 or 4
    num_inference_steps=2,  # required, see the note above
    generator=torch.Generator("cuda").manual_seed(1137),
)
export_to_video(output.frames[0], "lq_sr.mp4", fps=24)
```

With this package installed, `drop_unused_upscaler_modules(pipe.latent_upscaler)` (from `kandinsky_sr.pipeline.diffusers_upscaler`) frees 2.7 GiB of latent-upscaler weights that inference never uses; call it right after `from_pretrained`. The x2 upscaler stores the x4-style backbone it was initialized from, but its `forward` runs only its own x2 path. The x2 and x4 outputs stay bit-identical, and one pipeline can still run both scales. With the pipeline on the GPU the peak drops from 35.16 to 32.46 GiB at x2 and from 49.45 to 46.75 GiB at x4. The pruned pipeline is for inference only: don't `save_pretrained` it, because the saved latent upscaler would lack those weights.

The Diffusers pipeline is video-only; mux the source audio back in if you need it. A step-by-step version is in `notebooks/sr_inference_example_diffusers.ipynb`. See the [Diffusers Kandinsky 6 docs](https://huggingface.co/docs/diffusers/main/en/api/pipelines/kandinsky6#video-super-resolution) for details.

#### GGUF Q8_0

[Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF) stores the linear weights of the transformer blocks in Q8_0. Its transformer file takes 1.52 GB instead of 3.19 GB. The repository also includes the bf16 VAE and latent upscalers. Diffusers can't load this GGUF on its own, because `Kandinsky6SRTransformer3DModel` has no `from_single_file`. Use the loader from this package, which returns a regular `Kandinsky6SRPipeline`:

```bash
pip install "kandinsky-6-sr @ git+https://github.com/kandinskylab/kandinsky-video-sr"
```

```python
from huggingface_hub import hf_hub_download
from kandinsky_sr.gguf import load_gguf_pipeline

repo = "kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF"
pipe = load_gguf_pipeline(repo, hf_hub_download(repo, "Kandinsky-6.0-VSR-2.0-distilled2steps-Q8_0.gguf"))
# then as above: offload, flex attention, compile, num_inference_steps=2
```

The loader also drops the unused latent-upscaler weights described above. Weights in GPU memory drop from 12.68 to 8.76 GiB. On an H100 the speed is the same as bf16. The output matches bf16 at 52.5 dB PSNR at x2 and 53.8 dB at x4; two bf16 runs agree at 53.5 dB. With the pipeline on the GPU, peak VRAM drops by those 3.9 GiB: from 35.16 to 31.29 GiB at x2 and from 49.45 to 45.58 GiB at x4. With model CPU offload the peak doesn't change, because the KVAE decode sets it. The [model card](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF) has the measurements. A step-by-step version is in `notebooks/sr_inference_example_gguf.ipynb`. To export a bundle yourself, run `python -m kandinsky_sr.gguf.export --source <bundle-dir> --output <name>.gguf`.

Optionally, compile the KVAE decoder with `pipe.vae.decoder.compile()`. The decode takes about 70% of the run, and compiling it makes each next run about 30% faster: on an H100 x2 goes from 53.1 to 37.5 s and x4 from 172.7 to 120.9 s, with the output within run-to-run noise. The trade-off is higher peak VRAM, +9.3 GiB at x2 and +1.9 GiB at x4 with the pipeline on the GPU, and a first run of 15–17 minutes instead of 1.5–3.5. It pays off only when one process upscales many clips.

[docs/benchmarks.md](docs/benchmarks.md) compares the bf16 and GGUF bundles in Diffusers and in `kandy-sr`: weights on the GPU, peak VRAM, the time of a warmed-up run, and the time of the first run with its compilation.

The model also runs in [vLLM-Omni](https://docs.vllm.ai/projects/vllm-omni/en/latest/api/vllm_omni/diffusion/models/kandinsky6_sr/), [SGLang](https://docs.sglang.io/cookbook/diffusion/Kandinsky/Kandinsky6-SR) and [FastVideo](https://haoailab.com/FastVideo/inference/kandinsky6_sr/).

### Manual setup (this repository)

The `kandy-sr` CLI and the `kandinsky_sr` package run the same bundles with extra speedups (NABLA CuteDSL, tiled `split` / MagiCompiler KVAE), audio passthrough, delivery-resolution resizing and ComfyUI nodes.

#### 1. Install

Install the base package from GitHub. The default KVAE backend is the tiled, uncompiled `split_eager` VAE, and NABLA attention defaults to the block-64 kernel (`nabla: flex`). `nabla: cutedsl` runs FlexAttention CuteDSL at block 128 and needs flash-attn-4:

```bash
pip install "kandinsky-6-sr[flash4] @ git+https://github.com/kandinskylab/kandinsky-video-sr"
# CUDA 13: pip install "kandinsky-6-sr[flash4-cu13] @ git+https://github.com/kandinskylab/kandinsky-video-sr"
```

`flash-attn-4` provides `flash_attn.cute`, which FlexAttention `BACKEND=FLASH` imports. If that extra cannot be installed, install flash-attn 2 instead. NABLA then uses the block-64 kernel, and the dense flash paths use FA2:

```bash
pip install "kandinsky-6-sr[flash] @ git+https://github.com/kandinskylab/kandinsky-video-sr"
```

In a checkout, `just setup` does the same: it installs flash-attn-4 (the `flash4-cu13` extra on CUDA 13) and falls back to flash-attn 2 when that install fails.

<details>
<summary>[Optional] MagiCompiler KVAE backend (<code>vae_backend: magi</code>, Linux with NVIDIA CUDA)</summary>

The default `split_eager` backend needs none of this. The `[magi]` extra installs the supporting dependencies.
MagiCompiler itself is not available on PyPI and must be installed separately from its `v1.1.0` Git tag
(the older `v1.0.0` is not compatible):

```bash
pip install "kandinsky-6-sr[magi] @ git+https://github.com/kandinskylab/kandinsky-video-sr"
pip install "setuptools>=61.0" wheel versioningit
pip install --no-build-isolation "magi_compiler @ git+https://github.com/SandAI-org/MagiCompiler.git@v1.1.0"
```

Install the system Graphviz executable as well (Ubuntu/Debian: `sudo apt install graphviz`).
In a checkout, `just setup-magi` installs both the extra and MagiCompiler.
For a locally built wheel, replace the first command with
`pip install "./dist/kandinsky_6_sr-<version>-py3-none-any.whl[magi]"`.
Select `vae_backend: magi` in the config (or pass `--vae-backend magi`) to enable it.

If a run fails with `RuntimeError: CUDA driver error: invalid argument`, the MagiCompiler cache holds artifacts built
for another GPU / torch build. Point it at a fresh directory:
`MAGI_COMPILE_CACHE_ROOT_DIR=/path/to/new_cache_dir kandy-sr ...`.

</details>

#### 2. Setup config

```yaml
# sr_config.yaml
sr:
  checkpoint_path: kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers
  resolution_scale: 2      # 2, 4 or 2.25
  device: cuda:0
```

The models are published as Diffusers bundles: one repository holds the SR DiT, the KVAE and the x2 / x4 latent upscalers, and `checkpoint_path` alone loads all three (downloaded into the HF cache on first use). Three bundles are available — the 2-step π-Flow distilled VSR 2.0 [Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) (recommended), the first π-Flow release VSR 1.0 [Kandinsky-6.0-VSR-distilled2steps-5s-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-distilled2steps-5s-Diffusers), and the flow-matching teacher [Kandinsky-6.0-VSR-5s-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-5s-Diffusers); a local copy of a bundle works the same way (`checkpoint_path: /path/to/bundle`).

`vae_path` and `latent_upscaler_config` are only needed to take those models from somewhere else, e.g. `vae_path: kandinskylab/Kandinsky-6.0-VSR-5s-Diffusers/vae`. All parameters: [Config parameters](docs/config.md).

#### GGUF in `kandy-sr`

`checkpoint_path: kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF` runs the [GGUF Q8_0](#gguf-q8_0) bundle. The loader finds the `.gguf` file at the bundle root and keeps the block linears of the DiT in Q8_0. A local copy of the GGUF bundle works the same way. `kandy-sr` also frees the latent-upscaler weights that inference never uses, for every checkpoint. With the GGUF bundle, the default `split_eager` KVAE peaks at 21.9 GiB at both x2 and x4, against 25.8 GiB with the bf16 bundle. Memory, speed and first-run times of every variant are in [docs/benchmarks.md](docs/benchmarks.md).

#### 3. Run Inference

```bash
kandy-sr from-video --config sr_config.yaml --input lq.mp4 --output-dir outputs

# any config value can be overridden from the CLI, e.g. the GPU and x4 upscale
kandy-sr from-video --config sr_config.yaml --input lq.mp4 --output-dir outputs \
    --device "cuda:0" --resolution-scale 4
```

By default the KVAE runs without compilation (`vae_backend: split_eager`), which keeps the first run short. To upscale many clips in one process, add `--vae-backend split`: the first run gets about two minutes longer, and each next run a few seconds faster. All backends are explained in [docs/config.md](docs/config.md#kvae-backends). [docs/benchmarks.md](docs/benchmarks.md) has the trade-off for every variant.

`--config` can be replaced by the `KANDY_SR_CONFIG` env var; explicit CLI options override the YAML (`kandy-sr from-video --help` lists them).

From Python (see `notebooks/sr_inference_example.ipynb`):

```python
from kandinsky_sr.pipeline.factory import load_sr_pipeline

sr_pipeline = load_sr_pipeline("sr_config.yaml", device="cuda:0", force=True)
result = sr_pipeline(video=frames_tchw_uint8, source_video="lq.mp4", save_path="outputs/sr.mp4")
```

Several equal-shaped clips go through in one call: pass `video` as a `[B, T, 3, H, W]` tensor (or a list of clips) and `save_path` / `source_video` as lists — see `notebooks/sr_batch_inference_example.ipynb`.

`load_sr_pipeline` also accepts an `SRConfig`; pass `offload=` (any `kandinsky_sr.core.utils.offload.OffloadHandle`) to let the host pipeline manage module residency — the DiT, KVAE and latent upscaler are registered as `dit`, `vae`, `latent_upscaler`.

## ComfyUI

For ComfyUI, install [kandinsky6-sr](https://registry.comfy.org/nodes/kandinsky6-sr) through **ComfyUI Manager**, then restart ComfyUI.
The `comfyui/` directory contains extension source code; no manual copying is needed — see the [setup guide](comfyui/README.md) and [manual model downloads](comfyui/README.md#manual-downloads).

## Required Resources

`kandy-sr` with its default settings (`vae_backend: split_eager`, `nabla: flex`) on one H100 80GB, upscaling a 5-second 864×480 clip (121 frames, 24 fps) to 1728×960 at x2 and 3456×1920 at x4:

| Model | Weights on GPU | Peak VRAM x2 / x4 | First run x2 / x4 | Next runs x2 / x4 |
|---|---:|---:|---:|---:|
| [VSR 2.0, bf16](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) | 12.75 GiB | 25.8 / 25.8 GiB | 159 / 255 s | 42.6 / 139.7 s |
| [VSR 2.0, GGUF Q8_0](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF) | 8.87 GiB | 21.9 / 21.9 GiB | 153 / 251 s | 42.7 / 140.5 s |
| [VSR 2.0, GGUF Q8_0](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF) with offload | 0.03 GiB | 16.3 / 16.3 GiB | 200 / 416 s | 93.1 / 302.5 s |

- **Weights on GPU** is what the models keep on the GPU between calls. **Peak VRAM** is the peak PyTorch allocation during a call, and it already includes the weights.
- **First run** is the model load plus the first call, with empty compile caches. **Next runs** is one more call in the same process.
- **Offload** keeps the models in CPU memory and moves only the one the current stage runs (latent upscaler, DiT or KVAE) to the GPU. The `kandy-sr` CLI has no offload flag: an embedding application such as the Kandinsky 6 pipeline passes an offload handle to `load_sr_pipeline(..., offload=...)`. The row was measured with a simple module handle that moves the models for every tile, which makes each run about 2x slower.

[docs/benchmarks.md](docs/benchmarks.md) covers every KVAE backend, both attention kernels and the Diffusers pipeline.

## Inference Pipeline

<div align="center">
<img src="assets/inference_pipeline.svg" alt="SR inference with latent upscaler: latent tiling, per-tile latent upscale, LQ-latent degradation, iterative DiT denoising, KVAE decode, Hanning-blend stitching" width="100%">
</div>

The input video is encoded once with the KVAE-3D-2.0-t4s16 video tokenizer and the LQ latent is split into an overlapping tile grid. Each tile is upscaled by the learned latent upscaler (×2 / ×4), mixed with variance-preserving noise (the LQ-latent degradation the model was trained on) and used as the starting point of the denoising loop — the SR DiT predicts the velocity and an Euler step moves the latent towards t→0 (the distilled checkpoint needs 2 evaluations, the flow-matching one a few more). Every denoised tile is KVAE-decoded, and the HQ tiles are stitched back with Hanning-window blending.

Any input resolution works. The latent path needs the clip on the KVAE stride (16 px) and at least one tile wide and high, so the pipeline pads it bottom/right with a mirrored strip before the encode and crops the stitched result back to exactly `source × scale` — callers never resize or align their videos.

## License

This project is licensed under the [MIT License](LICENSE). Diffusers export templates retain their Apache-2.0 notices; see [LICENSE-APACHE](LICENSE-APACHE).

## Citation

If you use this model in your research or applications, please cite the Kandinsky 6.0 technical report:

```bibtex
@misc{kandinsky2026kandinsky60videofoundation,
      title={Kandinsky 6.0 Video: Foundation Models for Synchronized Video and Audio Generation},
      author={Team Kandinsky},
      year={2026},
      eprint={2610.05608},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2610.05608},
}
```
