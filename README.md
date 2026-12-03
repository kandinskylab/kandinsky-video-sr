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

- [Models](#models)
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

## Models

Each model is a Diffusers bundle: one repository holds the SR DiT, the KVAE and the x2 / x4 latent upscalers.

| Model | Version | Transformer | Sampling |
|---|---|---|---|
| [Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) (recommended) | VSR 2.0 | bf16 | π-Flow, 2 steps |
| [Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF) | VSR 2.0 | GGUF Q8_0 | π-Flow, 2 steps |
| [Kandinsky-6.0-VSR-distilled2steps-5s-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-distilled2steps-5s-Diffusers) | VSR 1.0 | bf16 | π-Flow, 2 steps |
| [Kandinsky-6.0-VSR-5s-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-5s-Diffusers) | teacher | bf16 | flow matching |

## 🚀 Getting Started

### Diffusers

Kandinsky 6.0 VSR ships in 🧨 Diffusers starting from v0.42.0:

```bash
pip install "diffusers>=0.42.0" transformers accelerate
```

Both `transformers` and `accelerate` are required to load the pipeline.

> [!IMPORTANT]
> With the π-Flow models from [Models](#models), always pass `num_inference_steps=2`. They are distilled for exactly 2 model evaluations per tile, but `Kandinsky6SRPipeline` defaults to 4 steps (the flow-matching setting) and does not take the step count from the bundle, so leaving the argument out runs the model off its trained schedule. `kandy-sr` and the ComfyUI nodes read it from the bundle and need nothing extra.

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

With this package installed, call `drop_unused_upscaler_modules(pipe.latent_upscaler)` (from `kandinsky_sr.pipeline.diffusers_upscaler`) right after `from_pretrained`: it frees 2.7 GiB of latent-upscaler weights that inference never uses, and the outputs stay bit-identical. The pruned pipeline is for inference only: don't `save_pretrained` it.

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

The loader also frees the unused latent-upscaler weights. Weights on the GPU drop from 12.68 to 8.76 GiB, the speed stays the same, and the output matches bf16 within run-to-run noise. A step-by-step version is in `notebooks/sr_inference_example_gguf.ipynb`.

To upscale many clips in one process, `pipe.vae.decoder.compile()` makes each next run about 30% faster, at the cost of more peak VRAM and a 15–17 minute first run; see [docs/benchmarks.md](docs/benchmarks.md).

The model also runs in [vLLM-Omni](https://docs.vllm.ai/projects/vllm-omni/en/latest/api/vllm_omni/diffusion/models/kandinsky6_sr/), [SGLang](https://docs.sglang.io/cookbook/diffusion/Kandinsky/Kandinsky6-SR) and [FastVideo](https://haoailab.com/FastVideo/inference/kandinsky6_sr/).

### Manual setup (this repository)

The `kandy-sr` CLI and the `kandinsky_sr` package run the same bundles with a tiled KVAE that keeps peak VRAM flat at x2 and x4, audio passthrough, delivery-resolution resizing and ComfyUI nodes.

#### 1. Install

Install the package from GitHub. The `[flash4]` extra adds flash-attn-4, which the default `nabla: cutedsl` attention needs on H100 and H200. Without it, or on other GPUs, `kandy-sr` runs the slower `nabla: flex`:

```bash
pip install "kandinsky-6-sr[flash4] @ git+https://github.com/kandinskylab/kandinsky-video-sr"
# CUDA 13: pip install "kandinsky-6-sr[flash4-cu13] @ git+https://github.com/kandinskylab/kandinsky-video-sr"
```

If flash-attn-4 cannot be installed, use flash-attn 2 instead:

```bash
pip install "kandinsky-6-sr[flash] @ git+https://github.com/kandinskylab/kandinsky-video-sr"
```

In a checkout, `just setup` installs flash-attn-4 and falls back to flash-attn 2.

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

`checkpoint_path` takes any bundle from [Models](#models), as a Hub repo id (downloaded into the HF cache on first use) or a local copy. It loads the DiT, the KVAE and the latent upscalers at once.

`vae_path` and `latent_upscaler_config` are only needed to take those models from somewhere else, e.g. `vae_path: kandinskylab/Kandinsky-6.0-VSR-5s-Diffusers/vae`. All parameters: [Config parameters](docs/config.md).

#### GGUF in `kandy-sr`

`checkpoint_path: kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF` runs the [GGUF Q8_0](#gguf-q8_0) bundle: the loader finds the `.gguf` file at the bundle root and keeps the DiT block linears in Q8_0. Its memory is in [Required Resources](#required-resources).

#### 3. Run Inference

```bash
kandy-sr from-video --config sr_config.yaml --input lq.mp4 --output-dir outputs

# any config value can be overridden from the CLI, e.g. the GPU and x4 upscale
kandy-sr from-video --config sr_config.yaml --input lq.mp4 --output-dir outputs \
    --device "cuda:0" --resolution-scale 4
```

To upscale many clips in one process, add `--vae-backend split`: the first run gets about two minutes longer and each next run a few seconds faster. All backends are in [docs/config.md](docs/config.md#kvae-backends).

`--config` can be replaced by the `KANDY_SR_CONFIG` env var; explicit CLI options override the YAML (`kandy-sr from-video --help` lists them).

From Python (see `notebooks/sr_inference_example.ipynb`):

```python
from kandinsky_sr.pipeline.factory import load_sr_pipeline

sr_pipeline = load_sr_pipeline("sr_config.yaml", device="cuda:0", force=True)
result = sr_pipeline(video=frames_tchw_uint8, source_video="lq.mp4", save_path="outputs/sr.mp4")
```

Several equal-shaped clips go through in one call: pass `video` as a `[B, T, 3, H, W]` tensor (or a list of clips) and `save_path` / `source_video` as lists — see `notebooks/sr_batch_inference_example.ipynb`.

`load_sr_pipeline` also accepts an `SRConfig` and an `offload=` handle, see [Required Resources](#required-resources).

## ComfyUI

For ComfyUI, install [kandinsky6-sr](https://registry.comfy.org/nodes/kandinsky6-sr) through **ComfyUI Manager**, then restart ComfyUI.
The `comfyui/` directory contains extension source code; no manual copying is needed — see the [setup guide](comfyui/README.md) and [manual model downloads](comfyui/README.md#manual-downloads).

## Required Resources

`kandy-sr` with its default settings (`vae_backend: split_eager`, `nabla: cutedsl`) on one H100 80GB, upscaling a 5-second 864×480 clip (121 frames, 24 fps) to 1728×960 at x2 and 3456×1920 at x4:

| Model | Weights on GPU | Peak VRAM x2 / x4 | First run x2 / x4 | Next runs x2 / x4 |
|---|---:|---:|---:|---:|
| [VSR 2.0, bf16](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) | 12.75 GiB | 25.8 / 25.8 GiB | 134 / 219 s | 37.9 / 123.2 s |
| [VSR 2.0, GGUF Q8_0](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF) | 8.87 GiB | 21.9 / 21.9 GiB | 120 / 210 s | 37.4 / 124.4 s |
| [VSR 2.0, GGUF Q8_0](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF) with offload | 0.03 GiB | 16.3 / 16.3 GiB | 179 / 377 s | 88.2 / 286.8 s |

- **Weights on GPU** is what the models keep on the GPU between calls. **Peak VRAM** is the peak PyTorch allocation during a call, and it already includes the weights.
- **First run** is the model load plus the first call, with empty compile caches. **Next runs** is one more call in the same process.
- **Offload** keeps the models in CPU memory and moves only the one the current stage runs (latent upscaler, DiT or KVAE) to the GPU. The `kandy-sr` CLI has no offload flag: an embedding application such as the Kandinsky 6 pipeline passes any `kandinsky_sr.core.utils.offload.OffloadHandle` to `load_sr_pipeline(..., offload=...)`, which registers the modules as `dit`, `vae` and `latent_upscaler`. The row was measured with a simple module handle that moves the models for every tile, which makes each run about 2.3 times slower.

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
