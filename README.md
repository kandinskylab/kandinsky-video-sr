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

Upscale video by **×2, ×2.25 or ×4** with Kandinsky 6.0 VSR 2.0 and 🧨 Diffusers.

[News](#news) · [Models](#models) · [Diffusers](#diffusers) · [CLI](#cli) · [Native Python API](#native-python-api) · [GGUF](docs/gguf.md) · [ComfyUI](#comfyui) · [Benchmarks](docs/benchmarks.md)

## News

- **2026-12-01** · [GGUF Q8_0](docs/gguf.md) brings lower VRAM usage to VSR 2.0.
- **2026-11-26** · [VSR 2.0](#models) improves ×4 upscaling from SD to 2K.
- **2026-10-23** · [Diffusers v0.42.0](https://github.com/huggingface/diffusers/releases/tag/v0.42.0) adds Kandinsky 6.0 and VSR.
- **2026-10-06** · [Kandinsky 6.0](https://github.com/kandinskylab/kandinsky-6) and Video SR released alongside the [technical report](https://arxiv.org/abs/2610.05608).

## Models

Each Hugging Face bundle includes the transformer, KVAE and both latent upscalers.

| Model | Transformer | Sampling |
| --- | --- | --- |
| [VSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) **Recommended** | BF16 | π-Flow, 2 steps |
| [VSR 2.0 GGUF](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF) · [Lower VRAM guide](docs/gguf.md) | Q8_0 | π-Flow, 2 steps |
| [VSR 1.0](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-distilled2steps-5s-Diffusers) | BF16 | π-Flow, 2 steps |
| [Teacher](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-5s-Diffusers) | BF16 | Flow matching |

For still images, see [Kandinsky ImageSR 2.0](https://github.com/kandinskylab/kandinsky-image-sr) · [Demo](https://huggingface.co/spaces/kandinskylab/Kandinsky-ImageSR-2.0-Demo) · [Weights](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0).

## Diffusers

Start with CUDA-enabled PyTorch and a 24 fps video with `1 + 4k` frames (for example, 121).
**Set `num_inference_steps=2` for distilled models.** Diffusers defaults to four steps.

```bash
python -m pip install "diffusers>=0.42.0" transformers accelerate imageio imageio-ffmpeg
```

```python
import torch
from diffusers import Kandinsky6SRPipeline
from diffusers.utils import export_to_video, load_video

torch._inductor.config.max_autotune = True
pipe = Kandinsky6SRPipeline.from_pretrained(
    "kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers", dtype=torch.bfloat16
)
pipe.enable_model_cpu_offload()
pipe.transformer.set_attention_backend("flex")
pipe.transformer.compile_repeated_blocks(fullgraph=True)

output = pipe(
    video=load_video("/path/to/lq.mp4"),
    resolution_scale=2,
    num_inference_steps=2,
    generator=torch.Generator("cuda").manual_seed(42),
)
export_to_video(output.frames[0], "sr.mp4", fps=24)
```

This writes `sr.mp4` at ×2. Change `resolution_scale` to `2.25` or `4` for a larger output.
Use the [CLI](#cli) to include the source audio.

[Diffusers notebook](notebooks/sr_inference_example_diffusers.ipynb) · [API reference](https://huggingface.co/docs/diffusers/main/en/api/pipelines/kandinsky6#video-super-resolution) · [GGUF loader](docs/gguf.md#diffusers)

<details>
<summary>Free unused upscaler weights in a Diffusers pipeline</summary>

With `kandinsky-6-sr` installed, call this helper right after `from_pretrained` and before enabling offload.
It frees 2.7 GiB of unused weights. Use the pruned pipeline for inference only. Do not call `save_pretrained` on it.

```python
from kandinsky_sr.pipeline.diffusers_upscaler import drop_unused_upscaler_modules

drop_unused_upscaler_modules(pipe.latent_upscaler)
```

</details>

## CLI

`kandy-sr` handles frame-rate conversion, audio and tiled KVAE inference.
For distilled models, it reads the sampling step count from the bundle.

### Install

Install directly from GitHub with Python 3.12–3.14 and Git. On H100 or H200, use
`[flash4]` for CUDA 12 or `[flash4-cu13]` for CUDA 13.

```bash
pip install "kandinsky-6-sr[flash4] @ git+https://github.com/kandinskylab/kandinsky-video-sr"
```

For `nabla: flex`, omit the extra. PyTorch provides FlexAttention.

### Upscale a video

Replace `/path/to/lq.mp4` with the path to your video. The first run downloads VSR 2.0 from Hugging Face.

```bash
# ×2 → outputs/x2/sr_lq.mp4
kandy-sr from-video --device cuda:0 \
  --checkpoint-path kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers \
  --resolution-scale 2 --input /path/to/lq.mp4 --output-dir outputs/x2

# ×4 → outputs/x4/sr_lq.mp4
kandy-sr from-video --device cuda:0 \
  --checkpoint-path kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers \
  --resolution-scale 4 --input /path/to/lq.mp4 --output-dir outputs/x4
```

- **[KVAE](docs/config.md#kvae-backends).** By default, `vae_backend: split_eager` decodes each tile in smaller pieces to reduce peak VRAM.
- **[DiT attention](docs/config.md#nabla-backend-selection).** On H100/H200 with PyTorch ≥ 2.11 and FlashAttention-4,
  the CLI uses `nabla: cutedsl` automatically. If CuteDSL is unavailable, it falls back to `nabla: flex`.
- **Duration.** The CLI takes up to 361 frames after frame-rate conversion (about 15 seconds at 24 fps)
  and trims to `1 + 8k` frames. The model was trained on 121-frame clips at 24 fps.

[Configuration options](docs/config.md) · [Time and VRAM measurements](docs/benchmarks.md)

<details>
<summary>Reuse a configuration file or local weights</summary>

`--checkpoint-path` also accepts a local bundle directory. To reuse settings, save the
[VSR 2.0 config](src/kandinsky_sr/configs/sr_release_hf.yaml) as `sr_config.yaml` and pass
`--config sr_config.yaml` or set `KANDY_SR_CONFIG` to its path. The file sets ×2 on `cuda:0`.
Explicit CLI options override YAML values.

</details>

<details>
<summary>Optional MagiCompiler KVAE backend</summary>

The optional `--vae-backend magi` requires Linux, NVIDIA CUDA, Graphviz and MagiCompiler v1.1.0.
Use `just setup-magi` in a checkout or install directly on Ubuntu or Debian.

```bash
sudo apt install graphviz
pip install "kandinsky-6-sr[magi] @ git+https://github.com/kandinskylab/kandinsky-video-sr"
pip install "setuptools>=61.0" wheel versioningit
pip install --no-build-isolation "magi_compiler @ git+https://github.com/SandAI-org/MagiCompiler.git@v1.1.0"
```

If you see `CUDA driver error: invalid argument` after switching GPUs or PyTorch builds, set
`MAGI_COMPILE_CACHE_ROOT_DIR` to a fresh directory.

</details>

## Native Python API

This example uses the [CLI installation](#install) and a 121-frame, 24 fps input.
For many clips, reuse the pipeline and set [`vae_backend="split"`](docs/config.md#kvae-backends) in `SRConfig`
(CLI flag `--vae-backend split`). Compilation increases startup time and speeds up subsequent calls.

```python
from pathlib import Path

from kandinsky_sr.pipeline.config import SRConfig
from kandinsky_sr.pipeline.factory import load_sr_pipeline
from kandinsky_sr.pipeline.video_io import read_video_tchw_uint8

config = SRConfig(
    checkpoint_path="kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers",
    resolution_scale=2,
)
pipe = load_sr_pipeline(config, device="cuda:0", force=True)
source = Path("/path/to/lq.mp4")
video, fps = read_video_tchw_uint8(source)
result = pipe(video=video, fps=round(fps), source_video=str(source), save_path="sr.mp4")
```

[Single clip notebook](notebooks/sr_inference_example.ipynb) · [Batch of equal-sized clips](notebooks/sr_batch_inference_example.ipynb)

## ComfyUI

In **ComfyUI Manager**, search the custom node list for `Kandinsky6` and select
[Kandinsky6 SR](https://registry.comfy.org/nodes/kandinsky6-sr) by `kandinskylab`.
Choose a numbered release, click **Install** and restart ComfyUI. ComfyUI cannot load the extension from the nightly build.

Open the standard workflow or the [GGUF Q8_0 workflow](comfyui/README.md#gguf-q8_0)
and click **Download models** in its setup note. See the [setup guide](comfyui/README.md)
or [download the weights manually](comfyui/README.md#manual-downloads).

## Required Resources

On one H100 80 GB, the native Python pipeline with the default CLI backends peaked at **25.8 GiB**
with BF16 and **21.9 GiB** with [GGUF](docs/gguf.md) at both ×2 and ×4. These figures measure
PyTorch allocations after warmup on a 121-frame 864×480 clip at 24 fps. Startup can require more VRAM.
See [benchmarks](docs/benchmarks.md#results) for timing and memory details.

## Inference Pipeline

<div align="center">
<img src="assets/inference_pipeline.svg" alt="SR inference with latent upscaler: latent tiling, per-tile latent upscale, LQ-latent degradation, iterative DiT denoising, KVAE decode, Hanning-blend stitching" width="100%">
</div>

In the native pipeline, the KVAE encodes the video once. The latent upscaler enlarges overlapping tiles, the DiT denoises them,
and the KVAE decodes each tile. A Hann window blends the overlaps. The pipeline pads the input to the
16-pixel KVAE stride and minimum tile size, then crops the result to the requested scale.

## License

This project is licensed under the [MIT License](LICENSE). Diffusers export templates retain their Apache-2.0 notices under the [Apache License 2.0](LICENSE-APACHE).

## Citation

If you use this model, please cite the [Kandinsky 6.0 technical report](https://arxiv.org/abs/2610.05608).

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
