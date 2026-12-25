[Video SR](../README.md) · [Configuration](config.md) · [Benchmarks](benchmarks.md)

# Kandinsky VSR 2.0 with GGUF Q8_0

Use the [GGUF bundle](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF)
to reduce GPU memory use. The transformer stores its block linear weights in Q8_0. The KVAE and
latent upscalers stay in BF16. The bundle takes 12.3 GB on disk, down from 17.5 GB.

## ComfyUI

Open **Kandinsky 6.0 Video Super Resolution GGUF** and click **Download models**.
The [standalone node pack](../comfyui/README.md#gguf-q8_0) loads the Q8_0 transformer
directly. The CLI and Diffusers installation steps below are optional for ComfyUI users.

## CLI

Follow the [installation instructions](../README.md#install). The `kandy-sr` CLI finds the
`.gguf` file at the root of the bundle. You only need the model ID and the desired scale.

```bash
kandy-sr from-video \
  --checkpoint-path kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF \
  --resolution-scale 2 --input /path/to/lq.mp4 --output-dir outputs
```

This writes `outputs/sr_lq.mp4` with the source audio. For ×4, use `--resolution-scale 4`.

If you already use the [release YAML](../src/kandinsky_sr/configs/sr_release_hf.yaml), change only
`sr.checkpoint_path` or override it with `--checkpoint-path`. The [KVAE and attention settings](config.md)
work the same way for both bundles.

## Diffusers

Use the loader from this repository to build a `Kandinsky6SRPipeline` with the quantized transformer.
It loads the KVAE, scheduler and latent upscalers from the bundle and drops unused upscaler weights.
The loader handles the GGUF file because the SR transformer in Diffusers 0.42.0 lacks `from_single_file`.

```bash
python -m pip install "kandinsky-6-sr @ git+https://github.com/kandinskylab/kandinsky-video-sr" imageio imageio-ffmpeg
```

For a 24 fps video with `1 + 4k` frames (for example, 121), run the following in Python.

```python
import torch
from diffusers.utils import export_to_video, load_video
from huggingface_hub import hf_hub_download
from kandinsky_sr.gguf import load_gguf_pipeline

repo = "kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF"
weights = hf_hub_download(repo, "Kandinsky-6.0-VSR-2.0-distilled2steps-Q8_0.gguf")
torch._inductor.config.max_autotune = True
pipe = load_gguf_pipeline(repo, weights)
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

The distilled checkpoint requires **two inference steps**. Diffusers exports video only.
See the [GGUF notebook](../notebooks/sr_inference_example_gguf.ipynb) for a walkthrough.

For repeated calls in one process, `pipe.vae.decoder.compile()` can reduce subsequent runtime by
about 30%. In the [H100 measurements](benchmarks.md#results), this increased peak memory and took
the first run to 15–17 minutes.

## Memory and runtime

These measurements use the native pipeline on one H100 80 GB with `split_eager` and CuteDSL,
processing 121 frames at 864×480 and 24 fps. Each pair of times gives ×2 first, then ×4.
Peak VRAM is the peak PyTorch allocation on the second call. It includes model weights and was the same at both scales.

| Bundle | Weights on GPU | Peak VRAM | First run, ×2 / ×4 | Next run, ×2 / ×4 |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 12.75 GiB | 25.8 GiB | 134 / 219 s | 37.9 / 123.2 s |
| GGUF Q8_0 | 8.87 GiB | 21.9 GiB | 120 / 210 s | 37.4 / 124.4 s |
| GGUF Q8_0 with module offload | 0.03 GiB | 16.3 GiB | 179 / 377 s | 88.2 / 286.8 s |

The offload row used the earlier implementation, which moved the entire KVAE for each stage.
The first run includes model loading and compilation with empty caches. The next run reuses the process.
See [output quality](benchmarks.md#output-quality) for the comparison with BF16 and
[all benchmarks](benchmarks.md#results) for the compiled KVAE and Diffusers results.

## Module offload

In the native Python API, pass an
[`OffloadHandle`](../src/kandinsky_sr/core/utils/offload.py) to `load_sr_pipeline(..., offload=...)`.
With `module` offload, the handle must accept `vae_encoder` and `vae_decoder`
alongside `dit` and the optional `latent_upscaler`. The native pipeline loads one KVAE half
at a time for `torch`, `eager`, `split` and `split_eager`. Magi keeps the single `vae` registration.
Block offload also keeps `vae` so Kandinsky 6 can stage the full KVAE before calling
`compile_vae_decode`. Direct calls to this helper also load the KVAE for warmup.
Custom samplers can access both halves together. The CLI has no offload flag.

On one H100, a separate ×2 test with GGUF Q8_0, `split_eager` and Flex processed 169 frames
at 960×544 and returned 1920×1088. Loading the encoder and decoder separately reduced peak
PyTorch allocation from **20.52 to 17.79 GiB** on the first call. The output frames matched
bit for bit. Encoding alone exceeded 16 GiB.
