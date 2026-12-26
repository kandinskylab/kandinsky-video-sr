# Kandinsky6 SR

Standalone video super resolution with **2x, 2.25x and 4x** scaling.
Includes a video-upscale workflow with audio preservation and NABLA attention.
ComfyUI manages the models; the Python SR pipeline and Diffusers library are
not required. The Kandinsky 6 generation extension is optional.

Requires ComfyUI 0.8.0+, Python 3.10+ and PyTorch 2.8+ with a suitable CUDA build.
This extension does not replace ComfyUI's PyTorch installation.

## Install

1. Open **ComfyUI Manager** and its custom-node list.
2. Search for `Kandinsky6`: the pack is listed as **Kandinsky6 SR** by `kandinskylab`
   (the Manager's search does not match the ID `kandinsky6-sr`).
   Pick a released version and click **Install**.
3. Restart ComfyUI, then follow **Models** and **Run** below.

Do not pick **nightly**: it clones the whole repository, where the extension lives in `comfyui/`,
so ComfyUI finds no `__init__.py` in `custom_nodes/kandinsky6-sr/` and skips the extension.

Alternatively, with [comfy-cli](https://docs.comfy.org/comfy-cli/getting-started)
and ComfyUI Manager installed:

```bash
comfy --workspace /path/to/ComfyUI node install kandinsky6-sr
```

Replace `/path/to/ComfyUI` with your ComfyUI folder and restart after installation.

For manual installation, clone [`kandinskylab/kandinsky-video-sr`](https://github.com/kandinskylab/kandinsky-video-sr) outside `custom_nodes/`,
copy the contents of `comfyui/` into `ComfyUI/custom_nodes/kandinsky6-sr/`, then run with
**ComfyUI's Python** and restart:

```bash
python -m pip install -r ComfyUI/custom_nodes/kandinsky6-sr/requirements.txt
```

## Models

Choose **Kandinsky 6.0 Video Super Resolution** for the standard bundle or
[**Kandinsky 6.0 Video Super Resolution GGUF**](#gguf-q8_0) for Q8_0.
Click **Download models** in the workflow's setup note. Each template downloads
only its own bundle. The **Kandinsky 6** menu also offers both downloads.

The button downloads the VSR DiT, KVAE and both latent-upscaler entries,
including all required JSON configs. The standard bundle goes into
`ComfyUI/models/diffusion_models/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/`.
If weights already exist in an extra model folder, **Download models** adds
missing JSON files there, following ComfyUI's search order. For read-only
folders, install the complete bundle manually. The extension downloads nothing
during installation or startup.

For gated/private models, obtain access and run `hf auth login` on the ComfyUI
server first.

### GGUF Q8_0

The [GGUF workflow](example_workflows/Kandinsky%206.0%20Video%20Super%20Resolution%20GGUF.json)
uses **Kandinsky6 SR GGUF Loader** in place of **Load Diffusion Model**. Connect
its `MODEL` output to `sr_model` on **Kandinsky6 SR Upscale**. The loader keeps
the transformer block weights packed and dequantizes one projection at a time.
It uses the `gguf` package included in this extension's requirements. If you
updated a manual installation, rerun the install command above and restart.

For manual setup, download the [VSR 2.0 GGUF bundle](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF/tree/main)
under `ComfyUI/models/diffusion_models/` with this layout.

```text
Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF/
├── Kandinsky-6.0-VSR-2.0-distilled2steps-Q8_0.gguf
├── model_index.json
├── transformer/config.json
├── scheduler/scheduler_config.json
├── vae/{config.json,diffusion_pytorch_model.safetensors}
└── latent_upscaler/{config.json,diffusion_pytorch_model.safetensors}
```

Select the `.gguf` file in the GGUF loader and the two `.safetensors` files in
their respective loaders. Keep the configs from the same bundle. The loader
checks the architecture, transformer config, weight names and dimensions.
Only the Kandinsky VSR Q8_0 format is supported.

The GGUF template uses sparse NABLA attention, `split_eager`, `low_vram_conv`,
`module_offload` and a tile batch size of 1. The same settings work with
the standard DiT. If Triton is unavailable, choose `eager` and turn off
both `low_vram_conv` and `use_nabla`.

### Manual downloads

For the standard Diffusers workflow, you can download these eight files separately.
All destinations below are relative to this folder in your **ComfyUI directory**:

```text
models/diffusion_models/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/
```

| Download | Destination inside that folder |
| --- | --- |
| [SR DiT weights](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/resolve/main/transformer/diffusion_pytorch_model.safetensors) | `transformer/diffusion_pytorch_model.safetensors` |
| [SR DiT config](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/resolve/main/transformer/config.json) | `transformer/config.json` |
| [KVAE weights](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/resolve/main/vae/diffusion_pytorch_model.safetensors) | `vae/diffusion_pytorch_model.safetensors` |
| [KVAE config](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/resolve/main/vae/config.json) | `vae/config.json` |
| [Latent-upscaler weights — both 2x and 4x](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/resolve/main/latent_upscaler/diffusion_pytorch_model.safetensors) | `latent_upscaler/diffusion_pytorch_model.safetensors` |
| [Latent-upscaler config](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/resolve/main/latent_upscaler/config.json) | `latent_upscaler/config.json` |
| [Model index](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/resolve/main/model_index.json) | `model_index.json` |
| [Scheduler config](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/resolve/main/scheduler/scheduler_config.json) | `scheduler/scheduler_config.json` |

Create the subfolders and keep all JSON configs at the paths shown. The SR DiT
reads its sampler settings (π-Flow shift and schedule, start noise) from
`transformer/config.json` and `scheduler/scheduler_config.json` next to its weights,
so every released bundle runs with the settings it was trained with. The single
latent-upscaler weights file contains both scales; no separate 4x download is needed.
For another drive, configure an extra `diffusion_models` path or use a symbolic
link (directory junction on Windows), preserving the bundle's folder layout.
Restart ComfyUI after placing the files, then select them as shown below.
Standalone SR does not need the generation models, text encoders or audio VAE;
it preserves the input video's audio.

## Run

For faster inference, try SageAttention: launch ComfyUI with `--use-sage-attention` instead of `--use-flash-attention` (requires `sageattention` in ComfyUI's Python environment and a supported NVIDIA GPU).

Select an input video and the three model files in your template.

- **Load Diffusion Model** → `transformer/diffusion_pytorch_model.safetensors` or **Kandinsky6 SR GGUF Loader** → the bundle’s `.gguf` file
- **Kandinsky6 SR VAE Loader** → `vae/diffusion_pytorch_model.safetensors`
- **Kandinsky6 SR Latent Upscaler Loader** → `latent_upscaler/diffusion_pytorch_model.safetensors`

Choose `2x` in the upscaler loader for **2x/2.25x**, or `4x` for **4x**; set the
corresponding scale in **Kandinsky6 SR Upscale**. Start with the other defaults.
Frames are resampled toward 24 fps and clipped to at most 361 frames (15 s); audio is
trimmed to match. Use the VSR node's image, frame-rate and audio outputs together,
as the template does.

**NABLA is on by default** in new nodes and both workflow templates. On CUDA,
`use_nabla=true` runs the model's sparse attention through PyTorch FlexAttention
with 64-token blocks. The first run compiles attention kernels. The DiT and
KVAE modules run eagerly.

If you saved a workflow with `use_nabla=false`, enable it in **Kandinsky6 SR
Upscale** to use NABLA. Leave it off if your system cannot compile the kernels.
This selects ComfyUI's dense attention backend and can change the output.

### KVAE and GPU memory

Choose `vae_backend` in **Kandinsky6 SR VAE Loader** and `module_offload` in
**Kandinsky6 SR Upscale**. Existing workflows keep their defaults.

| KVAE backend | Module offload | How it runs |
|---|---|---|
| `eager` | Off (default) | Cached KVAE with temporal segments. ComfyUI manages model residency. |
| `split_eager` | Off | KVAE processes spatial tiles without compiling the model. ComfyUI can keep weights on the GPU between tiles. |
| `split_eager` | On | ComfyUI loads the encoder and decoder separately and returns each SR module to CPU after use. This saves VRAM but adds transfers for every tile batch. |

`split_eager` uses the same KVAE checkpoint and config as `eager`. Keep the
`runtime/core/components/split_vae/assets` directory in the node pack.
The loader checks the bundled temporal kernels against the encoder weights.
On CUDA, Split KVAE uses Triton to fuse normalization and activation in the
encoder and decoder. This leaves the temporal context unchanged.

Module offload also works with `eager`. Use a ComfyUI version with
`unload_model_and_clones` (tested on 0.48.0) and CPU offloading enabled.
Avoid `--highvram` and `--gpu-only`. Offloading frees inactive weights.
The active codec still needs memory for intermediate tensors, so longer clips
can exceed the available VRAM even with a tile batch size of 1.

### Large convolution buffers

For long clips, select `split_eager` in **Kandinsky6 SR VAE Loader** and enable
`low_vram_conv` (off by default). This setting limits temporary activations.
You can also turn on `module_offload` in **Kandinsky6 SR Upscale** to reduce
the memory used by weights.

The encoder and decoder split large convolutions along time. Each block reads
the preceding frames required by the kernel. Only the beginning of the clip
uses temporal padding. The decoder also processes spatial upsampling in blocks
and reuses temporary buffers after computing the residual projection.

For large activations, the encoder and decoder use smaller spatial tiles.
The decoder switches from a 2×4 to a 4×4 grid for its last two upsampling
stages when the combined output exceeds 1 GiB. Each tile keeps its spatial
context and full time axis. Earlier layers still benefit from temporal
convolution blocks. BF16 rounding can change pixel values slightly.

### Measured GPU memory with NABLA

Start ComfyUI normally. For lower VRAM use with either model, set the following
options. The GGUF template already enables them.

| Node | Setting |
|---|---|
| Kandinsky6 SR VAE Loader | `vae_backend=split_eager`, `low_vram_conv=true` |
| Kandinsky6 SR Upscale | `use_nabla=true`, `module_offload=true`, `tiles_batch_size=1`, `steps=2` |

Peak GPU memory for VSR 2.0 at 24 fps with the 2x latent upscaler.

| Frames | Input | Output | BF16 | GGUF Q8_0 |
|---:|---|---|---:|---:|
| 121 | 960×544 | 1920×1088 | 12.75 GiB | 13.78 GiB |
| 169 | 960×544 | 1920×1088 | 14.41 GiB | 14.34 GiB |

Measured on Linux with ComfyUI 0.48.0, PyTorch 2.11.0+cu128 and an H100 80 GB
using default memory management. Each server processed 169 frames first, then
121 frames. These are single runs. Quantizing the DiT can have little effect
on peak memory when the decoder runs after the DiT has been offloaded.

We sampled device memory with `nvidia-smi` every 100 ms. Shorter peaks may be
missed. We haven't tested a physical 16 GB GPU. Other workflows, drivers and
display use can reduce available VRAM.
