# hermes-comfyui

Local image generation for [Hermes Agent](https://github.com/NousResearch/hermes-agent)
on a self-hosted [ComfyUI](https://github.com/comfyanonymous/ComfyUI) server. One plugin:

- **`image_gen` provider `comfyui`** — FLUX dev text-to-image, FLUX Kontext
  edits with up to 2 reference images (`image_url` + `reference_image_urls`),
  optional 4x model upscale (`upscale: true`).
- **Tools** in the `image_gen` toolset: `image_inpaint` (masked Kontext edit,
  rest of the image stays pixel-identical), `image_remove_background` (RGBA
  cutout via a rembg server, BiRefNet), `image_upscale` (4x-UltraSharp),
  `image_to_video` (animate a still into a 1-5 s mp4, Wan 2.1 image-to-video;
  no text-to-video, make the first frame with `image_generate`).
- **`hermes img`** CLI: `txt2img`, `edit`, `inpaint`, `rembg`, `upscale`, `video`.
- **Bundled skill** `comfyui:image-toolkit` (`skill_view("comfyui:image-toolkit")`).

## Install

```bash
hermes plugins install GuidoE/hermes-comfyui --ref <full 40-char commit sha> --enable
```

Then in `~/.hermes/config.yaml`:

```yaml
image_gen:
  provider: comfyui
plugins:
  enabled:
    - comfyui
```

and in `~/.hermes/.env`:

```
COMFYUI_URL=http://<comfyui-host>:8188
COMFYUI_UPSCALE_MODEL=4x-UltraSharp.pth      # optional; enables upscale
REMBG_URL=http://<rembg-host>:7000           # optional; else rembg runs locally if installed
```

Restart the gateway. `hermes plugins list` should show `comfyui  enabled`.

## ComfyUI side

Models expected under ComfyUI's `models/` (all public on Hugging Face):

| Dir | File |
|---|---|
| `checkpoints/` | `flux1-dev-fp8.safetensors` (all-in-one FLUX dev) |
| `diffusion_models/` | `flux1-dev-kontext_fp8_scaled.safetensors` |
| `clip/` | `clip_l.safetensors`, `t5xxl_fp8_e4m3fn_scaled.safetensors` |
| `vae/` | `ae.safetensors` |
| `upscale_models/` | `4x-UltraSharp.pth` (optional) |
| `diffusion_models/` | `wan2.1_i2v_480p_14B_fp8_scaled.safetensors` (video, optional) |
| `loras/` | `lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors` (video: 4 steps at cfg 1) |
| `clip/` | `umt5_xxl_fp8_e4m3fn_scaled.safetensors` (video) |
| `vae/` | `wan_2.1_vae.safetensors` (video) |

Stock ComfyUI ≥ 0.27 has every node the graphs use; no custom nodes.
Filenames are overridable via `COMFYUI_CHECKPOINT`, `COMFYUI_KONTEXT_UNET`,
`COMFYUI_CLIP_L`, `COMFYUI_T5`, `COMFYUI_VAE`. Tunables: `COMFYUI_STEPS`,
`COMFYUI_GUIDANCE`, `COMFYUI_KONTEXT_STEPS`, `COMFYUI_KONTEXT_GUIDANCE`,
`COMFYUI_TIMEOUT` (default 420 s).

Video: `COMFYUI_VIDEO_UNET`, `COMFYUI_VIDEO_LORA`, `COMFYUI_VIDEO_CLIP`,
`COMFYUI_VIDEO_VAE`, `COMFYUI_VIDEO_STEPS` (default 4) and `COMFYUI_VIDEO_TIMEOUT`
(default 900 s). A clip is 16 fps and takes the source image's shape at 480p
(480x480, 832x480 or 480x832). On a 24 GB card shared with other models, a 2 s
square clip took 64 s warm (about 2 minutes on a cold start) and a 4 s landscape clip 141 s. The tool saves to `$HERMES_HOME/cache/videos/`.

`REMBG_URL` points at any [`rembg s`](https://github.com/danielgatis/rembg)
server (`POST /api/remove`). A GPU-first / CPU-fallback container recipe lives
in the operator's infra repo; without `REMBG_URL`, `image_remove_background`
uses a locally installed `rembg` (`pip install rembg` in the Hermes venv).

## Layout

```
__init__.py        register(): provider + tools + CLI + skill
comfy_client.py    ComfyUI HTTP client and graph builders (no Hermes imports)
ops.py             pure operations used by tools and CLI
tools.py           tool schemas and handlers
cli.py             hermes img / standalone runner
skills/image-toolkit/SKILL.md
tests/
```

`python3 -m pytest tests -q` runs without ComfyUI or Hermes.

## License

MIT
