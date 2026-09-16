---
name: image-toolkit
description: Make, edit, cut out, and upscale images on the local ComfyUI server (FLUX + Kontext + rembg) — which tool to use for what.
---

# Image toolkit (local ComfyUI)

All image work runs on the local ComfyUI server (FLUX dev, FLUX Kontext) and the rembg server. Nothing goes to a cloud image API.

## Which tool

| Need | Tool |
|---|---|
| New image from text | `image_generate` with `prompt` + `aspect_ratio` (`square`, `landscape`, `portrait`). Add `upscale: true` for a 4x print-size result. |
| Change an existing image (recolor, restyle, add/remove something) | `image_generate` with `image_url` = absolute local path. Up to 2 `reference_image_urls` for style/character/object references. Say what changes **and** what must stay identical. |
| Change only one region, keep the rest pixel-identical | `image_inpaint` with a mask PNG (white = change). Build the mask with Pillow first. |
| Transparent cutout | `image_remove_background` → real RGBA PNG. Never ask the model for "transparent background". |
| Bigger file for print | `image_upscale` (4x, deterministic). |

Same operations from a shell: `hermes img txt2img|edit|inpaint|rembg|upscale …` (prints one JSON line with the output path).

## Rules of thumb
- Diffusion models get exact text and tiny glyphs wrong. Check spelling in the output; when exact wording matters, generate the art without text and add lettering deterministically with Pillow.
- Kontext keeps composition; it rescales to ~1 MP. For print, finish with `image_upscale`.
- Run a few seeds when quality matters; local renders are free. First call after idle takes ~70 s (model load), then ~25 s.
- Attach results in chat with `MEDIA:/absolute/path`. Send a phone-sized JPEG for review; keep the full PNG on disk and refer to it by path. Don't attach multi-megabyte images to the conversation just to look at them.
- On `connection_error`, say the image server is down rather than improvising a substitute.
