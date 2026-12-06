---
name: image-toolkit
description: Make, edit, cut out, upscale and animate images on the local ComfyUI server (FLUX + Kontext + rembg + Wan video) — which tool to use for what.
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
| A short clip from a still image | `image_to_video` with `image_path`, a `prompt` describing the **motion** (what moves, how, any camera move) and `seconds` (1-5, default 2). Saves an mp4. |

Same operations from a shell: `hermes img txt2img|edit|inpaint|rembg|upscale|video …` (prints one JSON line with the output path).

## Rules of thumb
- Diffusion models get exact text and tiny glyphs wrong. Check spelling in the output; when exact wording matters, generate the art without text and add lettering deterministically with Pillow.
- Kontext keeps composition; it rescales to ~1 MP. For print, finish with `image_upscale`.
- Run a few seeds when quality matters; local renders are free. First call after idle takes ~70 s (model load), then ~25 s.
- Attach results in chat with `MEDIA:/absolute/path`. Send a phone-sized JPEG for review; keep the full PNG on disk and refer to it by path. Don't attach multi-megabyte images to the conversation just to look at them.
- On `connection_error`, say the image server is down rather than improvising a substitute.

## Video
- There is no text-to-video. For a clip from a description: `image_generate` the first frame, look at it, then `image_to_video` it.
- The clip takes the source image's shape at 480p (square, landscape or portrait) at 16 fps. A 2 s square clip takes 1-2 minutes (the first call after idle is slower while models load); a 4 s landscape clip about 2.5 minutes. The call blocks until the clip is saved, so tell the user it will take a few minutes before you start.
- Write the prompt as motion: "the cube rotates slowly, steady camera", not a description of the picture. One main movement per clip works best; people, hands and text drift.
- Deliver with `MEDIA:/absolute/path.mp4`. Output is under `$HERMES_HOME/cache/videos/`.
- On `timeout`, the job may still finish on the server; say so rather than starting a second one straight away.
