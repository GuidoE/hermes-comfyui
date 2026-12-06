---
name: image-toolkit
description: Make, edit, cut out, upscale images and make short videos on the local ComfyUI server (FLUX + Kontext + rembg + Wan video) — which tool to use for what.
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
| A short clip, from a picture or from words | `video_generate` (see Video below). Saves an mp4. |

Same operations from a shell: `hermes img txt2img|edit|inpaint|rembg|upscale|video …` (prints one JSON line with the output path; `video` is picture-to-video only).

## Rules of thumb
- Diffusion models get exact text and tiny glyphs wrong. Check spelling in the output; when exact wording matters, generate the art without text and add lettering deterministically with Pillow.
- Kontext keeps composition; it rescales to ~1 MP. For print, finish with `image_upscale`.
- Run a few seeds when quality matters; local renders are free. First call after idle takes ~70 s (model load), then ~25 s.
- Attach results in chat with `MEDIA:/absolute/path`. Send a phone-sized JPEG for review; keep the full PNG on disk and refer to it by path. Don't attach multi-megabyte images to the conversation just to look at them.
- On `connection_error`, say the image server is down rather than improvising a substitute.

## Video
`video_generate` runs on this server too (Wan 2.1, 480p, 16 fps, 1-5 s). The tool says `image_url` is a public URL; here an absolute local path works as well.
- **From a picture:** `image_url` = the picture, `prompt` = the **motion** (what moves, how, any camera move), `duration` = 1-5 seconds (default 2). The clip takes the picture's shape.
- **From words only:** just `prompt`, describing the scene and its motion, and `aspect_ratio` (`16:9`, `9:16` or `1:1`). The plugin draws a first frame with FLUX from that prompt and animates it. When the look of the first frame matters, `image_generate` it yourself, check it, then animate it with `image_url`.
- A 2 s clip takes about 1-2 minutes (the first call after idle is slower while models load); 4 s landscape about 2.5 minutes; words-only adds the first frame. The call blocks until the clip is saved, so tell the user it will take a few minutes before you start. Hermes cuts a tool call off at 7 minutes, and the plugin stops at about 6.5 with a `timeout` error, so prefer shorter clips.
- Write motion, not a description of the picture: "the cube rotates slowly, steady camera". One main movement per clip works best; people, hands and text drift. `negative_prompt` adds to a built-in list (blur, flicker, watermark).
- Deliver with `MEDIA:` and the `video` path from the result (an absolute path under `$HERMES_HOME/cache/generated/videos/`).
- On `timeout`, the job may still finish on the server; say so rather than starting a second one straight away.
