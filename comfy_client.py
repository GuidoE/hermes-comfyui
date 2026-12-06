"""
ComfyUI client + graph builders (no Hermes imports — shared by the Hermes
image_gen provider in ``__init__.py`` and the ``coco_img.py`` CLI).

Targets the ComfyUI instance on the NAS (FLUX on the RTX 3090 Ti).

Environment:
    COMFYUI_URL               Base URL, e.g. http://192.168.4.100:8188 (required)
    COMFYUI_CHECKPOINT        txt2img all-in-one checkpoint
                              (default: flux1-dev-fp8.safetensors)
    COMFYUI_STEPS             txt2img sampler steps (default: 20)
    COMFYUI_GUIDANCE          txt2img FluxGuidance (default: 3.5)
    COMFYUI_KONTEXT_UNET      Kontext unet in models/diffusion_models
                              (default: flux1-dev-kontext_fp8_scaled.safetensors)
    COMFYUI_CLIP_L            models/clip (default: clip_l.safetensors)
    COMFYUI_T5                models/clip (default: t5xxl_fp8_e4m3fn_scaled.safetensors)
    COMFYUI_VAE               models/vae  (default: ae.safetensors)
    COMFYUI_KONTEXT_STEPS     Kontext sampler steps (default: 20)
    COMFYUI_KONTEXT_GUIDANCE  Kontext FluxGuidance (default: 2.5)
    COMFYUI_UPSCALE_MODEL     models/upscale_models (e.g. 4x-UltraSharp.pth)
    COMFYUI_TIMEOUT           Per-job wall clock budget, seconds (default: 420)
    COMFYUI_VIDEO_UNET        Wan image-to-video unet in models/diffusion_models
                              (default: wan2.1_i2v_480p_14B_fp8_scaled.safetensors)
    COMFYUI_VIDEO_LORA        Wan speed-up LoRA in models/loras, 4 steps at cfg 1
                              (default: lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors)
    COMFYUI_VIDEO_CLIP        models/clip (default: umt5_xxl_fp8_e4m3fn_scaled.safetensors)
    COMFYUI_VIDEO_VAE         models/vae  (default: wan_2.1_vae.safetensors)
    COMFYUI_VIDEO_STEPS       Wan sampler steps (default: 4, matches the LoRA)
    COMFYUI_VIDEO_TIMEOUT     Per-clip wall clock budget, seconds (default: 900)
    COMFYUI_VIDEO_TOOL_BUDGET Wall clock budget for one agent video_generate call, seconds
                              (default: 400; Hermes abandons a tool call after 420 s)
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_CHECKPOINT = "flux1-dev-fp8.safetensors"
DEFAULT_KONTEXT_UNET = "flux1-dev-kontext_fp8_scaled.safetensors"
DEFAULT_CLIP_L = "clip_l.safetensors"
DEFAULT_T5 = "t5xxl_fp8_e4m3fn_scaled.safetensors"
DEFAULT_VAE = "ae.safetensors"
DEFAULT_VIDEO_UNET = "wan2.1_i2v_480p_14B_fp8_scaled.safetensors"
DEFAULT_VIDEO_LORA = "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors"
DEFAULT_VIDEO_CLIP = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
DEFAULT_VIDEO_VAE = "wan_2.1_vae.safetensors"
VIDEO_FPS = 16
VIDEO_MAX_SECONDS = 5.0
VIDEO_MIN_SECONDS = 1.0
VIDEO_NEGATIVE = "blurry, distorted, flickering, jittery, low quality, watermark, text"
UPLOAD_SUBFOLDER = "coco_in"
MAX_REFERENCE_IMAGES = 3
MAX_SOURCE_BYTES = 50 * 1024 * 1024   # a source image from a path or URL is read into memory

# FLUX-friendly dimensions (multiples of 16, ~1MP — fast iteration sizes).
ASPECT_SIZES: Dict[str, Tuple[int, int]] = {
    "square": (1024, 1024),
    "landscape": (1216, 832),
    "portrait": (832, 1216),
}


# Wan 2.1 480p buckets (multiples of 16): the clip follows the source image's shape.
VIDEO_SIZES: Dict[str, Tuple[int, int]] = {
    "square": (480, 480),
    "landscape": (832, 480),
    "portrait": (480, 832),
}


class ComfyError(RuntimeError):
    def __init__(self, message: str, error_type: str = "provider_error"):
        super().__init__(message)
        self.error_type = error_type


# --------------------------------------------------------------------------
# env helpers
# --------------------------------------------------------------------------

def base_url() -> str:
    return (os.getenv("COMFYUI_URL") or "").rstrip("/")


def env_str(key: str, default: str) -> str:
    return (os.getenv(key) or "").strip() or default


def env_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, "") or default)
    except ValueError:
        return default


def env_float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, "") or default)
    except ValueError:
        return default


def truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def new_seed() -> int:
    return random.randint(0, 2**48)


def video_frames(seconds: float) -> int:
    """Wan wants 4n+1 frames; this is the closest to ``seconds`` at VIDEO_FPS."""
    return 4 * round(seconds * VIDEO_FPS / 4) + 1


def shape_for_ratio(ratio: Any) -> str:
    """'16:9' / '9:16' / '1:1' (any W:H) -> the ASPECT_SIZES / VIDEO_SIZES key; unknown -> landscape."""
    try:
        w, h = str(ratio).split(":")
        value = float(w) / float(h)
    except (ValueError, ZeroDivisionError):
        return "landscape"
    return "landscape" if value > 1.2 else "portrait" if value < 1 / 1.2 else "square"


def aspect_label(width: int, height: int) -> str:
    """The aspect ratio a Wan bucket stands for, as Hermes spells it."""
    return {"landscape": "16:9", "portrait": "9:16", "square": "1:1"}[shape_for_ratio(f"{width}:{height}")]


def video_tool_budget() -> float:
    return env_float("COMFYUI_VIDEO_TOOL_BUDGET", 400.0)


def video_size(width: int, height: int) -> Tuple[int, int]:
    """Pick the 480p bucket whose shape is closest to the source image."""
    ratio = width / height
    if ratio > 1.2:
        return VIDEO_SIZES["landscape"]
    if ratio < 1 / 1.2:
        return VIDEO_SIZES["portrait"]
    return VIDEO_SIZES["square"]


# --------------------------------------------------------------------------
# graph builders (pure)
# --------------------------------------------------------------------------

def build_txt2img(
    prompt: str,
    width: int,
    height: int,
    *,
    checkpoint: str,
    steps: int,
    guidance: float,
    seed: int,
    negative: str = "",
    upscale_model: Optional[str] = None,
) -> dict:
    """txt2img on the all-in-one FLUX checkpoint (the proven graph)."""
    wf = {
        "4": {"class_type": "CheckpointLoaderSimple",
              "inputs": {"ckpt_name": checkpoint}},
        "6": {"class_type": "CLIPTextEncode",
              "inputs": {"text": prompt, "clip": ["4", 1]}},
        "33": {"class_type": "CLIPTextEncode",
               "inputs": {"text": negative, "clip": ["4", 1]}},
        "35": {"class_type": "FluxGuidance",
               "inputs": {"guidance": guidance, "conditioning": ["6", 0]}},
        "5": {"class_type": "EmptySD3LatentImage",
              "inputs": {"width": width, "height": height, "batch_size": 1}},
        "3": {"class_type": "KSampler",
              "inputs": {"seed": seed, "steps": steps, "cfg": 1.0,
                         "sampler_name": "euler", "scheduler": "simple",
                         "denoise": 1.0, "model": ["4", 0],
                         "positive": ["35", 0], "negative": ["33", 0],
                         "latent_image": ["5", 0]}},
        "8": {"class_type": "VAEDecode",
              "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
    }
    image_src = ["8", 0]
    if upscale_model:
        wf["40"] = {"class_type": "UpscaleModelLoader",
                    "inputs": {"model_name": upscale_model}}
        wf["41"] = {"class_type": "ImageUpscaleWithModel",
                    "inputs": {"upscale_model": ["40", 0], "image": image_src}}
        image_src = ["41", 0]
    wf["9"] = {"class_type": "SaveImage",
               "inputs": {"filename_prefix": "coco", "images": image_src}}
    return wf


def build_kontext_edit(
    prompt: str,
    image_names: List[str],
    *,
    unet: str,
    clip_l: str,
    t5: str,
    vae: str,
    steps: int,
    guidance: float,
    seed: int,
) -> dict:
    """FLUX Kontext edit. ``image_names[0]`` is the image being edited (sets the
    output size); the rest are extra references chained as ReferenceLatents."""
    if not image_names:
        raise ValueError("kontext edit needs at least one image")
    if len(image_names) > MAX_REFERENCE_IMAGES:
        raise ValueError(f"at most {MAX_REFERENCE_IMAGES} images (got {len(image_names)})")

    wf: dict = {
        "u": {"class_type": "UNETLoader",
              "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "c": {"class_type": "DualCLIPLoader",
              "inputs": {"clip_name1": clip_l, "clip_name2": t5, "type": "flux"}},
        "v": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "p": {"class_type": "CLIPTextEncode",
              "inputs": {"text": prompt, "clip": ["c", 0]}},
        "n": {"class_type": "ConditioningZeroOut",
              "inputs": {"conditioning": ["p", 0]}},
    }
    cond = ["p", 0]
    for i, name in enumerate(image_names):
        wf[f"img{i}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
        wf[f"scl{i}"] = {"class_type": "FluxKontextImageScale",
                         "inputs": {"image": [f"img{i}", 0]}}
        wf[f"lat{i}"] = {"class_type": "VAEEncode",
                         "inputs": {"pixels": [f"scl{i}", 0], "vae": ["v", 0]}}
        wf[f"ref{i}"] = {"class_type": "ReferenceLatent",
                         "inputs": {"conditioning": cond, "latent": [f"lat{i}", 0]}}
        cond = [f"ref{i}", 0]
    wf["g"] = {"class_type": "FluxGuidance",
               "inputs": {"guidance": guidance, "conditioning": cond}}
    wf["k"] = {"class_type": "KSampler",
               "inputs": {"seed": seed, "steps": steps, "cfg": 1.0,
                          "sampler_name": "euler", "scheduler": "simple",
                          "denoise": 1.0, "model": ["u", 0],
                          "positive": ["g", 0], "negative": ["n", 0],
                          "latent_image": ["lat0", 0]}}
    wf["d"] = {"class_type": "VAEDecode",
               "inputs": {"samples": ["k", 0], "vae": ["v", 0]}}
    wf["s"] = {"class_type": "SaveImage",
               "inputs": {"filename_prefix": "coco_edit", "images": ["d", 0]}}
    return wf


def build_upscale(image_name: str, *, upscale_model: str) -> dict:
    """Model upscale (e.g. 4x-UltraSharp) of an uploaded image."""
    return {
        "img": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "m": {"class_type": "UpscaleModelLoader",
              "inputs": {"model_name": upscale_model}},
        "up": {"class_type": "ImageUpscaleWithModel",
               "inputs": {"upscale_model": ["m", 0], "image": ["img", 0]}},
        "s": {"class_type": "SaveImage",
              "inputs": {"filename_prefix": "coco_up", "images": ["up", 0]}},
    }


def build_wan_i2v(
    prompt: str,
    image_name: str,
    width: int,
    height: int,
    frames: int,
    *,
    unet: str,
    lora: str,
    clip: str,
    vae: str,
    steps: int,
    seed: int,
    negative: str = VIDEO_NEGATIVE,
) -> dict:
    """Wan 2.1 image-to-video with the lightx2v step-distill LoRA (cfg 1), saved as mp4."""
    return {
        "unet": {"class_type": "UNETLoader",
                 "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "lora": {"class_type": "LoraLoaderModelOnly",
                 "inputs": {"model": ["unet", 0], "lora_name": lora, "strength_model": 1.0}},
        "shift": {"class_type": "ModelSamplingSD3",
                  "inputs": {"model": ["lora", 0], "shift": 5.0}},
        "clip": {"class_type": "CLIPLoader",
                 "inputs": {"clip_name": clip, "type": "wan"}},
        "pos": {"class_type": "CLIPTextEncode",
                "inputs": {"text": prompt, "clip": ["clip", 0]}},
        "neg": {"class_type": "CLIPTextEncode",
                "inputs": {"text": negative, "clip": ["clip", 0]}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "img": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "i2v": {"class_type": "WanImageToVideo",
                "inputs": {"positive": ["pos", 0], "negative": ["neg", 0], "vae": ["vae", 0],
                           "width": width, "height": height, "length": frames,
                           "batch_size": 1, "start_image": ["img", 0]}},
        "k": {"class_type": "KSampler",
              "inputs": {"seed": seed, "steps": steps, "cfg": 1.0,
                         "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0,
                         "model": ["shift", 0], "positive": ["i2v", 0],
                         "negative": ["i2v", 1], "latent_image": ["i2v", 2]}},
        "d": {"class_type": "VAEDecode",
              "inputs": {"samples": ["k", 0], "vae": ["vae", 0]}},
        "mk": {"class_type": "CreateVideo",
               "inputs": {"images": ["d", 0], "fps": VIDEO_FPS}},
        "s": {"class_type": "SaveVideo",
              "inputs": {"video": ["mk", 0], "filename_prefix": "video/coco",
                         "format": "auto", "codec": "auto"}},
    }


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------

def http_json(url: str, payload: Optional[dict] = None, timeout: float = 15.0) -> dict:
    """GET (payload=None) or POST JSON; returns the decoded response body."""
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def is_available(timeout: float = 5.0) -> bool:
    base = base_url()
    if not base:
        return False
    try:
        http_json(f"{base}/system_stats", timeout=timeout)
        return True
    except Exception:
        return False


def read_image_source(src: str, timeout: float = 60.0, max_bytes: Optional[int] = None) -> Tuple[bytes, str]:
    """Return (bytes, filename) for a local path, http(s) URL, or data: URL.
    Refuses anything larger than ``max_bytes`` (default MAX_SOURCE_BYTES) without reading it all."""
    limit = MAX_SOURCE_BYTES if max_bytes is None else max_bytes

    def too_big() -> ComfyError:
        return ComfyError(f"source image is larger than {limit} bytes", "invalid_input")

    s = (src or "").strip()
    if not s:
        raise ComfyError("empty image source", "invalid_input")
    if s.startswith("data:"):
        header, _, b64 = s.partition(",")
        ext = mimetypes.guess_extension(header[5:].split(";")[0]) or ".png"
        if len(b64) > limit * 4 // 3 + 4:
            raise too_big()
        data = base64.b64decode(b64)
        if len(data) > limit:
            raise too_big()
        return data, f"inline{ext}"
    if s.startswith(("http://", "https://")):
        req = urllib.request.Request(s, headers={"User-Agent": "coco-comfyui/2"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read(limit + 1)
        if len(data) > limit:
            raise too_big()
        name = os.path.basename(urllib.parse.urlparse(s).path) or "remote.png"
        return data, name
    if s.startswith("file://"):
        s = urllib.parse.unquote(urllib.parse.urlparse(s).path)
    p = Path(s).expanduser()
    if not p.is_file():
        raise ComfyError(f"image not found: {s}", "invalid_input")
    if p.stat().st_size > limit:   # fast refusal; the bounded read below is what enforces the cap
        raise too_big()
    with p.open("rb") as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise too_big()
    return data, p.name


def upload_image(data: bytes, filename: str, *, subfolder: str = UPLOAD_SUBFOLDER,
                 timeout: float = 60.0) -> str:
    """POST to /upload/image; returns the ``subfolder/name`` LoadImage expects."""
    base = base_url()
    if not base:
        raise ComfyError("COMFYUI_URL is not set", "not_configured")
    stem, ext = os.path.splitext(filename)
    safe = f"{stem[:40] or 'img'}_{uuid.uuid4().hex[:8]}{ext or '.png'}"
    boundary = uuid.uuid4().hex
    ctype = mimetypes.guess_type(safe)[0] or "application/octet-stream"
    body = b"".join([
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; "
        f"filename=\"{safe}\"\r\nContent-Type: {ctype}\r\n\r\n".encode(), data, b"\r\n",
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"subfolder\"\r\n\r\n"
        f"{subfolder}\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\n"
        f"true\r\n".encode(),
        f"--{boundary}--\r\n".encode(),
    ])
    req = urllib.request.Request(
        f"{base}/upload/image", data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        info = json.loads(resp.read().decode())
    name, sub = info.get("name"), info.get("subfolder") or ""
    if not name:
        raise ComfyError(f"ComfyUI upload returned no name: {info}")
    return f"{sub}/{name}" if sub else name


def upload_source(src: str) -> str:
    data, filename = read_image_source(src)
    return upload_image(data, filename)


def run_workflow(workflow: dict, *, timeout: Optional[float] = None) -> Tuple[str, dict]:
    """Queue ``workflow`` and block until it finishes.
    Returns (prompt_id, history_entry). Raises ComfyError on failure/timeout."""
    base = base_url()
    if not base:
        raise ComfyError("COMFYUI_URL is not set", "not_configured")
    client_id = uuid.uuid4().hex
    try:
        queued = http_json(f"{base}/prompt", {"prompt": workflow, "client_id": client_id},
                           timeout=30.0)
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode()[:500]
        except Exception:
            pass
        raise ComfyError(f"ComfyUI rejected the workflow: {exc} {detail}")
    except Exception as exc:
        raise ComfyError(f"Could not reach ComfyUI at {base}: {exc}", "connection_error")

    prompt_id = queued.get("prompt_id")
    if not prompt_id:
        raise ComfyError(f"ComfyUI queue response had no prompt_id: {queued}")

    budget = timeout if timeout is not None else env_float("COMFYUI_TIMEOUT", 420.0)
    deadline = time.monotonic() + budget
    while time.monotonic() < deadline:
        time.sleep(2.0)
        try:
            hist = http_json(f"{base}/history/{prompt_id}", timeout=15.0)
        except Exception:
            continue
        entry = hist.get(prompt_id)
        if not entry:
            continue
        status = entry.get("status") or {}
        if status.get("completed") or status.get("status_str") == "success":
            return prompt_id, entry
        if status.get("status_str") == "error":
            msgs = [
                m[1].get("exception_message", "")
                for m in status.get("messages", [])
                if isinstance(m, (list, tuple)) and len(m) > 1
                and isinstance(m[1], dict) and m[0] == "execution_error"
            ]
            raise ComfyError(f"ComfyUI execution failed: {'; '.join(msgs) or status}")
    raise ComfyError(
        f"Timed out after {budget:.0f}s waiting for ComfyUI (prompt_id={prompt_id})",
        "timeout",
    )


def output_view_url(entry: dict) -> str:
    """URL of the last image a finished job saved (post-upscale when chained)."""
    images: List[dict] = []
    for output in (entry.get("outputs") or {}).values():
        images.extend(output.get("images") or [])
    if not images:
        raise ComfyError("ComfyUI finished but produced no images")
    img = images[-1]
    return f"{base_url()}/view?" + urllib.parse.urlencode({
        "filename": img.get("filename", ""),
        "subfolder": img.get("subfolder", ""),
        "type": img.get("type", "output"),
    })


def fetch(url: str, *, timeout: float = 120.0, max_bytes: int = 200 * 1024 * 1024) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ComfyError(f"output larger than {max_bytes} bytes")
    return data


def download(url: str, dest: Path, *, timeout: float = 120.0,
             max_bytes: int = 200 * 1024 * 1024) -> Path:
    data = fetch(url, timeout=timeout, max_bytes=max_bytes)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return dest


# --------------------------------------------------------------------------
# high-level jobs (return the ComfyUI /view URL of the result)
# --------------------------------------------------------------------------

def kontext_settings() -> Dict[str, Any]:
    return {
        "unet": env_str("COMFYUI_KONTEXT_UNET", DEFAULT_KONTEXT_UNET),
        "clip_l": env_str("COMFYUI_CLIP_L", DEFAULT_CLIP_L),
        "t5": env_str("COMFYUI_T5", DEFAULT_T5),
        "vae": env_str("COMFYUI_VAE", DEFAULT_VAE),
        "steps": env_int("COMFYUI_KONTEXT_STEPS", 20),
        "guidance": env_float("COMFYUI_KONTEXT_GUIDANCE", 2.5),
    }


def job_txt2img(prompt: str, aspect_ratio: str, *, negative: str = "",
                upscale: bool = False, seed: Optional[int] = None,
                timeout: Optional[float] = None) -> Tuple[str, dict]:
    width, height = ASPECT_SIZES.get(aspect_ratio, ASPECT_SIZES["landscape"])
    upscale_model = None
    if upscale:
        upscale_model = os.getenv("COMFYUI_UPSCALE_MODEL") or None
        if not upscale_model:
            raise ComfyError("upscale requested but COMFYUI_UPSCALE_MODEL is not set",
                             "not_configured")
    wf = build_txt2img(
        prompt, width, height,
        checkpoint=env_str("COMFYUI_CHECKPOINT", DEFAULT_CHECKPOINT),
        steps=env_int("COMFYUI_STEPS", 20),
        guidance=env_float("COMFYUI_GUIDANCE", 3.5),
        seed=new_seed() if seed is None else seed,
        negative=negative, upscale_model=upscale_model,
    )
    prompt_id, entry = run_workflow(wf, timeout=timeout)
    return output_view_url(entry), {"prompt_id": prompt_id, "width": width,
                                    "height": height, "upscaled": bool(upscale_model)}


def job_kontext_edit(prompt: str, sources: List[str], *,
                     seed: Optional[int] = None) -> Tuple[str, dict]:
    """``sources[0]`` = image to edit; the rest = references (paths/URLs)."""
    names = [upload_source(s) for s in sources]
    ks = kontext_settings()
    wf = build_kontext_edit(prompt, names, seed=new_seed() if seed is None else seed, **ks)
    prompt_id, entry = run_workflow(wf)
    return output_view_url(entry), {"prompt_id": prompt_id, "model": ks["unet"],
                                    "references": len(names) - 1}


def job_upscale(source: str) -> Tuple[str, dict]:
    upscale_model = os.getenv("COMFYUI_UPSCALE_MODEL") or None
    if not upscale_model:
        raise ComfyError("COMFYUI_UPSCALE_MODEL is not set", "not_configured")
    name = upload_source(source)
    prompt_id, entry = run_workflow(build_upscale(name, upscale_model=upscale_model))
    return output_view_url(entry), {"prompt_id": prompt_id, "model": upscale_model}


def job_video_from_image(prompt: str, image_name: str, width: int, height: int, seconds: float, *,
                         seed: Optional[int] = None, negative: str = VIDEO_NEGATIVE,
                         unet: Optional[str] = None,
                         timeout: Optional[float] = None) -> Tuple[str, dict]:
    """Animate an image already uploaded to ComfyUI (``image_name``) into an mp4."""
    frames = video_frames(seconds)
    unet = unet or env_str("COMFYUI_VIDEO_UNET", DEFAULT_VIDEO_UNET)
    wf = build_wan_i2v(
        prompt, image_name, width, height, frames,
        unet=unet,
        lora=env_str("COMFYUI_VIDEO_LORA", DEFAULT_VIDEO_LORA),
        clip=env_str("COMFYUI_VIDEO_CLIP", DEFAULT_VIDEO_CLIP),
        vae=env_str("COMFYUI_VIDEO_VAE", DEFAULT_VIDEO_VAE),
        steps=env_int("COMFYUI_VIDEO_STEPS", 4),
        seed=new_seed() if seed is None else seed,
        negative=negative,
    )
    budget = timeout if timeout is not None else env_float("COMFYUI_VIDEO_TIMEOUT", 900.0)
    prompt_id, entry = run_workflow(wf, timeout=budget)
    return output_view_url(entry), {"prompt_id": prompt_id, "model": unet, "width": width,
                                    "height": height, "frames": frames, "fps": VIDEO_FPS,
                                    "seconds": round((frames - 1) / VIDEO_FPS, 2)}


def job_video(prompt: str, source: str, width: int, height: int, seconds: float, *,
              seed: Optional[int] = None) -> Tuple[str, dict]:
    """Animate ``source`` (a path or URL) into an mp4. Blocks until the clip is saved."""
    return job_video_from_image(prompt, upload_source(source), width, height, seconds, seed=seed)
