"""
Pure image operations shared by the tools and the CLI (no Hermes imports).

Everything here takes/returns filesystem paths and plain dicts so it can be
unit-tested without ComfyUI. Network work is delegated to ``comfy_client``.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

try:  # loaded as a Hermes plugin package
    from . import comfy_client as cc
except ImportError:  # run as a plain script
    import comfy_client as cc  # type: ignore

DEFAULT_REMBG_MODEL = "birefnet-general"      # via REMBG_URL (GPU server)
LOCAL_REMBG_MODEL = "isnet-general-use"       # local fallback: ~1.2 GB RAM, ~7 s


# --------------------------------------------------------------------------
# paths
# --------------------------------------------------------------------------

def hermes_home() -> Path:
    return Path(os.getenv("HERMES_HOME") or Path.home() / ".hermes")


def cache_dir(folder: str = "images") -> Path:
    d = hermes_home() / "cache" / folder
    d.mkdir(parents=True, exist_ok=True)
    return d


def out_path(out: Optional[str], prefix: str, ext: str = "png", folder: str = "images") -> Path:
    if out:
        p = Path(out).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    return cache_dir(folder) / f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.{ext}"


def load_env_file() -> None:
    """Pick up COMFYUI_* / REMBG_* from $HERMES_HOME/.env when not already exported
    (the gateway exports them; a bare terminal usually doesn't)."""
    env = hermes_home() / ".env"
    if not env.is_file():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k = k.strip()
        if k.startswith(("COMFYUI_", "REMBG_")) and not os.getenv(k):
            os.environ[k] = v.strip().strip("'\"")


def require_file(path: str) -> Path:
    p = Path(path).expanduser()
    if not p.is_file():
        raise cc.ComfyError(f"image not found: {path}", "invalid_input")
    return p


# --------------------------------------------------------------------------
# compositing / stats
# --------------------------------------------------------------------------

def composite_masked(original_path: Path, edited_path: Path, mask_path: Path,
                     out: Path, *, feather: int = 8) -> dict:
    """Paste ``edited`` over ``original`` only where ``mask`` is white.

    ``edited`` is resized to the original's size first (Kontext rescales to
    ~1 MP). Mask luminance > 127 = "change this pixel". ``feather`` blurs the
    mask edge so the seam blends. Preserves the original's alpha if present."""
    from PIL import Image, ImageFilter

    lanczos = getattr(Image, "Resampling", Image).LANCZOS
    orig = Image.open(original_path)
    mode = "RGBA" if "A" in orig.getbands() else "RGB"
    orig = orig.convert("RGBA")
    edited = Image.open(edited_path).convert("RGBA").resize(orig.size, lanczos)
    mask = Image.open(mask_path).convert("L").resize(orig.size, lanczos)
    mask = mask.point(lambda v: 255 if v > 127 else 0)
    if feather > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(feather))
    if mode == "RGBA":
        edited.putalpha(Image.composite(edited.getchannel("A"), orig.getchannel("A"), mask))
    result = Image.composite(edited, orig, mask).convert(mode)
    result.save(out)
    changed = mask.size[0] * mask.size[1] - mask.histogram()[0]
    return {"size": list(orig.size), "changed_pixels": changed,
            "changed_fraction": round(changed / (orig.size[0] * orig.size[1]), 4)}


def alpha_stats(path: Path) -> dict:
    from PIL import Image
    im = Image.open(path)
    if "A" not in im.getbands():
        return {"has_alpha": False}
    hist = im.getchannel("A").histogram()
    total = im.size[0] * im.size[1]
    # matting models leave interior alpha at 250-254; count that as opaque
    return {"has_alpha": True, "size": list(im.size),
            "transparent_fraction": round(hist[0] / total, 4),
            "opaque_fraction": round(sum(hist[250:]) / total, 4)}


def image_size(path: Path) -> list:
    from PIL import Image
    return list(Image.open(path).size)


# --------------------------------------------------------------------------
# operations (each returns a result dict with "image")
# --------------------------------------------------------------------------

def op_txt2img(prompt: str, aspect: str = "landscape", *, seed: Optional[int] = None,
               upscale: bool = False, out: Optional[str] = None) -> dict:
    view, extra = cc.job_txt2img(prompt, aspect, seed=seed, upscale=upscale)
    dest = cc.download(view, out_path(out, "comfyui"))
    return {"success": True, "image": str(dest), **extra}


def op_edit(image: str, prompt: str, refs: Optional[list] = None, *,
            seed: Optional[int] = None, out: Optional[str] = None) -> dict:
    sources = [image, *(refs or [])]
    if len(sources) > cc.MAX_REFERENCE_IMAGES:
        raise cc.ComfyError(f"at most {cc.MAX_REFERENCE_IMAGES - 1} references", "invalid_input")
    view, extra = cc.job_kontext_edit(prompt, sources, seed=seed)
    dest = cc.download(view, out_path(out, "comfyui_edit"))
    return {"success": True, "image": str(dest), **extra}


def op_inpaint(image: str, mask: str, prompt: str, *, feather: int = 8,
               seed: Optional[int] = None, out: Optional[str] = None) -> dict:
    src, msk = require_file(image), require_file(mask)
    view, extra = cc.job_kontext_edit(prompt, [str(src)], seed=seed)
    edited = cc.download(view, out_path(None, "comfyui_inpaint_raw"))
    dest = out_path(out, "comfyui_inpaint")
    stats = composite_masked(src, edited, msk, dest, feather=feather)
    return {"success": True, "image": str(dest), "raw_edit": str(edited), **extra, **stats}


def _rembg_remote(src: Path, dest: Path, model: str, matting: bool) -> str:
    """POST to a rembg server (``REMBG_URL``). Returns which provider ran, if reported."""
    import urllib.parse
    import urllib.request
    base = os.environ["REMBG_URL"].rstrip("/")
    q = {"model": model, "ppm": "true"}
    if matting:
        q.update({"a": "true", "af": "240", "ab": "10", "ae": "10"})
    boundary = f"----hermescomfy{os.getpid()}"
    body = b"".join([
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
        f"filename=\"{src.name}\"\r\nContent-Type: application/octet-stream\r\n\r\n".encode(),
        src.read_bytes(), b"\r\n", f"--{boundary}--\r\n".encode(),
    ])
    req = urllib.request.Request(
        f"{base}/api/remove?{urllib.parse.urlencode(q)}", data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req, timeout=float(os.getenv("REMBG_TIMEOUT") or 300)) as resp:
        dest.write_bytes(resp.read())
        return resp.headers.get("X-Rembg-Provider") or "server"


def _rembg_local(src: Path, dest: Path, model: str, matting: bool) -> None:
    from rembg import new_session, remove
    from PIL import Image
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = os.cpu_count() or 4   # LXC rejects thread affinity pinning
    im = Image.open(src).convert("RGBA")
    result = remove(im, session=new_session(model, sess_opts=so), alpha_matting=matting,
                    alpha_matting_foreground_threshold=240, alpha_matting_background_threshold=10,
                    alpha_matting_erode_size=10, post_process_mask=True)
    result.save(dest, "PNG")


def op_rembg(image: str, *, model: Optional[str] = None, matting: bool = False,
             out: Optional[str] = None) -> dict:
    src = require_file(image)
    remote = bool(os.getenv("REMBG_URL"))
    model = model or (DEFAULT_REMBG_MODEL if remote else LOCAL_REMBG_MODEL)
    dest = out_path(out, "rembg")
    t0 = time.monotonic()
    try:
        if remote:
            where = "rembg-server:" + _rembg_remote(src, dest, model, matting)
        else:
            _rembg_local(src, dest, model, matting)
            where = "local"
    except ImportError as exc:
        raise cc.ComfyError(f"rembg is not installed locally and REMBG_URL is unset: {exc}",
                            "not_configured")
    except Exception as exc:  # noqa: BLE001
        raise cc.ComfyError(f"background removal failed ({'server' if remote else 'local'}): {exc}")
    return {"success": True, "image": str(dest), "model": model, "where": where,
            "seconds": round(time.monotonic() - t0, 1), **alpha_stats(dest)}


def op_upscale(image: str, *, out: Optional[str] = None) -> dict:
    src = require_file(image)
    view, extra = cc.job_upscale(str(src))
    dest = cc.download(view, out_path(out, "comfyui_up"))
    w, h = image_size(dest)
    return {"success": True, "image": str(dest), "width": w, "height": h, **extra}


def op_video(image: str, prompt: str, *, seconds: float = 2.0, seed: Optional[int] = None,
             out: Optional[str] = None) -> dict:
    """Animate a still image into a short mp4 (Wan 2.1 image-to-video)."""
    src = require_file(image)
    if not prompt.strip():
        raise cc.ComfyError("prompt is empty: describe the motion", "invalid_input")
    if not cc.VIDEO_MIN_SECONDS <= seconds <= cc.VIDEO_MAX_SECONDS:
        raise cc.ComfyError(f"seconds must be between {cc.VIDEO_MIN_SECONDS:g} and "
                            f"{cc.VIDEO_MAX_SECONDS:g} (got {seconds:g})", "invalid_input")
    width, height = cc.video_size(*image_size(src))
    view, extra = cc.job_video(prompt, str(src), width, height, seconds, seed=seed)
    dest = cc.download(view, out_path(out, "comfyui_video", "mp4", folder="videos"))
    return {"success": True, "video": str(dest), **extra}
