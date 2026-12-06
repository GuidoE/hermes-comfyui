"""Shared loader: imports the plugin package with just enough of Hermes stubbed."""

import base64 as b64
import importlib.util
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load_package(monkeypatch, saved_dir: Path):
    """Import ``__init__.py`` as a package. Hermes' provider modules are replaced by stubs that
    keep the real response shapes (``success_response`` merges ``extra`` at the top level)."""

    def save_url_image(url, **kwargs):  # what Hermes does with an address on the local network
        raise ValueError(f"Image URL failed the SSRF safety check: {url}")

    def save_b64_image(data, *, prefix="image", extension="png"):
        path = saved_dir / f"{prefix}.{extension}"
        path.write_bytes(b64.b64decode(data))
        return path

    image = types.ModuleType("agent.image_gen_provider")
    image.DEFAULT_ASPECT_RATIO = "landscape"
    image.ImageGenProvider = object
    image.error_response = lambda **kw: {"success": False, **kw}
    image.success_response = lambda **kw: {"success": True, **kw}
    image.resolve_aspect_ratio = lambda ratio: ratio
    image.save_url_image, image.save_b64_image = save_url_image, save_b64_image

    def save_bytes_video(raw, *, prefix="video", extension="mp4"):
        path = saved_dir / f"{prefix}.{extension}"
        path.write_bytes(raw)
        return path

    def video_success(*, video, model, prompt, modality="text", aspect_ratio="", duration=0,
                      provider, extra=None):
        payload = {"success": True, "video": video, "model": model, "prompt": prompt,
                   "modality": modality, "aspect_ratio": aspect_ratio,
                   "duration": int(duration) if duration else 0, "provider": provider}
        for k, v in (extra or {}).items():
            payload.setdefault(k, v)
        return payload

    def video_error(*, error, error_type="provider_error", provider="", model="", prompt="",
                    aspect_ratio=""):
        return {"success": False, "video": None, "error": error, "error_type": error_type,
                "model": model, "prompt": prompt, "aspect_ratio": aspect_ratio, "provider": provider}

    video = types.ModuleType("agent.video_gen_provider")
    video.DEFAULT_ASPECT_RATIO = "16:9"
    video.VideoGenProvider = object
    video.success_response, video.error_response = video_success, video_error
    video.save_bytes_video = save_bytes_video

    agent = types.ModuleType("agent")
    monkeypatch.setitem(sys.modules, "agent", agent)
    monkeypatch.setitem(sys.modules, "agent.image_gen_provider", image)
    monkeypatch.setitem(sys.modules, "agent.video_gen_provider", video)
    spec = importlib.util.spec_from_file_location("comfy_pkg", ROOT / "__init__.py",
                                                  submodule_search_locations=[str(ROOT)])
    package = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "comfy_pkg", package)
    spec.loader.exec_module(package)
    return package
