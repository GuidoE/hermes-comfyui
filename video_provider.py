"""
The ``video_gen`` provider: Hermes' native ``video_generate`` tool on the ComfyUI server.

Image-to-video animates the given picture with Wan 2.1 (480p class, 4-step lightx2v LoRA).
Text-to-video first draws a FLUX first frame from the same prompt, then animates that frame,
so one prompt carries both the scene and its motion. Clips are 1-5 s at 16 fps. A call blocks
until the mp4 is saved, so the whole call is kept under Hermes' 420 s tool-call limit.
"""

from __future__ import annotations

import io
import logging
import time
from typing import Any, Dict, List, Optional

from . import comfy_client as cc
from . import ops

from agent.video_gen_provider import (
    DEFAULT_ASPECT_RATIO,
    VideoGenProvider,
    error_response,
    save_bytes_video,
    success_response,
)

logger = logging.getLogger(__name__)

DEFAULT_SECONDS = 2
MIN_SECONDS = int(cc.VIDEO_MIN_SECONDS)
MAX_SECONDS = int(cc.VIDEO_MAX_SECONDS)
MIN_CLIP_BUDGET = 30.0


def _seconds(value: Any) -> int:
    """Whole seconds, clamped to what the model does well; junk or none means the default."""
    try:
        seconds = int(float(value))
    except (TypeError, ValueError):
        seconds = DEFAULT_SECONDS
    return max(MIN_SECONDS, min(MAX_SECONDS, seconds))


def _image_size(data: bytes) -> tuple:
    """(width, height) of encoded image bytes. Raises ComfyError unless they decode as a picture:
    the source comes from the agent, so nothing else is uploaded to the server."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise cc.ComfyError(f"Pillow is required to check the source image: {exc}", "not_configured")
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.verify()
        with Image.open(io.BytesIO(data)) as image:
            return image.size
    except Exception as exc:  # noqa: BLE001 - any decode failure means it is not a picture
        raise cc.ComfyError(f"the source is not a readable image ({type(exc).__name__})", "invalid_input")


class ComfyUIVideoProvider(VideoGenProvider):
    """Wan 2.1 image-to-video (and FLUX + Wan text-to-video) via the ComfyUI HTTP API."""

    @property
    def name(self) -> str:
        return "comfyui"

    @property
    def display_name(self) -> str:
        return "ComfyUI (local)"

    def is_available(self) -> bool:
        # Hermes calls this on every picker paint: configuration only, no network.
        return bool(cc.base_url())

    def list_models(self) -> List[Dict[str, Any]]:
        unet = cc.env_str("COMFYUI_VIDEO_UNET", cc.DEFAULT_VIDEO_UNET)
        return [{
            "id": unet,
            "display": f"Wan 2.1 image-to-video ({unet}) + FLUX first frame",
            "speed": "~1 min for 2 s, ~2.5 min for 4 s landscape (warm); +2 min cold",
            "strengths": "Free local clips of 1-5 s at 480p; text-to-video through a FLUX first frame",
            "price": "$0 (local)",
        }]

    def default_model(self) -> Optional[str]:
        return cc.env_str("COMFYUI_VIDEO_UNET", cc.DEFAULT_VIDEO_UNET)

    def get_setup_schema(self) -> Dict[str, Any]:
        return {
            "name": self.display_name,
            "badge": "local",
            "tag": "Local ComfyUI (Wan 2.1 + FLUX) - free, LAN-only, 1-5 s clips at 480p.",
            "env_vars": [{"key": "COMFYUI_URL", "prompt": "ComfyUI base URL (e.g. http://192.168.4.100:8188)"}],
        }

    def capabilities(self) -> Dict[str, Any]:
        ops.load_env_file()  # COMFYUI_* may live only in $HERMES_HOME/.env
        return {
            "modalities": ["text", "image"],
            "aspect_ratios": ["16:9", "9:16", "1:1"],
            "resolutions": ["480p"],
            "min_duration": MIN_SECONDS,
            "max_duration": MAX_SECONDS,
            "supports_audio": False,
            "supports_negative_prompt": True,
            "supports_seed": True,
            "supports_upscale": False,
            "max_reference_images": 0,
        }

    def generate(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        image_url: Optional[str] = None,
        reference_image_urls: Optional[List[str]] = None,
        duration: Optional[int] = None,
        aspect_ratio: str = DEFAULT_ASPECT_RATIO,
        resolution: str = "480p",
        negative_prompt: Optional[str] = None,
        audio: Optional[bool] = None,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        started = time.monotonic()
        unet = (model or "").strip() or self.default_model()
        seconds = _seconds(duration)
        shape = cc.shape_for_ratio(aspect_ratio)
        label = aspect_ratio
        modality = "image" if (image_url or "").strip() else "text"

        def _err(msg: str, error_type: str = "provider_error") -> Dict[str, Any]:
            return error_response(error=msg, error_type=error_type, provider=self.name,
                                  model=unet or "", prompt=prompt, aspect_ratio=label)

        if not (prompt or "").strip():
            return _err("prompt is required", "invalid_request")
        if not cc.base_url():
            return _err("COMFYUI_URL is not set", "not_configured")
        negative = (negative_prompt or "").strip()
        clip_negative = f"{cc.VIDEO_NEGATIVE}, {negative}" if negative else cc.VIDEO_NEGATIVE
        budget = cc.video_tool_budget()

        try:
            if modality == "image":
                try:
                    data, filename = cc.read_image_source(image_url)
                except cc.ComfyError:
                    raise
                except Exception as exc:  # noqa: BLE001 - a dead URL is the caller's input problem
                    logger.debug("[ComfyUI] source image unreadable", exc_info=True)
                    raise cc.ComfyError(f"could not read the source image ({type(exc).__name__})", "invalid_input")
                width, height = cc.video_size(*_image_size(data))
            else:
                view, frame = cc.job_txt2img(prompt, shape, negative=negative,
                                             timeout=max(MIN_CLIP_BUDGET, budget - (time.monotonic() - started)))
                data, filename = cc.fetch(view), "first_frame.png"
                width, height = cc.video_size(frame["width"], frame["height"])
            label = cc.aspect_label(width, height)

            image_name = cc.upload_image(data, filename)
            remaining = max(MIN_CLIP_BUDGET, budget - (time.monotonic() - started))
            clip_view, extra = cc.job_video_from_image(
                prompt, image_name, width, height, seconds, seed=seed, negative=clip_negative,
                unet=unet, timeout=min(cc.env_float("COMFYUI_VIDEO_TIMEOUT", 900.0), remaining))
        except cc.ComfyError as exc:
            return _err(str(exc), exc.error_type)
        except Exception as exc:  # noqa: BLE001
            logger.exception("[ComfyUI] unexpected video failure")
            return _err(f"ComfyUI backend error: {exc}")

        try:
            path = save_bytes_video(cc.fetch(clip_view), prefix="comfyui", extension="mp4")
        except Exception as exc:  # noqa: BLE001
            return _err(f"Generated OK but failed to download the clip from ComfyUI: {exc}")

        return success_response(video=str(path), model=extra.get("model") or unet or "", prompt=prompt,
                                modality=modality, aspect_ratio=label, duration=seconds,
                                provider=self.name, extra=extra)
