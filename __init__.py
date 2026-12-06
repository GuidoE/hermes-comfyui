"""
hermes-comfyui — local image generation for Hermes Agent on a ComfyUI server.

Registers, in one plugin:
  * an ``image_gen`` provider named ``comfyui`` (FLUX txt2img, FLUX Kontext
    edits with up to 2 references, optional 4x upscale via ``upscale=true``);
  * a ``video_gen`` provider named ``comfyui`` (Wan 2.1 image-to-video, and
    text-to-video through a FLUX first frame; Hermes' ``video_generate`` tool);
  * three tools in the ``image_gen`` toolset: ``image_inpaint``,
    ``image_remove_background``, ``image_upscale``;
  * the ``hermes img`` CLI;
  * a bundled skill ``comfyui:image-toolkit`` (``skill_view("comfyui:image-toolkit")``).

Enable with ``plugins.enabled: [comfyui]``, ``image_gen.provider: comfyui`` and
``video_gen.provider: comfyui`` (with the ``video_gen`` toolset on).
Env vars are documented in ``comfy_client.py`` (``COMFYUI_URL`` is required).
"""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import comfy_client as cc
from . import ops
from .cli import img_command, register_cli
from .tools import TOOLS, TOOLSET, check_available
from .video_provider import ComfyUIVideoProvider

from agent.image_gen_provider import (
    DEFAULT_ASPECT_RATIO,
    ImageGenProvider,
    error_response,
    resolve_aspect_ratio,
    save_b64_image,
    success_response,
)

logger = logging.getLogger(__name__)
_HERE = Path(__file__).resolve().parent


def _save_result(view: str, prefix: str) -> Path:
    """`view` is on the operator's own COMFYUI_URL, so the plugin fetches it itself: Hermes'
    URL downloader refuses a local address unless every private address is allowed."""
    return save_b64_image(base64.b64encode(cc.fetch(view)).decode(), prefix=prefix)


class ComfyUIProvider(ImageGenProvider):
    """FLUX txt2img + Kontext edit via the ComfyUI HTTP API."""

    @property
    def name(self) -> str:
        return "comfyui"

    @property
    def display_name(self) -> str:
        return "ComfyUI (local)"

    def is_available(self) -> bool:
        return cc.is_available()

    def list_models(self) -> List[Dict[str, Any]]:
        checkpoint = cc.env_str("COMFYUI_CHECKPOINT", cc.DEFAULT_CHECKPOINT)
        kontext = cc.env_str("COMFYUI_KONTEXT_UNET", cc.DEFAULT_KONTEXT_UNET)
        return [{
            "id": checkpoint,
            "display": f"FLUX ({checkpoint}) + Kontext edit ({kontext})",
            "speed": "~25s warm, ~70s cold",
            "strengths": "Free local generation; editing with up to 2 references; 4x upscale",
            "price": "$0 (local)",
        }]

    def default_model(self) -> Optional[str]:
        return cc.env_str("COMFYUI_CHECKPOINT", cc.DEFAULT_CHECKPOINT)

    def get_setup_schema(self) -> Dict[str, Any]:
        return {
            "name": self.display_name,
            "badge": "local",
            "tag": "Local ComfyUI (FLUX + Kontext) — free, LAN-only.",
            "env_vars": [{"key": "COMFYUI_URL", "prompt": "ComfyUI base URL (e.g. http://192.168.4.100:8188)"}],
        }

    def capabilities(self) -> Dict[str, Any]:
        ops.load_env_file()  # COMFYUI_* may live only in $HERMES_HOME/.env
        return {
            "modalities": ["text", "image"],
            "max_reference_images": cc.MAX_REFERENCE_IMAGES - 1,
            "supports_upscale": bool(cc.env_str("COMFYUI_UPSCALE_MODEL", "")),
        }

    def generate(
        self,
        prompt: str,
        aspect_ratio: str = DEFAULT_ASPECT_RATIO,
        *,
        image_url: Optional[str] = None,
        reference_image_urls: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        aspect_ratio = resolve_aspect_ratio(aspect_ratio)
        sources = [s for s in [image_url, *(reference_image_urls or [])] if isinstance(s, str) and s.strip()]
        edit = bool(sources)
        model = (cc.env_str("COMFYUI_KONTEXT_UNET", cc.DEFAULT_KONTEXT_UNET) if edit
                 else cc.env_str("COMFYUI_CHECKPOINT", cc.DEFAULT_CHECKPOINT))

        def _err(msg: str, error_type: str = "provider_error") -> Dict[str, Any]:
            return error_response(error=msg, error_type=error_type, provider=self.name,
                                  model=model, prompt=prompt, aspect_ratio=aspect_ratio)

        if not cc.base_url():
            return _err("COMFYUI_URL is not set", "not_configured")
        if edit and len(sources) > cc.MAX_REFERENCE_IMAGES:
            return _err(f"Kontext edit takes the source image plus at most {cc.MAX_REFERENCE_IMAGES - 1} "
                        f"references (got {len(sources)} images)", "invalid_input")
        upscale = cc.truthy(kwargs.get("upscale"))
        try:
            if edit:
                view, extra = cc.job_kontext_edit(prompt, sources)
                prefix = "comfyui_edit"
            else:
                view, extra = cc.job_txt2img(prompt, aspect_ratio,
                                             negative=str(kwargs.get("negative_prompt") or ""),
                                             upscale=upscale)
                prefix = "comfyui"
        except cc.ComfyError as exc:
            return _err(str(exc), exc.error_type)
        except Exception as exc:  # noqa: BLE001
            logger.exception("[ComfyUI] unexpected failure")
            return _err(f"ComfyUI backend error: {exc}")

        try:
            local_path = _save_result(view, prefix)
        except Exception as exc:  # noqa: BLE001
            return _err(f"Generated OK but failed to download from ComfyUI: {exc}")

        if edit and upscale:
            # Kontext output is ~1 MP; honor the request with the model upscaler afterwards.
            try:
                up_view, up_extra = cc.job_upscale(str(local_path))
                local_path = _save_result(up_view, prefix + "_up")
                extra.update({"upscaled": True, "upscale_model": up_extra.get("model")})
            except Exception as exc:  # noqa: BLE001 - the edit is done; a failed upscale must not lose it
                extra.update({"upscaled": False, "upscale_error": str(exc)})

        return success_response(image=str(local_path), model=model, prompt=prompt,
                                aspect_ratio=aspect_ratio, provider=self.name,
                                modality="image" if edit else "text", extra=extra)


def register(ctx) -> None:
    """Plugin entry point."""
    ops.load_env_file()
    ctx.register_image_gen_provider(ComfyUIProvider())
    ctx.register_video_gen_provider(ComfyUIVideoProvider())
    for name, schema, handler, emoji in TOOLS:
        ctx.register_tool(name=name, toolset=TOOLSET, schema=schema, handler=handler,
                          check_fn=check_available, requires_env=["COMFYUI_URL"], emoji=emoji)
    ctx.register_cli_command(
        name="img", help="Local image and video ops: txt2img, edit, inpaint, rembg, upscale, video",
        setup_fn=register_cli, handler_fn=img_command,
        description="FLUX / Kontext / rembg / upscale / Wan video on the ComfyUI server. See: hermes img --help",
    )
    skill = _HERE / "skills" / "image-toolkit" / "SKILL.md"
    if skill.exists():
        ctx.register_skill("image-toolkit", skill,
                           description="When to use image_generate vs image_inpaint / image_remove_background / image_upscale / hermes img")
