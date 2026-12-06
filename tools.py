"""
Agent-facing tools registered by the plugin (toolset ``image_gen``, so they
are enabled wherever ``image_generate`` is).

Handlers follow the Hermes contract: ``handler(args: dict, **kw) -> str`` (JSON).
"""

from __future__ import annotations

import json
from typing import Any, Dict

try:
    from . import comfy_client as cc
    from . import ops
except ImportError:  # pragma: no cover - script mode
    import comfy_client as cc  # type: ignore
    import ops  # type: ignore

TOOLSET = "image_gen"


def _schema(name: str, description: str, properties: Dict[str, Any], required=None) -> Dict[str, Any]:
    params: Dict[str, Any] = {"type": "object", "properties": properties, "additionalProperties": False}
    if required:
        params["required"] = required
    return {"name": name, "description": description, "parameters": params}


_IMAGE_PATH = {"type": "string",
               "description": "Absolute local path of the source image (a file from the conversation or a previous image result)."}

INPAINT_SCHEMA = _schema(
    "image_inpaint",
    "Change ONLY a masked region of an existing image (FLUX Kontext on the local ComfyUI server). "
    "Everything outside the white area of the mask stays pixel-identical at the original size. "
    "Make the mask first (a PNG the size of the image, white where the change goes, black elsewhere).",
    {
        "image_path": _IMAGE_PATH,
        "mask_path": {"type": "string", "description": "Absolute path of the mask PNG: white = change, black = keep."},
        "prompt": {"type": "string", "description": "What the masked region should become. Say what must stay the same too."},
        "feather": {"type": "integer", "description": "Edge blur in pixels for the seam (default 8)."},
        "seed": {"type": "integer", "description": "Optional seed for reproducibility."},
    },
    required=["image_path", "mask_path", "prompt"],
)

REMBG_SCHEMA = _schema(
    "image_remove_background",
    "Cut the subject out of an image and return a true RGBA PNG with a transparent background "
    "(BiRefNet via the rembg server). Use this for transparency; never ask an image model for a "
    "'transparent background'.",
    {
        "image_path": _IMAGE_PATH,
        "matting": {"type": "boolean", "description": "Alpha matting for hair/fur edges (slower). Default false."},
        "model": {"type": "string", "description": "rembg model name override (default birefnet-general)."},
    },
    required=["image_path"],
)

UPSCALE_SCHEMA = _schema(
    "image_upscale",
    "4x model upscale of an image (4x-UltraSharp on the local ComfyUI server), e.g. a ~1 MP render "
    "to ~16 MP for print. Deterministic; does not redraw content.",
    {"image_path": _IMAGE_PATH},
    required=["image_path"],
)


def _run(fn, *a, **kw) -> str:
    try:
        return json.dumps(fn(*a, **kw))
    except cc.ComfyError as exc:
        return json.dumps({"success": False, "error": str(exc), "error_type": exc.error_type})
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"success": False, "error": f"{type(exc).__name__}: {exc}", "error_type": "provider_error"})


def handle_inpaint(args: Dict[str, Any], **_kw) -> str:
    feather = args.get("feather")
    return _run(ops.op_inpaint, str(args.get("image_path", "")), str(args.get("mask_path", "")),
                str(args.get("prompt", "")), feather=int(feather) if feather is not None else 8,
                seed=args.get("seed"))


def handle_rembg(args: Dict[str, Any], **_kw) -> str:
    return _run(ops.op_rembg, str(args.get("image_path", "")), model=args.get("model") or None,
                matting=bool(args.get("matting", False)))


def handle_upscale(args: Dict[str, Any], **_kw) -> str:
    return _run(ops.op_upscale, str(args.get("image_path", "")))


def check_available() -> bool:
    """Tools are offered only when the ComfyUI server is configured."""
    return bool(cc.base_url())


TOOLS = (
    ("image_inpaint", INPAINT_SCHEMA, handle_inpaint, "🩹"),
    ("image_remove_background", REMBG_SCHEMA, handle_rembg, "✂️"),
    ("image_upscale", UPSCALE_SCHEMA, handle_upscale, "🔍"),
)
