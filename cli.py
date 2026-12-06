#!/usr/bin/env python3
"""
``hermes img`` — image operations from the terminal (and a standalone runner).

    hermes img txt2img -p "..." [--aspect square|landscape|portrait] [--seed N] [--upscale] [-o OUT]
    hermes img edit IMG -p "..." [-r REF ...] [-o OUT]
    hermes img inpaint IMG -m MASK -p "..." [--feather PX] [-o OUT]
    hermes img rembg IMG [--matting] [--model NAME] [-o OUT]
    hermes img upscale IMG [-o OUT]
    hermes img video IMG -p "the motion" [--seconds 1-5] [--seed N] [-o OUT.mp4]

Every command prints one JSON line with ``"image": "/abs/path"`` (``"video"`` for ``video``).
Standalone (no Hermes CLI): ``python <plugin dir>/cli.py <command> ...`` with the
Hermes venv python; reads COMFYUI_* / REMBG_* from $HERMES_HOME/.env.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

if __package__:  # loaded as part of the plugin package
    from . import comfy_client as cc
    from . import ops
else:  # run as a script
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import comfy_client as cc  # type: ignore
    import ops  # type: ignore


def _emit(payload: dict) -> int:
    print(json.dumps(payload))
    return 0 if payload.get("success") else 1


def _guard(fn, *a, **kw) -> int:
    try:
        return _emit(fn(*a, **kw))
    except cc.ComfyError as exc:
        return _emit({"success": False, "error": str(exc), "error_type": exc.error_type})


def register_cli(parser: argparse.ArgumentParser) -> None:
    """Attach subcommands to the ``hermes img`` parser (Hermes calls this)."""
    sub = parser.add_subparsers(dest="img_command", required=True)

    p = sub.add_parser("txt2img", help="generate from a prompt (FLUX)")
    p.add_argument("-p", "--prompt", required=True)
    p.add_argument("--aspect", default="landscape", choices=sorted(cc.ASPECT_SIZES))
    p.add_argument("--seed", type=int)
    p.add_argument("--upscale", action="store_true", help="chain the 4x model upscale")
    p.add_argument("-o", "--out")

    p = sub.add_parser("edit", help="Kontext edit with optional references")
    p.add_argument("image")
    p.add_argument("-p", "--prompt", required=True)
    p.add_argument("-r", "--ref", action="append", help="extra reference image (max 2)")
    p.add_argument("--seed", type=int)
    p.add_argument("-o", "--out")

    p = sub.add_parser("inpaint", help="change only the white area of a mask")
    p.add_argument("image")
    p.add_argument("-m", "--mask", required=True)
    p.add_argument("-p", "--prompt", required=True)
    p.add_argument("--feather", type=int, default=8)
    p.add_argument("--seed", type=int)
    p.add_argument("-o", "--out")

    p = sub.add_parser("rembg", help="transparent cutout (rembg server or local)")
    p.add_argument("image")
    p.add_argument("--model")
    p.add_argument("--matting", action="store_true")
    p.add_argument("-o", "--out")

    p = sub.add_parser("upscale", help="4x model upscale")
    p.add_argument("image")
    p.add_argument("-o", "--out")

    p = sub.add_parser("video", help="animate an image into an mp4 (Wan 2.1)")
    p.add_argument("image")
    p.add_argument("-p", "--prompt", required=True, help="the motion to apply")
    p.add_argument("--seconds", type=float, default=2.0, help="clip length, 1-5 (default 2)")
    p.add_argument("--seed", type=int)
    p.add_argument("-o", "--out")

    parser.set_defaults(func=img_command)


def img_command(args: argparse.Namespace) -> int:
    ops.load_env_file()
    c = args.img_command
    if c == "txt2img":
        return _guard(ops.op_txt2img, args.prompt, args.aspect, seed=args.seed,
                      upscale=args.upscale, out=args.out)
    if c == "edit":
        return _guard(ops.op_edit, args.image, args.prompt, args.ref, seed=args.seed, out=args.out)
    if c == "inpaint":
        return _guard(ops.op_inpaint, args.image, args.mask, args.prompt, feather=args.feather,
                      seed=args.seed, out=args.out)
    if c == "rembg":
        return _guard(ops.op_rembg, args.image, model=args.model, matting=args.matting, out=args.out)
    if c == "upscale":
        return _guard(ops.op_upscale, args.image, out=args.out)
    if c == "video":
        return _guard(ops.op_video, args.image, args.prompt, seconds=args.seconds,
                      seed=args.seed, out=args.out)
    return _emit({"success": False, "error": f"unknown command {c}"})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="hermes img", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    register_cli(parser)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
