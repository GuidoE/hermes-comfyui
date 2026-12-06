"""Unit tests for the pure parts (graph builders, compositing, tool handlers' error paths).

Run:  python3 -m pytest tests -q   (no ComfyUI or Hermes needed)"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import comfy_client as cc  # noqa: E402
import ops  # noqa: E402
import tools  # noqa: E402
import cli  # noqa: E402


def _links(wf: dict):
    for nid, node in wf.items():
        for key, val in node["inputs"].items():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str):
                assert val[0] in wf, f"{nid}.{key} -> missing node {val[0]}"


def test_txt2img_graph_shape():
    wf = cc.build_txt2img("a cat", 1024, 1024, checkpoint="ck", steps=20, guidance=3.5, seed=7)
    _links(wf)
    assert wf["6"]["inputs"]["text"] == "a cat" and wf["3"]["inputs"]["seed"] == 7
    assert wf["9"]["inputs"]["images"] == ["8", 0] and "40" not in wf


def test_txt2img_graph_upscale_chain():
    wf = cc.build_txt2img("x", 832, 1216, checkpoint="ck", steps=1, guidance=1.0, seed=1,
                          upscale_model="4x-UltraSharp.pth")
    _links(wf)
    assert wf["41"]["inputs"]["image"] == ["8", 0] and wf["9"]["inputs"]["images"] == ["41", 0]


KS = dict(unet="k.safetensors", clip_l="clip_l", t5="t5", vae="ae", steps=20, guidance=2.5, seed=3)


def test_kontext_single_and_chain():
    wf = cc.build_kontext_edit("blue", ["a.png"], **KS)
    _links(wf)
    assert wf["k"]["inputs"]["latent_image"] == ["lat0", 0] and wf["g"]["inputs"]["conditioning"] == ["ref0", 0]
    wf = cc.build_kontext_edit("p", ["a", "b", "c"], **KS)
    _links(wf)
    assert wf["ref2"]["inputs"]["conditioning"] == ["ref1", 0] and wf["g"]["inputs"]["conditioning"] == ["ref2", 0]
    with pytest.raises(ValueError):
        cc.build_kontext_edit("p", [], **KS)
    with pytest.raises(ValueError):
        cc.build_kontext_edit("p", ["1", "2", "3", "4"], **KS)


def test_upscale_graph():
    wf = cc.build_upscale("in/x.png", upscale_model="4x.pth")
    _links(wf)
    assert wf["s"]["inputs"]["images"] == ["up", 0]


def test_read_image_source(tmp_path):
    p = tmp_path / "pic.png"; p.write_bytes(b"\x89PNGfake")
    assert cc.read_image_source(str(p)) == (b"\x89PNGfake", "pic.png")
    data, name = cc.read_image_source("data:image/png;base64,aGVsbG8=")
    assert data == b"hello" and name.endswith(".png")
    with pytest.raises(cc.ComfyError):
        cc.read_image_source(str(tmp_path / "missing.png"))


PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402


def test_composite_masked(tmp_path):
    orig = Image.new("RGB", (100, 60), (255, 0, 0)); edited = Image.new("RGB", (50, 30), (0, 0, 255))
    mask = Image.new("L", (100, 60), 0); mask.paste(255, (0, 0, 50, 60))
    o, e, m, out = (tmp_path / n for n in ("o.png", "e.png", "m.png", "out.png"))
    orig.save(o); edited.save(e); mask.save(m)
    stats = ops.composite_masked(o, e, m, out, feather=0)
    res = Image.open(out).convert("RGB")
    assert res.size == (100, 60) and res.getpixel((10, 30)) == (0, 0, 255) and res.getpixel((90, 30)) == (255, 0, 0)
    assert stats["changed_fraction"] == pytest.approx(0.5, abs=0.01)


def test_alpha_stats(tmp_path):
    im = Image.new("RGBA", (10, 10), (0, 0, 0, 0)); im.paste((1, 2, 3, 253), (0, 0, 5, 10))
    p = tmp_path / "a.png"; im.save(p)
    s = ops.alpha_stats(p)
    assert s["has_alpha"] and s["transparent_fraction"] == 0.5 and s["opaque_fraction"] == 0.5


def test_tool_schemas_are_well_formed():
    for name, schema, handler, _ in tools.TOOLS:
        assert schema["name"] == name and schema["parameters"]["type"] == "object"
        assert "image_path" in schema["parameters"]["properties"]
        assert callable(handler)


def test_tool_handlers_report_missing_files(tmp_path, monkeypatch):
    monkeypatch.setenv("COMFYUI_URL", "http://127.0.0.1:1")
    out = json.loads(tools.handle_upscale({"image_path": str(tmp_path / "nope.png")}))
    assert out["success"] is False and out["error_type"] == "invalid_input"
    out = json.loads(tools.handle_inpaint({"image_path": "x", "mask_path": "y", "prompt": "p"}))
    assert out["success"] is False and out["error_type"] == "invalid_input"


def test_cli_parses_every_command():
    parser = __import__("argparse").ArgumentParser()
    cli.register_cli(parser)
    for argv in (["txt2img", "-p", "hi", "--upscale"], ["edit", "a.png", "-p", "x", "-r", "b.png"],
                 ["inpaint", "a.png", "-m", "m.png", "-p", "x"], ["rembg", "a.png", "--matting"],
                 ["upscale", "a.png"]):
        ns = parser.parse_args(argv)
        assert ns.func is cli.img_command and ns.img_command == argv[0]


# --- the image_generate provider, with just enough of Hermes stubbed to import it ---

def _load_provider(monkeypatch, saved_dir):
    import base64 as b64
    import importlib.util
    import types

    def save_url_image(url, **kwargs):  # what Hermes does with an address on the local network
        raise ValueError(f"Image URL failed the SSRF safety check: {url}")

    def save_b64_image(data, *, prefix="image", extension="png"):
        path = saved_dir / f"{prefix}.{extension}"
        path.write_bytes(b64.b64decode(data))
        return path

    hermes = types.ModuleType("agent.image_gen_provider")
    hermes.DEFAULT_ASPECT_RATIO = "landscape"
    hermes.ImageGenProvider = object
    hermes.error_response = lambda **kw: {"success": False, **kw}
    hermes.success_response = lambda **kw: {"success": True, **kw}
    hermes.resolve_aspect_ratio = lambda ratio: ratio
    hermes.save_url_image, hermes.save_b64_image = save_url_image, save_b64_image
    monkeypatch.setitem(sys.modules, "agent", types.ModuleType("agent"))
    monkeypatch.setitem(sys.modules, "agent.image_gen_provider", hermes)
    spec = importlib.util.spec_from_file_location("comfy_pkg", ROOT / "__init__.py",
                                                  submodule_search_locations=[str(ROOT)])
    package = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "comfy_pkg", package)
    spec.loader.exec_module(package)
    return package


def test_generate_saves_the_picture_from_a_comfyui_on_the_local_network(tmp_path, monkeypatch):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    picture = b"\x89PNG\r\n\x1a\nnot-really-a-picture"

    class ComfyView(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.end_headers()
            self.wfile.write(picture)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), ComfyView)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setenv("COMFYUI_URL", url)
        package = _load_provider(monkeypatch, tmp_path)
        monkeypatch.setattr(package.cc, "job_txt2img",
                            lambda *a, **k: (url + "/view?filename=coco.png", {"prompt_id": "p"}))
        result = package.ComfyUIProvider().generate("a red cube")
        assert result["success"] is True, result.get("error")
        assert Path(result["image"]).read_bytes() == picture
    finally:
        server.shutdown()


def test_a_finished_edit_survives_a_failed_upscale_download(tmp_path, monkeypatch):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    picture = b"\x89PNG\r\n\x1a\nthe-edit"

    class ComfyView(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(picture)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), ComfyView)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setenv("COMFYUI_URL", url)
        package = _load_provider(monkeypatch, tmp_path)
        monkeypatch.setattr(package.cc, "job_kontext_edit",
                            lambda *a, **k: (url + "/view?filename=edit.png", {}))
        # Nothing listens on port 9: the upscaled picture cannot be fetched.
        monkeypatch.setattr(package.cc, "job_upscale",
                            lambda *a, **k: ("http://127.0.0.1:9/view?filename=up.png", {"model": "m"}))
        result = package.ComfyUIProvider().generate("make it blue", image_url="cube.png", upscale=True)
        assert result["success"] is True, result.get("error")
        assert result["extra"]["upscaled"] is False
        assert Path(result["image"]).read_bytes() == picture
    finally:
        server.shutdown()
