"""The native Hermes ``video_gen`` provider: Wan 2.1 on ComfyUI, text-to-video via a FLUX first frame.

Run:  python3 -m pytest tests -q   (no ComfyUI or Hermes needed)"""

import io
import json
import types
from pathlib import Path

import pytest

from conftest import load_package

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

CLIP = b"\x00\x00\x00\x18ftypmp42fake-clip"


def _png(width, height) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (200, 30, 30)).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture
def world(tmp_path, monkeypatch):
    """The plugin package with the ComfyUI network layer replaced by recorders."""
    monkeypatch.setenv("COMFYUI_URL", "http://nas:8188")
    monkeypatch.delenv("COMFYUI_VIDEO_TOOL_BUDGET", raising=False)
    saved = tmp_path / "saved"
    saved.mkdir()
    package = load_package(monkeypatch, saved)
    cc = package.cc
    w = types.SimpleNamespace(package=package, cc=cc, saved=saved, calls=[], uploads=[], blobs={})
    w.provider = package.ComfyUIVideoProvider()

    def txt2img(prompt, aspect, **kw):
        w.calls.append(("txt2img", prompt, aspect, kw))
        size = {"landscape": (1216, 832), "portrait": (832, 1216), "square": (1024, 1024)}[aspect]
        w.blobs["http://nas:8188/view?filename=frame.png"] = _png(*size)
        return "http://nas:8188/view?filename=frame.png", {"prompt_id": "t", "width": size[0], "height": size[1]}

    def upload(data, filename, **kw):
        w.uploads.append((data, filename))
        return f"coco_in/{filename}"

    def video(prompt, image_name, width, height, seconds, **kw):
        w.calls.append(("video", prompt, image_name, width, height, seconds, kw))
        w.blobs["http://nas:8188/view?filename=v.mp4"] = CLIP
        return "http://nas:8188/view?filename=v.mp4", {
            "prompt_id": "v", "model": kw.get("unet") or "wan.safetensors", "width": width,
            "height": height, "frames": cc.video_frames(seconds), "fps": cc.VIDEO_FPS,
            "seconds": float(round(seconds))}

    monkeypatch.setattr(cc, "job_txt2img", txt2img)
    monkeypatch.setattr(cc, "upload_image", upload)
    monkeypatch.setattr(cc, "job_video_from_image", video)
    monkeypatch.setattr(cc, "fetch", lambda url, **kw: w.blobs[url])
    return w


def _video_call(w):
    return next(c for c in w.calls if c[0] == "video")


def test_the_provider_says_what_it_can_do(world):
    p = world.provider
    caps = p.capabilities()
    assert p.name == "comfyui"
    assert caps["modalities"] == ["text", "image"]
    assert (caps["min_duration"], caps["max_duration"]) == (1, 5)
    assert caps["resolutions"] == ["480p"]
    assert {"16:9", "9:16", "1:1"} <= set(caps["aspect_ratios"])
    assert caps["supports_seed"] and caps["supports_negative_prompt"]
    assert not caps["supports_upscale"] and not caps["supports_audio"]
    assert caps["max_reference_images"] == 0
    assert p.default_model() == world.cc.DEFAULT_VIDEO_UNET
    assert [m["id"] for m in p.list_models()] == [world.cc.DEFAULT_VIDEO_UNET]
    assert p.get_setup_schema()["env_vars"][0]["key"] == "COMFYUI_URL"


def test_availability_is_a_config_check_and_never_touches_the_network(world, monkeypatch):
    def no_network(*a, **k):
        raise AssertionError("is_available must not call ComfyUI")

    monkeypatch.setattr(world.cc, "http_json", no_network)
    assert world.provider.is_available() is True
    monkeypatch.setattr(world.cc, "base_url", lambda: "")
    assert world.provider.is_available() is False


def test_an_image_is_animated_in_the_shape_of_the_picture(world, tmp_path):
    pic = tmp_path / "wide.png"
    pic.write_bytes(_png(1216, 832))
    result = world.provider.generate("the cube turns slowly", image_url=str(pic), duration=2)
    assert result["success"] is True, result.get("error")
    assert Path(result["video"]).read_bytes() == CLIP and Path(result["video"]).suffix == ".mp4"
    assert result["modality"] == "image" and result["provider"] == "comfyui"
    assert result["aspect_ratio"] == "16:9" and result["duration"] == 2
    assert [c[0] for c in world.calls] == ["video"]          # no first frame is drawn
    _, prompt, image_name, width, height, seconds, _kw = _video_call(world)
    assert (prompt, width, height, seconds) == ("the cube turns slowly", 832, 480, 2)
    assert image_name == "coco_in/" + world.uploads[0][1] and world.uploads[0][0] == pic.read_bytes()


def test_a_data_url_is_a_valid_source(world):
    import base64
    url = "data:image/png;base64," + base64.b64encode(_png(480, 900)).decode()
    result = world.provider.generate("slow zoom", image_url=url, duration=1)
    assert result["success"] is True, result.get("error")
    assert _video_call(world)[3:5] == (480, 832) and result["aspect_ratio"] == "9:16"


def test_text_to_video_draws_a_first_frame_then_animates_it(world):
    result = world.provider.generate("a red cube on a white table, slowly rotating", duration=3,
                                     aspect_ratio="16:9")
    assert result["success"] is True, result.get("error")
    assert [c[0] for c in world.calls] == ["txt2img", "video"]
    assert world.calls[0][2] == "landscape"
    frame_png, _name = world.uploads[0]
    assert frame_png == world.blobs["http://nas:8188/view?filename=frame.png"]
    assert _video_call(world)[3:5] == (832, 480) and _video_call(world)[5] == 3
    assert result["modality"] == "text" and result["duration"] == 3


@pytest.mark.parametrize("ratio, shape, bucket", [
    ("9:16", "portrait", (480, 832)), ("1:1", "square", (480, 480)),
    ("3:4", "portrait", (480, 832)), ("21:9", "landscape", (832, 480)),
    ("nonsense", "landscape", (832, 480)),
])
def test_text_to_video_follows_the_requested_aspect_ratio(world, ratio, shape, bucket):
    result = world.provider.generate("a lighthouse in a storm", aspect_ratio=ratio)
    assert result["success"] is True, result.get("error")
    assert world.calls[0][2] == shape and _video_call(world)[3:5] == bucket


def test_duration_defaults_to_two_seconds_and_is_clamped(world, tmp_path):
    for given, used in ((None, 2), (99, 5), (0, 1), (-4, 1), ("3", 3), ("junk", 2)):
        world.calls.clear()
        result = world.provider.generate("a flag waves", duration=given)
        assert result["success"] is True, (given, result.get("error"))
        assert _video_call(world)[5] == used, given
        assert result["duration"] == used


def test_seed_negative_prompt_and_model_reach_the_clip_job(world, tmp_path):
    world.provider.generate("a flag waves", seed=11, negative_prompt="people", model="wan_custom.safetensors")
    kw = _video_call(world)[6]
    assert kw["seed"] == 11 and kw["unet"] == "wan_custom.safetensors"
    assert kw["negative"].startswith(world.cc.VIDEO_NEGATIVE) and kw["negative"].endswith("people")
    assert world.calls[0][3]["negative"] == "people"          # the first frame avoids it too
    world.calls.clear()
    world.provider.generate("a flag waves")
    assert _video_call(world)[6]["negative"] == world.cc.VIDEO_NEGATIVE


def test_unknown_options_are_ignored(world):
    result = world.provider.generate("a flag waves", reference_image_urls=["x.png"], audio=True,
                                     resolution="1080p", upscale=True, surprise=1)
    assert result["success"] is True, result.get("error")


def test_the_clip_job_gets_a_deadline_under_hermes_tool_limit(world, monkeypatch):
    world.provider.generate("a flag waves")
    timeout = _video_call(world)[6]["timeout"]
    assert 300 < timeout <= 400                                # Hermes abandons a tool call at 420 s
    monkeypatch.setenv("COMFYUI_VIDEO_TIMEOUT", "120")
    world.calls.clear()
    world.provider.generate("a flag waves")
    assert _video_call(world)[6]["timeout"] <= 120


def test_failures_come_back_as_errors(world, monkeypatch, tmp_path):
    cc = world.cc
    result = world.provider.generate("   ")
    assert result["success"] is False and result["error_type"] == "invalid_request"

    def boom(*a, **k):
        raise cc.ComfyError("Timed out after 400s", "timeout")

    monkeypatch.setattr(cc, "job_video_from_image", boom)
    result = world.provider.generate("a flag waves")
    assert result["success"] is False and result["error_type"] == "timeout"
    assert result["provider"] == "comfyui" and result["prompt"] == "a flag waves"

    result = world.provider.generate("a flag waves", image_url=str(tmp_path / "missing.png"))
    assert result["success"] is False and result["error_type"] == "invalid_input"

    monkeypatch.setattr(cc, "base_url", lambda: "")
    result = world.provider.generate("a flag waves")
    assert result["success"] is False and result["error_type"] == "not_configured"


def test_a_clip_that_cannot_be_downloaded_is_an_error(world, monkeypatch):
    def gone(url, **kw):
        raise OSError("connection reset")

    monkeypatch.setattr(world.cc, "fetch", gone)
    pic = world.saved / "p.png"
    pic.write_bytes(_png(64, 64))
    result = world.provider.generate("a flag waves", image_url=str(pic))
    assert result["success"] is False and "download" in result["error"].lower()


def test_register_adds_the_video_provider_and_no_video_tool(world):
    seen = {"image": [], "video": [], "tools": []}
    ctx = types.SimpleNamespace(
        register_image_gen_provider=lambda p: seen["image"].append(p.name),
        register_video_gen_provider=lambda p: seen["video"].append(p.name),
        register_tool=lambda **kw: seen["tools"].append(kw["name"]),
        register_cli_command=lambda **kw: None,
        register_skill=lambda *a, **k: None)
    world.package.register(ctx)
    assert seen["image"] == ["comfyui"] and seen["video"] == ["comfyui"]
    assert "image_to_video" not in seen["tools"]
    assert {"image_inpaint", "image_remove_background", "image_upscale"} <= set(seen["tools"])


def test_the_clip_job_builds_the_wan_graph_with_the_negative(monkeypatch):
    import comfy_client as flat
    seen = {}
    monkeypatch.setenv("COMFYUI_URL", "http://nas:8188")
    monkeypatch.setattr(flat, "run_workflow", lambda wf, *, timeout=None: (
        seen.update(wf=wf, timeout=timeout) or "pid",
        {"outputs": {"13": {"images": [{"filename": "v.mp4", "subfolder": "video", "type": "output"}]}}}))
    view, extra = flat.job_video_from_image("it turns", "coco_in/f.png", 480, 480, 2, seed=3,
                                            negative="people", unet="wan_custom.safetensors", timeout=123)
    assert "v.mp4" in view and seen["timeout"] == 123 and extra["model"] == "wan_custom.safetensors"
    nodes = list(seen["wf"].values())
    assert any(n["class_type"] == "UNETLoader" and n["inputs"]["unet_name"] == "wan_custom.safetensors" for n in nodes)
    assert any(n["class_type"] == "CLIPTextEncode" and n["inputs"]["text"].endswith("people") for n in nodes)
    assert any(n["class_type"] == "WanImageToVideo" and n["inputs"]["length"] == 33 for n in nodes)


# --- the source image comes from the agent: bound it and prove it is a picture before it leaves the box ---

def test_a_source_that_is_not_an_image_is_refused_before_upload(world, tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("TOKEN=do-not-upload")
    result = world.provider.generate("a flag waves", image_url=str(notes))
    assert result["success"] is False and result["error_type"] == "invalid_input"
    assert world.uploads == [] and "do-not-upload" not in json.dumps(result)


def test_an_oversized_source_is_refused_before_upload(world, tmp_path, monkeypatch):
    pic = tmp_path / "big.png"
    pic.write_bytes(_png(64, 64))
    monkeypatch.setattr(world.cc, "MAX_SOURCE_BYTES", 10)
    result = world.provider.generate("a flag waves", image_url=str(pic))
    assert result["success"] is False and result["error_type"] == "invalid_input"
    assert world.uploads == []


def test_read_image_source_stops_at_the_cap(tmp_path):
    import base64
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import comfy_client as flat

    path = tmp_path / "a.bin"
    path.write_bytes(b"x" * 20)
    data_url = "data:image/png;base64," + base64.b64encode(b"x" * 20).decode()

    class Big(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b"x" * 20)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Big)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        for src in (str(path), data_url, f"http://127.0.0.1:{server.server_port}/a.png"):
            with pytest.raises(flat.ComfyError) as err:
                flat.read_image_source(src, max_bytes=10)
            assert err.value.error_type == "invalid_input", src
        assert flat.read_image_source(str(path), max_bytes=20)[0] == b"x" * 20
    finally:
        server.shutdown()


def test_the_cap_holds_when_the_file_size_lies(tmp_path, monkeypatch):
    """A file can grow after the size check, or report 0 (procfs-style): the read itself is bounded."""
    import os

    import comfy_client as flat

    path = tmp_path / "grows.bin"
    path.write_bytes(b"x" * 20)
    real = os.stat(path)
    liar = os.stat_result((real.st_mode, real.st_ino, real.st_dev, real.st_nlink, real.st_uid,
                           real.st_gid, 0, int(real.st_atime), int(real.st_mtime), int(real.st_ctime)))
    monkeypatch.setattr(flat.Path, "stat", lambda self, **kw: liar)
    with pytest.raises(flat.ComfyError) as err:
        flat.read_image_source(str(path), max_bytes=10)
    assert err.value.error_type == "invalid_input"
