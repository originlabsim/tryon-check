"""Fast tests: no model downloads, made-up pictures only."""
import http.server
import json
import threading

import cv2
import numpy as np
import pytest

from tryon_check import judge, models
from tryon_check.checks import (Frame, Motion, VISIBLE, change_map, clothes, clothes_zone, garment_mask, palette,
                                palette_distance)
from tryon_check.verdict import judge_frames, overall
from tryon_check.video import Clip, find_sync, fit, read_image

RNG = np.random.default_rng(1)


def scene(w=640, h=360, seed=1):
    small = np.random.default_rng(seed).integers(30, 220, (9, 16, 3), np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def write(path, frames, fps=16):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, frames[0].shape[1::-1])
    for f in frames:
        out.write(f)
    out.release()
    return path


def moving(n=80):
    """A block crossing a fixed scene."""
    out = []
    for i in range(n):
        f = scene(320, 180)
        x = 10 + i * 3
        f[60:120, x:x + 40] = (20, 20, 240)
        out.append(f)
    return out


# ---- what changed

def test_same_picture_has_no_change():
    assert change_map(scene(), scene()).max() < 0.5


def test_small_shift_noise_and_compression_are_ignored():
    a = scene()
    b = np.roll(a, 2, axis=1)
    b = np.clip(b + RNG.normal(0, 3, b.shape), 0, 255).astype(np.uint8)
    b = cv2.imdecode(cv2.imencode(".jpg", b, [cv2.IMWRITE_JPEG_QUALITY, 70])[1], 1)
    assert (change_map(a, b)[:, 10:-10] > VISIBLE).mean() < 0.005


def test_repainted_area_is_found_where_it_is():
    a, b = scene(), scene()
    b[100:200, 300:420] = (0, 0, 255)
    bad = change_map(a, b) > VISIBLE
    assert bad[110:190, 310:410].mean() > 0.95
    bad[85:215, 285:435] = False
    assert not bad.any()


def test_clothes_zone_covers_both_garments_and_drops_specks():
    before, after = (np.zeros((360, 640), np.uint8) for _ in range(2))
    before[200:360, 200:400] = models.CLOTHES
    after[200:300, 200:440] = models.CLOTHES
    after[20:26, 20:26] = models.CLOTHES
    zone = clothes_zone(before, after)
    assert zone[350, 300] and zone[250, 430] and not zone[23, 23] and not zone[100, 300]
    assert not clothes(np.zeros((20, 20), np.uint8)).any()


# ---- garment colour

def test_palette_distance_orders_colours():
    full = np.ones((100, 100), bool)
    solid = lambda c: palette(np.full((100, 100, 3), c, np.uint8) + RNG.integers(0, 6, (100, 100, 3), np.uint8), full)  # noqa: E731
    navy, navy2, red = solid((80, 40, 20)), solid((95, 50, 28)), solid((30, 30, 200))
    assert palette_distance(navy, navy2) < 8 < 40 < palette_distance(navy, red)


def test_garment_mask_keeps_white_parts_inside():
    photo = np.full((200, 200, 3), 255, np.uint8)
    photo[40:160, 40:160] = (20, 20, 180)
    photo[90:110, 60:140] = 255
    mask = garment_mask(photo)
    assert mask[100, 100] and mask[50, 50] and not mask[5, 5]


def test_garment_mask_uses_transparency():
    photo = np.zeros((50, 50, 4), np.uint8)
    photo[10:40, 10:40, 3] = 255
    assert garment_mask(photo).sum() == 900


# ---- movement

def test_flicker_on_every_frame_is_seen_whatever_the_sampling():
    still = scene(320, 180)
    m = Motion((320, 180))
    m.protect(np.zeros((180, 320), bool))
    for i in range(17):
        m.add(still, np.clip(still.astype(int) + (25 if i % 8 == 0 else 0), 0, 255).astype(np.uint8))
    before, after = m.take()
    assert before == 0 and after > 3
    assert m.take() == (None, None)


# ---- lining the videos up

def test_finds_the_time_shift(tmp_path):
    frames = moving()
    b, a = write(tmp_path / "b.mp4", frames), write(tmp_path / "a.mp4", frames[12:])
    sync = find_sync(Clip(b), Clip(a))
    assert sync.offset == pytest.approx(12 / 16, abs=0.07) and not sync.mirror


def test_finds_mirroring_and_leaves_matching_videos_alone(tmp_path):
    frames = moving()
    b = write(tmp_path / "b.mp4", frames)
    flipped = write(tmp_path / "m.mp4", [cv2.flip(f, 1) for f in frames])
    assert find_sync(Clip(b), Clip(flipped)).mirror
    same = find_sync(Clip(b), Clip(b))
    assert same.offset == 0 and not same.mirror


def test_fit_crops_the_middle():
    img = np.zeros((100, 400, 3), np.uint8)
    img[:, 150:250] = 255
    assert fit(img, (50, 50)).min() > 250


def test_clip_reads_in_order_and_stops(tmp_path):
    frames = [np.full((90, 160, 3), i * 20, np.uint8) for i in range(10)]
    c = Clip(write(tmp_path / "v.mp4", frames))
    assert abs(int(c.at(7).mean()) - 140) < 6 and abs(int(c.at(2).mean()) - 40) < 6
    assert c.at(50) is None


def test_non_ascii_path_and_bad_files(tmp_path):
    p = tmp_path / "シャツ.png"
    p.write_bytes(cv2.imencode(".png", scene(40, 30))[1].tobytes())
    assert read_image(p).shape == (30, 40, 3)
    with pytest.raises(FileNotFoundError):
        Clip(tmp_path / "none.mp4")
    (tmp_path / "bad.mp4").write_bytes(b"not a video")
    with pytest.raises(ValueError):
        Clip(tmp_path / "bad.mp4")


# ---- verdicts

def frames(**k):
    base = dict(same_face=0.9, clothes=80.0, outside=0.1, changed={"background": 0.1}, motion_before=2.0, motion_after=2.0, garment=10.0)
    return [Frame(i / 10, **(base | k)) for i in range(10)]


@pytest.mark.parametrize("change,key,want", [
    ({}, "person", "pass"), ({"same_face": 0.5}, "person", "look"), ({"same_face": 0.1}, "person", "fail"),
    ({"same_face": None, "face_lost": True}, "person", "fail"), ({"same_face": None}, "person", "skipped"),
    ({"outside": 5.0}, "outside", "look"), ({"outside": 40.0}, "outside", "fail"),
    ({"motion_after": 8.0}, "steady", "fail"), ({"motion_after": 0.0}, "steady", "fail"),
    ({"motion_before": None, "motion_after": None}, "steady", "skipped"),
    ({"clothes": 3.0}, "clothes", "look"), ({"clothes": None}, "clothes", "skipped"),
    ({"garment": 28.0}, "garment", "look"), ({"garment": 60.0}, "garment", "fail"), ({"garment": None}, "garment", "skipped"),
])
def test_verdicts(change, key, want):
    checks = {c.key: c for c in judge_frames(frames(**change), True)}
    assert checks[key].status == want
    assert overall(list(checks.values())) == (want if want != "skipped" else "pass")


def test_garment_check_only_with_a_photo():
    assert "garment" not in {c.key for c in judge_frames(frames(), False)}


# ---- optional judge, against a local stand-in server

def test_judge_request_and_reply(monkeypatch):
    seen = {}

    class Api(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"], seen["auth"] = self.path, self.headers["Authorization"]
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text = 'Here you are: {"garment": 8, "person": 9, "scene": 10, "quality": 7, "note": "good"}'
            data = json.dumps({"choices": [{"message": {"content": text}}]}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Api)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("TRYON_JUDGE_MODEL", "m")
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1/")
    got = judge.ask(scene(), scene(), scene())
    server.shutdown()
    assert got == {"garment": 8, "person": 9, "scene": 10, "quality": 7, "note": "good"}
    assert seen["path"] == "/v1/chat/completions" and seen["auth"] == "Bearer k"
    assert sum(p["type"] == "image_url" for p in seen["body"]["messages"][1]["content"]) == 3


def test_judge_needs_settings(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError):
        judge.settings()
