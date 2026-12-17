"""Optional: ask a vision model how well the garment matches. Off unless --judge is given.

Sends the garment photo and three before/after frames to the API you configure:
    OPENAI_API_KEY, OPENAI_BASE_URL (default https://api.openai.com/v1), TRYON_JUDGE_MODEL
"""
from __future__ import annotations

import base64
import json
import os
import urllib.request

import cv2

KEYS = ("garment", "person", "scene", "quality")
PROMPT = """You grade a virtual try-on. You get the garment photo, the original frame and the edited frame.
Give each a whole number from 0 (bad) to 10 (perfect):
- garment: do the clothes on the person match the garment photo (type, colour, pattern, details)?
- person: is it the same person (face, hair, skin tone)?
- scene: are the background, pose and lighting the same?
- quality: is the edited frame realistic, without smears, warping or broken hands?
Reply with JSON only: {"garment": n, "person": n, "scene": n, "quality": n, "note": "<at most 15 words>"}"""


def _picture(img, side=768) -> dict:
    s = side / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    data = base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]).decode()
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}}


def settings() -> tuple[str, str, str]:
    key, model = os.environ.get("OPENAI_API_KEY", ""), os.environ.get("TRYON_JUDGE_MODEL", "")
    if not key or not model:
        raise ValueError("--judge needs OPENAI_API_KEY and TRYON_JUDGE_MODEL to be set")
    return key, model, (os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")


def ask(garment, before, after) -> dict:
    key, model, base = settings()
    content = []
    for label, img in (("Garment photo:", garment), ("Original frame:", before), ("Edited frame:", after)):
        content += [{"type": "text", "text": label}, _picture(img)]
    body = {"model": model, "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": content}]}
    req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=120) as r:
        text = json.load(r)["choices"][0]["message"]["content"]
    got = json.loads(text[text.index("{"):text.rindex("}") + 1])
    return {k: float(got[k]) for k in KEYS} | {"note": str(got.get("note", ""))}
