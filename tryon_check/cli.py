"""tryon-check before.mp4 after.mp4 [--garment shirt.jpg]"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import cv2

from . import __version__, judge, report
from .checks import analyse
from .verdict import judge_frames, overall
from .video import Clip, Sync, read_image

MARK = {"pass": "PASS", "look": "LOOK", "fail": "FAIL", "skipped": "skip"}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("tryon-check", description="Did the AI change the clothes and nothing else?")
    p.add_argument("before", help="the original video or picture")
    p.add_argument("after", help="the try-on result")
    p.add_argument("--garment", help="product photo of the garment, to check its colours")
    p.add_argument("--out", default="tryon-report", help="folder for the report (default: tryon-report)")
    p.add_argument("--max-frames", type=int, default=240, help="frames to check, spread over the video (default: 240)")
    p.add_argument("--offset", type=float, help="seconds the result runs ahead of the original (default: found automatically)")
    p.add_argument("--mirror", action="store_true", help="the result is mirrored (found automatically unless --offset is given)")
    p.add_argument("--judge", action="store_true", help="also ask a vision model; sends frames to the API you configure")
    p.add_argument("--strict", action="store_true", help="exit with code 1 when a check fails, for use in tests")
    p.add_argument("--version", action="version", version=__version__)
    return p


def run(a) -> int:
    if a.judge:
        if not a.garment:
            raise ValueError("--judge needs --garment")
        judge.settings()
    before, after = Clip(a.before), Clip(a.after)
    garment = read_image(a.garment, cv2.IMREAD_UNCHANGED) if a.garment else None
    if garment is not None and garment.ndim == 2:
        garment = cv2.cvtColor(garment, cv2.COLOR_GRAY2BGR)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    max_frames = max(1, a.max_frames)
    step = max(1, -(-after.count // max_frames))
    total = -(-max(1, after.count) // step)
    sync = None if a.offset is None and not a.mirror else Sync(a.offset or 0.0, a.mirror)
    moving = after.count > 1
    clip = report.ChangeVideo(out / "changes.webm", after.fps / step)
    moments, asked = [], []
    wanted = {round(total * x) for x in (0.2, 0.5, 0.8)} if moving else {0}

    def on_frame(i, b, f, change, zone):
        row = clip.add(b, f, change, zone)
        moments.append((float((change * ~zone > 10).mean()), i, row if i % max(1, total // 30) == 0 else None))
        if a.judge and i in wanted:
            asked.append((b, f))
        if sys.stderr.isatty():
            print(f"\rchecking {i + 1}/{total}", end="", file=sys.stderr)

    try:
        frames, sync = analyse(before, after, garment, sync, max_frames, on_frame)
    finally:
        clip.close()
        if sys.stderr.isatty():
            print("\r" + " " * 30 + "\r", end="", file=sys.stderr)
    if not moving:
        (out / "changes.webm").unlink(missing_ok=True)
        cv2.imwrite(str(out / "changes.png"), moments[0][2])

    checks = judge_frames(frames, garment is not None)
    status = overall(checks)
    # The worst moment of each third of the video, so they do not all show the same second.
    kept = [m for m in moments if m[2] is not None]
    thirds = [kept[len(kept) * k // 3:len(kept) * (k + 1) // 3] for k in range(3)]
    worst = [(frames[i].time, row) for _, i, row in (max(t, key=lambda m: m[0]) for t in thirds if t)]

    opinion = None
    if asked:
        photo = garment[..., :3]
        got = [judge.ask(photo, b, f) for b, f in asked]
        opinion = {k: sum(g[k] for g in got) / len(got) for k in judge.KEYS} | {"notes": [g["note"] for g in got]}

    title = f"{before.path.name} → {after.path.name}"
    report.write_html(out / "report.html", title, status, checks, frames, worst, "changes.webm" if moving else None, opinion)
    data = {"version": __version__, "before": before.path.name, "after": after.path.name, "result": status,
            "offset_s": round(sync.offset, 3), "mirrored": sync.mirror,
            "checks": {c.key: {"status": c.status, "value": c.value, "note": c.note} for c in checks},
            "judge": opinion, "frames": [asdict(f) for f in frames]}
    (out / "report.json").write_text(json.dumps(data, indent=1), encoding="utf-8")

    for c in checks:
        print(f"{MARK[c.status]}  {c.title:<17}{c.value.replace('–', '-').replace('×', 'x'):>7}  {c.note}")
    if opinion:
        print("AI judge, out of 10: " + ", ".join(f"{k} {opinion[k]:.1f}" for k in judge.KEYS))
    if sync.offset or sync.mirror:
        print(f"Lined up the videos: {sync.offset:+.2f} s{', mirrored' if sync.mirror else ''}")
    if moving and len(frames) < total * 0.9:
        print(f"Note: only {len(frames)} of {total} frames overlap in time")
    print(f"Report: {out / 'report.html'}")
    return 1 if a.strict and status == "fail" else 0


def main(argv=None) -> int:
    try:
        return run(parser().parse_args(argv))
    except (ValueError, OSError, RuntimeError) as err:
        print(f"tryon-check: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
