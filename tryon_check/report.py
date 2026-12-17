"""The "what changed" video and the one-page HTML report (one file, no internet needed)."""
from __future__ import annotations

import base64
import html
import json

import cv2
import numpy as np

from .checks import VISIBLE, Frame
from .models import quiet
from .verdict import Check

ICON = {"pass": "✓", "look": "!", "fail": "✕", "skipped": "–"}
WORD = {"pass": "Pass", "look": "Take a look", "fail": "Fail", "skipped": "Skipped"}


def paint(after: np.ndarray, change: np.ndarray, zone: np.ndarray) -> np.ndarray:
    """The "after" picture in grey, with everything that should not have changed in red."""
    grey = cv2.cvtColor(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR).astype(np.float32) * 0.6
    heat = np.clip((change - VISIBLE * 0.7) / (VISIBLE * 1.6), 0, 1) * ~zone
    heat = (heat * 0.85)[..., None]
    out = (grey * (1 - heat) + np.array([40, 30, 255], np.float32) * heat).astype(np.uint8)
    edge = cv2.morphologyEx(zone.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    out[edge > 0] = (200, 200, 200)
    return out


class ChangeVideo:
    """Writes before | after | what changed, side by side, as a WebM that browsers can play."""

    def __init__(self, path, fps: float, height: int = 360):
        self.path, self.fps, self.height, self.out = str(path), max(1.0, fps), height, None

    def add(self, before, after, change, zone) -> np.ndarray:
        h = self.height
        w = max(2, round(h * after.shape[1] / after.shape[0] / 2) * 2)
        row = np.concatenate([cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA)
                              for x in (before, after, paint(after, change, zone))], 1)
        if self.out is None:
            with quiet():
                self.out = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"VP80"), self.fps, (row.shape[1], h))
            if not self.out.isOpened():
                raise RuntimeError(f"cannot write {self.path}")
        self.out.write(row)
        return row

    def close(self):
        if self.out is not None:
            self.out.release()


def _jpg(img) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode()


def _chart(c: Check) -> str:
    """One thin line over time, with the pass limit dashed. The hover readout is added in the page."""
    if len(c.series) < 2:
        return ""
    w, h, left, right, top, bottom = 320, 96, 4, 4, 8, 8
    t0, t1 = c.series[0][0], c.series[-1][0]
    vals = [v for _, v in c.series] + ([c.limit] if c.limit is not None else [])
    lo, hi = min(0.0, *vals), max(vals) * 1.08 or 1.0
    x = lambda t: left + (t - t0) / ((t1 - t0) or 1) * (w - left - right)  # noqa: E731
    y = lambda v: h - bottom - (v - lo) / ((hi - lo) or 1) * (h - top - bottom)  # noqa: E731
    pts = [[round(x(t), 1), round(y(v), 1), round(t, 2), round(v, 2)] for t, v in c.series]
    line = " ".join(f"{p[0]},{p[1]}" for p in pts)
    limit = f'<line class="limit" x1="{left}" x2="{w - right}" y1="{y(c.limit):.1f}" y2="{y(c.limit):.1f}"/>' if c.limit is not None else ""
    return (f'<svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(c.title)} over time" '
            f"data-points='{json.dumps(pts)}'>"
            f'<line class="base" x1="{left}" x2="{w - right}" y1="{h - bottom}" y2="{h - bottom}"/>{limit}'
            f'<polyline points="{line}"/><line class="cross" y1="{top}" y2="{h - bottom}"/><circle r="4"/></svg>'
            f'<p class="axis"><span>{html.escape(c.unit)}</span><output>dashed: pass limit</output></p>')


CSS = """
:root{--page:#f9f9f9;--card:#fff;--ink:#191919;--soft:#666;--rule:#e7e7e7;--base:#c2c2c2;--line:#257de0;
--pass:#0aac23;--look:#fbb315;--fail:#dc3c3d;color-scheme:light dark}
@media(prefers-color-scheme:dark){:root{--page:#0b0b0b;--card:#191919;--ink:#efefef;--soft:#9c9c9c;--rule:#303030;--base:#474747;--line:#338ced}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
main{max-width:1200px;margin:auto;padding:32px 20px 64px}
h1{font-size:32px;line-height:1.2;margin:0 0 4px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
.soft,.axis{color:var(--soft)}header p{margin:0 0 24px;overflow-wrap:anywhere}
.labels{display:grid;grid-template-columns:repeat(3,1fr);color:var(--soft);font-size:14px;margin:0 0 6px}
video,.still{display:block;width:100%;border-radius:8px;background:#000}
.checks{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:16px;margin:24px 0 40px}
.check{background:var(--card);border:1px solid var(--rule);border-radius:8px;padding:16px}
.check h2{font-size:16px;margin:0;font-weight:600}.big{font-size:34px;line-height:1.2;margin:8px 0 0}
.check .note{margin:2px 0 12px;min-height:3em;font-size:14px;color:var(--soft)}
.tag{display:inline-flex;gap:7px;align-items:center;font-size:14px;font-weight:500;white-space:nowrap}
.tag i{width:20px;height:20px;border-radius:50%;display:grid;place-items:center;color:#fff;font:700 12px/1 system-ui;background:var(--base)}
.tag.pass i{background:var(--pass)}.tag.look i{background:var(--look);color:#0b0b0b}.tag.fail i{background:var(--fail)}
h1 .tag{font-size:18px}.top{display:flex;justify-content:space-between;gap:8px;align-items:center}
.chart{display:block;width:100%;height:auto;touch-action:pan-y}.chart polyline{fill:none;stroke:var(--line);stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.base{stroke:var(--base)}.limit{stroke:var(--soft);stroke-width:1.5;stroke-dasharray:6 4}
.cross{stroke:var(--base);visibility:hidden}.chart circle{fill:var(--line);stroke:var(--card);stroke-width:2;visibility:hidden}
.on .cross,.on circle{visibility:visible}.axis{display:flex;justify-content:space-between;gap:8px;font-size:12px;margin:4px 0 0;white-space:nowrap;font-variant-numeric:tabular-nums}
h3{font-size:20px;margin:0 0 12px}figure{margin:0 0 20px}figcaption{font-size:14px;color:var(--soft);margin-top:6px}
.scroll{overflow-x:auto}table{border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
td,th{padding:4px 12px 4px 0;text-align:right;border-bottom:1px solid var(--rule);white-space:nowrap}summary{cursor:pointer;margin:32px 0 12px}
"""
JS = """
document.querySelectorAll('.chart').forEach(s=>{const p=JSON.parse(s.dataset.points),o=s.nextElementSibling.querySelector('output'),
rest=o.textContent,c=s.querySelector('circle'),l=s.querySelector('.cross');
s.addEventListener('pointermove',e=>{const r=s.getBoundingClientRect(),x=(e.clientX-r.left)/r.width*320;
const q=p.reduce((a,b)=>Math.abs(b[0]-x)<Math.abs(a[0]-x)?b:a);c.setAttribute('cx',q[0]);c.setAttribute('cy',q[1]);
l.setAttribute('x1',q[0]);l.setAttribute('x2',q[0]);s.classList.add('on');o.textContent=q[2]+' s: '+q[3]});
s.addEventListener('pointerleave',()=>{s.classList.remove('on');o.textContent=rest})});
"""


def _tag(status: str) -> str:
    return f'<span class="tag {status}"><i aria-hidden="true">{ICON[status]}</i>{WORD[status]}</span>'


def write_html(path, title: str, status: str, checks: list[Check], frames: list[Frame], worst: list, video: str | None, judge=None):
    """`worst` is a list of (time, side-by-side picture)."""
    e = html.escape
    cards = "".join(
        f'<section class="check"><div class="top"><h2>{e(c.title)}</h2>{_tag(c.status)}</div>'
        f'<p class="big">{e(c.value)}</p><p class="note">{e(c.note)}</p>{_chart(c)}</section>' for c in checks)
    labels = '<div class="labels"><span>Before</span><span>After</span><span>Should not have changed, but did</span></div>'
    hero = (f'<video src="{e(video)}" autoplay loop muted playsinline controls></video>' if video
            else f'<img class="still" src="{_jpg(worst[0][1])}" alt="Before, after and what changed">')
    moments = "" if not video else "<h3>Biggest changes outside the clothes</h3>" + "".join(
        f'<figure><img class="still" src="{_jpg(img)}" alt="Before, after and what changed at {t:.1f} seconds"><figcaption>{t:.1f} s</figcaption></figure>'
        for t, img in worst)
    opinion = "" if not judge else ("<h3>AI judge, out of 10</h3><p>" + ", ".join(f"{k} {judge[k]:.1f}" for k in ("garment", "person", "scene", "quality"))
                                    + "".join(f'<br><span class="soft">{e(n)}</span>' for n in judge["notes"] if n) + "</p>")
    num = lambda v, d=2: "" if v is None else f"{v:.{d}f}"  # noqa: E731
    rows = "".join(f"<tr><td>{f.time:.2f}</td><td>{num(f.same_face)}</td><td>{num(f.outside)}</td>"
                   f"<td>{num(f.clothes)}</td><td>{num(f.motion_before)}</td><td>{num(f.motion_after)}</td><td>{num(f.garment, 1)}</td></tr>" for f in frames)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(title)} · tryon-check</title><style>{CSS}</style></head><body><main>
<header><h1>Try-on check {_tag(status)}</h1><p class="soft">{e(title)}</p></header>
{labels}{hero}<div class="checks">{cards}</div>{opinion}{moments}
<details><summary>All numbers</summary><div class="scroll"><table><tr><th>Seconds</th><th>Face match</th><th>% changed outside</th>
<th>% clothes changed</th><th>Movement before</th><th>Movement after</th><th>Garment colour</th></tr>{rows}</table></div></details>
</main><script>{JS}</script></body></html>"""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(page)
