"""From per-frame numbers to four answers: pass, look, or fail.

The limits are a guide, set by hand on a small number of clips. Change them to suit your own videos.
"""
from __future__ import annotations

from dataclasses import dataclass

from .checks import Frame

LIMITS = {  # check: (pass up to / from, fail beyond)
    # Cosine similarity, higher is better. OpenCV calls 0.363 "the same person" for two unrelated photos.
    # Here both pictures show the same moment, so a real match scores far higher and the limit is stricter.
    "person": (0.60, 0.45),
    "outside": (2.0, 10.0),  # % of the picture outside the clothes
    "steady": (1.35, 1.8),  # movement compared with "before"
    "frozen": (0.65, 0.4),
    "clothes": 15.0,  # % of the original clothes that must have changed
    "garment": (24.0, 32.0),  # colour distance
}
ORDER = ["pass", "look", "fail"]


@dataclass
class Check:
    key: str
    title: str
    status: str  # pass, look, fail, or skipped
    value: str
    note: str
    series: list  # (time, number) for the chart
    unit: str = ""
    limit: float | None = None


def _mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def _grade(x, good, bad):
    if good > bad:  # higher is better
        return "pass" if x >= good else "fail" if x < bad else "look"
    return "pass" if x <= good else "fail" if x > bad else "look"


def judge_frames(frames: list[Frame], has_garment: bool) -> list[Check]:
    out = []

    sims = [(f.time, f.same_face) for f in frames if f.same_face is not None]
    lost = sum(f.face_lost for f in frames)
    seen = len(sims) + lost
    if not seen:
        out.append(Check("person", "Same person", "skipped", "–", "No face large enough to compare.", []))
    else:
        mean = _mean([s for _, s in sims]) or 0.0
        status = _grade(mean, *LIMITS["person"])
        note = "The face still matches." if status == "pass" else "The face has drifted." if status == "look" else "This looks like a different person."
        if lost > 0.1 * seen:
            status = "fail" if lost > 0.5 * seen else max(status, "look", key=ORDER.index)
            note = f"The face is missing in {100 * lost / seen:.0f}% of frames."
        out.append(Check("person", "Same person", status, f"{mean:.2f}", note, sims, "face match", LIMITS["person"][0]))

    mean = _mean([f.outside for f in frames])
    status = _grade(mean, *LIMITS["outside"])
    worst = {k: _mean([f.changed.get(k) for f in frames]) for k in ("background", "hair", "face", "skin")}
    worst = {k: v for k, v in worst.items() if v is not None}
    parts = ", ".join(f"{k} {v:.0f}%" for k, v in sorted(worst.items(), key=lambda x: -x[1]) if v >= 1)
    note = f"Changed: {parts}." if parts else "Only the clothes changed."
    out.append(Check("outside", "Rest unchanged", status, f"{mean:.1f}%" if mean < 10 else f"{mean:.0f}%", note,
                     [(f.time, f.outside) for f in frames], "% changed", LIMITS["outside"][0]))

    mb, ma = _mean([f.motion_before for f in frames]), _mean([f.motion_after for f in frames])
    if mb is None:
        out.append(Check("steady", "Steady video", "skipped", "–", "Needs a video, not a single picture.", []))
    else:
        # The small constant keeps camera noise in a still scene from looking like flicker.
        ratio = (ma + 0.5) / (mb + 0.5)
        series = [(f.time, (f.motion_after + 0.5) / (f.motion_before + 0.5)) for f in frames if f.motion_before is not None]
        status, note = _grade(ratio, *LIMITS["steady"]), "Moves like the original."
        if status != "pass":
            note = "Flickers more than the original."
        elif ratio < LIMITS["frozen"][0]:
            status, note = _grade(ratio, *LIMITS["frozen"]), "Moves less than the original: it may be stuck."
        out.append(Check("steady", "Steady video", status, f"{ratio:.2f}×", note, series, "movement", LIMITS["steady"][0]))

    series = [(f.time, f.clothes) for f in frames if f.clothes is not None]
    if not series:
        out.append(Check("clothes", "Clothes changed", "skipped", "–", "No clothes found in the original.", []))
    else:
        mean = _mean([v for _, v in series])
        status = "pass" if mean >= LIMITS["clothes"] else "look"
        note = "The clothes are different." if status == "pass" else "The clothes look the same as before."
        out.append(Check("clothes", "Clothes changed", status, f"{mean:.0f}%", note, series, "% changed", LIMITS["clothes"]))

    if has_garment:
        series = [(f.time, f.garment) for f in frames if f.garment is not None]
        mean = _mean([g for _, g in series])
        if mean is None:
            out.append(Check("garment", "Garment colours", "skipped", "–", "No clothes found to compare.", []))
        else:
            status = _grade(mean, *LIMITS["garment"])
            note = {"pass": "Close to the product photo.", "look": "Some way off the product photo.",
                    "fail": "Far from the product photo."}[status]
            out.append(Check("garment", "Garment colours", status, f"{mean:.0f}", note + " Pattern and shape are not checked.", series,
                             "colour distance", LIMITS["garment"][0]))
    return out


def overall(checks: list[Check]) -> str:
    return max((c.status for c in checks if c.status != "skipped"), key=ORDER.index, default="skipped")
