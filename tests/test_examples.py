"""Whole runs on the example files. Needs the models; skip with: pytest -m "not models"."""
import json
from pathlib import Path

import pytest

from tryon_check.cli import main

EX = Path(__file__).parent.parent / "examples"
pytestmark = pytest.mark.models


def run(tmp_path, before, after, *more):
    code = main([str(EX / before), str(EX / after), "--out", str(tmp_path), *more])
    data = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    return code, data["result"], {k: v["status"] for k, v in data["checks"].items()}


def test_good_video_passes(tmp_path):
    code, result, _ = run(tmp_path, "before.mp4", "good.mp4", "--max-frames", "12", "--strict")
    assert (code, result) == (0, "pass")
    assert (tmp_path / "changes.webm").stat().st_size > 10_000
    assert "changes.webm" in (tmp_path / "report.html").read_text(encoding="utf-8")


def test_bad_picture_fails(tmp_path):
    code, result, checks = run(tmp_path, "before.jpg", "bad.jpg", "--strict")
    assert (code, result) == (1, "fail")
    assert checks["person"] == checks["outside"] == "fail" and checks["steady"] == "skipped"
    assert (tmp_path / "changes.png").exists() and not (tmp_path / "changes.webm").exists()


def test_unedited_picture_does_not_pass(tmp_path):
    _, result, checks = run(tmp_path, "before.jpg", "before.jpg")
    assert result == "look" and checks["clothes"] == "look"


def test_wrong_garment_photo_does_not_pass(tmp_path):
    # The result wears a navy jacket; bad.jpg shows a red and black one.
    _, _, checks = run(tmp_path, "before.jpg", "good.jpg", "--garment", str(EX / "bad.jpg"))
    assert checks["garment"] != "pass"
    _, _, checks = run(tmp_path, "before.jpg", "good.jpg", "--garment", str(EX / "good.jpg"))
    assert checks["garment"] == "pass"


def test_missing_file_is_a_clear_error(tmp_path, capsys):
    assert main(["nope.mp4", "nope2.mp4", "--out", str(tmp_path)]) == 2
    assert "no such file: nope.mp4" in capsys.readouterr().err
