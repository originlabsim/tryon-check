"""The three small models the checks use. All run on the CPU.

They are downloaded on first use from their publishers, checked against a fixed SHA-256, and kept
in ~/.cache/tryon-check (or $TRYON_CHECK_MODELS).
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
FILES = {
    "selfie_multiclass_256x256.tflite": (
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/"
        "float32/latest/selfie_multiclass_256x256.tflite",
        "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"),
    "face_detection_yunet_2023mar.onnx": (
        ZOO + "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    "face_recognition_sface_2021dec.onnx": (
        ZOO + "face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
}


@contextlib.contextmanager
def quiet():
    """Hide what the native libraries print to stderr while they start up."""
    sys.stderr.flush()
    keep, null = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 2)
        yield
    finally:
        os.dup2(keep, 2)
        os.close(keep)
        os.close(null)


# Classes of the segmentation model.
BACKGROUND, HAIR, SKIN, FACE, CLOTHES, OTHER = range(6)


def model_dir() -> Path:
    return Path(os.environ.get("TRYON_CHECK_MODELS") or Path.home() / ".cache" / "tryon-check")


def model_path(name: str) -> str:
    """Path to a model file, downloading and verifying it when it is not there yet."""
    url, sha = FILES[name]
    path = model_dir() / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {name} ...", file=sys.stderr)
        with urllib.request.urlopen(url, timeout=120) as r:
            data = r.read()
        got = hashlib.sha256(data).hexdigest()
        if got != sha:
            raise RuntimeError(f"{name}: the download does not match the expected file (sha256 {got})")
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(path)
    return str(path)


class Segmenter:
    """Labels every pixel as background, hair, body skin, face, clothes or other."""

    def __init__(self):
        from ai_edge_litert.interpreter import Interpreter

        path = model_path("selfie_multiclass_256x256.tflite")
        with quiet():
            self.net = Interpreter(path, num_threads=os.cpu_count() or 4)
            self.net.allocate_tensors()
        self.i = self.net.get_input_details()[0]["index"]
        self.o = self.net.get_output_details()[0]["index"]

    def __call__(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        x = cv2.cvtColor(cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        self.net.set_tensor(self.i, (x.astype(np.float32) / 255)[None])
        self.net.invoke()
        scores = np.array(self.net.get_tensor(self.o)[0])  # copy: the buffer is reused
        # Enlarge the scores, not the labels, so region edges stay smooth.
        big = [cv2.resize(scores[..., c], (w, h), interpolation=cv2.INTER_LINEAR) for c in range(6)]
        return np.argmax(np.stack(big), axis=0).astype(np.uint8)


class Faces:
    """Finds faces and turns each into a feature that can be compared between pictures."""

    def __init__(self):
        det, rec = model_path("face_detection_yunet_2023mar.onnx"), model_path("face_recognition_sface_2021dec.onnx")
        with quiet():
            self.det = cv2.FaceDetectorYN.create(det, "", (320, 320), 0.6, 0.3, 500)
            self.rec = cv2.FaceRecognizerSF.create(rec, "")

    def find(self, img: np.ndarray) -> list[np.ndarray]:
        """Faces in the picture, largest first."""
        self.det.setInputSize((img.shape[1], img.shape[0]))
        found = self.det.detect(img)[1]
        return [] if found is None else sorted(found, key=lambda f: -f[2] * f[3])

    def similarity(self, img_a, face_a, img_b, face_b) -> float:
        fa = self.rec.feature(self.rec.alignCrop(img_a, face_a)).copy()
        fb = self.rec.feature(self.rec.alignCrop(img_b, face_b)).copy()
        return float(self.rec.match(fa, fb, cv2.FaceRecognizerSF_FR_COSINE))
