# tryon-check

**Did the AI change the clothes, and nothing else?**

Give it the original video and the virtual try-on result. It tells you whether the person is still the same person, and shows in red everything that should not have changed but did.

![Two try-on results. Top: only the jacket changed. Bottom: the face and the whole stadium were redrawn, shown in red.](docs/good-and-bad.jpg)

*Left: original. Middle: try-on result. Right: what tryon-check sees. The white line marks the clothes, where changes are allowed.*

## Try it

Python 3.10 or newer. No GPU needed.

```bash
git clone https://github.com/originlabsim/tryon-check
cd tryon-check
pip install .
tryon-check examples/before.mp4 examples/good.mp4
tryon-check examples/before.jpg examples/bad.jpg
```

```
FAIL  Same person         0.37  This looks like a different person.
FAIL  Rest unchanged       30%  Changed: background 34%, skin 3%, hair 3%, face 1%.
skip  Steady video           -  Needs a video, not a single picture.
PASS  Clothes changed      84%  The clothes are different.
Report: tryon-report/report.html
```

Open `report.html` for the side-by-side video, the charts and the worst moments. `report.json` has every number.

The first run downloads three small models (54 MB). After that everything runs on your computer, and nothing is uploaded.

## What it checks

| Check | Question | How |
|---|---|---|
| Same person | Did the face change? | Compares the faces frame by frame |
| Rest unchanged | Did anything outside the clothes change? | Colour difference outside the clothes of both pictures, ignoring tiny shifts and compression |
| Steady video | Does it flicker, or get stuck? | Compares frame-to-frame movement with the original, on every frame |
| Clothes changed | Did the try-on do anything at all? | Colour difference inside the original clothes |
| Garment colours | Are the colours right? | Needs `--garment photo.jpg`; compares the main colours with the product photo |

Videos that start at slightly different times (up to 2 seconds) or are mirrored are lined up automatically. Different sizes and frame rates are fine.

## Options

```bash
tryon-check before.mp4 after.mp4 --garment shirt.jpg   # also check the garment's colours
tryon-check before.mp4 after.mp4 --strict              # exit code 1 on a fail, for automated tests
tryon-check before.mp4 after.mp4 --max-frames 60       # faster: check fewer frames
tryon-check before.mp4 after.mp4 --offset 0.7          # set the time shift yourself, in seconds
```

`--judge` also asks a vision model to score the garment, which covers pattern and shape. It **sends the garment photo and up to three pairs of frames** to the OpenAI-compatible API you set in `OPENAI_API_KEY`, `OPENAI_BASE_URL` and `TRYON_JUDGE_MODEL`.

## Limits

- The pass limits are a guide. They were set by hand on four results, all showing one AI-generated person. Check them against your own videos, and change them in [`verdict.py`](tryon_check/verdict.py).
- The garment check looks at colours only. A striped shirt that comes out plain in the same colours can pass.
- Mistakes **on** the clothes are not caught, such as hands that were not there before.
- One person, reasonably close to the camera, works best. The face must be at least 24 pixels wide, and only the largest face is compared.
- Face matching can be less accurate for some groups of people. Use the score to compare results, never to identify anyone.

## Models

| Model | Used for | Licence |
|---|---|---|
| [MediaPipe multiclass selfie segmentation](https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter) (Google) | Finding clothes, hair, face and skin | Apache-2.0 |
| [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (OpenCV Zoo) | Finding faces | MIT |
| [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) (OpenCV Zoo) | Comparing faces | Apache-2.0 |

They are downloaded from their publishers, not included here.

## Development

```bash
pip install -e .[dev]
pytest                    # everything
pytest -m "not models"    # fast tests only, no downloads
```

## Licence

Apache-2.0. Made by [Origin Labs](https://www.originlabs.im), who build [real-time virtual try-on](https://www.originlabs.im/virtual-try-on/) for online shops. The person in the examples is AI-generated.
