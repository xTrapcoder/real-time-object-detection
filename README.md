# Real-Time Object Detection App

A computer vision app that detects objects in images, video, and a live
webcam feed using a pretrained YOLO11 model — labeled bounding boxes,
class names, and confidence scores, no training required.

Two ways to run it:

| Mode | File | Where it runs | Input |
|---|---|---|---|
| Local real-time | `webcam_app.py` | Your machine | Live webcam |
| Web demo | `app.py` | Hugging Face Spaces (or locally) | Uploaded image/video |

## What it does

- Loads a pretrained **YOLO11n** model from Ultralytics (auto-downloaded,
  no training).
- **Local mode** (`webcam_app.py`): opens your webcam with OpenCV and
  shows live annotated video — boxes, class labels, confidence scores,
  and an FPS counter — in a window.
- **Web demo mode** (`app.py`): a Gradio app where you upload an image or
  a short video, adjust a confidence-threshold slider, and get back the
  annotated result plus a plain-text summary (e.g. `"3 person, 1 dog"`).
- Handles common failure cases without crashing: no objects detected, a
  corrupt/unsupported file, a webcam that won't open.

## Project structure

```
realtime-object-detection/
├── detector/
│   ├── __init__.py
│   └── core.py          # shared: model loading, inference, annotation
├── webcam_app.py         # local real-time webcam mode (run on your machine)
├── app.py                # Gradio web demo (Hugging Face Spaces entrypoint)
├── requirements.txt
├── .gitignore
└── README.md
```

`detector/core.py` is the single place that knows how to load the model,
run inference, and draw results. Both entry points import from it instead
of duplicating that logic — see the inline comments in that file for the
full reasoning.

## Setup

Requires **Python 3.11+**.

```bash
git clone <your-repo-url>
cd realtime-object-detection
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

No manual model download needed — the first time either app runs,
Ultralytics downloads `yolo11n.pt` automatically and caches it locally.

## Running locally

### Local real-time webcam mode

```bash
python webcam_app.py
```

- Press `q` in the video window to quit.
- Optional flags: `--camera-index 1` (if you have multiple cameras),
  `--confidence 0.4` (raise/lower the detection threshold).
- If the webcam fails to open, you'll get a clear error message with
  troubleshooting steps instead of a crash.

### Web demo (Gradio) — run locally before deploying

```bash
python app.py
```

Open the printed `http://127.0.0.1:7860` URL in a browser. Upload an
image or video, adjust the confidence slider, and click **Detect
Objects**.

## Deploying to Hugging Face Spaces

Hugging Face Spaces' **Gradio SDK** expects two things in the repo root:
an `app.py` that defines a module-level Gradio app object (this project's
`app.py` defines `demo = build_interface()` at import time, which is
exactly that contract), and a `requirements.txt` listing dependencies to
install in the Space's container before running it.

Steps:

1. Go to [huggingface.co/new-space](https://huggingface.co/new-space).
2. Pick a name, set **SDK** to **Gradio**, and choose the **free CPU**
   hardware tier (this app is CPU-only by design — no GPU needed).
3. Either:
   - **Push with git**: add the Space as a git remote and push.
     ```bash
     git remote add space https://huggingface.co/spaces/<your-username>/<space-name>
     git push space main
     ```
   - **Or upload via the web UI**: drag in `app.py`, `detector/core.py`,
     `detector/__init__.py`, and `requirements.txt` (keep the `detector/`
     folder structure intact — `app.py` imports from it).
4. The Space builds automatically: it installs `requirements.txt`, then
   runs `app.py`. On first launch, the YOLO11n weights download (a few MB)
   — this happens once and is cached in the Space's storage.
5. Once the build finishes, your demo is live at
   `https://huggingface.co/spaces/<your-username>/<space-name>`.

**Do not** upload `webcam_app.py`'s usage to the Space — it's meant for
local use only. The Space only needs `app.py` and the `detector/` package.

### Why the deployed demo uses uploads, not live webcam

Gradio *can* stream a browser's webcam to a server, but on Hugging Face's
free CPU tier that round-trip (browser → server → YOLO inference → server
→ browser, repeated many times a second) is far too slow to feel
real-time, and free Spaces also enforce compute/request limits that a
continuous video stream would burn through quickly. Upload-and-process is
the reliable way to demo the model in a hosted setting. True frame-by-frame
real-time detection is what `webcam_app.py` is for, running locally where
there's no network round-trip between camera and model.

## How it works

1. **Model**: `ultralytics.YOLO("yolo11n.pt")` loads a pretrained YOLO11
   "nano" model — the smallest, fastest variant in the YOLO11 family,
   trained on the 80-class COCO dataset. We don't train anything; this is
   inference-only, which is why no GPU and no dataset are needed.
2. **Inference**: `model.predict(frame, conf=...)` runs a forward pass on
   one image (or one video frame) and returns boxes, class IDs, and
   confidence scores — pre-filtered by the confidence threshold.
3. **Annotation**: the raw results are converted to a Supervision
   `Detections` object (`sv.Detections.from_ultralytics(...)`), then drawn
   with Supervision's `BoxAnnotator` (rectangles) and `LabelAnnotator`
   (class + confidence text), colored consistently per class.
4. **Two front ends, one core**: `webcam_app.py` feeds live OpenCV frames
   into this pipeline in a loop; `app.py` feeds in a single uploaded
   image, or a video read frame-by-frame and re-encoded with the
   annotated frames written out.

### Why Supervision's annotators over Ultralytics' built-in `.plot()`

Ultralytics' `Results.plot()` is a one-call convenience method that
returns a finished annotated image with no intermediate access to the
data. Supervision instead gives a typed `Detections` object we can
inspect, filter, and count *before* drawing — which is what makes the
per-class summary (`"3 person, 1 dog"`) possible, and mirrors how a real
CV pipeline is usually structured: detect → business logic → visualize,
as separate, composable steps.

## Tech stack

- **ultralytics** — pretrained YOLO11 model + inference
- **opencv-python-headless** — webcam capture, video I/O, frame handling
- **supervision** — detection-to-annotation conversion and drawing
- **gradio** — web demo UI, deployable to Hugging Face Spaces

---

## 5-line explanation for an interview

A pretrained YOLO11 model (trained on COCO, 80 everyday object classes)
takes one image and, in a single forward pass, predicts a set of candidate
bounding boxes, each with a class label and a confidence score. We filter
out predictions below a confidence threshold so only confident detections
remain. Those raw boxes get converted into a structured `Detections`
object so we can count/group them by class. Finally, an annotator draws
each box and its `"class confidence"` label onto a copy of the original
image, color-coded consistently per class. The same pipeline runs once
per webcam frame for live video, or once per uploaded image/video frame
for the hosted demo.
