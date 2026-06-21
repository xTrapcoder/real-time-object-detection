"""
detector/core.py
-----------------
Shared detection logic used by BOTH entry points (webcam_app.py and app.py).

Why this file exists (interview note):
Both the webcam script and the Gradio app need to do the exact same three
things: load a YOLO model, run inference on a frame, and draw boxes/labels.
Putting that logic in one place means there's a single source of truth for
"how we detect and draw" — if we change the model, the confidence default,
or the annotation style, we change it once here, not in two diverging
copies. This is the standard "shared core, thin entry points" pattern.

Design decisions worth defending in an interview:
1. Model loading is cached with functools.lru_cache so repeated calls
   (e.g. Gradio re-running on every slider change) don't reload the model
   from disk every time — only the first call pays that cost.
2. We use Supervision (Roboflow's annotation library) instead of
   Ultralytics' built-in `.plot()` for two reasons: (a) Supervision gives us
   a typed `Detections` object we can filter/inspect/count ourselves before
   drawing, whereas `.plot()` is a black box that returns a finished image
   with no intermediate access to the data; (b) separating "what was
   detected" from "how it's drawn" mirrors how production CV pipelines are
   structured (detect -> business logic -> visualize), which is a better
   thing to point to in an interview than "I called one convenience method."
3. Detection confidence filtering happens at the model.predict() call
   (the `conf` kwarg), not after the fact, so we're not wasting time
   computing boxes we'll throw away.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import supervision as sv
from ultralytics import YOLO

# yolo11n = the "nano" variant of YOLO11, the smallest/fastest model in the
# family. On CPU (no GPU on free Hugging Face Spaces, and most laptops won't
# have a CUDA GPU either) inference speed matters more than squeezing out a
# few extra points of mAP, so we trade some accuracy for speed by picking
# the smallest model. Ultralytics auto-downloads the .pt weights file the
# first time this model name is requested and caches it locally afterward.
DEFAULT_MODEL_NAME = "yolo11n.pt"

# Below this confidence, predictions are noisy enough that showing them
# usually hurts a demo more than it helps (flickery boxes on nothing).
# Exposed as a tunable default so callers can override it (e.g. via a
# Gradio slider) without touching this file.
DEFAULT_CONFIDENCE = 0.25


@dataclass
class DetectionResult:
    """
    A small, explicit container for "what came back from one inference call".

    Why a dataclass instead of just returning the raw Supervision
    `Detections` object: callers (the webcam loop, the Gradio handler) don't
    need to know anything about Supervision's internals — they just want the
    annotated frame and a human-readable summary. This keeps the boundary
    between "detection logic" and "presentation logic" clean.
    """

    annotated_frame: np.ndarray  # BGR image, ready to display or save
    detections: sv.Detections  # raw detections, kept in case the caller wants them
    class_counts: dict[str, int]  # e.g. {"person": 3, "dog": 1}
    num_detections: int


@lru_cache(maxsize=1)
def load_model(model_name: str = DEFAULT_MODEL_NAME) -> YOLO:
    """
    Load (and cache) a pretrained Ultralytics YOLO model.

    lru_cache means: the first call actually constructs the YOLO object
    (which on a cold start also triggers the weights download). Every
    subsequent call with the same model_name returns the same in-memory
    object instantly. This matters a lot for the Gradio app, where the
    handler function can be invoked many times in one process lifetime.

    We deliberately do NOT wrap this in try/except here — if the model
    fails to load, that's a startup-time failure both apps should surface
    immediately and loudly, not silently swallow.
    """
    return YOLO(model_name)


def _build_annotators() -> tuple[sv.BoxAnnotator, sv.LabelAnnotator]:
    """
    Construct the two Supervision annotators we use.

    - BoxAnnotator draws the rectangle.
    - LabelAnnotator draws the background-filled text label (class + confidence).

    color_lookup=sv.ColorLookup.CLASS means every detection of the same
    class gets the same color across the whole frame (all "person" boxes
    are the same color), which makes a multi-object scene much easier to
    read at a glance than random-per-box coloring.
    """
    box_annotator = sv.BoxAnnotator(
        thickness=2,
        color_lookup=sv.ColorLookup.CLASS,
    )
    label_annotator = sv.LabelAnnotator(
        text_scale=0.5,
        text_thickness=1,
        text_padding=4,
        color_lookup=sv.ColorLookup.CLASS,
    )
    return box_annotator, label_annotator


# Built once at import time and reused — annotators are stateless drawing
# helpers, so there's no reason to recreate them on every frame.
_BOX_ANNOTATOR, _LABEL_ANNOTATOR = _build_annotators()


def _format_labels(detections: sv.Detections) -> list[str]:
    """
    Build "class_name 0.87" style strings for each detection.

    detections["class_name"] is populated by Detections.from_ultralytics()
    (Supervision reads the human-readable names straight off the YOLO
    model's `.names` dict, so we never hardcode a COCO class list here —
    if the model changes, the labels stay correct automatically).
    """
    return [
        f"{class_name} {confidence:.2f}"
        for class_name, confidence in zip(
            detections["class_name"], detections.confidence
        )
    ]


def _summarize_classes(detections: sv.Detections) -> dict[str, int]:
    """
    Turn raw detections into a {class_name: count} dict, e.g.
    {"person": 3, "dog": 1}. Sorted by count (descending) so the most
    prominent classes show up first when displayed to the user.
    """
    counts: dict[str, int] = {}
    for class_name in detections["class_name"]:
        # str(...) here because Supervision stores class_name as a numpy
        # string type (np.str_); casting keeps the dict keys plain Python
        # strings, which matters if a caller later serializes this dict
        # (e.g. to JSON for a Gradio Label component or an API response).
        name = str(class_name)
        counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: item[1], reverse=True))


def run_detection(
    frame: np.ndarray,
    model: YOLO | None = None,
    confidence: float = DEFAULT_CONFIDENCE,
) -> DetectionResult:
    """
    The single function both apps call: take one BGR frame in, get an
    annotated frame + structured results out.

    Parameters
    ----------
    frame : np.ndarray
        A single image in BGR format (OpenCV's native order). Both a
        webcam frame and a Gradio-uploaded image (after conversion, see
        app.py) end up in this format before reaching this function — that
        shared format is exactly why this function can serve both apps.
    model : YOLO, optional
        Pass an already-loaded model to avoid repeated cache lookups in a
        tight loop (the webcam script does this). If omitted, the cached
        default model is loaded.
    confidence : float
        Minimum confidence score (0-1) for a detection to be kept. Passed
        straight to YOLO's predictor so low-confidence boxes are filtered
        out by the model itself, not after the fact.

    Returns
    -------
    DetectionResult
    """
    if model is None:
        model = load_model()

    # verbose=False stops Ultralytics from printing a results line to
    # stdout on every single frame, which would otherwise flood the
    # terminal in the webcam loop (30 prints/second).
    results = model.predict(frame, conf=confidence, verbose=False)[0]

    # Convert Ultralytics' result object into Supervision's framework-
    # agnostic Detections format. This is the "translation layer" that lets
    # us use Supervision's annotators (or any other Supervision tooling)
    # without caring which underlying detector produced the boxes.
    detections = sv.Detections.from_ultralytics(results)

    annotated = frame.copy()
    annotated = _BOX_ANNOTATOR.annotate(scene=annotated, detections=detections)
    annotated = _LABEL_ANNOTATOR.annotate(
        scene=annotated, detections=detections, labels=_format_labels(detections)
    )

    return DetectionResult(
        annotated_frame=annotated,
        detections=detections,
        class_counts=_summarize_classes(detections),
        num_detections=len(detections),
    )


def format_summary(class_counts: dict[str, int]) -> str:
    """
    Turn {"person": 3, "dog": 1} into "3 person, 1 dog" for display.
    Returns a clear "no objects detected" message instead of an empty
    string when there's nothing to show — an empty string in a UI looks
    like a bug, an explicit message doesn't.
    """
    if not class_counts:
        return "No objects detected."
    return ", ".join(f"{count} {name}" for name, count in class_counts.items())
