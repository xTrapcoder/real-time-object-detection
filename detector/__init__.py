"""
The `detector` package holds all shared model-loading, inference, and
annotation logic. Both webcam_app.py (local real-time mode) and app.py
(Gradio web demo) import from here so the "how do we detect and draw
objects" code exists in exactly one place.
"""

from detector.core import (
    DEFAULT_CONFIDENCE,
    DEFAULT_MODEL_NAME,
    DetectionResult,
    format_summary,
    load_model,
    run_detection,
)

__all__ = [
    "DEFAULT_CONFIDENCE",
    "DEFAULT_MODEL_NAME",
    "DetectionResult",
    "format_summary",
    "load_model",
    "run_detection",
]
