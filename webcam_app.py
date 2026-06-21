"""
webcam_app.py
-------------
LOCAL real-time mode: opens your machine's webcam with OpenCV, runs YOLO
detection on every frame, and shows the annotated video stream live in a
window. Run this on your own machine — it will NOT work on Hugging Face
Spaces (free-tier containers have no camera device attached, and even if
they did, browser-to-server webcam streaming on a free CPU instance is too
slow to feel "real-time" — that's exactly why the deployed demo, app.py,
uses upload-based inference instead).

Run with:
    python webcam_app.py

Press 'q' in the video window to quit.
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2

from detector.core import DEFAULT_CONFIDENCE, format_summary, load_model, run_detection

WINDOW_NAME = "Real-Time Object Detection (press 'q' to quit)"


def parse_args() -> argparse.Namespace:
    """
    CLI args so the camera index and confidence threshold are adjustable
    without editing source code. --camera-index exists because on a
    machine with multiple cameras (e.g. a laptop webcam + an external USB
    webcam) OpenCV needs to be told which device index to open; 0 is the
    default/built-in camera on almost every system.
    """
    parser = argparse.ArgumentParser(description="Local real-time webcam object detection.")
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="OpenCV camera device index (default: 0, usually the built-in webcam).",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help=f"Minimum detection confidence, 0-1 (default: {DEFAULT_CONFIDENCE}).",
    )
    return parser.parse_args()


def open_webcam(camera_index: int) -> cv2.VideoCapture:
    """
    Open the webcam and FAIL LOUDLY with a clear message if it can't be
    opened, instead of letting the program crash later with a cryptic
    OpenCV error the first time we try to read a frame.

    Common real reasons cap.isOpened() is False: no camera attached, the
    camera is already in use by another app (Zoom, Teams, etc.), or
    (on Linux) missing permissions on /dev/video0.
    """
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(
            f"\n[ERROR] Could not open webcam at index {camera_index}.\n"
            "Things to check:\n"
            "  - Is a webcam physically connected?\n"
            "  - Is another application (Zoom, Teams, OBS...) already using it?\n"
            "  - Try a different index with --camera-index 1 (or 2, etc.)\n",
            file=sys.stderr,
        )
        sys.exit(1)
    return cap


def main() -> None:
    args = parse_args()

    print("Loading YOLO model (first run downloads weights, this can take a moment)...")
    model = load_model()  # load once, outside the loop — reloading per-frame would be very slow
    print("Model loaded. Opening webcam...")

    cap = open_webcam(args.camera_index)

    # Track a simple rolling FPS counter. This isn't required functionality,
    # but in an interview "what's your inference speed" is a near-certain
    # question, and having it visible on-screen means you can answer with
    # a number you measured rather than a guess.
    prev_time = time.time()
    fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                # A single dropped frame (common over USB/driver hiccups)
                # shouldn't kill the whole app — log it and keep going.
                print("[WARN] Failed to read a frame from the webcam; skipping.", file=sys.stderr)
                continue

            result = run_detection(frame, model=model, confidence=args.confidence)

            # --- FPS calculation ---
            current_time = time.time()
            elapsed = current_time - prev_time
            prev_time = current_time
            if elapsed > 0:
                # Exponential moving average smooths out frame-to-frame
                # jitter so the displayed number doesn't flicker wildly.
                instantaneous_fps = 1.0 / elapsed
                fps = fps * 0.9 + instantaneous_fps * 0.1 if fps else instantaneous_fps

            display_frame = result.annotated_frame
            cv2.putText(
                display_frame,
                f"FPS: {fps:.1f}  |  {format_summary(result.class_counts)}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

            cv2.imshow(WINDOW_NAME, display_frame)

            # waitKey(1) both drives the GUI event loop AND lets us check
            # for a keypress. Without it, the OpenCV window won't render
            # or respond at all.
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        # Always release the camera and close windows, even if something
        # above raised — otherwise the camera can be left "locked" and
        # unusable by other applications until the process is killed.
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
