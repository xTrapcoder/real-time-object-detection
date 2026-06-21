"""
app.py
------
WEB DEMO mode: a Gradio app that accepts an uploaded image OR video,
runs YOLO detection, and returns the annotated result. This is the file
Hugging Face Spaces runs directly (Spaces' Gradio SDK looks for app.py
as the entrypoint and auto-launches whatever Gradio app it defines).

Why uploads instead of live webcam here (also explained in the README):
Gradio can stream a browser webcam to a server, but on Hugging Face's
free CPU tier that round-trip (browser -> server -> YOLO -> server ->
browser, repeated many times a second) is far too slow to feel
real-time, and free Spaces have strict request/compute limits that a
continuous video stream would burn through quickly. Upload-and-process
is the reliable, reproducible way to demo this model in a hosted setting;
true real-time webcam detection is what webcam_app.py is for, running
locally where there's no network round-trip.

Two separate tabs (Image / Video) rather than one ambiguous "file" input
because the two need different processing pipelines (single-frame vs.
frame-by-frame video) and different output components (gr.Image vs.
gr.Video) — keeping them visually separate also makes it obvious to a
first-time user which kind of file goes where.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from detector.core import DEFAULT_CONFIDENCE, format_summary, load_model, run_detection

# Cap how many seconds of video we'll process. Free Spaces CPU hardware
# is slow (no GPU) and has a request timeout, so without a cap a user
# could upload a 10-minute clip and either time out the request or make
# the demo unusable for everyone else. This is a deliberate scope
# decision for a free-tier demo, not a hard technical limit of the code.
MAX_VIDEO_SECONDS = 20


def _load_model_once() -> None:
    """
    Warm the model cache at import time (when the Gradio app starts up),
    not on the first user request. This means the *first* user to try the
    demo doesn't pay the one-time model-download/load cost — the Space
    pays it once during startup instead.
    """
    load_model()


def detect_on_image(
    image: np.ndarray | None, confidence: float
) -> tuple[np.ndarray | None, str]:
    """
    Gradio callback for the Image tab.

    Parameters
    ----------
    image : np.ndarray | None
        RGB numpy array from gr.Image(type="numpy"), or None if the user
        hasn't uploaded anything yet (Gradio calls handlers with None on
        initial render in some configurations, so we must handle it).
    confidence : float
        Value from the confidence slider, 0-1.

    Returns
    -------
    (annotated_image_rgb, summary_text)
    """
    if image is None:
        return None, "Upload an image to get started."

    try:
        # Gradio's numpy images are RGB; OpenCV/YOLO/Supervision all work
        # in BGR internally, so we convert in both directions at the
        # boundary of this function rather than touching detector/core.py
        # (which stays format-agnostic about WHERE its BGR frames come from).
        bgr_frame = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        result = run_detection(bgr_frame, confidence=confidence)
        annotated_rgb = cv2.cvtColor(result.annotated_frame, cv2.COLOR_BGR2RGB)
        summary = format_summary(result.class_counts)
        return annotated_rgb, summary
    except Exception as exc:  # noqa: BLE001 - intentionally broad: this is a UI boundary
        # Anything unexpected (corrupt image data, an unsupported color
        # mode, etc.) should surface as a readable message in the UI, not
        # a stack trace that crashes the Gradio worker process.
        return None, f"Could not process this image: {exc}"


def detect_on_video(
    video_path: str | None, confidence: float, progress: gr.Progress = gr.Progress()
) -> tuple[str | None, str]:
    """
    Gradio callback for the Video tab.

    Parameters
    ----------
    video_path : str | None
        Filesystem path to the uploaded video (gr.Video gives us a path,
        not raw bytes/frames — Gradio saves the upload to a temp file for us).
    confidence : float
        Value from the confidence slider, 0-1.
    progress : gr.Progress
        Gradio's built-in progress-bar hook; video processing is the
        slowest path in this app (every single frame runs inference), so
        visible progress matters for UX on a free CPU instance where a
        10-second clip might take well over 10 seconds to process.

    Returns
    -------
    (path_to_annotated_video, summary_text)
    """
    if video_path is None:
        return None, "Upload a video to get started."

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        # Mirrors the same "fail loudly with a clear message" approach as
        # webcam_app.py's open_webcam() — here the failure usually means
        # a corrupt file or a codec OpenCV can't decode.
        return None, "Could not open this video file. It may be corrupted or in an unsupported format."

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0  # fall back to a sane default if metadata is missing
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frames = int(MAX_VIDEO_SECONDS * fps)

    if width == 0 or height == 0:
        cap.release()
        return None, "Could not read video dimensions; the file may be corrupted."

    # mp4v is a widely-supported, dependency-free codec for writing .mp4
    # files with OpenCV. We don't need a fancier codec here — this is a
    # short demo clip, not a production video pipeline.
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    output_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Aggregate class counts across ALL frames so the summary reflects the
    # whole clip (e.g. "47 person, 12 car") rather than just the last frame.
    aggregate_counts: dict[str, int] = {}
    model = load_model()  # load once, reuse for every frame in this video
    frame_index = 0

    try:
        while frame_index < max_frames:
            ok, frame = cap.read()
            if not ok:
                break  # reached the end of the video (or a read error) — stop, don't crash

            result = run_detection(frame, model=model, confidence=confidence)
            writer.write(result.annotated_frame)

            for class_name, count in result.class_counts.items():
                aggregate_counts[class_name] = aggregate_counts.get(class_name, 0) + count

            frame_index += 1
            if total_frames > 0:
                progress(min(frame_index / min(total_frames, max_frames), 1.0), desc="Running detection...")
    finally:
        # Same reasoning as webcam_app.py: always release capture/writer
        # handles, even on an exception mid-loop, or temp files and OS
        # video handles can leak.
        cap.release()
        writer.release()

    if frame_index == 0:
        Path(output_path).unlink(missing_ok=True)
        return None, "No frames could be read from this video."

    summary = format_summary(dict(sorted(aggregate_counts.items(), key=lambda kv: kv[1], reverse=True)))
    note = "" if total_frames <= max_frames else f" (processed first {MAX_VIDEO_SECONDS}s only)"
    return output_path, summary + note


def build_interface() -> gr.Blocks:
    """
    Build the Gradio Blocks layout. Using Blocks (rather than the simpler
    gr.Interface) because we need two distinct input/output pairs (image
    and video) sharing one confidence slider, arranged in tabs — Blocks
    gives us that layout control.
    """
    with gr.Blocks(title="Real-Time Object Detection") as demo:
        gr.Markdown(
            "# Real-Time Object Detection\n"
            "Detect objects in an image or video using a pretrained YOLO11 model. "
            "Upload a file, adjust the confidence threshold if needed, and see labeled "
            "bounding boxes with confidence scores."
        )

        # Shared across both tabs so the user sets it once. Min 0.05 (not
        # 0) because at confidence 0 every box the model ever considers
        # gets drawn, which floods the image with noise and isn't a
        # useful demo state.
        confidence_slider = gr.Slider(
            minimum=0.05,
            maximum=0.95,
            value=DEFAULT_CONFIDENCE,
            step=0.05,
            label="Confidence threshold",
            info="Detections below this score are filtered out.",
        )

        with gr.Tabs():
            with gr.Tab("Image"):
                with gr.Row():
                    image_input = gr.Image(type="numpy", label="Upload image")
                    image_output = gr.Image(type="numpy", label="Detections")
                image_summary = gr.Textbox(label="Summary", interactive=False)
                image_button = gr.Button("Detect Objects", variant="primary")

            with gr.Tab("Video"):
                with gr.Row():
                    video_input = gr.Video(label="Upload video")
                    video_output = gr.Video(label="Detections")
                video_summary = gr.Textbox(label="Summary", interactive=False)
                video_button = gr.Button("Detect Objects", variant="primary")
                gr.Markdown(
                    f"_Videos are processed frame-by-frame on CPU, so this can take a while. "
                    f"Only the first {MAX_VIDEO_SECONDS} seconds are processed to keep demo "
                    f"runtimes reasonable on free hosting._"
                )

        # We trigger on a button click rather than on every slider/upload
        # change. Auto-running detection on every slider tick would mean
        # a full model inference pass for every pixel the user drags
        # through — wasteful on a free CPU instance and a worse experience
        # than "adjust settings, then hit detect."
        image_button.click(
            fn=detect_on_image,
            inputs=[image_input, confidence_slider],
            outputs=[image_output, image_summary],
        )
        video_button.click(
            fn=detect_on_video,
            inputs=[video_input, confidence_slider],
            outputs=[video_output, video_summary],
        )

    return demo


# Module-level `demo` variable: this is the name Hugging Face Spaces'
# Gradio SDK looks for by convention when it imports app.py, so it must
# be named exactly `demo` and exist at import time, not just inside main().
_load_model_once()
demo = build_interface()


if __name__ == "__main__":
    # share=False because this is meant to run as a Space or locally on
    # localhost, not generate a temporary public Gradio link.
    demo.launch()
