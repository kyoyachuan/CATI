#!/usr/bin/env python3
"""
Gradio interface for CATI / MISA Referring Audio-Visual Segmentation.

Designed for free Google Colab GPU notebooks (CATI_Demo.ipynb) and local GPU servers.
Accepts an MP4 video clip (constrained to <= 10 seconds) and a referring expression,
runs MISA inference (Sa2VA-1B + SAM 2 + MERT-v1-330M), and returns:
  - Segmented overlay MP4 video (with audio preserved)
  - Binary mask MP4 video
  - Gallery of the 10 sampled frames with segmentation overlays
  - Prediction status (including abstention / rejection detection)

Environment variables:
    MISA_CHECKPOINT_REPO      Hugging Face model repo ID (default: kyoyachuan/MISA_CATI)
    MISA_CHECKPOINT_FILENAME  Checkpoint filename in repo (default: finetune.pth)
    MISA_CHECKPOINT_PATH      Local path to finetune.pth (overrides repo download)
    MISA_BASE_MODEL_DIR       Directory for staged ByteDance/Sa2VA-1B + MISA overlay
    MISA_PRELOAD              Set to "1" to load weights eagerly at startup on GPU
    GRADIO_SHARE              Set to "1" to create a public gradio.live share link
    HF_TOKEN                  Optional Hugging Face token for private checkpoint repos
"""

from __future__ import annotations

import argparse
import inspect
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import gradio as gr
import torch

from inference import (
    MASK_COLORS_RGB,
    MAX_VIDEO_SECONDS,
    MAX_VIDEO_SIZE_BYTES,
    MISAInferenceEngine,
    ValidationError,
)

logging.basicConfig(
    level=os.environ.get("MISA_LOG_LEVEL", "INFO").upper(),
    format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("misa_demo")

# Optional ZeroGPU compatibility on Hugging Face Spaces; no-op on dedicated GPUs / local runs
try:
    import spaces  # type: ignore

    _GPU_DECORATOR = spaces.GPU(duration=120)
except ImportError:
    def _GPU_DECORATOR(fn):
        return fn


OUTPUT_ROOT = (Path(tempfile.gettempdir()) / "misa_demo_outputs").resolve()
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
try:
    os.chmod(OUTPUT_ROOT, 0o700)
except OSError:
    pass

OUTPUT_TTL_SECONDS = int(os.environ.get("MISA_OUTPUT_TTL_SECONDS", "3600"))

AUDIO_MODE_MAP: dict[str, str] = {
    "Original video audio": "original",
    "Silent audio (ablation)": "silent",
    "Custom replacement audio (counterfactual)": "custom",
}

SUGGESTED_EXPRESSIONS: list[str] = [
    "The sounding object.",
    "The object making the loudest sound.",
    "The object that keeps making sound at all times.",
    "The object making the longest sound duration.",
    "The object making the shortest sound duration.",
    "The object making a sound by singing a song.",
]

DEFAULT_CHECKPOINT_REPO = "kyoyachuan/MISA_CATI"

ENGINE = MISAInferenceEngine(
    checkpoint_repo=os.environ.get("MISA_CHECKPOINT_REPO") or DEFAULT_CHECKPOINT_REPO
)


def _prune_old_outputs(max_age_seconds: int = OUTPUT_TTL_SECONDS) -> None:
    """Remove expired per-request output directories to keep Space disk usage bounded."""
    now = time.time()
    root_prefix = str(OUTPUT_ROOT) + os.sep
    try:
        for entry in OUTPUT_ROOT.iterdir():
            resolved = entry.resolve()
            if not str(resolved).startswith(root_prefix):
                continue
            try:
                age = now - resolved.stat().st_mtime
                if age > max_age_seconds:
                    if resolved.is_dir():
                        shutil.rmtree(resolved, ignore_errors=True)
                    else:
                        resolved.unlink(missing_ok=True)
            except OSError:
                continue
    except OSError:
        pass


def _extract_media_path(value: Any) -> Optional[str]:
    """Normalize Gradio 4/5/6 file/video component inputs to a filesystem path."""
    if value is None:
        return None
    if isinstance(value, str):
        return value or None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        for key in ("video", "path", "name"):
            if key in value:
                extracted = _extract_media_path(value[key])
                if extracted:
                    return extracted
        return None
    path_attr = getattr(value, "path", None)
    if isinstance(path_attr, (str, Path)) and str(path_attr):
        return str(path_attr)
    return None


def _toggle_custom_audio(audio_mode_label: str):
    is_custom = AUDIO_MODE_MAP.get(audio_mode_label) == "custom"
    return gr.update(visible=is_custom)


@_GPU_DECORATOR
def run_segmentation(
    video_input: Any,
    expression: str,
    audio_mode_label: str,
    custom_audio_input: Any,
    trim_to_10s: bool,
    mask_threshold: float,
    overlay_alpha: float,
    mask_color_name: str,
):
    """Validate inputs, run MISA audio-visual segmentation, and return rendered outputs."""
    _prune_old_outputs()

    video_path = _extract_media_path(video_input)
    custom_audio_path = _extract_media_path(custom_audio_input)
    audio_mode = AUDIO_MODE_MAP.get(audio_mode_label, "original")

    def _error_outputs(user_msg: str):
        gr.Warning(user_msg)
        return (None, None, [], f"Error: {user_msg}", user_msg)

    try:
        # TODO(security): Malware scanning of uploaded MP4/audio files is not enabled
        # in this stateless demo; inputs are strictly validated by extension allow-list,
        # size cap, container magic bytes, and 10 s duration limit.
        result = ENGINE.predict(
            video_path=video_path or "",
            expression=expression or "",
            output_dir=OUTPUT_ROOT,
            audio_mode=audio_mode,
            custom_audio_path=custom_audio_path,
            trim_to_10s=bool(trim_to_10s),
            mask_threshold=float(mask_threshold),
            overlay_alpha=float(overlay_alpha),
            mask_color_name=mask_color_name,
        )
    except ValidationError as exc:
        logger.info("Input validation rejected request: %s", exc)
        return _error_outputs(str(exc))
    except FileNotFoundError as exc:
        logger.error("Model checkpoint configuration error: %s", exc)
        return _error_outputs(
            "Model checkpoint ('finetune.pth') is not configured on this server. "
            "Set MISA_CHECKPOINT_REPO or MISA_CHECKPOINT_PATH."
        )
    except RuntimeError as exc:
        logger.exception("Runtime error during MISA inference")
        if "CUDA" in str(exc):
            return _error_outputs(
                "A CUDA GPU runtime (e.g., Colab T4 GPU) is required to run MISA."
            )
        return _error_outputs(
            "Video processing or model inference failed. Check the server/Colab logs for details."
        )
    except Exception:
        logger.exception("Unexpected error during MISA inference")
        return _error_outputs(
            "An internal error occurred during segmentation. Check the server/Colab logs for details."
        )

    if result.abstained:
        status_text = "Abstained: no matching target object found (no [SEG] token)."
    else:
        status_text = (
            f"Segmented: target localized (mean mask area: "
            f"{result.mean_mask_coverage_pct:.2f}%)."
        )

    # Save gallery keyframes as PNG files under run_dir (inside OUTPUT_ROOT) for
    # reliable Gradio 5/6 serving across all Pillow/WebP builds.
    run_dir = result.overlay_video_path.parent
    gallery_items: list[tuple[str, str]] = []
    for idx, (frame_pil, caption) in enumerate(result.overlay_frames):
        frame_path = run_dir / f"gallery_{idx:02d}.png"
        frame_pil.convert("RGB").save(frame_path, format="PNG")
        gallery_items.append((str(frame_path), caption))

    trim_note = " (trimmed to 10.0 s)" if result.was_trimmed else ""
    summary_lines = [
        f"Status: {status_text}",
        f"Model response: {result.prediction_text or '(empty)'}",
        f"Prompt: {result.prompt_text}",
        (
            f"Clip duration: {result.effective_duration_sec:.2f} s "
            f"(source: {result.original_duration_sec:.2f} s){trim_note}"
        ),
        f"Output resolution: {result.resolution[0]}x{result.resolution[1]} (10 sampled frames)",
        f"Audio condition: {result.audio_note}",
        f"Inference time: {result.inference_seconds:.2f} s",
    ]
    summary_text = "\n".join(summary_lines)

    return (
        str(result.overlay_video_path),
        str(result.mask_video_path),
        gallery_items,
        status_text,
        summary_text,
    )


def build_demo() -> gr.Blocks:
    max_mb = MAX_VIDEO_SIZE_BYTES // (1024 * 1024)

    with gr.Blocks(
        title="CATI / MISA: Referring Audio-Visual Segmentation",
        theme=gr.themes.Soft(),
    ) as demo:
        gr.Markdown(
            "# CATI / MISA: Referring Audio-Visual Segmentation\n"
            "Segment the visual object referred to by a natural-language expression "
            "grounded in **both video and audio**.\n\n"
            f"- **Input constraint**: MP4 video clips up to **{MAX_VIDEO_SECONDS:.0f} seconds** "
            f"(max {max_mb} MB), matching MISA's 10-second / 10-frame / 24 kHz MERT window.\n"
            "- **Audio grounding & abstention**: Try switching to **Silent audio** or uploading a "
            "**Custom replacement audio** track to test counterfactual audio-text intervention; "
            "when the audio no longer supports the referring expression, MISA can abstain."
        )

        with gr.Row():
            with gr.Column(scale=5):
                video_in = gr.Video(
                    label=f"Input Video (MP4, max {MAX_VIDEO_SECONDS:.0f} seconds)",
                    format="mp4",
                    sources=["upload"],
                )
                expression_in = gr.Textbox(
                    label="Referring Expression",
                    placeholder="e.g., The object making the loudest sound.",
                    lines=2,
                    max_lines=3,
                )

                gr.Markdown("**Quick example expressions:**")
                with gr.Row():
                    for expr in SUGGESTED_EXPRESSIONS[:3]:
                        btn = gr.Button(expr, size="sm")
                        btn.click(
                            fn=lambda e=expr: e,
                            inputs=[],
                            outputs=[expression_in],
                        )
                with gr.Row():
                    for expr in SUGGESTED_EXPRESSIONS[3:]:
                        btn = gr.Button(expr, size="sm")
                        btn.click(
                            fn=lambda e=expr: e,
                            inputs=[],
                            outputs=[expression_in],
                        )

                audio_mode_in = gr.Radio(
                    label="Audio Condition",
                    choices=list(AUDIO_MODE_MAP.keys()),
                    value="Original video audio",
                )
                custom_audio_in = gr.Audio(
                    label="Custom Replacement Audio (WAV/MP3/FLAC/OGG/M4A, <= 10 s)",
                    type="filepath",
                    sources=["upload"],
                    visible=False,
                )
                trim_in = gr.Checkbox(
                    label="Trim videos longer than 10 s (use first 10 s instead of rejecting)",
                    value=False,
                )

                with gr.Accordion("Visualization Settings", open=False):
                    threshold_in = gr.Slider(
                        label="Mask Probability Threshold",
                        minimum=0.1,
                        maximum=0.9,
                        step=0.05,
                        value=0.5,
                    )
                    alpha_in = gr.Slider(
                        label="Overlay Opacity",
                        minimum=0.1,
                        maximum=0.9,
                        step=0.05,
                        value=0.45,
                    )
                    color_in = gr.Dropdown(
                        label="Mask Color",
                        choices=list(MASK_COLORS_RGB.keys()),
                        value="Emerald Green",
                    )

                run_btn = gr.Button("Run Segmentation", variant="primary")

            with gr.Column(scale=7):
                status_out = gr.Textbox(
                    label="Segmentation Status",
                    interactive=False,
                    lines=1,
                )
                with gr.Tabs():
                    with gr.Tab("Segmented Video (Overlay)"):
                        overlay_video_out = gr.Video(
                            label="Segmented Video (MP4 with audio)",
                            format="mp4",
                            interactive=False,
                        )
                    with gr.Tab("Binary Mask Video"):
                        mask_video_out = gr.Video(
                            label="Binary Segmentation Mask (MP4)",
                            format="mp4",
                            interactive=False,
                        )
                    with gr.Tab("10 Sampled Frames"):
                        gallery_out = gr.Gallery(
                            label="Per-Frame Segmentation Overlay",
                            columns=5,
                            rows=2,
                            object_fit="contain",
                            height="auto",
                        )

                summary_out = gr.Textbox(
                    label="Inference Details",
                    interactive=False,
                    lines=7,
                )

        audio_mode_in.change(
            fn=_toggle_custom_audio,
            inputs=[audio_mode_in],
            outputs=[custom_audio_in],
        )

        run_btn.click(
            fn=run_segmentation,
            inputs=[
                video_in,
                expression_in,
                audio_mode_in,
                custom_audio_in,
                trim_in,
                threshold_in,
                alpha_in,
                color_in,
            ],
            outputs=[
                overlay_video_out,
                mask_video_out,
                gallery_out,
                status_out,
                summary_out,
            ],
        )

    demo.queue(default_concurrency_limit=1, max_size=20)
    return demo


def _parse_optional_auth() -> Optional[tuple[str, str]]:
    """Optional Gradio basic auth via GRADIO_AUTH='user:pass' for private deployments."""
    # TODO(security): Public Hugging Face Spaces intentionally run without login.
    # For private or internal deployments, set GRADIO_AUTH="username:strongpassword"
    # (or enable Hugging Face Space private visibility / OAuth).
    raw = os.environ.get("GRADIO_AUTH", "").strip()
    if not raw:
        return None
    if ":" not in raw:
        logger.warning("Ignoring malformed GRADIO_AUTH (expected 'username:password').")
        return None
    user, password = raw.split(":", 1)
    if not user or not password:
        logger.warning("Ignoring empty GRADIO_AUTH credentials.")
        return None
    return (user, password)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the CATI / MISA Gradio demo.")
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share link (useful in Google Colab).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        help="Local TCP port (default: 7860).",
    )
    parser.add_argument(
        "--preload",
        action="store_true",
        help="Eagerly stage and load MISA weights onto CUDA before launching.",
    )
    args = parser.parse_args()

    should_preload = args.preload or os.environ.get("MISA_PRELOAD", "0") == "1"
    if should_preload and torch.cuda.is_available():
        logger.info("Preloading MISA weights onto GPU...")
        try:
            ENGINE.ensure_loaded()
        except Exception as exc:
            logger.error("Preload failed (will retry on first request): %s", exc)

    demo = build_demo()

    # Bind strictly to 127.0.0.1 locally unless explicitly overridden.
    if os.environ.get("GRADIO_SERVER_NAME"):
        server_name: Optional[str] = os.environ["GRADIO_SERVER_NAME"]
    elif os.environ.get("SPACE_ID"):
        server_name = None
    else:
        server_name = "127.0.0.1"

    # TODO(security): share=True creates a temporary public gradio.live tunnel
    # intended for Google Colab demos; leave disabled (default) for private runs.
    use_share = args.share or os.environ.get("GRADIO_SHARE", "0") == "1"
    max_file_size = f"{MAX_VIDEO_SIZE_BYTES // (1024 * 1024)}mb"

    launch_kwargs: dict[str, Any] = {
        "server_name": server_name,
        "server_port": args.port,
        "share": use_share,
        "auth": _parse_optional_auth(),
        "max_file_size": max_file_size,
        "allowed_paths": [str(OUTPUT_ROOT)],
    }
    if "show_api" in inspect.signature(demo.launch).parameters:
        launch_kwargs["show_api"] = False

    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
