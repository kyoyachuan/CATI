#!/usr/bin/env python3
r"""
MISA referring audio-visual segmentation inference pipeline for 10-second MP4 clips.

Model construction, audio preprocessing, and prompt formatting mirror
../evaluation/evaluate.py and ../evaluation/overlay/modeling_sa2va_chat.py.

Can be imported by app.py (Hugging Face Spaces Gradio app) or executed directly
from the command line:

    python inference.py \
        --video sample.mp4 \
        --expression "the object making the loudest sound" \
        --checkpoint ./finetune.pth \
        --out segmented.mp4
"""

from __future__ import annotations

import argparse
import gc
import logging
import math
import os
import pickle
import re
import shutil
import subprocess
import tempfile
import threading
import time
import types
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import soundfile as sf
import torch
from PIL import Image

from prepare_base_model import BASE_REPO, BASE_REVISION, prepare_base_model

logger = logging.getLogger(__name__)

# ---- Model & preprocessing constants (matching evaluation/evaluate.py) ----
AUDIO_ENCODER = "m-a-p/MERT-v1-330M"
AUDIO_SR = 24000
AUDIO_SECONDS = 10
AUDIO_SAMPLES = AUDIO_SR * AUDIO_SECONDS
AUDIO_DIM = 1024
# MERT frames for a 10 s clip at 24 kHz
NUM_AUD_TOKENS = 749
NUM_FRAMES = 10

PREFIX_TEXT = "<image>Please segment "
POSTFIX_TEXT = " given the audio and video."

# ---- Input constraints & safety limits ----
MAX_VIDEO_SECONDS = 10.0
# Small tolerance for AAC/MP4 container padding on 10 s clips (e.g. 10.04 s).
# Clips within (10.0, 10.5] are cleanly clamped to 10.0 s.
DURATION_TOLERANCE_SECONDS = 0.5
MAX_VIDEO_SIZE_BYTES = int(os.environ.get("MISA_MAX_VIDEO_MB", "100")) * 1024 * 1024
MAX_AUDIO_SIZE_BYTES = int(os.environ.get("MISA_MAX_AUDIO_MB", "50")) * 1024 * 1024
MAX_EXPRESSION_CHARS = 500
MAX_VIDEO_EDGE = 1280
MAX_DECODE_FRAMES = 1200  # hard cap for VFR / malformed headers
FFMPEG_TIMEOUT_SECONDS = 60

ALLOWED_VIDEO_EXTENSIONS = frozenset({".mp4"})
ALLOWED_AUDIO_EXTENSIONS = frozenset({".wav", ".mp3", ".flac", ".ogg", ".m4a"})

MASK_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "Emerald Green": (0, 220, 120),
    "Cyan": (0, 210, 255),
    "Coral Red": (255, 85, 85),
    "Amber": (255, 190, 40),
    "Magenta": (235, 70, 220),
}

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_AUDIO_STREAM_RE = re.compile(r"Stream #\d+:\d+.*Audio:")


class ValidationError(ValueError):
    """Raised when user-supplied media or prompt inputs fail validation."""


@dataclass
class VideoData:
    frames: list[Image.Image]
    timestamps_sec: list[float]
    original_duration_sec: float
    effective_duration_sec: float
    original_fps: float
    width: int
    height: int
    has_audio_stream: bool
    was_trimmed: bool


@dataclass
class SegmentationResult:
    overlay_video_path: Path
    mask_video_path: Path
    overlay_frames: list[tuple[Image.Image, str]]
    prediction_text: str
    prompt_text: str
    abstained: bool
    original_duration_sec: float
    effective_duration_sec: float
    was_trimmed: bool
    resolution: tuple[int, int]
    audio_mode: str
    audio_note: str
    mean_mask_coverage_pct: float
    per_frame_coverage_pct: list[float] = field(default_factory=list)
    inference_seconds: float = 0.0


# ---- FFmpeg discovery & safe invocation ----

def find_ffmpeg() -> str:
    """Locate a verified ffmpeg binary (system PATH first, then imageio-ffmpeg)."""
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        resolved = Path(sys_ffmpeg).resolve()
        if resolved.is_file() and os.access(resolved, os.X_OK):
            return str(resolved)
    try:
        import imageio_ffmpeg

        bundled = Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve()
        if bundled.is_file() and os.access(bundled, os.X_OK):
            return str(bundled)
    except Exception:
        pass
    raise RuntimeError(
        "ffmpeg executable not found. Install ffmpeg (included via packages.txt "
        "on Hugging Face Spaces) or imageio-ffmpeg."
    )


def _run_ffmpeg(cmd: list[str], cwd: Optional[Path] = None) -> subprocess.CompletedProcess:
    """Execute ffmpeg safely without shell interpretation and with a timeout."""
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        check=False,
        timeout=FFMPEG_TIMEOUT_SECONDS,
    )


# ---- Strict input validation ----

def validate_video_file(video_path: str | Path) -> Path:
    """Validate extension, file size, and MP4 container magic bytes."""
    if not video_path:
        raise ValidationError("Please upload an MP4 video clip (max 10 seconds).")

    path = Path(video_path).resolve()
    if not path.is_file():
        raise ValidationError("Uploaded video file could not be read.")

    ext = path.suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise ValidationError(
            f"Unsupported video format '{ext or 'unknown'}'. Only .mp4 files are accepted."
        )

    size = path.stat().st_size
    if size <= 0:
        raise ValidationError("Uploaded video file is empty.")
    if size > MAX_VIDEO_SIZE_BYTES:
        limit_mb = MAX_VIDEO_SIZE_BYTES // (1024 * 1024)
        raise ValidationError(
            f"Video file is too large ({size / (1024 * 1024):.1f} MB). "
            f"Maximum allowed size is {limit_mb} MB."
        )

    with path.open("rb") as fh:
        header = fh.read(16)
    if len(header) < 12 or header[4:8] != b"ftyp":
        raise ValidationError(
            "Invalid MP4 file header. Please upload a valid H.264/MPEG-4 (.mp4) video."
        )
    return path


def validate_audio_file(audio_path: str | Path) -> Path:
    """Validate optional custom audio file extension, size, and header magic bytes."""
    path = Path(audio_path).resolve()
    if not path.is_file():
        raise ValidationError("Uploaded replacement audio file could not be read.")

    ext = path.suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_AUDIO_EXTENSIONS))
        raise ValidationError(
            f"Unsupported audio format '{ext or 'unknown'}'. Allowed formats: {allowed}."
        )

    size = path.stat().st_size
    if size <= 0:
        raise ValidationError("Uploaded replacement audio file is empty.")
    if size > MAX_AUDIO_SIZE_BYTES:
        limit_mb = MAX_AUDIO_SIZE_BYTES // (1024 * 1024)
        raise ValidationError(
            f"Replacement audio file is too large ({size / (1024 * 1024):.1f} MB). "
            f"Maximum allowed size is {limit_mb} MB."
        )

    with path.open("rb") as fh:
        header = fh.read(16)
    if not _is_valid_audio_header(ext, header):
        raise ValidationError(
            f"Replacement audio file content does not match its '{ext}' extension."
        )
    return path


def _is_valid_audio_header(ext: str, header: bytes) -> bool:
    if len(header) < 4:
        return False
    if ext == ".wav":
        return len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE"
    if ext == ".flac":
        return header[:4] == b"fLaC"
    if ext == ".ogg":
        return header[:4] == b"OggS"
    if ext == ".m4a":
        return len(header) >= 12 and header[4:8] == b"ftyp"
    if ext == ".mp3":
        return header[:3] == b"ID3" or (header[0] == 0xFF and (header[1] & 0xE0) == 0xE0)
    return False


def sanitize_expression(expression: str) -> tuple[str, str]:
    """Validate the referring expression and format it for MISA inference.

    Returns:
        (cleaned_expression, full_model_prompt)
    """
    if not isinstance(expression, str):
        raise ValidationError("Please enter a referring expression.")

    # Remove non-printable control characters and collapse whitespace
    cleaned = "".join(ch if ch.isprintable() else " " for ch in expression)
    cleaned = " ".join(cleaned.split()).strip()
    if not cleaned:
        raise ValidationError("Please enter a non-empty referring expression.")
    if len(cleaned) > MAX_EXPRESSION_CHARS:
        raise ValidationError(
            f"Referring expression is too long ({len(cleaned)} chars). "
            f"Maximum allowed length is {MAX_EXPRESSION_CHARS} characters."
        )

    # Mirror evaluation/evaluate.py: PREFIX_TEXT + exp.lower().replace('.', '') + POSTFIX_TEXT
    normalized = cleaned.lower().replace(".", "").strip()
    if normalized.startswith("please segment "):
        normalized = normalized[len("please segment "):].strip()
    if normalized.endswith(" given the audio and video"):
        normalized = normalized[: -len(" given the audio and video")].strip()
    if not normalized:
        raise ValidationError("Please describe the target object to segment.")

    prompt = f"{PREFIX_TEXT}{normalized}{POSTFIX_TEXT}"
    return cleaned, prompt


# ---- Video probing & 10-second constrained frame extraction ----

def probe_video_metadata(video_path: Path) -> tuple[float, float, int, int, int, bool]:
    """Probe duration, fps, frame_count, width, height, and audio presence."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValidationError("Could not decode the uploaded MP4 video.")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()

    if width <= 0 or height <= 0:
        raise ValidationError("Uploaded MP4 does not contain a readable video stream.")

    cv_duration = (frame_count / fps) if (fps > 0 and frame_count > 0) else 0.0

    # Cross-check container duration and audio stream via ffmpeg
    ffmpeg_duration = 0.0
    has_audio = False
    try:
        ffmpeg = find_ffmpeg()
        proc = _run_ffmpeg([ffmpeg, "-v", "info", "-i", str(video_path)])
        stderr = proc.stderr or ""
        match = _DURATION_RE.search(stderr)
        if match:
            hh, mm, ss = match.groups()
            ffmpeg_duration = int(hh) * 3600.0 + int(mm) * 60.0 + float(ss)
        has_audio = bool(_AUDIO_STREAM_RE.search(stderr))
    except Exception as exc:
        logger.warning("ffmpeg metadata probe failed, using OpenCV metadata: %s", exc)
        has_audio = True  # attempt audio extraction later and fall back cleanly

    duration = ffmpeg_duration if ffmpeg_duration > 0 else cv_duration
    if duration <= 0:
        raise ValidationError("Could not determine video duration from the uploaded MP4.")

    return duration, fps, frame_count, width, height, has_audio


def _compute_target_size(width: int, height: int) -> tuple[int, int]:
    """Scale proportionally if needed and enforce even dimensions for H.264 yuv420p."""
    scale = 1.0
    longest = max(width, height)
    if longest > MAX_VIDEO_EDGE:
        scale = MAX_VIDEO_EDGE / float(longest)
    out_w = max(2, int(round(width * scale)) & ~1)
    out_h = max(2, int(round(height * scale)) & ~1)
    return out_w, out_h


def load_video_frames(
    video_path: str | Path,
    num_frames: int = NUM_FRAMES,
    trim_to_10s: bool = False,
) -> VideoData:
    """Validate the MP4, enforce the 10-second constraint, and sample 10 RGB frames."""
    validated_path = validate_video_file(video_path)
    duration, fps, frame_count, width, height, has_audio = probe_video_metadata(
        validated_path
    )

    if duration > MAX_VIDEO_SECONDS + DURATION_TOLERANCE_SECONDS:
        if not trim_to_10s:
            raise ValidationError(
                f"Video duration is {duration:.2f} s, which exceeds the "
                f"{MAX_VIDEO_SECONDS:.0f}-second limit. Please upload an MP4 clip "
                f"of at most {MAX_VIDEO_SECONDS:.0f} seconds, or enable "
                "'Trim videos longer than 10 s'."
            )
        effective_duration = MAX_VIDEO_SECONDS
        was_trimmed = True
    else:
        effective_duration = min(duration, MAX_VIDEO_SECONDS)
        was_trimmed = duration > MAX_VIDEO_SECONDS

    target_w, target_h = _compute_target_size(width, height)

    cap = cv2.VideoCapture(str(validated_path))
    if not cap.isOpened():
        raise ValidationError("Failed to open uploaded MP4 for frame extraction.")

    selected_bgr: list[np.ndarray] = []
    timestamps: list[float] = []

    try:
        if fps > 0 and frame_count > 0:
            max_window_frames = min(
                frame_count, max(1, int(round(effective_duration * fps)))
            )
            if max_window_frames >= num_frames:
                target_indices = [
                    min(
                        max_window_frames - 1,
                        int(math.floor((i + 0.5) * max_window_frames / num_frames)),
                    )
                    for i in range(num_frames)
                ]
            else:
                target_indices = [
                    int(round(x))
                    for x in np.linspace(0, max_window_frames - 1, num_frames)
                ]

            needed_set = set(target_indices)
            max_idx = max(target_indices)
            captured: dict[int, np.ndarray] = {}
            last_valid: Optional[np.ndarray] = None

            for idx in range(max_idx + 1):
                if idx in needed_set:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    captured[idx] = frame
                    last_valid = frame
                else:
                    if not cap.grab():
                        break

            if not captured:
                raise ValidationError("No readable video frames found in the MP4.")

            avail_keys = sorted(captured.keys())
            for t_idx in target_indices:
                if t_idx in captured:
                    frame = captured[t_idx]
                    actual_idx = t_idx
                else:
                    # Handle slightly overestimated header frame_count gracefully
                    nearest = min(avail_keys, key=lambda k: abs(k - t_idx))
                    frame = captured[nearest] if nearest in captured else last_valid
                    actual_idx = nearest
                selected_bgr.append(frame)
                timestamps.append(min(effective_duration, actual_idx / fps))
        else:
            # Fallback for VFR / unknown frame_count videos
            decoded: list[tuple[np.ndarray, float]] = []
            max_ms = effective_duration * 1000.0
            while len(decoded) < MAX_DECODE_FRAMES:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                if decoded and pos_ms > max_ms + 50.0:
                    break
                decoded.append((frame, pos_ms / 1000.0))

            if not decoded:
                raise ValidationError("No readable video frames found in the MP4.")

            picks = [
                int(round(x)) for x in np.linspace(0, len(decoded) - 1, num_frames)
            ]
            for pick in picks:
                frame, ts = decoded[pick]
                selected_bgr.append(frame)
                timestamps.append(ts)
            if fps <= 0:
                fps = len(decoded) / max(effective_duration, 1e-3)
    finally:
        cap.release()

    pil_frames: list[Image.Image] = []
    for bgr in selected_bgr:
        if bgr.shape[1] != target_w or bgr.shape[0] != target_h:
            bgr = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_frames.append(Image.fromarray(rgb))

    return VideoData(
        frames=pil_frames,
        timestamps_sec=timestamps,
        original_duration_sec=duration,
        effective_duration_sec=effective_duration,
        original_fps=fps,
        width=target_w,
        height=target_h,
        has_audio_stream=has_audio,
        was_trimmed=was_trimmed,
    )


# ---- Audio extraction & MERT waveform preparation (matching evaluation/evaluate.py) ----

def extract_audio_wav(
    media_path: Path,
    out_wav_path: Path,
    max_seconds: float = MAX_VIDEO_SECONDS,
) -> bool:
    """Extract up to max_seconds of mono PCM audio to out_wav_path.

    Returns True if an audio track was extracted, False if the media had no audio.
    """
    ffmpeg = find_ffmpeg()
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        str(media_path),
        "-vn",
        "-t",
        f"{min(max_seconds, MAX_VIDEO_SECONDS):.6f}",
        "-ac",
        "1",
        "-acodec",
        "pcm_s16le",
        str(out_wav_path),
    ]
    proc = _run_ffmpeg(cmd)
    if proc.returncode != 0 or not out_wav_path.is_file() or out_wav_path.stat().st_size <= 44:
        logger.info("No usable audio track extracted from %s", media_path.name)
        return False
    return True


def load_waveform(wav_path: str | Path) -> np.ndarray:
    """Load a 10 s mono waveform at 24 kHz for MERT-v1-330M.

    Crops or zero-pads at the file's native sample rate and resamples afterwards,
    matching evaluation/evaluate.py and training preprocessing.
    """
    wav, sr = sf.read(str(wav_path))
    if wav.ndim == 2:
        wav = wav[:, 0]
    wav = np.asarray(wav, dtype=np.float64)

    want = int(round(AUDIO_SECONDS * sr))
    if len(wav) > want:
        wav = wav[:want]
    elif len(wav) < want:
        wav = np.pad(wav, (0, want - len(wav)), mode="constant", constant_values=0.0)

    if sr != AUDIO_SR:
        try:
            import librosa

            wav = librosa.resample(wav, orig_sr=sr, target_sr=AUDIO_SR, res_type="fft")
        except ImportError:
            from scipy.signal import resample

            wav = resample(wav, AUDIO_SAMPLES)

    # Guarantee exact 240,000 samples (749 MERT tokens) across all source sample rates
    if len(wav) > AUDIO_SAMPLES:
        wav = wav[:AUDIO_SAMPLES]
    elif len(wav) < AUDIO_SAMPLES:
        wav = np.pad(wav, (0, AUDIO_SAMPLES - len(wav)), mode="constant", constant_values=0.0)
    return wav


def silent_waveform() -> np.ndarray:
    """Return 10 s of zeros at 24 kHz (matching evaluation/evaluate.py)."""
    return np.zeros(AUDIO_SAMPLES, dtype=np.float64)


# ---- Visualization & MP4 rendering ----

def overlay_mask_on_frame(
    frame_pil: Image.Image,
    binary_mask: np.ndarray,
    color_rgb: tuple[int, int, int] = (0, 220, 120),
    alpha: float = 0.45,
    draw_contour: bool = True,
) -> Image.Image:
    """Blend a binary mask onto an RGB PIL frame with a crisp contour outline."""
    img = np.array(frame_pil, dtype=np.uint8).copy()
    mask_bool = np.asarray(binary_mask, dtype=bool)
    if mask_bool.shape != img.shape[:2]:
        mask_u8 = cv2.resize(
            mask_bool.astype(np.uint8),
            (img.shape[1], img.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        mask_bool = mask_u8 > 0

    if mask_bool.any():
        color_arr = np.array(color_rgb, dtype=np.float32)
        blended = (
            img[mask_bool].astype(np.float32) * (1.0 - alpha) + color_arr * alpha
        )
        img[mask_bool] = np.clip(blended, 0, 255).astype(np.uint8)

        if draw_contour:
            contours, _ = cv2.findContours(
                mask_bool.astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            cv2.drawContours(img, contours, -1, color_rgb, thickness=2)

    return Image.fromarray(img)


def render_frames_to_mp4(
    frames: list[Image.Image],
    out_mp4_path: Path,
    duration_sec: float,
    audio_wav_path: Optional[Path] = None,
    out_fps: int = 24,
) -> Path:
    """Encode PIL frames into a browser-playable H.264 MP4 (optionally muxing audio)."""
    if not frames:
        raise ValueError("Cannot render an empty frame list to MP4.")

    ffmpeg = find_ffmpeg()
    out_mp4_path = out_mp4_path.resolve()
    out_mp4_path.parent.mkdir(parents=True, exist_ok=True)

    safe_duration = max(0.2, min(float(duration_sec), MAX_VIDEO_SECONDS))
    per_frame_dt = safe_duration / len(frames)

    with tempfile.TemporaryDirectory(prefix="misa_render_") as tmp_str:
        tmp_dir = Path(tmp_str)
        concat_lines: list[str] = []
        last_name = ""
        for idx, frame in enumerate(frames):
            fname = f"frame_{idx:04d}.png"
            frame.save(tmp_dir / fname, format="PNG")
            concat_lines.append(f"file '{fname}'")
            concat_lines.append(f"duration {per_frame_dt:.6f}")
            last_name = fname
        # FFmpeg concat demuxer requires repeating the last frame entry
        # so its duration directive is honored.
        concat_lines.append(f"file '{last_name}'")
        (tmp_dir / "concat.txt").write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

        cmd = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-f",
            "concat",
            "-i",
            "concat.txt",
        ]
        if audio_wav_path is not None and audio_wav_path.is_file():
            cmd.extend(["-i", str(audio_wav_path.resolve())])

        cmd.extend([
            "-vf",
            f"scale=trunc(iw/2)*2:trunc(ih/2)*2,fps={out_fps}",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
        ])

        if audio_wav_path is not None and audio_wav_path.is_file():
            cmd.extend(["-c:a", "aac", "-b:a", "128k"])

        cmd.extend([
            "-t",
            f"{safe_duration:.6f}",
            "-movflags",
            "+faststart",
            str(out_mp4_path),
        ])

        proc = _run_ffmpeg(cmd, cwd=tmp_dir)
        if proc.returncode != 0 or not out_mp4_path.is_file():
            logger.error("ffmpeg encoding failed: %s", proc.stderr)
            raise RuntimeError("Failed to encode output segmentation MP4 video.")

    return out_mp4_path


# ---- Model loading (mirroring evaluation/evaluate.py) ----

def _add_special_tokens(model, tokenizer) -> None:
    tokenizer.add_tokens(["[SEG]", "<p>", "</p>", "<vp>", "</vp>"], special_tokens=True)
    model.language_model.resize_token_embeddings(len(tokenizer))
    model.seg_token_idx = tokenizer.convert_tokens_to_ids("[SEG]")


def _add_audio_tokens(model, tokenizer) -> None:
    added = tokenizer.add_tokens(
        ["<AUD_CONTEXT>", "<aud>", "</aud>"], special_tokens=True
    )
    if added > 0:
        model.language_model.resize_token_embeddings(len(tokenizer))
    model.aud_context_token_id = tokenizer.convert_tokens_to_ids("<AUD_CONTEXT>")
    model.aud_start_token_id = tokenizer.convert_tokens_to_ids("<aud>")
    model.aud_end_token_id = tokenizer.convert_tokens_to_ids("</aud>")


def _take(state_dict: dict, prefix: str) -> dict:
    return {k.replace(prefix, ""): v for k, v in state_dict.items() if prefix in k}


def resolve_checkpoint_path(
    checkpoint_path: Optional[str | Path] = None,
    checkpoint_repo: Optional[str] = None,
    checkpoint_filename: Optional[str] = None,
    checkpoint_revision: Optional[str] = None,
) -> Path:
    """Resolve the MISA checkpoint from local path, repo defaults, or Hugging Face Hub."""
    explicit = checkpoint_path or os.environ.get("MISA_CHECKPOINT_PATH")
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"MISA checkpoint not found at: {path}")
        return path

    demo_dir = Path(__file__).resolve().parent
    local_candidates = [
        demo_dir / "finetune.pth",
        demo_dir / "checkpoints" / "finetune.pth",
        demo_dir.parent / "checkpoints" / "finetune.pth",
    ]
    for candidate in local_candidates:
        if candidate.is_file():
            return candidate.resolve()

    repo_id = checkpoint_repo or os.environ.get("MISA_CHECKPOINT_REPO")
    if repo_id:
        from huggingface_hub import hf_hub_download

        filename = (
            checkpoint_filename
            or os.environ.get("MISA_CHECKPOINT_FILENAME")
            or "finetune.pth"
        )
        revision = checkpoint_revision or os.environ.get("MISA_CHECKPOINT_REVISION") or None
        token = os.environ.get("HF_TOKEN") or None
        logger.info("Downloading checkpoint %s from %s", filename, repo_id)
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            token=token,
        )
        return Path(downloaded).resolve()

    raise FileNotFoundError(
        "No MISA checkpoint ('finetune.pth') configured. Set MISA_CHECKPOINT_REPO "
        "(Hugging Face model repo ID hosting finetune.pth) or MISA_CHECKPOINT_PATH "
        "(local path to finetune.pth), or place finetune.pth in demo/checkpoints/."
    )


_IGNORED_CKPT_MODULES = ("mmengine", "xtuner", "mmcv", "mmdet", "deepspeed")


class _IgnoredMetaType(type):
    """Metaclass absorbing class-level attribute lookups (e.g., HistoryBuffer.min)."""

    def __getattr__(cls, name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _IgnoredCheckpointMeta()


class _IgnoredCheckpointMeta(metaclass=_IgnoredMetaType):
    """Harmless stub absorbing unused mmengine/xtuner metadata objects during torch.load."""

    def __new__(cls, *args, **kwargs):
        return super().__new__(cls)

    def __init__(self, *args, **kwargs) -> None:
        pass

    def __setstate__(self, _state) -> None:
        pass

    def __setitem__(self, _key, _value) -> None:
        pass

    def __getattr__(self, name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return self

    def append(self, _item) -> None:
        pass

    def extend(self, _items) -> None:
        pass

    def __call__(self, *args, **kwargs):
        return self


def _build_compat_pickle_module() -> types.ModuleType:
    """Return a pickle-compatible module that skips missing training-only metadata classes."""

    class _CompatUnpickler(pickle.Unpickler):
        def find_class(self, mod_name: str, name: str):
            try:
                return super().find_class(mod_name, name)
            except (ModuleNotFoundError, ImportError, AttributeError):
                top_pkg = mod_name.split(".", 1)[0]
                if top_pkg in _IGNORED_CKPT_MODULES:
                    return _IgnoredCheckpointMeta
                raise

    compat = types.ModuleType("misa_compat_pickle")
    for attr in dir(pickle):
        setattr(compat, attr, getattr(pickle, attr))
    compat.Unpickler = _CompatUnpickler
    return compat


def load_checkpoint_state_dict(ckpt_path: str | Path) -> dict[str, torch.Tensor]:
    """Load only the tensor state_dict from a MISA .pth checkpoint without requiring mmengine."""
    # TODO(security): MISA checkpoints are saved by MMEngine/XTuner as pickled
    # dicts containing a 'state_dict' key alongside training metadata, which
    # requires weights_only=False. Only load trusted checkpoints.
    raw_ckpt = torch.load(
        str(ckpt_path),
        map_location="cpu",
        weights_only=False,
        pickle_module=_build_compat_pickle_module(),
    )
    if isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt:
        state_dict = raw_ckpt["state_dict"]
    elif isinstance(raw_ckpt, dict):
        state_dict = raw_ckpt
    else:
        raise ValueError("Unexpected checkpoint format: expected a dict or state_dict.")

    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("Checkpoint state_dict is empty or invalid.")
    return state_dict


def default_base_model_dir() -> Path:
    env_dir = os.environ.get("MISA_BASE_MODEL_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return (Path(hf_home).expanduser() / "misa_base_model").resolve()
    return (Path(__file__).resolve().parent / "base_model").resolve()


class MISAInferenceEngine:
    """Thread-safe wrapper around MISA model staging, loading, and video inference."""

    def __init__(
        self,
        base_model_dir: Optional[str | Path] = None,
        checkpoint_path: Optional[str | Path] = None,
        checkpoint_repo: Optional[str] = None,
        checkpoint_filename: Optional[str] = None,
        sampled_frames: int = NUM_FRAMES,
    ) -> None:
        self.base_model_dir = (
            Path(base_model_dir).expanduser().resolve()
            if base_model_dir
            else default_base_model_dir()
        )
        self.checkpoint_path_arg = checkpoint_path
        self.checkpoint_repo = checkpoint_repo
        self.checkpoint_filename = checkpoint_filename
        self.sampled_frames = sampled_frames

        self._lock = threading.Lock()
        self._model = None
        self._tokenizer = None
        self._audio_processor = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def ensure_loaded(self) -> None:
        """Stage base model if needed and load MISA weights onto CUDA once."""
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            self._load_locked()

    def _load_locked(self) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA GPU is required for MISA inference (Sa2VA-1B + SAM2 use CUDA/bfloat16). "
                "Please assign a GPU runtime (e.g., L4, A10G, or ZeroGPU) in Hugging Face Spaces."
            )

        from transformers import (
            AutoModel,
            AutoModelForCausalLM,
            AutoTokenizer,
            Wav2Vec2FeatureExtractor,
        )

        staged_dir = prepare_base_model(
            out_dir=self.base_model_dir,
            repo_id=BASE_REPO,
            revision=BASE_REVISION,
        )
        ckpt_path = resolve_checkpoint_path(
            checkpoint_path=self.checkpoint_path_arg,
            checkpoint_repo=self.checkpoint_repo,
            checkpoint_filename=self.checkpoint_filename,
        )

        logger.info("Loading patched base model from %s", staged_dir)
        model = AutoModelForCausalLM.from_pretrained(
            str(staged_dir),
            torch_dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            trust_remote_code=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            str(staged_dir),
            trust_remote_code=True,
        )

        logger.info("Loading MISA checkpoint from %s", ckpt_path)
        state_dict = load_checkpoint_state_dict(ckpt_path)

        model.grounding_encoder.load_state_dict(
            _take(state_dict, "grounding_encoder."), strict=False
        )
        model.text_hidden_fcs.load_state_dict(_take(state_dict, "text_hidden_fcs."))

        logger.info("Attaching audio encoder %s", AUDIO_ENCODER)
        token = os.environ.get("HF_TOKEN") or None
        model.audio_model = AutoModel.from_pretrained(
            AUDIO_ENCODER, trust_remote_code=True, token=token
        ).cuda()
        llm_dim = model.language_model.config.hidden_size
        model.audio_projector = torch.nn.Sequential(
            torch.nn.LayerNorm(AUDIO_DIM),
            torch.nn.Linear(AUDIO_DIM, llm_dim),
            torch.nn.GELU(),
            torch.nn.Linear(llm_dim, llm_dim),
        ).cuda()
        model.audio_projector.load_state_dict(
            _take(state_dict, "mllm.model.audio_projector.")
        )

        _add_special_tokens(model, tokenizer)
        _add_audio_tokens(model, tokenizer)

        # Fine-tuned language model weights are stored as a LoRA adapter over the base LLM
        model.wrap_llm_lora()
        model.language_model.load_state_dict(
            _take(state_dict, "mllm.model.language_model."), strict=False
        )
        model.language_model.merge_and_unload()

        del state_dict
        gc.collect()

        model.use_audio = True
        model.num_aud_tokens = NUM_AUD_TOKENS
        model.sampled_frames = self.sampled_frames

        for module in (
            model.vision_model,
            model.language_model,
            model.grounding_encoder,
            model.audio_model,
            model.audio_projector,
            model.text_hidden_fcs,
            model.mlp1,
        ):
            module.to(torch.bfloat16)
        model.eval()

        audio_processor = Wav2Vec2FeatureExtractor.from_pretrained(
            AUDIO_ENCODER, trust_remote_code=True, token=token
        )

        self._model = model
        self._tokenizer = tokenizer
        self._audio_processor = audio_processor
        logger.info("MISA inference engine ready on CUDA.")

    def _prepare_audio_features(self, wav: np.ndarray) -> torch.Tensor:
        values = self._audio_processor(
            torch.from_numpy(wav),
            sampling_rate=AUDIO_SR,
            return_tensors="pt",
        ).input_values
        return values.to(torch.bfloat16).cuda()

    def predict(
        self,
        video_path: str | Path,
        expression: str,
        output_dir: str | Path,
        audio_mode: str = "original",
        custom_audio_path: Optional[str | Path] = None,
        trim_to_10s: bool = False,
        mask_threshold: float = 0.5,
        overlay_alpha: float = 0.45,
        mask_color_name: str = "Emerald Green",
    ) -> SegmentationResult:
        """Run end-to-end MISA inference on a <=10 s MP4 video and render outputs."""
        t0 = time.perf_counter()

        # 1. Validate inputs before touching the GPU
        _, prompt_text = sanitize_expression(expression)
        video_data = load_video_frames(
            video_path, num_frames=self.sampled_frames, trim_to_10s=trim_to_10s
        )
        if audio_mode not in ("original", "silent", "custom"):
            raise ValidationError("Invalid audio mode selection.")
        mask_threshold = float(np.clip(mask_threshold, 0.05, 0.95))
        overlay_alpha = float(np.clip(overlay_alpha, 0.05, 0.95))
        color_rgb = MASK_COLORS_RGB.get(mask_color_name, MASK_COLORS_RGB["Emerald Green"])

        out_root = Path(output_dir).resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        run_id = uuid.uuid4().hex
        run_dir = (out_root / run_id).resolve()
        if not str(run_dir).startswith(str(out_root) + os.sep):
            raise RuntimeError("Invalid output directory path.")
        run_dir.mkdir(parents=True, exist_ok=True)

        # 2. Prepare audio waveform (always constrained to <= 10 s)
        mux_audio_wav: Optional[Path] = None
        audio_note = ""
        extracted_wav = run_dir / "audio_input.wav"

        if audio_mode == "silent":
            wav = silent_waveform()
            audio_note = "Silent audio ablation (zeros fed to MERT)."
        elif audio_mode == "custom":
            if not custom_audio_path:
                raise ValidationError(
                    "Please upload a replacement audio file when using custom audio mode."
                )
            validated_audio = validate_audio_file(custom_audio_path)
            ok = extract_audio_wav(
                validated_audio, extracted_wav, max_seconds=video_data.effective_duration_sec
            )
            if not ok:
                raise ValidationError("Could not decode the uploaded replacement audio file.")
            wav = load_waveform(extracted_wav)
            mux_audio_wav = extracted_wav
            audio_note = "Custom replacement audio (counterfactual intervention)."
        else:
            validated_video = Path(video_path).resolve()
            if video_data.has_audio_stream and extract_audio_wav(
                validated_video, extracted_wav, max_seconds=video_data.effective_duration_sec
            ):
                wav = load_waveform(extracted_wav)
                mux_audio_wav = extracted_wav
                audio_note = "Original video soundtrack (24 kHz mono, 10 s window)."
            else:
                wav = silent_waveform()
                audio_note = "No audio stream found in MP4; fell back to silent audio."

        # 3. Run MISA inference under lock
        self.ensure_loaded()
        with self._lock:
            audio_tensor = self._prepare_audio_features(wav)
            with torch.no_grad():
                raw_result = self._model.predict_forward(
                    video=video_data.frames,
                    text=prompt_text,
                    audio=audio_tensor,
                    tokenizer=self._tokenizer,
                )

            prediction_text = str(raw_result.get("prediction", "")).strip()
            logit_masks = raw_result.get("logit_masks", [])
            abstained = len(logit_masks) == 0

            if not abstained:
                # Shape: (T, H, W)
                logits = logit_masks[0].float().cpu()
                binary_masks = (logits.sigmoid() > mask_threshold).numpy()
            else:
                binary_masks = np.zeros(
                    (len(video_data.frames), video_data.height, video_data.width),
                    dtype=bool,
                )

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # 4. Render overlay frames, binary mask frames, and output MP4s
        overlay_pils: list[Image.Image] = []
        overlay_gallery: list[tuple[Image.Image, str]] = []
        mask_pils: list[Image.Image] = []
        per_frame_cov: list[float] = []

        for idx, frame_pil in enumerate(video_data.frames):
            mask = binary_masks[idx] if idx < len(binary_masks) else np.zeros(
                (video_data.height, video_data.width), dtype=bool
            )
            cov_pct = float(mask.mean() * 100.0)
            per_frame_cov.append(cov_pct)

            overlaid = overlay_mask_on_frame(
                frame_pil, mask, color_rgb=color_rgb, alpha=overlay_alpha
            )
            overlay_pils.append(overlaid)
            ts = video_data.timestamps_sec[idx] if idx < len(video_data.timestamps_sec) else float(idx)
            caption = f"Frame {idx + 1} ({ts:.1f}s) | {cov_pct:.1f}% mask"
            overlay_gallery.append((overlaid, caption))

            mask_u8 = (mask.astype(np.uint8) * 255)
            mask_pils.append(Image.fromarray(mask_u8).convert("RGB"))

        overlay_mp4 = render_frames_to_mp4(
            overlay_pils,
            run_dir / "segmented_overlay.mp4",
            duration_sec=video_data.effective_duration_sec,
            audio_wav_path=mux_audio_wav,
        )
        mask_mp4 = render_frames_to_mp4(
            mask_pils,
            run_dir / "segmented_mask.mp4",
            duration_sec=video_data.effective_duration_sec,
            audio_wav_path=None,
        )

        # Clean up intermediate WAV now that MP4 muxing is complete
        if extracted_wav.exists():
            try:
                extracted_wav.unlink()
            except OSError:
                pass

        elapsed = time.perf_counter() - t0
        mean_cov = float(np.mean(per_frame_cov)) if per_frame_cov else 0.0

        return SegmentationResult(
            overlay_video_path=overlay_mp4,
            mask_video_path=mask_mp4,
            overlay_frames=overlay_gallery,
            prediction_text=prediction_text,
            prompt_text=prompt_text,
            abstained=abstained,
            original_duration_sec=video_data.original_duration_sec,
            effective_duration_sec=video_data.effective_duration_sec,
            was_trimmed=video_data.was_trimmed,
            resolution=(video_data.width, video_data.height),
            audio_mode=audio_mode,
            audio_note=audio_note,
            mean_mask_coverage_pct=mean_cov,
            per_frame_coverage_pct=per_frame_cov,
            inference_seconds=elapsed,
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--video", required=True, help="Input MP4 video (max 10 s).")
    parser.add_argument(
        "--expression", required=True, help="Referring expression to segment."
    )
    parser.add_argument(
        "--out", default="segmented.mp4", help="Output overlay MP4 path."
    )
    parser.add_argument(
        "--mask-out", default=None, help="Optional output binary mask MP4 path."
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Patched base model directory (auto-staged if missing).",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to MISA finetune.pth checkpoint (or set MISA_CHECKPOINT_REPO).",
    )
    parser.add_argument(
        "--checkpoint-repo",
        default=None,
        help="Hugging Face model repo ID hosting finetune.pth.",
    )
    parser.add_argument(
        "--audio-mode",
        default="original",
        choices=("original", "silent", "custom"),
        help="Audio condition fed to MISA.",
    )
    parser.add_argument(
        "--custom-audio",
        default=None,
        help="Replacement audio file when --audio-mode custom is used.",
    )
    parser.add_argument(
        "--trim",
        action="store_true",
        help="Trim videos longer than 10 s to the first 10 s instead of rejecting.",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5, help="Mask sigmoid threshold."
    )
    parser.add_argument(
        "--alpha", type=float, default=0.45, help="Mask overlay opacity."
    )
    args = parser.parse_args()

    engine = MISAInferenceEngine(
        base_model_dir=args.model_path,
        checkpoint_path=args.checkpoint,
        checkpoint_repo=args.checkpoint_repo,
    )

    with tempfile.TemporaryDirectory(prefix="misa_cli_") as work_dir:
        res = engine.predict(
            video_path=args.video,
            expression=args.expression,
            output_dir=work_dir,
            audio_mode=args.audio_mode,
            custom_audio_path=args.custom_audio,
            trim_to_10s=args.trim,
            mask_threshold=args.threshold,
            overlay_alpha=args.alpha,
        )
        out_path = Path(args.out).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(res.overlay_video_path, out_path)
        print(f"[done] Overlay video written to {out_path}")

        if args.mask_out:
            mask_out = Path(args.mask_out).resolve()
            mask_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(res.mask_video_path, mask_out)
            print(f"[done] Binary mask video written to {mask_out}")

        status = "ABSTAINED (no [SEG])" if res.abstained else f"SEGMENTED ({res.mean_mask_coverage_pct:.1f}% avg mask)"
        print(f"[info] Status: {status}")
        print(f"[info] Model output: {res.prediction_text}")
        print(f"[info] Duration: {res.effective_duration_sec:.2f}s / {res.original_duration_sec:.2f}s | {res.audio_note}")
        print(f"[info] Elapsed: {res.inference_seconds:.2f}s")


if __name__ == "__main__":
    main()
