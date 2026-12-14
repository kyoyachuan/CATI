# CATI / MISA: Interactive Demo (Google Colab & Local GPU)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kyoyachuan/CATI/blob/main/demo/CATI_Demo.ipynb)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-MISA__CATI-ffb000)](https://huggingface.co/kyoyachuan/MISA_CATI)
[![Audio](https://img.shields.io/badge/%F0%9F%A4%97%20Audio-CATI__audio-2563eb)](https://huggingface.co/datasets/kyoyachuan/CATI_audio)

Interactive web demo, Google Colab notebook, and CLI for **MISA** trained with **CATI** (Counterfactual Audio-Text Intervention), mirroring the model loading and inference pipeline in `../evaluation/`.

Given an **MP4 video clip (constrained to at most 10 seconds)** and a **referring expression**, the demo segments the referred sounding object across 10 uniformly sampled frames and renders:

- **Segmented Video (MP4)** with translucent mask overlay, contour outline, and synchronized audio.
- **Binary Mask Video (MP4)** for downstream use.
- **10-Frame Keyframe Gallery** with per-frame timestamps and mask area percentages.
- **Abstention Detection**, showing when MISA refuses to produce a `[SEG]` token (e.g., under silence or mismatched counterfactual audio).

## Option 1: Run on Google Colab (100% Free GPU)

Click the button below to launch the interactive Gradio demo on a free Google Colab T4 GPU (no local GPU or paid subscription required):

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kyoyachuan/CATI/blob/main/demo/CATI_Demo.ipynb)

1. In Colab, ensure a GPU runtime is enabled: **Runtime -> Change runtime type -> T4 GPU**.
2. Run **Cell 1** to clone the repo and install dependencies.
3. Run **Cell 2** to stage `ByteDance/Sa2VA-1B` + `overlay/modeling_sa2va_chat.py` and download `finetune.pth` from [`kyoyachuan/MISA_CATI`](https://huggingface.co/kyoyachuan/MISA_CATI).
4. Run **Cell 3** to launch the Gradio interface inline (and generate a temporary public `*.gradio.live` link), or use **Cell 4** for direct Python inference on an uploaded MP4.

## Model Architecture & Constraints

| Component | Details |
| :-- | :-- |
| Base VLM + Mask Decoder | `ByteDance/Sa2VA-1B` at pinned revision `1059a41774e0541f4d2a333ae8e9b97b64901f89` with `overlay/modeling_sa2va_chat.py` |
| Audio Encoder | `m-a-p/MERT-v1-330M` (24 kHz mono, 10 s window = 749 audio tokens) |
| Fine-Tuned Weights | `finetune.pth` from [`kyoyachuan/MISA_CATI`](https://huggingface.co/kyoyachuan/MISA_CATI) |
| Input Video | `.mp4` only, **max 10 seconds** (clips > 10.5 s are rejected by default, or optionally trimmed to the first 10 s), max 100 MB |
| Frame Sampling | 10 uniformly sampled frames across the clip (matching `evaluation/evaluate.py`) |
| Hardware | CUDA GPU with ~8-10 GB VRAM (fits on free Colab T4 15 GB GPU) |

## Files in `demo/`

| File | Purpose |
| :-- | :-- |
| `CATI_Demo.ipynb` | One-click Google Colab notebook (free T4 GPU + Gradio UI + direct Python inference) |
| `app.py` | Gradio web interface (defaults to pulling `finetune.pth` from `kyoyachuan/MISA_CATI`) |
| `inference.py` | Video/audio validation, 10 s constraint enforcement, MISA inference, MP4 rendering, and CLI |
| `prepare_base_model.py` | Downloads pinned `ByteDance/Sa2VA-1B` and applies `overlay/modeling_sa2va_chat.py` |
| `overlay/modeling_sa2va_chat.py` | MISA inference overlay (identical to `../evaluation/overlay/modeling_sa2va_chat.py`) |
| `requirements.txt` | Python dependencies |
| `packages.txt` | System packages (`ffmpeg`, `libsndfile1`) |
| `run.sh` | Convenience script to stage the base model and launch locally |

## Option 2: Run Locally on Your Own GPU

### 1. Install dependencies

Requires Python 3.10+, a CUDA GPU, and `ffmpeg` (a fallback binary is also installed via `imageio-ffmpeg`).

```bash
cd demo
pip install -r requirements.txt
```

### 2. Launch the Gradio web demo

```bash
# Auto-downloads finetune.pth from kyoyachuan/MISA_CATI
bash run.sh --preload

# Or use a local checkpoint
bash run.sh --checkpoint ../checkpoints/finetune.pth --preload

# Add --share to generate a temporary public gradio.live link
bash run.sh --preload --share
```

By default, the local server listens on `http://127.0.0.1:7860`.

### 3. Command-line inference (single MP4)

You can also run `inference.py` directly without Gradio:

```bash
python inference.py \
    --video clip_10s.mp4 \
    --expression "the object making the loudest sound" \
    --checkpoint-repo kyoyachuan/MISA_CATI \
    --out segmented.mp4 \
    --mask-out mask.mp4
```

Optional flags:

- `--checkpoint PATH`: local path to `finetune.pth` (instead of `--checkpoint-repo`).
- `--audio-mode {original,silent,custom}`: test silence ablation or counterfactual audio intervention (`--custom-audio replacement.wav`).
- `--trim`: trim clips longer than 10 s to the first 10 s instead of rejecting them.
- `--threshold 0.5`: sigmoid mask threshold.
- `--alpha 0.45`: overlay mask opacity.

## Environment Variables

| Variable | Default | Description |
| :-- | :-- | :-- |
| `MISA_CHECKPOINT_REPO` | `kyoyachuan/MISA_CATI` (in `app.py`) | Hugging Face model repo ID containing `finetune.pth` |
| `MISA_CHECKPOINT_PATH` | *(auto-detect local)* | Local path to `finetune.pth` (overrides repo download) |
| `MISA_CHECKPOINT_FILENAME` | `finetune.pth` | Checkpoint filename inside `MISA_CHECKPOINT_REPO` |
| `MISA_CHECKPOINT_REVISION` | *(main)* | Optional commit/branch/tag for `MISA_CHECKPOINT_REPO` |
| `MISA_BASE_MODEL_DIR` | `./base_model` (or `$HF_HOME/misa_base_model`) | Where the patched `ByteDance/Sa2VA-1B` model is staged |
| `MISA_PRELOAD` | `0` | Set to `1` to load the model eagerly on startup when CUDA is present |
| `GRADIO_SHARE` | `0` | Set to `1` (or pass `--share`) to create a temporary public `gradio.live` link |
| `MISA_MAX_VIDEO_MB` | `100` | Maximum allowed uploaded MP4 size in MB |
| `MISA_OUTPUT_TTL_SECONDS` | `3600` | Lifetime of temporary rendered output videos before automatic cleanup |
| `GRADIO_AUTH` | *(unset)* | Optional `username:password` basic auth for private deployments |
| `HF_TOKEN` | *(unset)* | Hugging Face token if pulling from a private repository |
