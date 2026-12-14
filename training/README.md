# MISA — training

Two stages. Stage 1 aligns audio with text so that audio tokens are meaningful to the
language model; stage 2 instruction-tunes on Ref-AVS together with the CATI counterfactual
samples. Both checkpoints are published as the model artifact (see the root README), so
this folder is only needed to retrain.

<p align="center">
  <img src="../page/assets/figures/fig4_misa_architecture.png" width="92%" alt="MISA architecture and two-stage training paradigm">
</p>
<p align="center">
  <em>MISA two-stage training: (a) Audio-Text Alignment on AudioCaps and MusicQA, and (b) Audio-Conditioned Instruction Tuning on Ref-AVS + CATI with LoRA and rejection supervision.</em>
</p>

## Install

    pip install -r requirements.txt

The SAM 2 and Segment Anything sources are vendored under `third_parts/`, so they do not
need installing separately. A CUDA build of PyTorch matching your driver is assumed.

## What you need

| | Stage 1 | Stage 2 |
| :-- | :-- | :-- |
| AudioCaps — https://github.com/cdjkim/audiocaps | ✓ | |
| MusicQA — https://huggingface.co/datasets/mu-llama/MusicQA | ✓ | |
| Ref-AVS media and masks — https://github.com/GeWu-Lab/Ref-AVS | | ✓ |
| CATI counterfactual audio — the data artifact, or generated with `../cati/` | | ✓ |
| SAM 2 large checkpoint — https://github.com/facebookresearch/sam2 | ✓ | ✓ |
| `ByteDance/Sa2VA-1B` | ✓ | ✓ |
| `m-a-p/MERT-v1-330M` | ✓ | ✓ |
| `pretrain.pth` from stage 1 | | ✓ |

Dataset roots, the SAM 2 checkpoint path and the stage 1 checkpoint path are set in the
config files, not on the command line. Edit them before launching.

## Layout

| Path | Contents |
| :-- | :-- |
| `projects/misa/configs/pretrain.py` | Stage 1: audio-text alignment |
| `projects/misa/configs/instruction_tunning.py` | Stage 2: Ref-AVS instruction tuning with CATI |
| `projects/misa/datasets/` | `AudioCaps_Dataset`, `MusicQA_Dataset` for stage 1; `RAVS_Dataset` and `RAVSAugmented_Dataset` for stage 2 |
| `projects/misa/models/` | The MISA model: the audio branch, the SAM 2 predictor and the grounding head |
| `third_parts/` | Vendored SAM 2, Segment Anything and the mmdet losses used by the grounding head |
| `tools/train.py`, `tools/test.py` | Entry points |

## Run (with 8 GPUs)

    # stage 1 — audio-text alignment
    bash tools/dist.sh train projects/misa/configs/pretrain.py 8

    # stage 2 — Ref-AVS instruction tuning with CATI
    bash tools/dist.sh train projects/misa/configs/instruction_tunning.py 8

Stage 2 starts from the stage 1 checkpoint, so set that path in
`instruction_tunning.py` before launching.

## Acknowledgements

This training codebase is built on [Sa2VA](https://github.com/bytedance/Sa2VA) and uses datasets and task definitions from [Ref-AVS](https://github.com/GeWu-Lab/Ref-AVS).
