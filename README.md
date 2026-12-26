<div align="center">

# Improving Audio Grounding in Referring Audio-Visual Segmentation via Counterfactual Audio-Text Intervention

**Published in Transactions on Machine Learning Research (TMLR'26)**

[Jun-Chuan Chiew](https://kyoyachuan.github.io/)<sup>1</sup>,
[Ching-Chun Huang](https://acm.cs.nycu.edu.tw/)<sup>1</sup>,
[Chien-Yi Wang](https://chienyiwang.github.io/)<sup>2</sup>,
[Yi-Hsuan Tsai](https://sites.google.com/site/yihsuantsai/)<sup>3</sup>,
[Wei-Chen Chiu](https://walonchiu.github.io/)<sup>1</sup>

<sup>1</sup>Department of Computer Science, National Yang Ming Chiao Tung University, Taiwan &nbsp;&middot;&nbsp; <sup>2</sup>Amazon &nbsp;&middot;&nbsp; <sup>3</sup>Atmanity Inc.

[![Project Page](https://img.shields.io/badge/Project-Page-1d4ed8?logo=githubpages&logoColor=white)](https://kyoyachuan.github.io/CATI/)
[![Paper](https://img.shields.io/badge/Paper-TMLR%2726-b31b1b?logo=openreview&logoColor=white)](https://openreview.net/forum?id=J8039zf6Ym)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-MISA__CATI-ffb000)](https://huggingface.co/kyoyachuan/MISA_CATI)
[![Audio Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Audio-CATI__audio-2563eb)](https://huggingface.co/datasets/kyoyachuan/CATI_audio)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kyoyachuan/CATI/blob/main/demo/CATI_Demo.ipynb)
[![Video](https://img.shields.io/badge/Video-YouTube-ff0000?logo=youtube&logoColor=white)](https://youtu.be/kFSzy3DD_Vs)

</div>

This repository holds the code, metadata, project page, and demo for **CATI**, a counterfactual augmentation that holds the visual frames fixed while manipulating the audio and the referring expression together so the correct target mask changes with the audio alone; **MISA**, the model it is trained on; and **C-Ref-AVSBench**, a leakage-filtered modality-split evaluation set.

<p align="center">
  <img src="./page/assets/figures/fig1_modality_scenarios.png" width="95%" alt="Modality-specific scenarios for audio grounding across Audio-Centric, AV-Grounded, and Visual-Centric queries">
</p>
<p align="center">
  <em>Modality-specific scenarios in Ref-AVS (Audio-Centric, AV-Grounded, and Visual-Centric). Combining MISA with CATI resolves fine-grained volume, rhythm, and temporal acoustic cues without sacrificing visual performance.</em>
</p>

## Method Overview

**CATI (Counterfactual Audio-Text Intervention)** decomposes sound sources via vocal/non-vocal separation (`ht-demucs`) or solo instrument sampling (`MUSIC21`), applies keyword-conditioned acoustic manipulations (volume scaling, rhythm stretching, temporal masking, and sounding/muted), and recomposes counterfactual mixtures paired with matched expressions under fixed visual frames.

<p align="center">
  <img src="./page/assets/figures/fig3_cati_pipeline.png" width="92%" alt="CATI three-stage counterfactual audio-text intervention pipeline">
</p>

**MISA (MERT-based Instructed Segmentation Assistant)** integrates `MERT-v1-330M` into `Sa2VA-1B` (`InternVL2.5-1B` + `SAM 2`) with two-stage audio-text alignment and audio-conditioned instruction tuning with LoRA and rejection supervision.

<p align="center">
  <img src="./page/assets/figures/fig4_misa_architecture.png" width="92%" alt="MISA architecture and two-stage training paradigm">
</p>

## Qualitative Results

<p align="center">
  <img src="./page/assets/figures/fig6_qualitative_results.png" width="92%" alt="Qualitative segmentation results comparing EEMC, MISA, and MISA + CATI on Audio-Centric duration and rhythm queries">
</p>
<p align="center">
  <em>Qualitative comparisons on Audio-Centric duration (Ukulele &amp; Woman) and rhythm (Handpan &amp; Violin) queries across EEMC, MISA, and MISA + CATI.</em>
</p>

## Layout

| Folder | Contents |
| :-- | :-- |
| `data/` | Metadata for every dataset and split used in the paper |
| `benchmark/` | Scripts to build C-Ref-AVSBench from the Ref-AVSBench metadata (see [`benchmark/README.md`](./benchmark/README.md)) |
| `cati/` | Generation of the counterfactual audio (see [`cati/README.md`](./cati/README.md)) |
| `training/` | Pretraining and instruction tuning of MISA (see [`training/README.md`](./training/README.md)) |
| `evaluation/` | Inference, metrics, and confidence-interval analysis (see [`evaluation/README.md`](./evaluation/README.md)) |
| `demo/` | Free Google Colab notebook (`CATI_Demo.ipynb`), Gradio web app, and CLI for 10-second MP4 segmentation (see [`demo/README.md`](./demo/README.md)) |
| `page/` | Static research project page deployed automatically via GitHub Pages (see [`page/README.md`](./page/README.md)) |

Each code folder has its own README with its requirements and commands. This file describes the metadata, external data, and released artifacts each stage needs.

## Metadata

| File | Contents |
| :-- | :-- |
| `ref-avsbench_metadata.csv` | Ref-AVSBench, the original benchmark |
| `c-ref-avsbench_metadata.csv` | C-Ref-AVSBench: the filtered evaluation split, with the modality label per expression (`Audio-Centric`, `AV-Grounded`, `Visual-Centric`) |
| `removed_overlap_vids.csv` | Video IDs shared between the Ref-AVSBench train and test splits, removed when building C-Ref-AVSBench |
| `rephrased-c-ref-avsbench_metadata.csv` | C-Ref-AVSBench expressions rephrased to vary the surface form while preserving the acoustic attribute |
| `human_annotation_samples_c-ref-avsbench.csv` | 100 expressions annotated by hand against the audio-visual content, blind to the rule output, for validating the modality labels |
| `cati_metadata.csv` | The generated counterfactual training set: one row per sample, with its expression and keyword condition |
| `d_separation_sets.csv` | The Separation selection, `D_sep`: samples whose counterfactual audio comes from separating the original soundtrack |
| `d_sampling_sets.csv` | The Sampling selection, `D_samp`: samples whose counterfactual audio is composed from solo recordings |
| `counterfactual_candidate_sources.csv` | The sources separated for the paired test set, `vid` and `subcategory`: 348 sources over 199 videos, the input to `omnisep/infer_omnisep.py` |
| `counterfactual_composition_targets.csv` | The targets kept after listening to those stems, two annotated sources per video: 20 targets over 10 videos, the input to the composition stage |
| `counterfactual_testing.csv` | The counterfactual paired test set: 166 samples (83 pairs) over 10 held-out videos |
| `counterfactual_testing_nonoverlap.csv` | The subset of `counterfactual_testing.csv` whose source YouTube ID appears in no training clip: 98 samples (49 pairs) over 6 videos |
| `counterfactual_testing_rephrased.csv` | Same as `counterfactual_testing.csv` but with rephrased expressions |
| `gemini_prompt.md` | The prompt used to produce the rephrased expressions |

The metadata carries IDs, not media. Frames, masks, and audio come from the source datasets below, indexed by `vid` and `fid`.

## External Data

Which of these you need depends on the stage you want to run.

| Source | Needed for | Where |
| :-- | :-- | :-- |
| Ref-AVS | Every stage: the frames, masks, and soundtracks | https://github.com/GeWu-Lab/Ref-AVS |
| MUSIC21 | CATI generation, Sampling path; also supplies `MUSIC21_solo_videos.json` | https://github.com/roudimit/MUSIC_dataset |
| AudioCaps | Stage 1, audio-text alignment | https://github.com/cdjkim/audiocaps |
| MusicQA | Stage 1, audio-text alignment | https://huggingface.co/datasets/mu-llama/MusicQA |
| SAM 2 (large) | Training: the segmentation backbone's checkpoint | https://github.com/facebookresearch/sam2 |

## Artifacts

| Artifact | Contents | Where |
| :-- | :-- | :-- |
| Audio | The generated audio: `training_augmentation_audio/` and `counterfactual_testing_audio/`, each sample holding its mixture and the stems it was built from | https://huggingface.co/datasets/kyoyachuan/CATI_audio |
| Model | `pretrain.pth` from stage 1 and `finetune.pth` from stage 2, the checkpoint that reproduces the reported results | https://huggingface.co/kyoyachuan/MISA_CATI |

With the audio artifact, `benchmark/` is not needed to generate the evaluation split, and `cati/` is not needed to train because the counterfactual audio is already generated. With the model artifact, `training/` is not needed to evaluate or run the demo.

## Acknowledgements

This codebase builds upon the following open-source projects, and we thank their authors for releasing their code and datasets:

- **Sa2VA**: [https://github.com/bytedance/Sa2VA](https://github.com/bytedance/Sa2VA) (base multimodal segmentation framework, training pipeline, and inference code)
- **Ref-AVS**: [https://github.com/GeWu-Lab/Ref-AVS](https://github.com/GeWu-Lab/Ref-AVS) (Ref-AVSBench dataset, task protocol, and evaluation metrics)
- **OmniSep**: [https://github.com/Exgc/OmniSep](https://github.com/Exgc/OmniSep) (source separation front-end used for constructing the counterfactual paired test set)

This work was supported by the National Science and Technology Council (NSTC), Taiwan, under Grant `NSTC-115-2634-F-A49-011-`, Grant `NSTC-115-2634-F-A49-010-`, Grant `NSTC-115-2628-E-A49-024-`.

## Citation

If you find CATI, MISA, or C-Ref-AVSBench helpful in your research, please cite:

```bibtex
@article{chiew2026improving,
  title   = {Improving Audio Grounding in Referring Audio-Visual Segmentation via Counterfactual Audio-Text Intervention},
  author  = {Jun-Chuan Chiew and Ching-Chun Huang and Chien-Yi Wang and Yi-Hsuan Tsai and Wei-Chen Chiu},
  journal = {Transactions on Machine Learning Research},
  issn    = {2835-8856},
  year    = {2026},
  url     = {https://openreview.net/forum?id=J8039zf6Ym},
  note    = {}
}
```
