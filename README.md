# Improving Audio Grounding in Referring Audio-Visual Segmentation via Counterfactual Audio-Text Intervention
 
This repository holds the code and metadata for CATI, a counterfactual augmentation that
holds the visual frames fixed while manipulating the audio and the referring expression
together, so the correct target mask changes with the audio alone; MISA, the model it is
trained on; and C-Ref-AVSBench, a leakage-filtered modality-split evaluation set.
 
## Layout
 
| Folder | Contents |
| :-- | :-- |
| `data/` | Metadata for every dataset and split used in the paper |
| `benchmark/` | Scripts to build C-Ref-AVSBench from the Ref-AVSBench metadata |
| `cati/` | Generation of the counterfactual audio (see `cati/README.md`) |
| `training/` | Pretraining and instruction tuning of MISA (see `training/README.md`) |
| `evaluation/` | Inference, metrics and confidence-interval analysis (see `evaluation/README.md`) |
 
Each code folder has its own README with its requirements and commands. This file
describes the metadata and the external data each stage needs.
 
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
 
The metadata carries IDs, not media. Frames, masks and audio come from the source
datasets below, indexed by `vid` and `fid`.
 
## External data
 
Which of these you need depends on the stage you want to run.
 
| Source | Needed for | Where |
| :-- | :-- | :-- |
| Ref-AVS | Every stage: the frames, masks and soundtracks | https://github.com/GeWu-Lab/Ref-AVS |
| MUSIC21 | CATI generation, Sampling path; also supplies `MUSIC21_solo_videos.json` | https://github.com/roudimit/MUSIC_dataset |
| AudioCaps | Stage 1, audio-text alignment | https://github.com/cdjkim/audiocaps |
| MusicQA | Stage 1, audio-text alignment | https://huggingface.co/datasets/mu-llama/MusicQA |
| SAM 2 (large) | Training: the segmentation backbone's checkpoint | https://github.com/facebookresearch/sam2 |
 
## Artifacts
 
| Artifact | Contents | Where |
| :-- | :-- | :-- |
| Data | The generated audio: `training_augmentation_audio/` and `counterfactual_testing_audio/`, each sample holding its mixture and the stems it was built from | https://anonymous-hf.com/a/38sx3ye9nik3/ |
| Model | `pretrain.pth` from stage 1 and `finetune.pth` from stage 2, the checkpoint that reproduces the reported results | https://anonymous-hf.com/a/nv7f1271x2ft/ |
 
With the data artifact, `benchmark/` is not needed to generate the evaluation split. `cati/` is not needed to train: the counterfactual audio is already generated. With the model artifact, `training/` is not needed to evaluate.
 