# CATI — generating the counterfactual audio
 
`cati.py` builds the counterfactual training set. The visual frames and the target mask
stay fixed; the audio is manipulated and paired with a matched referring expression, so
the correct target changes with the audio alone.
 
If you only want to train or evaluate, the generated audio is published as the data
artifact (see the root README) and this stage can be skipped.

<p align="center">
  <img src="../page/assets/figures/fig3_cati_pipeline.png" width="92%" alt="CATI three-stage counterfactual audio-text intervention pipeline">
</p>
<p align="center">
  <em>CATI pipeline: Source Decomposition (Separation / Sampling), State Manipulation, and Counterfactual Composition.</em>
</p>

<p align="center">
  <img src="../page/assets/figures/fig9_cati_examples.png" width="88%" alt="Concrete examples of Separation-based and Sampling-based CATI workflows">
</p>
<p align="center">
  <em>Concrete examples of (a) Separation (ht-demucs) and (b) Sampling (MUSIC21) counterfactual generation.</em>
</p>

## Install
 
    pip install -r requirements.txt
 
## What you need
 
| | |
| :-- | :-- |
| Ref-AVS media | the soundtracks, under `--media-root` as `<media-root>/<vid>/audio.wav` |
| MUSIC21 solo recordings | under `--music-root`, for the Sampling path |
| `MUSIC21_solo_videos.json` | the MUSIC21 index, from https://github.com/roudimit/MUSIC_dataset — place it in `../data/` |
| `../data/d_separation_sets.csv`, `../data/d_sampling_sets.csv` | the two selections, already in this repository |
 
## Run
 
Three stages. The first two are needed; verification is optional and off by default.
 
### 1. Separate
 
Splits each soundtrack of the Separation set into vocal and non-vocal stems with
ht-demucs, so the two can be manipulated relative to each other.
 
    python cati.py separate \
        --media-root ./media \
        --videos ../data/d_separation_sets.csv
 
### 2. Generate
 
Applies the keyword-conditioned manipulation and composes the counterfactual mixture.
 
    python cati.py generate \
        --sep-set ../data/d_separation_sets.csv \
        --samp-set ../data/d_sampling_sets.csv \
        --media-root ./media \
        --music-root ./music_solo \
        --music-index ../data/MUSIC21_solo_videos.json \
        --out-root ./augmented \
        --out-metadata augmented_metadata.csv
 
Each sample is written to `<out-root>/<aid>/`:
 
| File | Contents |
| :-- | :-- |
| `audio.wav` | the counterfactual mixture — the model input |
| `target.wav` | the manipulated target stem |
| `ref.wav` | the manipulated reference stem, when the sample has one |
 
The metadata written to `--out-metadata` has the columns `vid`, `subcategory`, `fid`,
`split`, `aid`, `exp`, `type`, where `aid` is the sample directory name and `type` is one
of `loudest_volume`, `lowest_volume`, `fastest_speed`, `slowest_speed`,
`longest_duration`, `shortest_duration`, `first_sounding`, `last_sounding`,
`sounding_source`, `muted_instrument`.
 
All audio is mono at 24 kHz. Clips are 10 s.
 
### 3. Verify (optional)
 
    python cati.py verify \
        --metadata augmented_metadata.csv \
        --data-root ./augmented
 
Pass `--verify` to `generate` to run this immediately afterwards.

## Label noise
 
`build_label_noise.py` builds the mislabelled training sets for the robustness study. A
noisy row keeps its audio and its target mask and carries an expression drawn from a
different keyword: the mixture was manipulated to satisfy one relation and the text asks
for another. `--ratio 1.0` reproduces the random-expression row of the state-manipulation
comparison.
 
    python build_label_noise.py --metadata augmented_metadata.csv \
        --ratio 0.10 --out ../data/cati_train_noisy_r10.csv

## OmniSep separation for the counterfactual paired test set

## What you need
 
| | |
| :-- | :-- |
| a trained OmniSep run directory | containing `checkpoints/best_model.pt` and `train-args.json` |
| the soundtracks | `<media-root>/<vid>/audio.wav` |
| `../data/counterfactual_candidate_sources.csv` | the sources to separate: `vid`, `subcategory`, 348 stems over 199 videos, already in this repository |
 
OmniSep itself is not vendored here; `clipsep`, `omnisep`, `utils` and ImageBind come
from the OmniSep release.
 
### Run
 
    cd OmniSep/omnisep
    OMP_NUM_THREADS=1 python infer_omnisep.py \
        -o <trained-omnisep-run-dir> \
        --selection ../data/counterfactual_candidate_sources.csv \
        --media-root ./media

## Composing the counterfactual paired test set
 
## What you need
 
| | |
| :-- | :-- |
| the OmniSep stems | `<media-root>/<vid>/<stems-dir>/<subcategory>.wav`, one per separated source |
| `../data/counterfactual_composition_targets.csv` | the targets to compose: `vid`, `subcategory`, `fid`, `split`, 20 targets over 10 videos, already in this repository |
 
### Run
 
    python cati.py generate \
        --stems omnisep \
        --skip-sampling \
        --sep-set ../data/counterfactual_composition_targets.csv \
        --media-root ./media \
        --out-root ./counterfactual_testing_audio \
        --out-metadata counterfactual_testing.csv
 
    python cati.py verify \
        --metadata counterfactual_testing.csv \
        --data-root ./counterfactual_testing_audio

## Acknowledgements

Counterfactual paired test set source separation builds on [OmniSep](https://github.com/Exgc/OmniSep), and soundtracks / metadata derive from [Ref-AVS](https://github.com/GeWu-Lab/Ref-AVS).
 