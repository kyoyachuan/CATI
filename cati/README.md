# CATI — generating the counterfactual audio
 
`cati.py` builds the counterfactual training set. The visual frames and the target mask
stay fixed; the audio is manipulated and paired with a matched referring expression, so
the correct target changes with the audio alone.
 
If you only want to train or evaluate, the generated audio is published as the data
artifact (see the root README) and this stage can be skipped.
 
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