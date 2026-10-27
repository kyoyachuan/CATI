# CATI — Counterfactual Audio-Text Intervention

Reference implementation of the data pipeline: one script, three stages.

## Install

    pip install -r requirements.txt     # demucs is only needed for `separate`

## Layout

    <media-root>/<vid>/audio.wav              input soundtrack
    <media-root>/<vid>/stems/*.wav            written by `separate`
    <music-root>/<category>/<id>.wav          solo recordings (MUSIC21), listed in the index
    <out-root>/<aid>/target.wav               manipulated target stem
    <out-root>/<aid>/ref.wav                  manipulated reference stem
    <out-root>/<aid>/audio.wav                the mixture the model consumes

## Selection files

These decide which samples are intervened on; the script applies no filtering
of its own. Required columns are `vid`, `fid`, `subcategory`. `split` is carried
through to the output.

On the sampling path the reference category is another category appearing in the
same video, so the pair is within-scene.

## Run

    python cati.py separate --media-root ./media --videos data/videos.csv

    python cati.py generate \
        --sep-set data/d_separation_sets.csv \
        --samp-set data/d_sampling_sets.csv \
        --media-root ./media \
        --music-root ./music_solo --music-index data/music_index.json \
        --out-root ./augmented --out-metadata augmented_metadata.csv

    python cati.py verify --metadata augmented_metadata.csv --data-root ./augmented

Verification is a separate stage and is off by default; `generate --verify` runs
it immediately afterwards.

## Output

`augmented_metadata.csv`:

    vid,subcategory,fid,split,aid,exp,type
