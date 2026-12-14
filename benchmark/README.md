# C-Ref-AVSBench — building the evaluation split

`build_c_ref_avsbench.py` derives C-Ref-AVSBench from the Ref-AVSBench metadata. It does
two things: it labels each expression by the modality it requires, and it removes test
clips that leak from training, so that a score cannot be obtained by recognising a scene
seen during training.

The resulting files are already in `../data/`; this script is what produced them.

<p align="center">
  <img src="../page/assets/figures/fig10_data_leakage.png" width="88%" alt="Example of source-video leakage between Ref-AVSBench training and testing splits">
</p>
<p align="center">
  <em>Example of source-video leakage (Pe1LuVFTczE) appearing in both Ref-AVSBench train and test splits, removed when constructing C-Ref-AVSBench.</em>
</p>

## Install

    pip install -r requirements.txt

## What you need

| | |
| :-- | :-- |
| `../data/ref-avsbench_metadata.csv` | the Ref-AVSBench metadata, already in this repository |

No media is read: the script works on expressions and clip IDs alone.

## Run

    python build_c_ref_avsbench.py

Two files are written to `../data/`:

| File | Contents |
| :-- | :-- |
| `c-ref-avsbench_metadata.csv` | the evaluation split, one row per expression |
| `removed_overlap_vids.csv` | the clip IDs dropped for leakage, one per row |

The columns of `c-ref-avsbench_metadata.csv` are `vid`, `uid`, `split`, `fid`, `exp`,
`subcategory`, `category`, `mod_split`, `audio_subset`, where `mod_split` is one of
`Audio-Centric`, `AV-Grounded` or `Visual-Centric`, and `audio_subset` is `Volume`,
`Rhythm`, `Temporal` or `NA`.

## Output

The script prints what it dropped and the composition of the result, which should match
the statistics reported in the paper:

    [info] 20459 rows, 3574 clips
    [info] test_s: 2288 expressions over 273 clips
    [info] 158 clips share a source video with training -> ../data/removed_overlap_vids.csv
    [info] dropping 1370 expressions from those clips

    C-Ref-AVSBench: 918 expressions over 115 clips
      Audio-Centric    308
      AV-Grounded      432
      Visual-Centric   178
      Volume           31
      Rhythm           20
      Temporal         62

## Acknowledgements

C-Ref-AVSBench is derived from the Ref-AVSBench metadata released by [Ref-AVS](https://github.com/GeWu-Lab/Ref-AVS).
