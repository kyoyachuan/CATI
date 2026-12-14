# MISA — inference, metrics and analysis

MISA is built on a base model loaded with `trust_remote_code`, so its modelling code ships
inside the base repository rather than here. MISA modifies one of those files, which means
the modification has to be applied to a specific revision of that repository.
`prepare_base_model.py` does this: it downloads the pinned revision, stages it locally, and
replaces the modified file from `overlay/`.

    base repository  ByteDance/Sa2VA-1B
    revision         1059a41774e0541f4d2a333ae8e9b97b64901f89

## Install

    pip install -r requirements.txt

## What you need

| | |
| :-- | :-- |
| `finetune.pth` | the MISA checkpoint, from the model artifact (see the root README) |
| Ref-AVS media and masks | laid out as below |
| `../data/c-ref-avsbench_metadata.csv` | the evaluation split, already in this repository |
| counterfactual audio | the audio artifact, for `--audio counterfactual` (see the root README) |

Expected data layout:

    <data-root>/media/<vid>/frames/<i>.jpg        i = 0 .. frames-1
    <data-root>/media/<vid>/audio.wav
    <data-root>/gt_mask/<vid>/fid_<fid>/0000<i>.png
    <cf-root>/<aid>/audio.wav                     --audio counterfactual only

Metadata columns used: `vid`, `fid`, `exp` and `mod_split`, where `mod_split` is one of
`Audio-Centric`, `AV-Grounded` or `Visual-Centric`. The released metadata is
C-Ref-AVSBench, which is already the filtered evaluation split, so there is no split
selection or train-overlap filtering to apply.

## Run

    # 1. stage the base remote code with the MISA changes applied
    python prepare_base_model.py --out ./base_model

    # 2. evaluate
    python evaluate.py \
        --model-path ./base_model \
        --checkpoint ./finetune.pth \
        --metadata ../data/c-ref-avsbench_metadata.csv \
        --data-root ./refavs \
        --out results.csv

    # 3. report with confidence intervals
    python analyze.py --results results.csv

## Perturbing the audio
 
`--audio` changes what the model hears and leaves the frames, the expression and the
ground-truth mask alone, so the four conditions are directly comparable:
 
| | |
| :-- | :-- |
| `original` | the clip's own soundtrack; the default |
| `silent` | zeros of the same length |
| `swap` | the soundtrack of another clip, drawn at random |
| `counterfactual` | `<cf-root>/<aid>/audio.wav`, the manipulated mixture |
 
    # silence, on the Audio-Centric subset
    python evaluate.py ... --audio silent \
        --subset Audio-Centric --out results_silent_audio.csv
 
    # a soundtrack from an unrelated scene
    python evaluate.py ... --audio swap \
        --swap-metadata ../data/ref-avsbench_metadata.csv \
        --subset Audio-Centric --out results_swap_audio.csv
 
    # the counterfactual paired test set
    python evaluate.py \
        --model-path ./base_model --checkpoint ./finetune.pth \
        --metadata ../data/counterfactual_testing.csv \
        --data-root ./refavs --cf-root ./counterfactual_testing_audio \
        --audio counterfactual --out results_cf.csv

    # the counterfactual paired test set (non-overlap)
    python evaluate.py \
        --model-path ./base_model --checkpoint ./finetune.pth \
        --metadata ../data/counterfactual_testing_nonoverlap.csv \
        --data-root ./refavs --cf-root ./counterfactual_testing_audio \
        --audio counterfactual --out results_cf_nonoverlap.csv

    # the counterfactual paired test set (rephrased)
    python evaluate.py \
        --model-path ./base_model --checkpoint ./finetune.pth \
        --metadata ../data/counterfactual_testing_rephrased.csv \
        --data-root ./refavs --cf-root ./counterfactual_testing_audio \
        --audio counterfactual --out results_cf_rephrased.csv

## Analysis
 
Three scripts read the results files; they share one set of confidence-interval
machinery, which lives in `analyze.py` and the other two import.
 
| | |
| :-- | :-- |
| `analyze.py` | J, F and J&F per subset, and the paired difference between two models |
| `analyze_counterfactual.py` | the flip rate on the counterfactual paired test set |
| `analyze_perturbation.py` | an original run against a silent or swapped one |
 
### Counterfactual flip rate
 
    python analyze_counterfactual.py --results results_cf.csv
    python analyze_counterfactual.py --results results_cf_nonoverlap.csv
    python analyze_counterfactual.py --results results_cf_rephrased.csv

 
### Silence and swapped audio
 
    python analyze_perturbation.py --results results.csv \
        --negative results_silent.csv --negative-label silent \
        --subset Audio-Centric

## Output

`results.csv` has one row per expression: every column of the input metadata, followed by
`miou`, `F_score`, `is_null` and `abstained`. The means are printed at the end. For an
expression whose ground truth is empty (`is_null`), both metric columns hold the Null
metric instead: the fraction of the frame the model predicted, where a correct abstention
is near zero. `abstained` records that no `[SEG]` token was produced, which is the model
answering with a rejection.

`analyze.py` prints J, F and J&F per subset with the half-width of a 95% confidence
interval from a bootstrap that resamples **videos** rather than expressions, since
expressions from the same video share frames, objects and separation quality. Rows are
reported overall and per `mod_split`, with the rejection rate alongside when `abstained`
is present. Passing several result files treats them as training seeds of one model and
combines the bootstrap and across-seed terms; `--compare` adds a second model evaluated on
the same rows and reports the paired difference, which cancels the video-to-video
variation common to both and is much tighter than differencing two marginal intervals.

## Metrics & Acknowledgements

`metrics.py` is ported from the [Ref-AVS](https://github.com/GeWu-Lab/Ref-AVS) reference implementation
(`utils/metric/utility.py`) so that the numbers are directly comparable. The base inference model and overlay build on [Sa2VA](https://github.com/bytedance/Sa2VA).