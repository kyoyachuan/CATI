# CATI

## Data
- Ref-AVSBench: ref-avsbench_metadata.csv
- C-Ref-AVSBench: c-ref-avsbench_metadata.csv
- CATI training samples: cati_metadata.csv
  - Dsep: D_separation_sets.csv; Dsamp: D_sampling_sets.csv
  - Data artifacts will be released soon.
- Removed train-test overlap video IDs: removed_overlap_vids.csv
- Counterfactual testing set: counterfactual_testing.csv
- Rephrased questions for Ref-AVSBench: rephrased-c-ref-avsbench_metadata.csv
- 100 samples human label: human_annotation_samples_c-ref-avsbench.csv

## Folder
- data/: metadata of all datasets
- cati/: scripts for data augmentation (CATI)
- training/: scripts for model pretraining & fine-tuning (MISA)
- evaluation/: scripts for model inferencing & evaluation & analysis