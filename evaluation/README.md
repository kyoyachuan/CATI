# MISA — evaluation

MISA is built on a base model that is loaded with `trust_remote_code`, so its
modelling code ships inside the base repository rather than here. MISA modifies
one of those files, which means the modification has to be applied to a specific
revision of that repository. `prepare_base_model.py` does this: it downloads the
pinned revision, stages it locally, and replaces the modified file from
`overlay/`.

    base repository  ByteDance/Sa2VA-1B
    revision         1059a41774e0541f4d2a333ae8e9b97b64901f89

## Install

    pip install -r requirements.txt

## Run

    # 1. stage the base remote code with the MISA changes applied
    python prepare_base_model.py --out ./base_model

    # 2. evaluate
    python evaluate.py \
        --model-path ./base_model \
        --checkpoint ./checkpoints/misa_cati.pth \
        --metadata ./data/c-ref-avsbench_metadata.csv \
        --data-root ./refavs \
        --out results.csv

    # 3. report with confidence intervals
    python analyze.py \
        --metadata ./data/c-ref-avsbench_metadata.csv --results results.csv
