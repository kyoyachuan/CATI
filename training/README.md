# MISA

Our training pipeline was adopted from Sa2VA. The code implementation is modified within the `projects/misa` directory. Important changes include `models`, `configs`, and `datasets`.

## Prerequisite
- Installation via `pip install -r requirements.txt`
- Search `TODO` for config and model files to change the dataset path, model path, etc.

## Training

- audio-text pretraining stage
```bash
> bash tools/dist.sh train projects/misa/configs/pretrain.py 8
```

- instruction tuning stage
```bash
> bash tools/dist.sh train projects/misa/configs/instruction_tunning.py 8
```