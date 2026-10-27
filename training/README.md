# MISA

Our training pipeline was adopted from Sa2VA.

## Prerequisite
- Installation via `pip install -r requirements.txt`
- Search `TODO` for config and model files to change dataset path, model path, etc.

## Training

- audio-text pretraining stage
```bash
> bash tools/dist.sh train projects/misa/configs/pretrain.py 8
```

- instruction tuning stage
```bash
> bash tools/dist.sh train projects/misa/configs/instruction_tunning.py 8
```