# AMLS 2026 Exercise Solution

This folder implements the required six-script pipeline for the AI image detection exercise:

1. `python clean.py`
2. `python prepare.py`
3. `python train.py`
4. `python predict.py`
5. `python train_augmented.py`
6. `python predict_augmented.py`

Default paths assume the runtime layout from the exercise PDF:

- input data: `solution/data/`
- writable outputs: `solution/artifacts/`

For local development in this workspace, the dataset currently lives one level above `solution/`, so use:

```bash
python clean.py --data_dir ../data
python prepare.py --data_dir ../data
python train.py --data_dir ../data
python predict.py --data_dir ../data
python train_augmented.py --data_dir ../data
python predict_augmented.py --data_dir ../data
python explain.py --data_dir ../data
```

The modeling pipeline is deliberately CPU-friendly:

- deterministic feature extraction from center-cropped RGB images
- multiclass source-model training collapsed to `P(ai) = 1 - P(real)`
- calibration-set threshold selection under `FPR(real) <= 0.20`
- a more robust task03 feature mode that averages several transformed image views
