# Quickstart

Run all commands from the `solution/` directory:

```bash
cd solution
python clean.py --data_dir ../data
python prepare.py --data_dir ../data
python train.py --data_dir ../data
python predict.py --data_dir ../data
python train_augmented.py --data_dir ../data
python predict_augmented.py --data_dir ../data
```


# Ergebniszusammenfassung

Gewähltes Modell für beide Tasks: **CNN**

## Task 02

| Split       | Accuracy | Recall AI | FPR Real | Threshold |
|-------------|----------|-----------|----------|-----------|
| Calibration | 0.839    | 0.831     | 0.118    | 0.625     |
| Validation  | 0.805    | 0.806     | 0.197    | 0.625     |

## Task 03

| Split                  | Accuracy | Recall AI | FPR Real | Threshold |
|------------------------|----------|-----------|----------|-----------|
| Calibration            | 0.812    | 0.803     | 0.143    | 0.620     |
| Calibration (augm.)    | 0.697    | 0.670     | 0.168    | 0.620     |
| Validation             | 0.793    | 0.787     | 0.181    | 0.620     |
| Validation (augm.)     | 0.707    | 0.684     | 0.176    | 0.620     |
