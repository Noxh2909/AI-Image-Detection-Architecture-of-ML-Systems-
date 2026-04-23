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

Results will be written to `solution/artifacts/`.
