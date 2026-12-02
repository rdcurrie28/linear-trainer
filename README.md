# linear-trainer

A small PyTorch script that trains a single linear layer to recover a known linear relationship.

## What it does

1. Creates a random 15 x 15 weight matrix `w`, which is the relationship to learn.
2. Generates data as `y = x @ w` plus a small amount of random noise (scale 0.01).
3. Trains `nn.Linear(15, 15)` on 42 samples for 1000 steps, using L1 loss and the Adam optimizer (learning rate 0.01).
4. Measures the loss on 100 new samples that were not used in training.
5. Saves the trained weights to `model.pt`.

The random seed is fixed, so runs are repeatable on the same setup.

## Setup

Developed with Python 3.9. In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```powershell
python train.py
```

The script prints the training loss every 25 steps, followed by the test loss.

## Result

The test loss is about 0.0106. The noise in the data puts the practical floor at about 0.008.
