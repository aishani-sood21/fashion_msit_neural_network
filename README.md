# Fashion-MNIST MLP from scratch (NumPy only)

A 2-hidden-layer neural network (784 → 256 → ReLU → 128 → ReLU → 10) for
Fashion-MNIST, written with NumPy only: forward pass, backpropagation,
SGD and Adam, L2 and dropout. No PyTorch, TensorFlow or scikit-learn.
Matplotlib is used for plots only.

**Final test accuracy: 87.58%** (8758 / 10000). See [report.md](report.md) for
the full write-up.

## Project structure

| Path | What it does |
|---|---|
| `nn/data.py` | Downloads and parses the Fashion-MNIST IDX files, scales pixels to [0, 1], fixed 54k / 6k train/validation split, one-hot labels, mini-batch iterator |
| `nn/model.py` | `Linear` (He or zero init), `ReLU`, `Dropout` (inverted), `SoftmaxCrossEntropy`, each with `forward()` / `backward()`; `Model` chains them and adds optional L2 |
| `nn/optimizers.py` | `SGD` and `Adam`, both updating parameters in place via `step(model.parameters())` |
| `nn/train.py` | Training loop logging train/val loss and accuracy per epoch; optional early stopping |
| `nn/metrics.py` | Confusion matrix, per-class accuracy, most-confused class pairs |
| `nn/gradient_check.py` | Centered finite-difference check of every gradient |
| `experiments/exp1_sgd_vs_adam.py` | Experiment 1: SGD vs Adam convergence |
| `experiments/run_experiments.py` | Experiments 2–4 (learning rate, initialization, regularization), then the final model and error analysis |
| `docs/derivations.tex` | Gradient derivations (softmax + cross-entropy, ReLU, sigmoid) |
| `results/` | Every plot and table produced by the scripts |
| `report.md` | Report |

## Setup

Tested with Python 3.12 on Linux.

```bash
python3 -m venv .venv
```
```bash
source .venv/bin/activate
```
```bash
pip install -r requirements.txt
```

The dataset (4 files, about 30 MB) downloads automatically into `data/` the
first time any script runs. `data/` is gitignored.

## Running

Run every command from the project root (the folder containing this README).
Times are from my laptop.

| Command | What it does | Time |
|---|---|---|
| `python -m nn.data` | Downloads the data and prints shapes and class counts | a few s |
| `python -m nn.gradient_check` | Checks all 12,894 parameters of a small network against finite differences → `results/gradient_check.txt` | ~3 s |
| `python -m experiments.exp1_sgd_vs_adam` | Trains SGD and Adam for 5 epochs → `results/exp1_sgd_vs_adam.{png,txt,json}` | ~1–2 min |
| `python -m experiments.run_experiments` | Experiments 2–4, final model, confusion matrix → `results/exp2_*`, `exp3_*`, `exp4_*`, `experiments_summary.txt`, `final_*` | ~4 min |

The scripts must be run with `python -m` so that `nn` can be imported.

## Seeds and reproducibility

Every source of randomness uses an explicit `np.random.default_rng(seed)`
generator, never NumPy's global random state:

| Randomness | Seed | Where |
|---|---|---|
| Train/validation split | `split_seed = 0` | `nn/data.py`. Fixed for all experiments, so every run is validated on the same 6,000 images |
| Weight initialization | `SEED = 0` | the `rng` passed to `Model(...)` |
| Mini-batch order | `SEED + 1 = 1` | the `rng` passed to `train(...)` |
| Dropout masks | `SEED = 0` | drawn from the model's `rng`, after the weights |

Every run within an experiment therefore starts from identical weights and
sees mini-batches in the identical order, so only the setting under test
changes. Rerunning a script reproduces its numbers exactly on the same machine
(checked for experiment 1). A different NumPy/BLAS build could change the
last digits through floating-point rounding.

The test set is used once, by the final model in `run_experiments.py`.
All choices (learning rate, regularizer, early-stopping epoch) are made on the
validation set.

## Derivations

`docs/derivations.tex` builds as-is on [Overleaf](https://www.overleaf.com), or locally with:

```bash
cd docs && pdflatex derivations.tex && pdflatex derivations.tex
```
