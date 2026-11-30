"""Experiment 1: convergence of mini-batch SGD vs Adam.

Both runs use the same seed, so they start from IDENTICAL initial weights and
see the mini-batches in the IDENTICAL order. The only difference is the optimizer.

Run from the project root:  python -m experiments.exp1_sgd_vs_adam
Outputs: results/exp1_sgd_vs_adam.json  (full history)
         results/exp1_sgd_vs_adam.txt   (summary table)
         results/exp1_sgd_vs_adam.png   (convergence plot)
"""

import json
import os

import matplotlib
matplotlib.use("Agg")  # write image files without needing a display
import matplotlib.pyplot as plt
import numpy as np

from nn.data import load_fashion_mnist
from nn.model import Model
from nn.optimizers import SGD, Adam
from nn.train import train

SEED = 0
EPOCHS = 5
BATCH_SIZE = 64
HIDDEN1, HIDDEN2 = 256, 128
SMOOTH_WINDOW = 100      # mini-batches averaged per point in the per-step loss curve
LOSS_TARGET = 0.5        # convergence speed: steps until the smoothed loss first drops below this

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

# Optimizer settings: each at its commonly used learning rate.
OPTIMIZERS = {
    "SGD":  lambda: SGD(lr=0.1),
    "Adam": lambda: Adam(lr=1e-3),
}
COLORS = {"SGD": "#2a78d6", "Adam": "#eb6834"}   # colorblind-safe pair
INK, MUTED, GRID = "#2b2b2a", "#6b6a64", "#e4e3de"


def moving_average(values, window):
    """Mean of each run of `window` consecutive values (shorter output than input)."""
    return np.convolve(values, np.ones(window) / window, mode="valid")


def run():
    train_data, val_data, _ = load_fashion_mnist()   # the test set is not used here

    histories = {}
    for name, make_optimizer in OPTIMIZERS.items():
        print(f"\n{name}")
        model = Model(np.random.default_rng(SEED), hidden1=HIDDEN1, hidden2=HIDDEN2)  # same init weights
        batch_rng = np.random.default_rng(SEED + 1)                                    # same batch order
        histories[name] = train(model, make_optimizer(), train_data, val_data,
                                EPOCHS, BATCH_SIZE, batch_rng)
    return histories


def summarize(histories):
    lines = [
        f"Experiment 1: SGD vs Adam | 784-{HIDDEN1}-{HIDDEN2}-10 | batch {BATCH_SIZE} | "
        f"{EPOCHS} epochs | seed {SEED}",
        "SGD lr = 0.1; Adam lr = 1e-3, beta1 = 0.9, beta2 = 0.999",
        "",
        f"{'optimizer':<10} {'val acc ep1':>11} {'val acc final':>13} {'val loss final':>14} "
        f"{'train acc final':>15} {f'steps to loss<{LOSS_TARGET}':>18} {'s/epoch':>8}",
        "-" * 95,
    ]
    for name, h in histories.items():
        smooth = moving_average(h["batch_loss"], SMOOTH_WINDOW)
        below = np.nonzero(smooth < LOSS_TARGET)[0]
        steps = str(below[0] + SMOOTH_WINDOW) if len(below) else "never"
        lines.append(
            f"{name:<10} {h['val_acc'][1]:>11.4f} {h['val_acc'][-1]:>13.4f} {h['val_loss'][-1]:>14.4f} "
            f"{h['train_acc'][-1]:>15.4f} {steps:>18} {np.mean(h['epoch_time'][1:]):>8.1f}"
        )
    return "\n".join(lines)


def style_axis(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)


def plot(histories, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    steps_per_epoch = len(histories["SGD"]["batch_loss"]) / EPOCHS

    # (a) Per-step training loss, smoothed: shows how fast each optimizer gets going
    ax = axes[0]
    smoothed = {name: moving_average(h["batch_loss"], SMOOTH_WINDOW) for name, h in histories.items()}
    highest = max(smoothed, key=lambda name: smoothed[name][-1])
    for name, smooth in smoothed.items():
        x = (np.arange(len(smooth)) + SMOOTH_WINDOW) / steps_per_epoch   # in epochs
        ax.plot(x, smooth, color=COLORS[name], linewidth=2, label=name)
        dy = 6 if name == highest else -6          # label above the higher line, below the lower
        ax.annotate(name, (x[-1], smooth[-1]), xytext=(6, dy), textcoords="offset points",
                    va="center", color=INK, fontsize=9)
    style_axis(ax, f"(a) Mini-batch training loss ({SMOOTH_WINDOW}-step average)",
               "epoch", "cross-entropy loss")

    # (b) Train (dashed) and validation (solid) loss at the end of each epoch.
    # Epoch 0 (~2.6) is left out so it does not flatten the rest; panel (a) shows the early drop.
    ax = axes[1]
    for name, h in histories.items():
        ax.plot(h["epoch"][1:], h["train_loss"][1:], color=COLORS[name], linewidth=2, linestyle="--",
                marker="o", markersize=5, label=f"{name} train")
        ax.plot(h["epoch"][1:], h["val_loss"][1:], color=COLORS[name], linewidth=2,
                marker="o", markersize=5, label=f"{name} val")
    style_axis(ax, "(b) Loss per epoch (epoch 0 omitted)", "epoch", "cross-entropy loss")
    ax.set_xticks(range(1, EPOCHS + 1))

    # (c) Validation accuracy per epoch (train dashed for reference)
    ax = axes[2]
    for name, h in histories.items():
        ax.plot(h["epoch"][1:], h["train_acc"][1:], color=COLORS[name], linewidth=2,
                linestyle="--", marker="o", markersize=5, label=f"{name} train")
        ax.plot(h["epoch"][1:], h["val_acc"][1:], color=COLORS[name], linewidth=2,
                marker="o", markersize=5, label=f"{name} val")
        ax.annotate(f"{h['val_acc'][-1]:.3f}", (h["epoch"][-1], h["val_acc"][-1]),
                    xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    style_axis(ax, "(c) Accuracy per epoch (epoch 0 omitted)", "epoch", "accuracy")
    ax.set_xticks(range(1, EPOCHS + 1))

    # handlelength=3.5 makes the legend samples long enough to show dashed vs solid
    axes[1].legend(frameon=False, fontsize=9, labelcolor=INK, handlelength=3.5)
    axes[2].legend(frameon=False, fontsize=9, labelcolor=INK, handlelength=3.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    histories = run()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    with open(os.path.join(RESULTS_DIR, "exp1_sgd_vs_adam.json"), "w") as f:
        json.dump(histories, f)

    summary = summarize(histories)
    print("\n" + summary)
    with open(os.path.join(RESULTS_DIR, "exp1_sgd_vs_adam.txt"), "w") as f:
        f.write(summary + "\n")

    plot(histories, os.path.join(RESULTS_DIR, "exp1_sgd_vs_adam.png"))
    print(f"\nsaved results to {RESULTS_DIR}")
