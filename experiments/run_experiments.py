"""Experiments 2-4, then the final model with error analysis.

    Experiment 2: learning-rate sweep with SGD
    Experiment 3: weight initialization, zeros vs He
    Experiment 4: regularization, none vs L2 vs inverted dropout (on a 10k subset so overfitting shows)
    Final model:  best learning rate and regularizer (chosen on VALIDATION accuracy),
                  trained on the full training set with early stopping on validation
                  accuracy, then evaluated ONCE on the test set

Every run starts from the same seeded weights and sees the same batch order,
so within an experiment only the setting being tested changes.

Runs are scored by their mean validation accuracy over the last SCORE_EPOCHS
epochs, not the last epoch alone: with a constant learning rate, SGD keeps
bouncing around the minimum and single-epoch accuracy jumps by several points.

Run from the project root:  python -m experiments.run_experiments
Outputs in results/:
    exp2_lr_sweep.png, exp3_init.png, exp4_regularization.png
    experiments_summary.txt        one row per run
    experiments_histories.json     every run's full history
    final_confusion_matrix.png     test-set confusion matrix + per-class accuracy
    final_confused_examples.png    test images from the most confused pairs
    final_results.txt              test accuracy, per-class accuracy, top confused pairs
"""

import json
import os

import matplotlib
matplotlib.use("Agg")  # write image files without needing a display
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from experiments.exp1_sgd_vs_adam import GRID, INK, MUTED, style_axis
from nn.data import CLASS_NAMES, load_fashion_mnist
from nn.metrics import confusion_matrix, per_class_accuracy, top_confused_pairs
from nn.model import Model
from nn.optimizers import SGD
from nn.train import train

SEED = 0
BATCH_SIZE = 64
HIDDEN1, HIDDEN2 = 256, 128
SCORE_EPOCHS = 3   # a run's score = mean val accuracy over its last 3 epochs

# Experiment 2: learning-rate sweep (full training set)
SWEEP_LRS = [0.001, 0.01, 0.1, 0.5]
SWEEP_EPOCHS = 5

# Experiment 3: initialization (full training set)
INIT_LR = 0.1
INIT_EPOCHS = 5

# Experiment 4: regularization. A 10k subset and more epochs make overfitting
# visible, which is what regularization is supposed to reduce. lr = 0.05 rather
# than 0.1: at 0.1 on 10k images, val accuracy swung by up to 20 points between
# epochs, which hid the (much smaller) effect of regularization.
REG_SUBSET = 10000
REG_EPOCHS = 20
REG_LR = 0.05
L2_LAMBDA = 1e-3
DROPOUT_P = 0.3
REG_CONFIGS = {
    "none": {},
    f"L2 (lambda={L2_LAMBDA:g})": {"l2": L2_LAMBDA},
    f"dropout (p={DROPOUT_P:g})": {"dropout": DROPOUT_P},
}

# Final model
FINAL_EPOCHS = 15
TOP_PAIRS = 5

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

# Colors. Learning rate is ordered, so one blue hue from light (small lr) to dark (large lr).
LR_COLORS = ["#5598e7", "#2a78d6", "#1c5cab", "#104281"]
CATEGORY_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]   # blue, orange, aqua (colorblind-checked)


# ----------------------------------------------------------------------------- running

def run(train_data, val_data, epochs, lr, restore_best=False, **model_options):
    """Train one configuration from the fixed seed. Returns (model, history)."""
    model = Model(np.random.default_rng(SEED), hidden1=HIDDEN1, hidden2=HIDDEN2, **model_options)
    batch_rng = np.random.default_rng(SEED + 1)
    history = train(model, SGD(lr=lr), train_data, val_data, epochs, BATCH_SIZE, batch_rng,
                    restore_best=restore_best)
    return model, history


def experiment_lr_sweep(train_data, val_data):
    histories = {}
    for lr in SWEEP_LRS:
        print(f"\n[exp 2] SGD lr = {lr:g}")
        _, histories[f"lr={lr:g}"] = run(train_data, val_data, SWEEP_EPOCHS, lr)
    return histories


def experiment_init(train_data, val_data):
    histories = {}
    for init in ["he", "zeros"]:
        print(f"\n[exp 3] init = {init}")
        _, histories[init] = run(train_data, val_data, INIT_EPOCHS, INIT_LR, init=init)
    return histories


def experiment_regularization(train_data, val_data):
    X_train, y_train = train_data
    # The training set is already shuffled by load_fashion_mnist, so the first
    # 10k images are a random subset.
    subset = (X_train[:REG_SUBSET], y_train[:REG_SUBSET])
    histories = {}
    for label, options in REG_CONFIGS.items():
        print(f"\n[exp 4] regularization = {label}")
        _, histories[label] = run(subset, val_data, REG_EPOCHS, REG_LR, **options)
    return histories


def score(history):
    """Mean validation accuracy over the last SCORE_EPOCHS epochs (smooths out SGD noise)."""
    return float(np.mean(history["val_acc"][-SCORE_EPOCHS:]))


def best_by_val_acc(histories):
    """Label of the run with the highest score (diverged runs excluded)."""
    usable = {label: h for label, h in histories.items() if not h["diverged"]}
    return max(usable, key=lambda label: score(usable[label]))


# ----------------------------------------------------------------------------- summary table

def summary_table(all_experiments):
    lines = [
        f"Experiments 2-4 | 784-{HIDDEN1}-{HIDDEN2}-10 | SGD | batch {BATCH_SIZE} | seed {SEED}",
        f"score = mean val acc over the last {SCORE_EPOCHS} epochs (used to pick the best run).",
        f"Other values are averaged over the same last {SCORE_EPOCHS} epochs. "
        "gap = train acc - val acc (larger = more overfitting).",
        "",
        f"{'experiment':<20} {'setting':<20} {'lr':>5} {'epochs':>6} {'train loss':>10} {'train acc':>9} "
        f"{'val loss':>8} {'gap':>7} {'score':>7}",
        "-" * 100,
    ]
    for experiment, histories in all_experiments.items():
        lr = {"2: learning rate": None, "3: initialization": INIT_LR, "4: regularization": REG_LR}[experiment]
        best = best_by_val_acc(histories) if len(histories) > 1 else None
        for label, h in histories.items():
            run_lr = float(label.split("=")[1]) if lr is None else lr
            if h["diverged"]:
                lines.append(f"{experiment:<20} {label:<20} {run_lr:>5g} {'diverged (loss became nan/inf)':>40}")
                continue
            last = lambda key: float(np.mean(h[key][-SCORE_EPOCHS:]))
            marker = "  <- best" if label == best else ""
            lines.append(
                f"{experiment:<20} {label:<20} {run_lr:>5g} {h['epoch'][-1]:>6} {last('train_loss'):>10.4f} "
                f"{last('train_acc'):>9.4f} {last('val_loss'):>8.4f} "
                f"{last('train_acc') - last('val_acc'):>7.4f} {score(h):>7.4f}{marker}"
            )
    return "\n".join(lines)


# ----------------------------------------------------------------------------- plots

def label_line_ends(ax, items, min_gap_fraction=0.06):
    """Write a label to the right of each line's last point, nudging labels apart
    vertically so none overlap. items: list of (x, y, text). Call after plotting."""
    low, high = ax.get_ylim()
    min_gap = min_gap_fraction * (high - low)
    items = sorted(items, key=lambda item: item[1])        # bottom to top
    placed_y = []
    for x, y, text in items:
        if placed_y and y - placed_y[-1] < min_gap:
            y = placed_y[-1] + min_gap                       # push up just enough
        placed_y.append(y)
        ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=9, annotation_clip=False)


def plot_lr_sweep(histories, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    end_labels = []
    for (label, h), color in zip(histories.items(), LR_COLORS):
        name = label + (" (diverged)" if h["diverged"] else "")
        axes[0].plot(h["epoch"], h["train_loss"], color=color, linewidth=2, marker="o",
                     markersize=5, label=name)
        axes[1].plot(h["epoch"][1:], h["val_acc"][1:], color=color, linewidth=2, marker="o",
                     markersize=5, label=name)
        if len(h["epoch"]) > 1:
            end_labels.append((h["epoch"][-1], h["val_acc"][-1], f"{label}  {h['val_acc'][-1]:.3f}"))
    label_line_ends(axes[1], end_labels)
    style_axis(axes[0], "(a) Training loss per epoch", "epoch", "cross-entropy loss")
    style_axis(axes[1], "(b) Validation accuracy per epoch", "epoch", "accuracy")
    axes[1].set_xticks(range(1, SWEEP_EPOCHS + 1))
    axes[1].set_xlim(0.8, SWEEP_EPOCHS + 1.4)    # room for the end labels
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK, title="SGD learning rate",
                   title_fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_init(histories, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    names = {"he": "He init", "zeros": "zero init"}
    end_labels = []
    for (label, h), color in zip(histories.items(), CATEGORY_COLORS):
        axes[0].plot(h["epoch"], h["train_loss"], color=color, linewidth=2, marker="o",
                     markersize=5, label=names[label])
        axes[1].plot(h["epoch"], h["val_acc"], color=color, linewidth=2, marker="o",
                     markersize=5, label=names[label])
        end_labels.append((h["epoch"][-1], h["val_acc"][-1], f"{names[label]}  {h['val_acc'][-1]:.3f}"))
    label_line_ends(axes[1], end_labels)
    style_axis(axes[0], "(a) Training loss per epoch", "epoch", "cross-entropy loss")
    style_axis(axes[1], "(b) Validation accuracy per epoch", "epoch", "accuracy")
    axes[1].set_xlim(-0.2, INIT_EPOCHS + 1.6)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_regularization(histories, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    end_labels = []
    for (label, h), color in zip(histories.items(), CATEGORY_COLORS):
        epochs = h["epoch"][1:]
        axes[0].plot(epochs, h["train_acc"][1:], color=color, linewidth=2, linestyle="--",
                     label=f"{label} train")
        axes[0].plot(epochs, h["val_acc"][1:], color=color, linewidth=2, label=f"{label} val")
        axes[1].plot(epochs, h["val_loss"][1:], color=color, linewidth=2, label=label)
        end_labels.append((epochs[-1], h["val_loss"][-1], label))
    label_line_ends(axes[1], end_labels)
    style_axis(axes[0], f"(a) Accuracy, train dashed / val solid ({REG_SUBSET // 1000}k images, lr {REG_LR:g})",
               "epoch", "accuracy")
    style_axis(axes[1], "(b) Validation loss per epoch", "epoch", "cross-entropy loss")
    axes[1].set_xlim(0.5, REG_EPOCHS + 7)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK, handlelength=3.5, ncol=2,
                   loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_confusion(cm, path):
    fig, (ax, ax_bar) = plt.subplots(1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1.45, 1]})
    row_fraction = cm / cm.sum(axis=1, keepdims=True)    # color = share of the true class
    cmap = LinearSegmentedColormap.from_list(
        "blues", ["#ffffff", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    ax.imshow(row_fraction, cmap=cmap, vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] == 0:
                continue
            text_color = "white" if row_fraction[i, j] > 0.5 else INK
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color=text_color)
    ticks = range(len(CLASS_NAMES))
    ax.set_xticks(ticks, CLASS_NAMES, rotation=45, ha="right", fontsize=9, color=INK)
    ax.set_yticks(ticks, CLASS_NAMES, fontsize=9, color=INK)
    ax.set_xlabel("predicted class", color=MUTED)
    ax.set_ylabel("true class", color=MUTED)
    ax.set_title("(a) Test confusion matrix (counts; shade = share of true class)",
                 loc="left", fontsize=11, color=INK, pad=10)
    for spine in ax.spines.values():
        spine.set_color(GRID)

    accuracy = per_class_accuracy(cm)
    order = np.argsort(accuracy)                           # worst class at the top
    y_pos = np.arange(len(order))
    ax_bar.barh(y_pos, accuracy[order], color="#2a78d6", height=0.6)
    for y, value in zip(y_pos, accuracy[order]):
        ax_bar.text(value + 0.005, y, f"{value:.3f}", va="center", fontsize=9, color=INK)
    ax_bar.set_yticks(y_pos, [CLASS_NAMES[i] for i in order], fontsize=9, color=INK)
    ax_bar.set_xlim(0, 1.08)
    style_axis(ax_bar, "(b) Per-class test accuracy (worst first)", "accuracy", "")
    ax_bar.grid(axis="y", visible=False)

    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_confused_examples(X_test, y_test, y_pred, pairs, path, per_direction=3):
    """For each confused pair (i, j): a few test images of i predicted as j, then j predicted as i."""
    fig, axes = plt.subplots(len(pairs), 2 * per_direction, figsize=(2 * per_direction * 1.35, len(pairs) * 1.75))
    for row, (i, j, _, _) in enumerate(pairs):
        for direction, (true_class, pred_class) in enumerate([(i, j), (j, i)]):
            idx = np.nonzero((y_test == true_class) & (y_pred == pred_class))[0][:per_direction]
            for col in range(per_direction):
                ax = axes[row, direction * per_direction + col]
                ax.axis("off")
                if col < len(idx):
                    ax.imshow(X_test[idx[col]].reshape(28, 28), cmap="gray_r", vmin=0, vmax=1)
                    ax.set_title(f"true: {CLASS_NAMES[true_class]}\npred: {CLASS_NAMES[pred_class]}",
                                 fontsize=7, color=INK)
    fig.suptitle("Misclassified test images from the most confused pairs", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------- final model

def final_model(train_data, val_data, test_data, lr, reg_label):
    print(f"\n[final] SGD lr = {lr:g}, regularization = {reg_label}, {FINAL_EPOCHS} epochs, full train set")
    model, history = run(train_data, val_data, FINAL_EPOCHS, lr, restore_best=True,
                         **REG_CONFIGS[reg_label])
    best = history["best_epoch"]

    X_test, y_test = test_data
    y_pred = model.predict(X_test)                          # the only time the test set is used
    cm = confusion_matrix(y_test, y_pred)
    accuracy = per_class_accuracy(cm)
    pairs = top_confused_pairs(cm, TOP_PAIRS)

    lines = [
        "Final model",
        f"784-{HIDDEN1}-{HIDDEN2}-10 | He init | SGD lr = {lr:g} | regularization = {reg_label} | "
        f"batch {BATCH_SIZE} | up to {FINAL_EPOCHS} epochs on all {len(train_data[1])} training images | seed {SEED}",
        "(lr and regularization chosen by validation accuracy in experiments 2 and 4;",
        f" early stopping kept the weights from epoch {best}, the best validation epoch)",
        "",
        f"train accuracy:      {history['train_acc'][best]:.4f}   (epoch {best})",
        f"validation accuracy: {history['val_acc'][best]:.4f}   (epoch {best})",
        f"TEST accuracy:       {np.trace(cm) / cm.sum():.4f}   ({np.trace(cm)} / {cm.sum()})",
        "",
        "Per-class test accuracy (worst first)",
        f"{'class':<12} {'accuracy':>8} {'correct':>8}",
    ]
    for i in np.argsort(accuracy):
        lines.append(f"{CLASS_NAMES[i]:<12} {accuracy[i]:>8.3f} {cm[i, i]:>4} / {cm[i].sum()}")
    lines += ["", f"Top {TOP_PAIRS} confused pairs (test set)",
              f"{'pair':<26} {'total':>5}   breakdown"]
    for i, j, i_as_j, j_as_i in pairs:
        pair = f"{CLASS_NAMES[i]} <-> {CLASS_NAMES[j]}"
        lines.append(f"{pair:<26} {i_as_j + j_as_i:>5}   {CLASS_NAMES[i]} as {CLASS_NAMES[j]}: {i_as_j}, "
                     f"{CLASS_NAMES[j]} as {CLASS_NAMES[i]}: {j_as_i}")
    lines += ["", "Confusion matrix (rows = true, columns = predicted, order as CLASS_NAMES)", str(cm)]

    plot_confusion(cm, os.path.join(RESULTS_DIR, "final_confusion_matrix.png"))
    plot_confused_examples(X_test, y_test, y_pred, pairs[:3],
                           os.path.join(RESULTS_DIR, "final_confused_examples.png"))
    return history, "\n".join(lines)


# ----------------------------------------------------------------------------- main

if __name__ == "__main__":
    train_data, val_data, test_data = load_fashion_mnist()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    experiments = {
        "2: learning rate": experiment_lr_sweep(train_data, val_data),
        "3: initialization": experiment_init(train_data, val_data),
        "4: regularization": experiment_regularization(train_data, val_data),
    }
    plot_lr_sweep(experiments["2: learning rate"], os.path.join(RESULTS_DIR, "exp2_lr_sweep.png"))
    plot_init(experiments["3: initialization"], os.path.join(RESULTS_DIR, "exp3_init.png"))
    plot_regularization(experiments["4: regularization"],
                        os.path.join(RESULTS_DIR, "exp4_regularization.png"))

    summary = summary_table(experiments)
    print("\n" + summary)
    with open(os.path.join(RESULTS_DIR, "experiments_summary.txt"), "w") as f:
        f.write(summary + "\n")

    best_lr_label = best_by_val_acc(experiments["2: learning rate"])       # e.g. "lr=0.1"
    best_lr = float(best_lr_label.split("=")[1])
    best_reg = best_by_val_acc(experiments["4: regularization"])
    final_history, final_report = final_model(train_data, val_data, test_data, best_lr, best_reg)
    experiments["final"] = {"final": final_history}

    print("\n" + final_report)
    with open(os.path.join(RESULTS_DIR, "final_results.txt"), "w") as f:
        f.write(final_report + "\n")
    with open(os.path.join(RESULTS_DIR, "experiments_histories.json"), "w") as f:
        json.dump(experiments, f)
    print(f"\nsaved results to {RESULTS_DIR}")
