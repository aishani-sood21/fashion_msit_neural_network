# A NumPy-only MLP for Fashion-MNIST

**Result:** 87.58% test accuracy (8758 / 10000) with a 784-256-128-10 ReLU network,
trained with SGD (lr 0.1) and dropout 0.3, early-stopped on validation accuracy.
Every number below comes from the files in `results/` and can be reproduced with
the commands in the README.

## 1. Approach

- **Data.** 60k training images are split once (fixed seed) into 54k train and
  6k validation. The 10k test images are used only for the final evaluation.
  Pixels are scaled to [0, 1], and each 28×28 image is flattened to a 784-vector.
- **Model.** `Linear → ReLU → Linear → ReLU → Linear → softmax + cross-entropy`,
  with He initialization (std = √(2 / fan_in)) and zero biases. Each layer is a
  class whose `forward()` caches what `backward()` needs. Softmax subtracts the
  row max before exponentiating, and the loss uses log p = z − log Σe^z, so it
  never takes log(0).
- **Training.** Mini-batches of 64, reshuffled every epoch. SGD: w ← w − η g.
  Adam: bias-corrected first and second moments (β₁ = 0.9, β₂ = 0.999).
  Optional L2 (adds λW to dW, biases not penalized) and inverted dropout
  (drop with probability p, scale survivors by 1/(1−p), identity at evaluation).
- **Model selection.** With a constant learning rate, validation accuracy jumps
  by several points between epochs, so runs are compared by their **mean
  validation accuracy over the last 3 epochs** (the "score"). The final model
  keeps the weights from its best validation epoch (early stopping).

## 2. Gradient derivation

<!-- PLACEHOLDER: replace with a photo of the handwritten derivation, e.g.
     ![Handwritten derivation](docs/derivation_handwritten.jpg) -->
*[Photo of handwritten derivation pages goes here.]*

The full typed derivation is in `docs/derivations.tex`. The results used in the code:

| Quantity | Result |
|---|---|
| Softmax + cross-entropy (one sample) | ∂L/∂z = p − y |
| Same, batch of B, mean loss | ∂L/∂Z = (P − Y) / B |
| ReLU | ∂L/∂U = ∂L/∂A ⊙ 1[U > 0] |
| Linear layer U = XW + b | dW = Xᵀ dU, db = Σ_batch dU, dX = dU Wᵀ |
| L2 penalty (λ/2)‖W‖² | adds λW to dW |
| Inverted dropout | dA = dOut ⊙ mask (the same mask as the forward pass) |

The key step for softmax: ∂p_k/∂z_j = p_k(δ_kj − p_j). Summing over k with
∂L/∂p_k = −y_k / p_k gives −y_j + p_j Σ_k y_k = p_j − y_j, because the one-hot y sums to 1.

## 3. Numerical gradient check

Every parameter of a small network (784-16-12-10, 12,894 parameters) is compared
with a centered difference (L(w+ε) − L(w−ε)) / 2ε, using ε = 1e-5, float64 and a batch
of 8 real images. The relative error is ‖a − n‖ / (‖a‖ + ‖n‖).

| param | shape | entries | max \|diff\| | relative error | result |
|---|---|---|---|---|---|
| fc1.W | (784, 16) | 12544 | 5.04e-11 | 1.60e-10 | PASS |
| fc1.b | (16,) | 16 | 2.05e-11 | 5.54e-11 | PASS |
| fc2.W | (16, 12) | 192 | 2.79e-11 | 6.90e-11 | PASS |
| fc2.b | (12,) | 12 | 2.45e-11 | 4.35e-11 | PASS |
| fc3.W | (12, 10) | 120 | 3.23e-11 | 2.65e-10 | PASS |
| fc3.b | (10,) | 10 | 2.45e-11 | 3.12e-11 | PASS |

The worst relative error is **2.65e-10**, which is at the level expected from the ε²
truncation error plus float64 rounding. The smallest |pre-activation| at a ReLU was
6.78e-4, far larger than ε, so no finite-difference step crossed ReLU's kink. The L2 and
dropout gradients (dropout with a fixed mask) were checked the same way during
development; that check is not part of the saved script.

## 4. Experiment 1: SGD vs Adam

Same initial weights and batch order, 5 epochs, full training set. Each optimizer uses
its usual default learning rate (SGD 0.1, Adam 1e-3).

| optimizer | val acc, epoch 1 | val acc, epoch 5 | val loss, epoch 5 | train acc, epoch 5 | steps until loss < 0.5 |
|---|---|---|---|---|---|
| SGD | 0.8298 | 0.8697 | 0.3340 | 0.8861 | 437 |
| Adam | 0.8402 | **0.8823** | **0.3047** | 0.9047 | **356** |

<img src="results/exp1_sgd_vs_adam.png" width="100%" alt="SGD vs Adam">

Adam's training loss falls faster from the first steps. It reaches a smoothed loss of 0.5 in
18.5% fewer steps, and its loss stays below SGD's for all 5 epochs, because each weight gets its
own step size from √v̂. Adam also starts to overfit sooner: its train–val gap at epoch 5
is 2.2 points, against 1.6 for SGD. SGD's validation accuracy fell from 0.8752 to 0.8697
between epochs 4 and 5 while its training accuracy rose, a first sign of the constant-lr
noise discussed below. Adam took 7.4 s per epoch against 2.3 s for SGD. That difference comes
from my implementation allocating new arrays for every moment update, not from the algorithm,
so the comparison above is per step.

## 5. Experiments 2–4 (SGD, seed 0)

| experiment | setting | train acc | val loss | train–val gap | score |
|---|---|---|---|---|---|
| 2: learning rate (5 ep.) | 0.001 | 0.7512 | 0.7599 | 0.0062 | 0.7451 |
| | 0.01 | 0.8464 | 0.4474 | 0.0051 | 0.8412 |
| | **0.1** | 0.8805 | 0.3460 | 0.0114 | **0.8691** |
| | 0.5 | 0.8712 | 0.3745 | 0.0105 | 0.8608 |
| 3: init (lr 0.1, 5 ep.) | **He** | 0.8805 | 0.3460 | 0.0114 | **0.8691** |
| | zeros | 0.1001 | 2.3029 | 0.0007 | 0.0994 |
| 4: regularization (10k images, lr 0.05, 20 ep.) | none | 0.8542 | 0.5623 | 0.0428 | 0.8114 |
| | L2 λ = 1e-3 | 0.8569 | 0.5239 | 0.0408 | 0.8161 |
| | **dropout p = 0.3** | 0.8839 | 0.4050 | 0.0341 | **0.8498** |

*All values are means over each run's last 3 epochs.*

**Experiment 2: learning rate.**
<img src="results/exp2_lr_sweep.png" width="100%" alt="Learning-rate sweep">
lr = 0.1 is best. At 0.001 the steps are too small: after 5 epochs the training loss is
still 0.70. lr = 0.5 does not diverge, but it overshoots and ends 0.8 points below 0.1. The
learning rate trades speed against stability.

**Experiment 3: initialization.**
<img src="results/exp3_init.png" width="100%" alt="Zero vs He initialization">
With all-zero weights every hidden pre-activation is 0, so ReLU outputs 0 and its mask
is 0. Then dW = Xᵀ dU = 0 for every layer, and no gradient passes back through the zero
weights. Only the output bias learns, which gives the class prior: validation loss stays at
2.3029 ≈ ln 10 and accuracy at 10%. Random He initialization breaks this symmetry and keeps
the activation variance stable through the ReLU layers.

**Experiment 4: L2 vs dropout.** This runs on a 10k subset for 20 epochs so that overfitting
appears. lr = 0.05 is used because at 0.1 the epoch-to-epoch noise hid the effect.
<img src="results/exp4_regularization.png" width="100%" alt="Regularization">
Dropout is the most useful regularizer here, but most of its advantage is **stability, not
peak accuracy**:
- **Steadiness:** epoch-to-epoch swings in validation accuracy are 3× smaller (mean change
  1.5 points, against 4.6 without regularization).
- **Last 10 epochs:** dropout's mean validation accuracy is 0.843, against 0.819 without
  regularization. Its train–val gap is 2.9 points, against 3.5.
- **Last 3 epochs:** dropout also has the lowest validation loss (0.405).
- **Best single epoch:** 0.857 for dropout against 0.852, only 0.5 points apart.
- **The +3.8-point score lead is partly one bad epoch:** without regularization, accuracy
  dropped to 0.738 at epoch 18.

L2 with λ = 1e-3 had almost no effect (+0.5 points on the score). At lr 0.05, each step
shrinks the weights by only lr·λ = 0.005%, which is too weak to matter over 20 epochs.

## 6. Final model and error analysis

The final model uses lr 0.1 (from experiment 2), He init (experiment 3) and dropout 0.3
(experiment 4). It was trained on all 54k training images for 15 epochs, and early stopping
kept epoch 13. Accuracy: **train 0.9016, validation 0.8833, test 0.8758.**

<img src="results/final_confusion_matrix.png" width="100%" alt="Confusion matrix and per-class accuracy">

| class | Shirt | T-shirt/top | Coat | Pullover | Dress | Sneaker | Bag | Sandal | Ankle boot | Trouser |
|---|---|---|---|---|---|---|---|---|---|---|
| test acc | 0.729 | 0.768 | 0.785 | 0.810 | 0.895 | 0.927 | 0.954 | 0.960 | 0.964 | 0.966 |

| most confused pair | test errors | breakdown |
|---|---|---|
| T-shirt/top ↔ Shirt | 260 | T-shirt→Shirt 178, Shirt→T-shirt 82 |
| Pullover ↔ Coat | 203 | Pullover→Coat 91, Coat→Pullover 112 |
| Pullover ↔ Shirt | 173 | Pullover→Shirt 78, Shirt→Pullover 95 |
| Coat ↔ Shirt | 132 | Coat→Shirt 71, Shirt→Coat 61 |
| Sneaker ↔ Ankle boot | 72 | Sneaker→Boot 43, Boot→Sneaker 29 |

<img src="results/final_confused_examples.png" width="80%" alt="Misclassified examples">

**Why these pairs.** The four worst classes are all upper-body garments with the same
silhouette: a torso with sleeves. They differ in small details such as a collar, a button
line, a zip or the fabric thickness, which at 28×28 come down to a few grey pixels.
The misclassified examples show this: long-sleeved T-shirts read as shirts, and coats without
a visible zip read as pullovers. Shirt is the catch-all class, losing images to and taking
images from all three of the others, which makes it the worst class at 72.9%. An MLP makes
this harder because it sees 784 independent pixels: it cannot learn "a vertical line of
buttons" in a way that tolerates a shift of a few pixels. Footwear errors are fewer
(high-top sneakers vs ankle boots). Trouser and Bag are almost never confused.

## 7. Limitations

- **One seed.** Every result is a single run. Differences below about 1 point
  (lr 0.1 vs 0.5, L2 vs none) are within the epoch-to-epoch noise and are not firm conclusions.
- **Constant learning rate, no momentum for SGD.** This causes the oscillation seen in
  experiments 1 and 4. A learning-rate schedule would likely give steadier and better
  final weights.
- **Coarse tuning.** One value each for λ and p; Adam not tuned. Experiment 4's
  regularizer was chosen on a 10k subset at lr 0.05 and then reused on the full set at lr 0.1.
- **The architecture ignores spatial structure.** This is the main cause of the errors between
  upper-body classes. A convolutional model would address it.
- **Wall-clock comparison not meaningful.** Adam's slower epochs reflect my implementation's
  memory allocation, not the algorithm.
- **The optional deep-sigmoid vanishing-gradient demo was not run.** Only the theory is in
  `docs/derivations.tex` (σ′ ≤ 1/4 per layer).
