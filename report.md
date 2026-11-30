# A NumPy-only MLP for Fashion-MNIST

**Result:** 87.58% test accuracy (8758 / 10000) with a 784-256-128-10 ReLU network,
trained with SGD (lr 0.1) and dropout 0.3, early-stopped on validation accuracy.
Every number below comes from the files in `results/` and can be reproduced with
the commands in the README.

## 1. Approach

- **Data.** The 60k training images are split once, with a fixed seed, into 54k train and
  6k validation. The 10k test images are used only for the final evaluation. Pixels are
  scaled to [0, 1], and each 28×28 image is flattened to a 784-vector.
- **Model.** `Linear → ReLU → Linear → ReLU → Linear → softmax + cross-entropy`, with He
  initialization and zero biases. Each layer is a class whose `forward()` caches what its
  `backward()` needs, and `Model` chains them. Everything is NumPy.
- **Training.** Mini-batches of 64, reshuffled every epoch, optimized with SGD or Adam. L2 and
  inverted dropout are optional. Gradients were verified numerically before any training.
- **Protocol.** Every run in an experiment starts from the same seeded weights and the same
  batch order. With a constant learning rate, validation accuracy jumps by several points
  between epochs, so runs are compared by their **score**: mean validation accuracy over the
  last 3 epochs. The final model keeps the weights from its best validation epoch (early
  stopping). All choices are made on validation data, and the test set is used once.

## 2. Underlying mathematics

The full derivations of the softmax + cross-entropy gradient (for K classes), ReLU and
sigmoid are in [`docs/derivations.pdf`](docs/derivations.pdf). This section lists only the
results the code implements. The last four rows are standard results that aren't derived
there.

Notation: B = batch size, P = softmax probabilities, Y = one-hot labels, ⊙ = element-wise
product, dV = ∂L/∂V.

| Component | Forward | Backward / rule |
|---|---|---|
| Softmax + cross-entropy | P = softmax(Z − max Z), L = −(1/B) Σₙ log P[n, yₙ] | dZ = (P − Y) / B |
| ReLU | A = max(0, U) | dU = dA ⊙ 1[U > 0] |
| Linear | U = XW + b | dW = Xᵀ dU, db = Σₙ dU (sum over the batch), dX = dU Wᵀ |
| L2 penalty | adds (λ/2) Σ ‖W‖² to the loss | dW += λW |
| Inverted dropout | A′ = A ⊙ M, M = 1[keep] / (1 − p) | dA = dA′ ⊙ M |
| He init | W ~ Normal(0, 2 / n_in) | keeps activation variance the same across ReLU layers |
| Adam | m, v = running means of g and g²; bias-corrected m̂, v̂ | θ ← θ − η · m̂ / (√v̂ + ε) |

**Key points used later in the report.**
- **Softmax + cross-entropy.** The softmax Jacobian pₖ(δₖⱼ − pⱼ) cancels against −yₖ/pₖ,
  leaving p − y. A sample that is already classified correctly with high confidence
  therefore contributes almost no gradient.
- **Zero initialization.** With all-zero weights every hidden unit outputs ReLU(0) = 0, so every
  weight gradient is exactly 0 and only the output bias can learn (§3.3).
- **Sigmoid.** σ′ = σ(1 − σ) ≤ 1/4, so the σ′ factors alone shrink a gradient by at least 4×
  per layer. This vanishing-gradient effect is what ReLU's derivative of 1 avoids.
- **Gradient check.** It uses the centered difference (L(θ + ε) − L(θ − ε)) / 2ε, which has
  error O(ε²), and compares by relative error ‖gₐ − gₙ‖ / (‖gₐ‖ + ‖gₙ‖), where gₐ is the
  analytic (backprop) gradient and gₙ the numerical one.

## 3. Results

### 3.1 Gradient check
Every parameter of a 784-16-12-10 network (12,894 parameters) was checked, with
ε = 1e-5, float64 and 8 real images.

| param | fc1.W | fc1.b | fc2.W | fc2.b | fc3.W | fc3.b |
|---|---|---|---|---|---|---|
| entries | 12544 | 16 | 192 | 12 | 120 | 10 |
| max abs diff | 5.04e-11 | 2.05e-11 | 2.79e-11 | 2.45e-11 | 3.23e-11 | 2.45e-11 |
| relative error | 1.60e-10 | 5.54e-11 | 6.90e-11 | 4.35e-11 | 2.65e-10 | 3.12e-11 |

- All six parameters pass. The worst relative error, **2.65e-10**, is at the level of the
  ε² truncation error plus float64 rounding.
- The smallest |pre-activation| at a ReLU was 6.78e-4, far larger than ε, so no step crossed
  ReLU's kink.
- The L2 and dropout gradients (dropout with a fixed mask) were checked the same way during
  development; that check isn't in the saved script.

### 3.2 Experiment 1: SGD vs Adam
Same initial weights and batch order, 5 epochs, full training set, each optimizer at its usual
default learning rate.

| optimizer | val acc, epoch 1 | val acc, epoch 5 | val loss, epoch 5 | train acc, epoch 5 | steps until loss < 0.5 |
|---|---|---|---|---|---|
| SGD (lr 0.1) | 0.8298 | 0.8697 | 0.3340 | 0.8861 | 437 |
| Adam (lr 1e-3) | 0.8402 | **0.8823** | **0.3047** | 0.9047 | **356** |

<img src="results/exp1_sgd_vs_adam.png" width="100%" alt="SGD vs Adam">

- **Speed:** Adam reaches a smoothed loss of 0.5 in 18.5% fewer steps and stays below SGD's
  loss for all 5 epochs.
- **Overfitting:** Adam overfits sooner, with a train–val gap of 2.2 points against 1.6.
- **Noise:** SGD's validation accuracy fell from 0.8752 to 0.8697 between epochs 4 and 5 while
  its training accuracy kept rising. That's the constant-learning-rate noise.
- **Wall-clock:** Adam took 7.4 s per epoch against 2.3 s. That's my implementation allocating
  new arrays for each update, not the algorithm, so the comparison above is per step.

### 3.3 Experiments 2–4 (SGD, seed 0; values are means over each run's last 3 epochs)

| experiment | setting | train acc | val loss | train–val gap | score |
|---|---|---|---|---|---|
| 2: learning rate (5 ep.) | 0.001 / 0.01 / **0.1** / 0.5 | 0.751 / 0.846 / 0.881 / 0.871 | 0.760 / 0.447 / 0.346 / 0.375 | 0.0062 / 0.0051 / 0.0114 / 0.0105 | 0.745 / 0.841 / **0.869** / 0.861 |
| 3: init (lr 0.1, 5 ep.) | **He** / zeros | 0.881 / 0.100 | 0.346 / 2.303 | 0.0114 / 0.0007 | **0.869** / 0.099 |
| 4: regularization (10k images, lr 0.05, 20 ep.) | none / L2 λ = 1e-3 / **dropout p = 0.3** | 0.854 / 0.857 / 0.884 | 0.562 / 0.524 / 0.405 | 0.0428 / 0.0408 / 0.0341 | 0.811 / 0.816 / **0.850** |

<img src="results/exp2_lr_sweep.png" width="100%" alt="Learning-rate sweep">

**Learning rate.**
- **lr = 0.1 is best.**
- At 0.001 the steps are too small: after 5 epochs the training loss is still 0.70.
- 0.5 doesn't diverge, but it overshoots and ends 0.8 points below 0.1.

<img src="results/exp3_init.png" width="100%" alt="Zero vs He initialization">

**Initialization.**
- **Zero init never learns.** Validation loss stays at 2.3029 ≈ ln 10 and accuracy at 10%,
  exactly as §2 predicts: only the output bias moves, so the model just predicts the class
  prior.
- **He init** learns normally and reaches the 0.869 score.

<img src="results/exp4_regularization.png" width="100%" alt="Regularization">

**Regularization.** Run on a 10k subset for 20 epochs so that overfitting appears. lr = 0.05
was used because at 0.1 the noise hid the effect. Dropout helps most, but mainly through
stability:
- **Steadiness:** epoch-to-epoch swings in validation accuracy are 3× smaller with dropout
  (mean change 1.5 points against 4.6).
- **Last 10 epochs:** dropout's mean validation accuracy is 0.843 against 0.819, and its
  train–val gap is 2.9 points against 3.5.
- **Last 3 epochs:** dropout also has the lowest validation loss, 0.405.
- **Best single epoch:** 0.857 against 0.852, only 0.5 points apart.
- **The +3.8-point score lead is partly one bad epoch:** without regularization, accuracy
  dropped to 0.738 at epoch 18.
- **L2 at λ = 1e-3 did almost nothing** (+0.5 points on the score). Each step shrinks the
  weights by only ηλ = 0.005%.

### 3.4 Final model and error analysis
The final model uses lr 0.1, He init and dropout 0.3, trained on all 54k training images for
15 epochs; early stopping kept epoch 13.
**Train 0.9016, validation 0.8833, test 0.8758.**

<img src="results/final_confusion_matrix.png" width="100%" alt="Confusion matrix and per-class accuracy">

| most confused pair | test errors | breakdown |
|---|---|---|
| T-shirt/top ↔ Shirt | 260 | T-shirt→Shirt 178, Shirt→T-shirt 82 |
| Pullover ↔ Coat | 203 | Pullover→Coat 91, Coat→Pullover 112 |
| Pullover ↔ Shirt | 173 | Pullover→Shirt 78, Shirt→Pullover 95 |
| Coat ↔ Shirt | 132 | Coat→Shirt 71, Shirt→Coat 61 |
| Sneaker ↔ Ankle boot | 72 | Sneaker→Boot 43, Boot→Sneaker 29 |

<img src="results/final_confused_examples.png" width="80%" alt="Misclassified examples">

**Per-class accuracy.**
- Worst: Shirt 0.729, T-shirt/top 0.768, Coat 0.785, Pullover 0.810.
- Best: Trouser 0.966, Ankle boot 0.964, Sandal 0.960, Bag 0.954.

**Why these pairs get confused.**
- **Same silhouette.** The four worst classes are all a torso with sleeves. They differ in
  collars, button lines, zips and fabric thickness, which at 28×28 come down to a few grey
  pixels.
- **The examples show it.** Long-sleeved T-shirts read as shirts, and coats without a visible
  zip read as pullovers.
- **Shirt is the catch-all class.** It both loses and takes images from the other three.
- **The architecture adds to it.** The MLP sees 784 independent pixels, so it can't learn "a
  line of buttons" in a way that tolerates a shift of a few pixels.
- **Footwear errors are smaller** (high-top sneakers vs ankle boots), and Trouser and Bag are
  almost never confused.

## 4. Limitations

- **One seed.** Every result is a single run. Differences below about 1 point
  (lr 0.1 vs 0.5, L2 vs none) are within the epoch-to-epoch noise.
- **Constant learning rate, no momentum for SGD.** This causes the oscillation seen in
  experiments 1 and 4. A learning-rate schedule would likely give steadier, better final weights.
- **Coarse tuning.** One value each for λ and p, and Adam wasn't tuned. The regularizer was
  chosen on a 10k subset at lr 0.05, then reused on the full set at lr 0.1.
- **No spatial structure.** The flattened-pixel MLP is the main reason upper-body garments get
  confused. A convolutional network would address it.
- **Wall-clock comparison not meaningful.** Adam's slower epochs reflect my implementation's
  memory allocation, not the algorithm.
- **The optional deep-sigmoid vanishing-gradient demo wasn't run.** Only its theory (§2 and `docs/derivations.pdf`) is
  included.
