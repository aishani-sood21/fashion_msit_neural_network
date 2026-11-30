"""Training loop and evaluation.

train() runs mini-batch training for a number of epochs and returns a history
dict with per-epoch train/val loss and accuracy (plus every mini-batch loss),
so experiments can plot and save it.
"""

import time

import numpy as np

from nn.data import iterate_minibatches


def evaluate(model, X, y, chunk_size=10000):
    """Mean loss and accuracy of the model on (X, y). No training happens here.

    Works through the data in chunks so the hidden activations of all 54k
    images never have to sit in memory at once. Results are the same as one big batch.
    The loss is the data loss only (no L2 penalty), so runs with and without L2
    can be compared directly.
    """
    model.set_training(False)   # dropout off while evaluating
    total_loss = 0.0
    correct = 0
    for start in range(0, len(X), chunk_size):
        X_chunk, y_chunk = X[start:start + chunk_size], y[start:start + chunk_size]
        logits = model.forward(X_chunk)
        loss = model.loss_layer.forward(logits, y_chunk)    # mean loss of this chunk
        total_loss += loss * len(y_chunk)                   # turn the mean back into a sum
        correct += (logits.argmax(axis=1) == y_chunk).sum()
    return total_loss / len(X), correct / len(X)


def train(model, optimizer, train_data, val_data, epochs, batch_size, rng, verbose=True,
          restore_best=False):
    """Train with mini-batches and return the history of losses and accuracies.

    rng controls the batch order, so the same seed gives exactly the same run.
    Epoch 0 in the history is the untrained model, so curves start at the beginning.

    restore_best=True is early stopping: after training, the model's weights are
    set back to the epoch with the highest validation accuracy (stored in
    history["best_epoch"]). Only validation data is used for this choice.
    """
    X_train, y_train = train_data
    X_val, y_val = val_data

    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
               "batch_loss": [], "epoch_time": [], "diverged": False}

    def log_epoch(epoch, seconds):
        train_loss, train_acc = evaluate(model, X_train, y_train)
        val_loss, val_acc = evaluate(model, X_val, y_val)
        history["epoch"].append(epoch)
        history["train_loss"].append(float(train_loss))
        history["train_acc"].append(float(train_acc))
        history["val_loss"].append(float(val_loss))
        history["val_acc"].append(float(val_acc))
        history["epoch_time"].append(seconds)
        if verbose:
            print(f"  epoch {epoch:2d} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
                  f"val loss {val_loss:.4f} acc {val_acc:.4f} | {seconds:.1f}s")

    log_epoch(0, 0.0)  # before any training
    best_weights = None

    for epoch in range(1, epochs + 1):
        start_time = time.time()
        model.set_training(True)                    # dropout on (evaluate() turned it off)
        for X_batch, y_batch in iterate_minibatches(X_train, y_train, batch_size, rng):
            loss = model.loss(X_batch, y_batch)     # 1. forward (layers save their caches)
            if not np.isfinite(loss):               # learning rate too large: weights blew up
                history["diverged"] = True
                if verbose:
                    print(f"  epoch {epoch:2d} | loss became {loss}, stopping (diverged)")
                return history
            model.backward()                        # 2. backward (fills every dW, db)
            optimizer.step(model.parameters())      # 3. update weights in place
            history["batch_loss"].append(float(loss))
        log_epoch(epoch, time.time() - start_time)

        if restore_best and history["val_acc"][-1] == max(history["val_acc"][1:]):
            best_weights = [param.copy() for _, param, _ in model.parameters()]   # new best: save a copy
            history["best_epoch"] = epoch

    if restore_best and best_weights is not None:
        for (_, param, _), saved in zip(model.parameters(), best_weights):
            param[...] = saved                      # copy back in place
        if verbose:
            print(f"  restored weights from epoch {history['best_epoch']} "
                  f"(val acc {history['val_acc'][history['best_epoch']]:.4f})")

    return history
