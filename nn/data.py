"""Load Fashion-MNIST using only NumPy and the Python standard library.

The dataset comes as 4 gzipped files in the IDX binary format:
    a small header (big-endian integers), then one unsigned byte per value.
Images: 16-byte header (magic=2051, count, rows, cols), then count*28*28 pixels.
Labels:  8-byte header (magic=2049, count), then count labels in 0..9.
"""

import gzip
import os
import urllib.request

import numpy as np

BASE_URL = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"

FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

NUM_CLASSES = 10

# <project root>/data, no matter which folder a script is run from
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def download(data_dir=DATA_DIR):
    """Download any of the 4 files that are not already on disk."""
    os.makedirs(data_dir, exist_ok=True)
    for filename in FILES.values():
        path = os.path.join(data_dir, filename)
        if os.path.exists(path):
            continue
        print(f"Downloading {filename} ...")
        # Download to a temporary name first, so an interrupted download
        # never leaves a half-written file that looks complete.
        urllib.request.urlretrieve(BASE_URL + filename, path + ".part")
        os.rename(path + ".part", path)


def read_images(path):
    """Return a (count, 784) uint8 array: one flattened 28x28 image per row."""
    with gzip.open(path, "rb") as f:
        raw = f.read()
    magic = int.from_bytes(raw[0:4], "big")
    count = int.from_bytes(raw[4:8], "big")
    rows = int.from_bytes(raw[8:12], "big")
    cols = int.from_bytes(raw[12:16], "big")
    assert magic == 2051, f"{path} is not an IDX image file (magic={magic})"
    pixels = np.frombuffer(raw, dtype=np.uint8, offset=16)
    return pixels.reshape(count, rows * cols)


def read_labels(path):
    """Return a (count,) uint8 array of class ids 0..9."""
    with gzip.open(path, "rb") as f:
        raw = f.read()
    magic = int.from_bytes(raw[0:4], "big")
    count = int.from_bytes(raw[4:8], "big")
    assert magic == 2049, f"{path} is not an IDX label file (magic={magic})"
    labels = np.frombuffer(raw, dtype=np.uint8, offset=8)
    assert len(labels) == count
    return labels


def load_fashion_mnist(val_size=6000, split_seed=0, data_dir=DATA_DIR):
    """Return (X_train, y_train), (X_val, y_val), (X_test, y_test).

    X arrays are float32 of shape (n, 784) with pixels scaled to [0, 1].
    y arrays are int64 of shape (n,) with class ids 0..9.

    The validation set is carved out of the 60k training images. It uses its
    own fixed seed (split_seed), so every experiment sees the same split no
    matter which seed it uses for training. The 10k test set is untouched
    and should only be used for final numbers.
    """
    download(data_dir)

    def path(key):
        return os.path.join(data_dir, FILES[key])

    X_all = read_images(path("train_images")).astype(np.float32) / 255.0
    y_all = read_labels(path("train_labels")).astype(np.int64)
    X_test = read_images(path("test_images")).astype(np.float32) / 255.0
    y_test = read_labels(path("test_labels")).astype(np.int64)

    rng = np.random.default_rng(split_seed)
    order = rng.permutation(len(X_all))
    val_idx, train_idx = order[:val_size], order[val_size:]

    return (
        (X_all[train_idx], y_all[train_idx]),
        (X_all[val_idx], y_all[val_idx]),
        (X_test, y_test),
    )


def one_hot(y, num_classes=NUM_CLASSES):
    """Turn class ids (n,) into a (n, num_classes) matrix of 0s and 1s.

    Example: y = [2, 0] -> [[0,0,1,0,...], [1,0,0,0,...]]
    """
    Y = np.zeros((len(y), num_classes), dtype=np.float32)
    Y[np.arange(len(y)), y] = 1.0
    return Y


def iterate_minibatches(X, y, batch_size, rng, shuffle=True):
    """Yield (X_batch, y_batch) pairs that together cover the data once (one epoch).

    Shuffling uses the rng passed in, so the same seed gives the same batch
    order. The last batch may be smaller than batch_size.
    """
    indices = np.arange(len(X))
    if shuffle:
        rng.shuffle(indices)
    for start in range(0, len(X), batch_size):
        batch = indices[start:start + batch_size]
        yield X[batch], y[batch]


if __name__ == "__main__":
    # Quick sanity check: python -m nn.data
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_fashion_mnist()
    print("train:", X_train.shape, y_train.shape)
    print("val:  ", X_val.shape, y_val.shape)
    print("test: ", X_test.shape, y_test.shape)
    print("pixel range:", X_train.min(), "to", X_train.max())
    print("train images per class:", np.bincount(y_train, minlength=NUM_CLASSES))
