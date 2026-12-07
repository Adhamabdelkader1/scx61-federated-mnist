"""MNIST loading and the non-IID split - the data half of the project.

Everything here is plain numpy: the IDX files are parsed by hand, so there is
no torch, no tensorflow and no extra download. The split is what makes this
project federated learning instead of plain training: each client is given only
a couple of digit classes, so no client has ever seen most of the digits.

No MPI and no model code in this file.
"""
from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np

from fl_config import DATA_DIR, N_CLASSES, N_FEATURES, REPO_ROOT

def _read_idx(path):
    """Read an MNIST IDX file (gzip-compressed) with numpy only."""
    with gzip.open(str(path), "rb") as f:
        magic = struct.unpack(">I", f.read(4))[0]
        # MNIST IDX magic: two zero bytes, one type byte (0x08 = unsigned
        # byte), one dimension count byte. So 0x00000803 = 3-D ubyte images.
        if (magic >> 8) & 0xFF != 0x08:
            raise ValueError(f"{path} is not an IDX ubyte file (magic {magic:#010x})")
        ndim = magic & 0xFF
        dims = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        buf = f.read()
    return np.frombuffer(buf, dtype=np.uint8).reshape(dims)


def _as_images(raw):
    """(n, 28, 28) uint8 -> (n, 784) float32 in [0, 1]."""
    n = raw.shape[0]
    return (raw.reshape(n, -1).astype(np.float32) / 255.0)


def load_mnist(data_dir=None, sample=False, subset=20000, test_subset=5000):
    """Return (X_train, y_train, X_test, y_test).

    sample=True reads the tiny committed copy in data/sample/ so the demo
    runs with no download at all. Otherwise the IDX files that
    data/download.sh fetched into data/mnist/raw/ are used.
    """
    data_dir = Path(data_dir or DATA_DIR)
    if sample:
        tr = np.load(data_dir / "sample" / "sample_train.npz")
        te = np.load(data_dir / "sample" / "sample_test.npz")
        X_tr, y_tr = tr["X"], tr["y"].astype(np.int64)
        X_te, y_te = te["X"], te["y"].astype(np.int64)
    else:
        raw = data_dir / "mnist" / "raw"
        missing = [p.name for p in (
            raw / "train-images-idx3-ubyte.gz", raw / "train-labels-idx1-ubyte.gz",
            raw / "t10k-images-idx3-ubyte.gz", raw / "t10k-labels-idx1-ubyte.gz",
        ) if not p.exists()]
        if missing:
            raise SystemExit(
                "MNIST is not downloaded: missing " + ", ".join(missing) +
                f"\nFix:  bash {REPO_ROOT / 'data' / 'download.sh'}"
                "\nor run with --sample for the tiny committed copy."
            )
        X_tr = _as_images(_read_idx(raw / "train-images-idx3-ubyte.gz"))
        y_tr = _read_idx(raw / "train-labels-idx1-ubyte.gz").astype(np.int64)
        X_te = _as_images(_read_idx(raw / "t10k-images-idx3-ubyte.gz"))
        y_te = _read_idx(raw / "t10k-labels-idx1-ubyte.gz").astype(np.int64)

    if subset:
        X_tr, y_tr = X_tr[:subset], y_tr[:subset]
    if test_subset:
        X_te, y_te = X_te[:test_subset], y_te[:test_subset]
    return X_tr, y_tr, X_te, y_te


def partition_non_iid(y, n_clients, classes_per_client=2, seed=42):
    """Split the training labels into n_clients non-IID shards.

    Each client is given `classes_per_client` digit classes, taken from a
    seeded shuffle of 0..9, and keeps every training row of its classes. So
    no client has ever seen most of the digits: that is the non-IID part of
    the project, and it is what makes FedAvg harder than plain training.

    Two special cases, both there to keep the comparison fair:

    * classes_per_client=10 means every client holds all ten digits, so the
      data is split at random into disjoint slices instead (the IID-ish
      baseline used by the non-IID severity extension).
    * If n_clients * classes_per_client is below 10, some digits would be
      missing from the whole training set and accuracy would collapse for a
      reason that has nothing to do with distribution, so the leftover
      classes go to the first clients in order. With 4 clients and 2 classes
      each, the shards hold 3, 3, 2 and 2 digits.

    Every training row belongs to exactly one client, so total work does not
    change when you change the number of workers. (If n_clients *
    classes_per_client goes above 10, clients start sharing digit classes and
    rows; keep the product at 10 or below for a clean benchmark.)

    Returns a list of index arrays, one per client. Shard sizes are unequal,
    exactly like the course labs: some digits have more examples than others.
    """
    k = max(1, min(int(classes_per_client), N_CLASSES))
    rng = np.random.default_rng([int(seed), 991])
    order = rng.permutation(N_CLASSES)

    if k >= N_CLASSES:
        perm = rng.permutation(len(y))
        return [np.sort(chunk) for chunk in np.array_split(perm, n_clients)]

    assign = [[int(order[(c * k + j) % N_CLASSES]) for j in range(k)]
              for c in range(n_clients)]
    covered = {c for classes in assign for c in classes}
    missing = [int(c) for c in order if int(c) not in covered]
    for j, cls in enumerate(missing):
        assign[j % n_clients].append(cls)

    return [np.where(np.isin(y, classes))[0] for classes in assign]
