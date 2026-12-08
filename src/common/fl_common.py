"""Shared model, schedule and command-line code for the SCx61 federated-MNIST
capstone.

There is NO MPI in this file on purpose. The serial baseline, the serial
FedAvg oracle, the MPI clients and the correctness test all import it, so every
one of them sees exactly the same model and the same arithmetic. That is what
makes "the distributed answer equals the serial answer" a meaningful check
instead of a coincidence.

The data half lives in fl_data.py (loading MNIST + the non-IID split) and the
constants in fl_config.py; both are re-exported here so every entry script can
keep using one import:  import fl_common as fl

Layout of the federated experiment
    world rank 0        = server / aggregator (holds no training data)
    world ranks 1..N    = clients, one non-IID shard of MNIST each

Model: multinomial logistic regression (softmax over 10 digit classes) on
28x28 = 784 pixels. The whole parameter vector is 784*10 + 10 = 7850 float64
values, which is small enough that averaging it every round is cheap and the
network is never the bottleneck.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fl_config import (DATA_DIR, N_CLASSES, N_FEATURES, REPO_ROOT,  # noqa: F401
                       RESULTS_DIR, THETA_LEN)
from fl_data import (_as_images, _read_idx, load_mnist,  # noqa: F401
                     partition_non_iid)

def build_parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data-dir", default=str(DATA_DIR),
                   help="folder holding mnist/raw/*.gz and sample/ (default: <repo>/data)")
    p.add_argument("--sample", action="store_true",
                   help="use data/sample/ instead of the full MNIST download (offline demo)")
    p.add_argument("--subset", type=int, default=20000,
                   help="use only the first N training rows (0 = all 60000)")
    p.add_argument("--test-subset", type=int, default=5000,
                   help="use only the first N test rows (0 = all 10000)")
    p.add_argument("--clients", type=int, default=0,
                   help="number of client shards (default: MPI world size - 1)")
    p.add_argument("--rounds", type=int, default=15, help="federated communication rounds")
    p.add_argument("--classes-per-client", type=int, default=2,
                   help="how many digit classes each client holds (10 = IID-ish, 2 = pathological)")
    p.add_argument("--participation", type=float, default=0.8,
                   help="fraction of clients that take part in each round (1.0 = all)")
    p.add_argument("--local-epochs", type=int, default=1, help="local SGD epochs per round")
    p.add_argument("--batch", type=int, default=64, help="local SGD mini-batch size")
    p.add_argument("--lr", type=float, default=0.15, help="local SGD learning rate")
    p.add_argument("--seed", type=int, default=42, help="global seed (data, partition, schedule)")
    p.add_argument("--schedule", default=None,
                   help="JSON file with the participation schedule (default: generated from --participation)")
    p.add_argument("--out", default=None, help="output .npz name inside results/")
    p.add_argument("--quiet", action="store_true", help="only print the final summary lines")
    return p


def parse_args(argv, description="SCx61 federated MNIST"):
    return build_parser(description).parse_args(argv)


def make_schedule(n_clients, rounds, participation=0.8, seed=42):
    """Which clients take part in which round. Keys are ints 1..rounds.

    The same function is used by the serial oracle and by the MPI program, so
    both run the identical schedule. A client that is not selected in a round
    simply does not join that round's communicator (Week 4's Comm.Split).
    """
    rng = np.random.default_rng([seed, 4242])
    n_sel = max(1, min(n_clients, int(round(participation * n_clients))))
    return {r: sorted(int(x) for x in rng.choice(n_clients, size=n_sel, replace=False))
            for r in range(1, rounds + 1)}


def load_schedule(path):
    with open(path) as f:
        raw = json.load(f)
    return {int(r): list(v) for r, v in raw["selected"].items()}


def save_schedule(schedule, path):
    with open(path, "w") as f:
        json.dump({"selected": {str(r): v for r, v in schedule.items()}}, f, indent=2)


def initial_theta(seed=42):
    """Deterministic starting point (zeros: a deliberately blind first guess).

    `seed` is accepted but deliberately unused: the starting point is identical
    in the serial oracle and in the MPI program whatever the seed is, so a
    difference between the two can only come from the data, the schedule or the
    arithmetic - never from a different initial guess.
    """
    return np.zeros(THETA_LEN, dtype=np.float64)


def _unpack(theta):
    return theta[:N_FEATURES * N_CLASSES].reshape(N_FEATURES, N_CLASSES), theta[N_FEATURES * N_CLASSES:]


def logits(theta, X):
    W, b = _unpack(theta)
    return X @ W + b


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def accuracy(theta, X, y):
    return float((logits(theta, X).argmax(axis=1) == y).mean())


def loss(theta, X, y):
    p = _softmax(logits(theta, X))
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)).mean())


def grad(theta, X, y):
    """Gradient of mean cross-entropy for one mini-batch."""
    p = _softmax(logits(theta, X))
    p[np.arange(len(y)), y] -= 1.0
    p /= len(y)
    W_grad = X.T @ p
    return np.concatenate([W_grad.ravel(), p.sum(axis=0)])


def local_train(theta, X, y, epochs=1, lr=0.15, batch=64, seed=0):
    """One client's local training: mini-batch SGD over its own shard.

    `seed` makes the shuffling reproducible: the oracle and the MPI client
    for (round, client) use the same seed, so they do the same arithmetic in
    the same order.
    """
    theta = np.array(theta, dtype=np.float64, copy=True)
    rng = np.random.default_rng(seed)
    n = len(y)
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch):
            idx = order[start:start + batch]
            theta -= lr * grad(theta, X[idx], y[idx])
    return theta


def results_path(name):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR / name


def log(rank, rnd, msg):
    """One flushed line per event, so a stalled run leaves usable evidence."""
    print(f"rank {rank} round {rnd}: {msg}", flush=True)


def client_seed(seed, rnd, client):
    """The RNG seed for one client in one round.

    Both the serial oracle and the MPI client call this, so a client's local
    training is bit-for-bit the same shuffle in both programs. Nothing here
    depends on how many workers the job was launched with.
    """
    return int(seed) * 100003 + int(rnd) * 1009 + int(client)
