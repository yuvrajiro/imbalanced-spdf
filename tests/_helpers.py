"""Deterministic data generators and tree introspection shared by the tests."""

import hashlib

import numpy as np


def make_data(n, d, seed=0, minority=0.25):
    """A reproducible imbalanced problem with real signal in features 0, 1, 2.

    `surface_funs` documents itself as valid for d >= 3, so callers should not
    go below three features.
    """
    rng = np.random.RandomState(seed)
    X = rng.rand(n, d)
    score = X[:, 0] + X[:, 1] - 0.5 * X[:, 2]
    return X, (score > np.quantile(score, 1 - minority)).astype(int)


def stratified_test_set(d, per_class=12, seed=77):
    """Balanced hold-out set, so a degenerate all-zero model cannot score well."""
    X, y = make_data(400, d, seed)
    i1 = np.flatnonzero(y == 1)[:per_class]
    i0 = np.flatnonzero(y == 0)[:per_class]
    idx = np.concatenate([i1, i0])
    return X[idx], y[idx]


def n_leaves(node):
    return 1 if node.leaf else n_leaves(node.left) + n_leaves(node.right)


def tree_signature(node):
    """Depth-first structural fingerprint: splits and leaf labels."""
    if node.leaf:
        return [("leaf", int(node.class_label))]
    out = [("split", int(node.split[0]), float(node.split[1]))]
    out.extend(tree_signature(node.left))
    out.extend(tree_signature(node.right))
    return out


def pred_digest(model, d, n=200, seed=1234):
    """Stable hash of predictions over a large sample.

    Far more sensitive to drift than the small pinned arrays, while staying
    compact enough to keep in the test file.
    """
    rng = np.random.RandomState(seed)
    X = rng.rand(n, d)
    pred = np.asarray(model.predict(X), dtype=np.int64)
    return hashlib.sha256(pred.tobytes()).hexdigest()[:16]
