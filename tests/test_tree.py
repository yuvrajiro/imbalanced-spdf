"""Characterization tests for the shape-penalized tree.

The golden values below were generated from the implementation as it stood
before any optimization work. They exist to prove that refactors -- the
vectorization pass, and later the Cython kernel -- do not change the fitted
model. Do NOT regenerate them to make a failing test pass: a diff here means
the tree changed, which is either a bug or a deliberate algorithm change that
belongs in the release notes.
"""

import numpy as np
import pytest

from _helpers import make_data, n_leaves, pred_digest, stratified_test_set, tree_signature

from imbalanced_spdf.tree import tree

# name -> (n, d, seed, pen, weight, maximal_leaves)
CONFIGS = {
    "pen0_d4": (150, 4, 0, 0.0, 2, 10),
    "pen001_d4": (150, 4, 0, 0.01, 2, 10),
    "pen005_d4": (150, 4, 0, 0.05, 3, 9),
    "pen001_d3": (150, 3, 1, 0.01, 2, 8),
}

GOLDEN = {
    "pen0_d4": {
        "pred": [1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1],
        "root": (1, 0.5192959233690241),
        "leaves": 10,
        "digest": "b1c10f8bcf2cdb8e",
    },
    "pen001_d4": {
        "pred": [1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        "root": (1, 0.5192959233690241),
        "leaves": 10,
        "digest": "9e00ae9dd66241e6",
    },
    "pen005_d4": {
        "pred": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1],
        "root": (1, 0.4012670980736288),
        "leaves": 8,
        "digest": "327de5c794b2d527",
    },
    "pen001_d3": {
        "pred": [1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
        "root": (0, 0.38994542684903616),
        "leaves": 8,
        "digest": "e0e4c50044978d78",
    },
}


def fit(name):
    n, d, seed, pen, weight, leaves = CONFIGS[name]
    X, y = make_data(n, d, seed)
    t = tree()
    t.fit_sv(X, y, pen, weight=weight, maximal_leaves=leaves)
    return t, d


@pytest.mark.parametrize("name", list(CONFIGS))
def test_golden_predictions(name):
    t, d = fit(name)
    Xt, _ = stratified_test_set(d)
    np.testing.assert_array_equal(t.predict(Xt), GOLDEN[name]["pred"])


@pytest.mark.parametrize("name", list(CONFIGS))
def test_golden_root_split(name):
    t, _ = fit(name)
    assert not t.leaf
    feature, threshold = GOLDEN[name]["root"]
    assert int(t.split[0]) == feature
    assert t.split[1] == pytest.approx(threshold, rel=0, abs=0)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_golden_leaf_count(name):
    t, _ = fit(name)
    assert n_leaves(t) == GOLDEN[name]["leaves"]


@pytest.mark.parametrize("name", list(CONFIGS))
def test_golden_prediction_digest(name):
    """Broader drift check than the 24-point pinned array."""
    t, d = fit(name)
    assert pred_digest(t, d) == GOLDEN[name]["digest"]


@pytest.mark.parametrize("name", list(CONFIGS))
def test_leaf_count_within_budget(name):
    t, _ = fit(name)
    assert n_leaves(t) <= CONFIGS[name][5]


def test_fit_is_deterministic():
    a, _ = fit("pen001_d4")
    b, _ = fit("pen001_d4")
    assert tree_signature(a) == tree_signature(b)


def test_predictions_are_binary_labels():
    t, d = fit("pen001_d4")
    Xt, _ = stratified_test_set(d)
    pred = t.predict(Xt)
    assert set(np.unique(pred)).issubset({0, 1})
    assert pred.shape == (Xt.shape[0],)


def test_penalty_changes_the_tree():
    """A non-zero shape penalty must actually alter the fitted partition."""
    unpenalized, _ = fit("pen0_d4")
    penalized, _ = fit("pen005_d4")
    assert tree_signature(unpenalized) != tree_signature(penalized)


def test_stronger_penalty_does_not_grow_tree():
    assert GOLDEN["pen005_d4"]["leaves"] <= GOLDEN["pen0_d4"]["leaves"]


def test_constant_feature_is_rejected():
    X, y = make_data(80, 4, seed=3)
    X[:, 2] = 0.5
    t = tree()
    with pytest.raises(Exception, match="only one value"):
        t.fit_sv(X, y, 0.01, weight=2, maximal_leaves=6)


def _walk(node):
    yield node
    if not node.leaf:
        yield from _walk(node.left)
        yield from _walk(node.right)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_training_data_is_released_after_fit(name):
    """Nodes must not retain their training subsets once growth is done."""
    t, _ = fit(name)
    for node in _walk(t):
        assert node.X is None
        assert node.Y is None


def test_fitted_tree_size_does_not_scale_with_n():
    """Guards the regression that made a fitted tree ~5.5x its training data.

    Absolute size is the wrong invariant -- a fixed leaf budget gives a fixed
    node count, so the model has a floor that has nothing to do with n. What
    must hold is that size stops tracking the training set.
    """
    import pickle

    def fitted(n):
        X, y = make_data(n, 4, seed=0)
        t = tree()
        t.fit_sv(X, y, 0.01, weight=2, maximal_leaves=10)
        return len(pickle.dumps(t))

    assert fitted(2400) < 2 * fitted(150)


def test_standardization_parameters_are_recorded():
    t, _ = fit("pen001_d4")
    shifts, multipliers = t.standardize_para
    assert shifts.shape == (4,)
    assert multipliers.shape == (4, 4)


@pytest.mark.parametrize(
    "wyleft,wleft,wy,w",
    [
        (3.0, 10.0, 12.0, 40.0),
        (1.0, 2.0, 9.0, 30.0),
        (7.0, 9.0, 8.0, 20.0),
        (0.0, 5.0, 6.0, 25.0),
        (5.0, 5.0, 11.0, 26.0),
        (13.0, 21.0, 17.0, 34.0),
    ],
)
def test_fast_signed_impurity_matches_reference(wyleft, wleft, wy, w):
    """`_sign_node_impu_all` must agree bit-for-bit with `Compute_SignNodeImpu`.

    fit_sv calls the batched version for speed; this equivalence is what makes
    that substitution exact rather than an approximation.
    """
    fast = tree._sign_node_impu_all(wyleft, wleft, wy, w)
    for i, labels in enumerate([[1, 1], [0, 0], [0, 1], [1, 0]]):
        reference = tree.Compute_SignNodeImpu(wyleft, wleft, wy, w, labels)
        assert fast[i] == reference


def test_predict_matches_training_labels_better_than_chance():
    """Guards against a silently degenerate model that the goldens alone
    would happily pin."""
    t, d = fit("pen001_d4")
    Xt, yt = stratified_test_set(d)
    assert (t.predict(Xt) == yt).mean() > 0.6
