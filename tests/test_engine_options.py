"""Engine capabilities that the sklearn-wrapped ensembles depend on.

sklearn's BaggingClassifier cannot drive a tree that raises on a constant
feature (a bootstrap sample makes one constant often enough), and
AdaBoostClassifier cannot drive one that ignores sample_weight, because SAMME
reweights rather than resamples. These tests pin both.
"""

import numpy as np
import pytest

from _helpers import make_data, tree_signature

from imbalanced_spdf.tree import tree


def _fit(X, y, **kw):
    t = tree()
    t.fit_sv(X, y, kw.pop("pen", 0.01), weight=kw.pop("weight", 2),
             maximal_leaves=kw.pop("leaves", 10), **kw)
    return t


# --------------------------------------------------------------- sample_weight

def test_none_matches_uniform_ones():
    """The default path must reproduce the historical arithmetic exactly."""
    X, y = make_data(400, 5, seed=1)
    a = _fit(X, y)
    b = _fit(X, y, sample_weight=np.ones(len(y)))
    assert tree_signature(a) == tree_signature(b)


@pytest.mark.parametrize("factor", [1e-4, 0.5, 2.0, 10.0, 1e4])
def test_uniform_rescaling_is_invariant(factor):
    """Risk is built from ratios and weighted averages, so scaling every
    weight by a constant must not move the tree.

    The extreme factors matter: an earlier version of this test used only
    0.5/2/10, which all happen to leave the absolute min_leaf_weight guard
    non-binding, so it passed while tiny weights silently disabled splitting
    altogether.
    """
    X, y = make_data(400, 5, seed=1)
    assert tree_signature(_fit(X, y, sample_weight=factor * np.ones(len(y)))) == tree_signature(_fit(X, y))


def test_adaboost_scale_weights_do_not_disable_splitting():
    """Regression: min_leaf_weight and min_split_weight are absolute
    thresholds that assume unit weights. AdaBoost normalises sample_weight to
    sum to 1, which made `wleft < min_leaf_weight` true for every candidate
    and collapsed the tree to a single leaf -- so boosting stalled after one
    round with error equal to the minority fraction.
    """
    X, y = make_data(400, 5, seed=1)
    tiny = _fit(X, y, sample_weight=np.full(len(y), 1.0 / len(y)))
    assert not tiny.leaf, "tree collapsed to a single leaf under normalised weights"
    assert tree_signature(tiny) == tree_signature(_fit(X, y))


@pytest.mark.parametrize("bad,match", [
    (lambda n: -np.ones(n), "non-negative"),
    (lambda n: np.zeros(n), "sum to zero"),
])
def test_invalid_sample_weight_values_raise(bad, match):
    X, y = make_data(200, 4, seed=1)
    with pytest.raises(ValueError, match=match):
        _fit(X, y, sample_weight=bad(len(y)))


def test_weighting_changes_the_tree():
    """Guard against sample_weight being silently ignored."""
    X, y = make_data(400, 5, seed=1)
    rng = np.random.RandomState(0)
    sw = rng.uniform(0.2, 5.0, size=len(y))
    assert tree_signature(_fit(X, y, sample_weight=sw)) != tree_signature(_fit(X, y))


def test_duplicating_rows_matches_doubling_their_weight():
    """Classic sample_weight semantics. Thresholds are allowed to differ
    slightly: duplication changes n, and the standardize border padding is
    (max-min)/(n-1), so the two runs use marginally different scalings."""
    X, y = make_data(400, 5, seed=1)
    rng = np.random.RandomState(3)
    dup = rng.choice(len(y), 120, replace=False)
    sw = np.ones(len(y))
    sw[dup] = 2.0

    weighted = _fit(X, y, pen=0.0, weight=1, leaves=8, sample_weight=sw)
    expanded = _fit(np.vstack([X, X[dup]]), np.concatenate([y, y[dup]]),
                    pen=0.0, weight=1, leaves=8)

    a = [s for s in tree_signature(weighted) if s[0] == "split"]
    b = [s for s in tree_signature(expanded) if s[0] == "split"]
    assert [s[1] for s in a] == [s[1] for s in b]


@pytest.mark.parametrize("bad", [np.ones(3), np.ones((400, 2))])
def test_bad_sample_weight_shape_raises(bad):
    X, y = make_data(400, 5, seed=1)
    with pytest.raises(ValueError, match="sample_weight"):
        _fit(X, y, sample_weight=bad)


@pytest.mark.parametrize("use_cython", [False, True])
def test_sample_weight_agrees_across_backends(use_cython):
    X, y = make_data(250, 4, seed=2)
    rng = np.random.RandomState(9)
    sw = rng.uniform(0.3, 3.0, size=len(y))
    a = _fit(X, y, sample_weight=sw, use_cython=False)
    b = _fit(X, y, sample_weight=sw, use_cython=use_cython)
    assert tree_signature(a) == tree_signature(b)


# ------------------------------------------------------------ constant columns

def test_constant_feature_raises_by_default():
    X, y = make_data(200, 4, seed=3)
    X[:, 2] = 0.5
    with pytest.raises(Exception, match="only one value"):
        _fit(X, y)


def test_constant_feature_tolerated_with_unit_border():
    X, y = make_data(200, 4, seed=3)
    X[:, 2] = 0.5
    t = _fit(X, y, on_constant="unit")
    assert not t.leaf
    # a constant column can never yield a candidate threshold
    assert all(s[1] != 2 for s in tree_signature(t) if s[0] == "split")


def test_all_but_one_feature_constant():
    """The degenerate end of what a bootstrap sample can produce."""
    X, y = make_data(200, 4, seed=4)
    X[:, 1] = 0.25
    X[:, 2] = 0.5
    X[:, 3] = 0.75
    t = _fit(X, y, on_constant="unit")
    assert all(s[1] == 0 for s in tree_signature(t) if s[0] == "split")


def test_constant_feature_does_not_change_the_useful_split():
    """Adding a constant column must not perturb the tree grown on the rest."""
    X, y = make_data(200, 4, seed=5)
    without = _fit(X, y)
    with_const = _fit(np.hstack([X, np.full((len(y), 1), 0.5)]), y, on_constant="unit")
    a = [(s[1], s[2]) for s in tree_signature(without) if s[0] == "split"]
    b = [(s[1], s[2]) for s in tree_signature(with_const) if s[0] == "split"]
    assert [f for f, _ in a] == [f for f, _ in b]
