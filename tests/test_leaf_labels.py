"""Leaf label readouts.

This tree does not label leaves by frequency. Every non-root leaf takes its
class_label from _CHILD_LABELS[argmin] -- the global risk minimisation over
the four child-label assignments -- so a leaf can be labelled 0 while most of
the samples in it are 1, whenever that lowers the shape penalty. The root is
the sole exception: it is seeded with a majority label and keeps it only if it
never splits.

predict() can therefore report three different things, and these tests pin
that they stay distinct and that 'risk' remains the default.
"""

import numpy as np
import pytest

from _helpers import make_data, stratified_test_set

from imbalanced_spdf.tree import tree


def _fit(n=600, d=5, seed=1, pen=0.01, weight=2, leaves=12):
    X, y = make_data(n, d, seed)
    t = tree()
    t.fit_sv(X, y, pen, weight=weight, maximal_leaves=leaves)
    return t


def _leaves(node):
    return [node] if node.leaf else _leaves(node.left) + _leaves(node.right)


def test_default_is_the_risk_optimal_label():
    t = _fit()
    Xt, _ = stratified_test_set(5)
    np.testing.assert_array_equal(t.predict(Xt), t.predict(Xt, leaf_label="risk"))


def test_every_leaf_records_all_three_labels():
    t = _fit()
    for leaf in _leaves(t):
        assert leaf.class_label in (0, 1)
        assert leaf.majority_label in (0, 1)
        assert leaf.frequency_label in (0, 1)
        assert 0.0 <= leaf.leaf_proportion <= 1.0
        assert leaf.n_node_samples > 0


def test_risk_label_can_disagree_with_the_majority():
    """The whole point of the shape penalty. If this ever stops happening the
    penalty has stopped biting and the other tests here are vacuous."""
    t = _fit(pen=0.1, weight=3, leaves=11)
    assert any(l.class_label != l.majority_label for l in _leaves(t))


def test_weighted_and_raw_majorities_disagree_under_weight():
    """'majority' uses wy/wn, which `weight` has already skewed; 'frequency'
    uses raw counts. They must not be silently the same thing."""
    t = _fit(pen=0.01, weight=2, leaves=12)
    assert any(l.majority_label != l.frequency_label for l in _leaves(t))


def test_readouts_coincide_without_penalty_or_weight():
    """With pen=0 and weight=1 there is nothing to pull the labels apart."""
    t = _fit(pen=0.0, weight=1, leaves=12)
    for leaf in _leaves(t):
        assert leaf.class_label == leaf.majority_label == leaf.frequency_label


def test_predictions_actually_change_with_the_readout():
    t = _fit(pen=0.1, weight=3, leaves=11)
    Xt, _ = stratified_test_set(5)
    risk = t.predict(Xt, leaf_label="risk")
    majority = t.predict(Xt, leaf_label="majority")
    assert not np.array_equal(risk, majority)


@pytest.mark.parametrize("leaf_label", ["risk", "majority", "frequency"])
def test_all_readouts_produce_valid_labels(leaf_label):
    t = _fit()
    Xt, _ = stratified_test_set(5)
    pred = t.predict(Xt, leaf_label=leaf_label)
    assert set(np.unique(pred)).issubset({0, 1})
    assert pred.shape == (Xt.shape[0],)


def test_unknown_readout_raises():
    t = _fit()
    Xt, _ = stratified_test_set(5)
    with pytest.raises(ValueError, match="leaf_label"):
        t.predict(Xt, leaf_label="mayority")
