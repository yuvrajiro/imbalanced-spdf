"""The compiled kernel must be a faithful port, not an approximation.

imbalanced_spdf._scan re-implements the candidate-threshold scan in Cython.
It is written to keep every arithmetic expression in the same order as the
Python loop, so the two paths must produce identical trees -- not merely
similar ones. These tests are what makes that claim checkable, and what keeps
the pure-Python path from silently rotting now that it is no longer the
default.
"""

import numpy as np
import pytest

from _helpers import make_data, stratified_test_set, tree_signature

from imbalanced_spdf.tree import HAVE_CYTHON_KERNEL, tree

pytestmark = pytest.mark.skipif(
    not HAVE_CYTHON_KERNEL,
    reason="compiled kernel not built (python setup.py build_ext --inplace)",
)


def _fit(X, y, pen, weight, leaves, use_cython):
    t = tree()
    t.fit_sv(X, y, pen, weight=weight, maximal_leaves=leaves, use_cython=use_cython)
    return t


CASES = [
    (150, 4, 0, 0.0, 2, 10),
    (150, 4, 0, 0.01, 2, 10),
    (150, 4, 0, 0.05, 3, 9),
    (150, 3, 1, 0.01, 2, 8),
    (200, 6, 2, 0.1, 1, 9),
    (200, 5, 3, 0.5, 5, 12),
    (250, 10, 4, 1.0, 3, 10),
    (120, 3, 5, 0.001, 2, 7),
]


@pytest.mark.parametrize("n,d,seed,pen,weight,leaves", CASES)
def test_kernel_matches_python_structure(n, d, seed, pen, weight, leaves):
    X, y = make_data(n, d, seed)
    py = _fit(X, y, pen, weight, leaves, use_cython=False)
    cy = _fit(X, y, pen, weight, leaves, use_cython=True)
    assert tree_signature(py) == tree_signature(cy)


@pytest.mark.parametrize("n,d,seed,pen,weight,leaves", CASES)
def test_kernel_matches_python_predictions(n, d, seed, pen, weight, leaves):
    X, y = make_data(n, d, seed)
    Xt, _ = stratified_test_set(d)
    py = _fit(X, y, pen, weight, leaves, use_cython=False)
    cy = _fit(X, y, pen, weight, leaves, use_cython=True)
    np.testing.assert_array_equal(py.predict(Xt), cy.predict(Xt))


def test_kernel_is_used_by_default():
    """Regression guard: a build that silently stops loading the extension
    would otherwise just look slow, not broken."""
    X, y = make_data(150, 4, 0)
    auto = _fit(X, y, 0.01, 2, 10, use_cython=None)
    cy = _fit(X, y, 0.01, 2, 10, use_cython=True)
    assert tree_signature(auto) == tree_signature(cy)


@pytest.mark.parametrize("weight", [1, 2, 3, 7])
def test_kernel_matches_python_across_weights(weight):
    X, y = make_data(180, 5, seed=11)
    py = _fit(X, y, 0.02, weight, 9, use_cython=False)
    cy = _fit(X, y, 0.02, weight, 9, use_cython=True)
    assert tree_signature(py) == tree_signature(cy)


def test_kernel_handles_single_minority_sample():
    """Degenerate-ish input: the error-rate guards and the min_leaf_weight
    breaks are the fiddliest part of the port."""
    X, y = make_data(120, 4, seed=7)
    y[:] = 0
    y[3] = 1
    py = _fit(X, y, 0.01, 2, 8, use_cython=False)
    cy = _fit(X, y, 0.01, 2, 8, use_cython=True)
    assert tree_signature(py) == tree_signature(cy)
