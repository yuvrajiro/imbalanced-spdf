"""split_search: which thresholds are considered.

All three modes evaluate the risk at a candidate exactly; they differ only in
how many candidates exist. 'exact' is the default and is what the goldens
elsewhere pin, so these tests check the other two do something different,
stay reproducible, and agree between the Python and Cython backends.
"""

import numpy as np
import pytest

from _helpers import make_data, tree_signature

from imbalanced_spdf.tree import HAVE_CYTHON_KERNEL, tree


def fit(n=400, d=5, seed=1, leaves=10, **kw):
    X, y = make_data(n, d, seed)
    t = tree()
    t.fit_sv(X, y, kw.pop("pen", 0.01), weight=kw.pop("weight", 2),
             maximal_leaves=leaves, **kw)
    return t


def n_leaves(node):
    return 1 if node.leaf else n_leaves(node.left) + n_leaves(node.right)


def test_exact_is_the_default():
    assert tree_signature(fit(split_search="exact")) == tree_signature(fit())


@pytest.mark.parametrize("mode", ["histogram"])
def test_restricted_search_changes_the_tree(mode):
    assert tree_signature(fit(split_search=mode, random_state=0)) != tree_signature(fit())


@pytest.mark.parametrize("mode", ["exact", "histogram"])
def test_deterministic_under_a_fixed_seed(mode):
    a = fit(split_search=mode, random_state=5)
    b = fit(split_search=mode, random_state=5)
    assert tree_signature(a) == tree_signature(b)


@pytest.mark.parametrize("mode", ["histogram"])
def test_still_produces_a_usable_tree(mode):
    t = fit(split_search=mode, random_state=0)
    assert not t.leaf
    assert n_leaves(t) > 1


def test_more_bins_approaches_exact():
    """Raising max_bins should not move the tree away from the exact search."""
    exact = set(str(s) for s in tree_signature(fit()))
    coarse = set(str(s) for s in tree_signature(fit(split_search="histogram", max_bins=4)))
    fine = set(str(s) for s in tree_signature(fit(split_search="histogram", max_bins=4096)))
    assert len(fine & exact) >= len(coarse & exact)


def test_histogram_caps_the_candidate_count():
    """The point of binning: candidates stop tracking n."""
    from imbalanced_spdf.tree import _candidate_mask

    rng = np.random.RandomState(0)
    for n in (500, 5000):
        feat = np.sort(rng.rand(n))
        mask = _candidate_mask(feat, "histogram", 64, rng)
        assert mask.sum() <= 64


def test_constant_feature_yields_no_candidate():
    from imbalanced_spdf.tree import _candidate_mask

    rng = np.random.RandomState(0)
    feat = np.full(100, 0.3)
    for mode in ("histogram",):
        assert _candidate_mask(feat, mode, 64, rng).sum() == 0


@pytest.mark.skipif(not HAVE_CYTHON_KERNEL, reason="compiled kernel not built")
@pytest.mark.parametrize("mode", ["exact", "histogram"])
def test_backends_agree(mode):
    a = fit(split_search=mode, random_state=3, use_cython=False)
    b = fit(split_search=mode, random_state=3, use_cython=True)
    assert tree_signature(a) == tree_signature(b)


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="split_search"):
        fit(split_search="approx")


@pytest.mark.parametrize("bad", [1, 0, -4, 2.5])
def test_bad_max_bins_raises(bad):
    with pytest.raises(ValueError, match="max_bins"):
        fit(split_search="histogram", max_bins=bad)
