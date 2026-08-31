"""Growth policy and the standard tree hyperparameters.

Every option here is a no-op at its default, so the pre-existing goldens
still pin the historical tree. These tests check the other direction: that
each option actually does something when set.
"""

import numpy as np
import pytest

from _helpers import make_data, tree_signature

from imbalanced_spdf.tree import tree


def fit(**kw):
    X, y = make_data(600, 6, seed=1)
    t = tree()
    t.fit_sv(X, y, kw.pop("pen", 0.01), weight=kw.pop("weight", 2),
             maximal_leaves=kw.pop("leaves", 12), **kw)
    return t


def depth_of(node, cur=0):
    return cur if node.leaf else max(depth_of(node.left, cur + 1), depth_of(node.right, cur + 1))


def n_leaves(node):
    return 1 if node.leaf else n_leaves(node.left) + n_leaves(node.right)


# ------------------------------------------------------------- growth policy

def test_default_policy_is_breadth_first():
    assert tree_signature(fit()) == tree_signature(fit(growth_policy="breadth-first"))


def test_depth_first_builds_a_deeper_tree_for_the_same_budget():
    """The characteristic difference: same leaf budget, different shape.
    Breadth-first spends it near the root, depth-first down one branch."""
    bf = fit(growth_policy="breadth-first")
    df = fit(growth_policy="depth-first")
    assert n_leaves(bf) == n_leaves(df)
    assert depth_of(df) > depth_of(bf)
    assert tree_signature(bf) != tree_signature(df)


@pytest.mark.parametrize("policy", ["breadth-first", "depth-first", "best-first"])
def test_policies_are_deterministic(policy):
    assert tree_signature(fit(growth_policy=policy)) == tree_signature(fit(growth_policy=policy))


def test_unknown_policy_raises():
    with pytest.raises(ValueError, match="growth_policy"):
        fit(growth_policy="leaf-wise")


def test_all_three_policies_give_different_trees():
    sigs = [tree_signature(fit(growth_policy=p))
            for p in ("breadth-first", "depth-first", "best-first")]
    assert len({str(s) for s in sigs}) == 3


def test_best_first_respects_the_leaf_budget():
    for budget in (4, 8, 12):
        assert n_leaves(fit(growth_policy="best-first", leaves=budget)) <= budget


def test_best_first_obeys_depth_and_sample_limits():
    """The frontier scan applies the same stopping rules as the pop path,
    so a node that cannot legally split is never picked."""
    t = fit(growth_policy="best-first", max_depth=2)
    assert depth_of(t) <= 2
    t = fit(growth_policy="best-first", min_samples_leaf=60)
    for node in _walk(t):
        if node.leaf:
            assert node.n_node_samples >= 60


def test_best_first_stops_when_nothing_improves():
    """With a large budget and a heavy penalty the frontier runs dry before
    the budget does; the loop must exit rather than spin."""
    t = fit(growth_policy="best-first", pen=1.0, leaves=200)
    assert n_leaves(t) < 200


# ------------------------------------------------------------------ max_depth

@pytest.mark.parametrize("max_depth,expected_leaves", [(1, 2), (2, 4), (3, 8)])
def test_max_depth_caps_depth_and_leaves(max_depth, expected_leaves):
    t = fit(max_depth=max_depth)
    assert depth_of(t) <= max_depth
    assert n_leaves(t) <= expected_leaves


def test_max_depth_none_is_unrestricted():
    assert tree_signature(fit(max_depth=None)) == tree_signature(fit())


# ------------------------------------------------- min_samples_split / _leaf

@pytest.mark.parametrize("param", ["min_samples_split", "min_samples_leaf"])
def test_sample_minimums_shrink_the_tree(param):
    baseline = n_leaves(fit())
    assert n_leaves(fit(**{param: 50})) < baseline
    assert n_leaves(fit(**{param: 150})) < n_leaves(fit(**{param: 50}))


def test_sample_minimum_defaults_are_no_ops():
    base = tree_signature(fit())
    assert tree_signature(fit(min_samples_split=2)) == base
    assert tree_signature(fit(min_samples_leaf=1)) == base


def test_min_samples_leaf_is_respected():
    t = fit(min_samples_leaf=60)
    for node in _walk(t):
        if node.leaf:
            assert node.n_node_samples >= 60


def _walk(node):
    yield node
    if not node.leaf:
        yield from _walk(node.left)
        yield from _walk(node.right)


# --------------------------------------------------------------- max_features

def test_max_features_none_is_a_no_op():
    assert tree_signature(fit(max_features=None)) == tree_signature(fit())


def test_max_features_is_reproducible_and_seed_sensitive():
    a = fit(max_features="sqrt", random_state=0)
    b = fit(max_features="sqrt", random_state=0)
    c = fit(max_features="sqrt", random_state=1)
    assert tree_signature(a) == tree_signature(b)
    assert tree_signature(a) != tree_signature(c)


def test_max_features_changes_the_tree():
    assert tree_signature(fit(max_features="sqrt", random_state=0)) != tree_signature(fit())


@pytest.mark.parametrize("spec,expected", [
    ("sqrt", 2), ("log2", 2), (3, 3), (0.5, 3), (1.0, 6), (None, None),
])
def test_max_features_resolution(spec, expected):
    assert tree._resolve_max_features(spec, 6) == expected


@pytest.mark.parametrize("bad", ["median", 0, 7, -1, 0.0, 1.5])
def test_bad_max_features_raises(bad):
    with pytest.raises(ValueError):
        tree._resolve_max_features(bad, 6)
