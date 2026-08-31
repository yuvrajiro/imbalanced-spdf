"""SVRTree: the scikit-learn estimator over the growth engine."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from _helpers import make_data, stratified_test_set

from imbalanced_spdf import SVRTree

POLICIES = ["breadth-first", "depth-first", "best-first"]
SEARCHES = ["exact", "histogram"]



@pytest.fixture(scope="module")
def train():
    return make_data(400, 5, seed=1)


def fitted(train, **kw):
    params = dict(pen=0.01, weight=2, max_leaf_nodes=10)
    params.update(kw)
    return SVRTree(**params).fit(*train)


# --------------------------------------------------------------- basic contract

def test_fit_predict(train):
    model = fitted(train)
    Xt, yt = stratified_test_set(5)
    pred = model.predict(Xt)
    assert pred.shape == (Xt.shape[0],)
    assert set(np.unique(pred)).issubset(set(model.classes_))


def test_fitted_attributes(train):
    model = fitted(train)
    np.testing.assert_array_equal(model.classes_, [0, 1])
    assert model.n_features_in_ == 5
    assert model.tree_ is not None


def test_predict_before_fit_raises():
    Xt, _ = stratified_test_set(5)
    with pytest.raises(NotFittedError):
        SVRTree().predict(Xt)


def test_wrong_feature_count_raises(train):
    model = fitted(train)
    with pytest.raises(ValueError, match="features"):
        model.predict(np.zeros((3, 9)))


def test_multiclass_is_rejected(train):
    X, y = train
    with pytest.raises(ValueError, match="binary"):
        SVRTree().fit(X, np.arange(len(y)) % 3)


def test_non_numeric_labels_round_trip(train):
    X, y = train
    labels = np.where(y == 1, "pos", "neg")
    model = SVRTree(pen=0.01, weight=2, max_leaf_nodes=10).fit(X, labels)
    np.testing.assert_array_equal(model.classes_, ["neg", "pos"])
    assert set(np.unique(model.predict(X))).issubset({"neg", "pos"})


# ------------------------------------------------------------------ probabilities

def test_predict_proba_is_a_distribution(train):
    proba = fitted(train).predict_proba(stratified_test_set(5)[0])
    assert proba.shape[1] == 2
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_predict_proba_agrees_with_the_majority_readout(train):
    """argmax of the leaf proportion is by construction the majority label."""
    model = fitted(train, pen=0.05, weight=3)
    Xt, _ = stratified_test_set(5)
    proba = model.predict_proba(Xt)
    np.testing.assert_array_equal(model.classes_[proba.argmax(axis=1)],
                                  model.predict(Xt, leaf_label="majority"))


def test_predict_proba_may_disagree_with_the_risk_label(train):
    """Documented, and inherent: the risk label is not frequency-based, so
    argmax(proba) is not obliged to match the default predict.

    This is a property of the leaves, so it is asserted there. Whether any
    particular test point lands in a disagreeing leaf is incidental -- a
    24-point hold-out can easily miss them all.
    """
    model = fitted(train, pen=0.05, weight=3)

    def leaves(node):
        return [node] if node.leaf else leaves(node.left) + leaves(node.right)

    assert any(l.class_label != l.majority_label for l in leaves(model.tree_))


# ------------------------------------------------------------------ the options

@pytest.mark.parametrize("growth_policy", POLICIES)
@pytest.mark.parametrize("split_search", SEARCHES)
def test_every_option_combination_fits(train, growth_policy, split_search):
    Xt, yt = stratified_test_set(5)
    model = fitted(train, growth_policy=growth_policy,
                   split_search=split_search, random_state=0)
    assert model.score(Xt, yt) > 0.5


def test_sample_weight_is_accepted(train):
    X, y = train
    sw = np.random.RandomState(0).uniform(0.3, 3.0, size=len(y))
    assert SVRTree(pen=0.01, weight=2, max_leaf_nodes=10).fit(X, y, sample_weight=sw).tree_ is not None


def test_constant_column_is_tolerated(train):
    """BaggingClassifier will hand us bootstrap samples with constant columns."""
    X, y = train
    X = X.copy()
    X[:, 2] = 0.5
    assert SVRTree(pen=0.01, weight=2, max_leaf_nodes=10).fit(X, y).tree_ is not None


def test_standardize_false_accepts_prescaled_input(train):
    """The path the ensembles use, so that pen means the same shape penalty
    in every tree instead of being measured in each sample's own units."""
    X, y = train
    Xs = (X - X.min(0)) / (X.max(0) - X.min(0))
    model = SVRTree(pen=0.01, weight=2, max_leaf_nodes=10, standardize=False).fit(Xs, y)
    assert model.tree_.standardize_para is None
    assert model.score(Xs, y) > 0.5


def test_leaf_label_constructor_default_is_used(train):
    Xt, _ = stratified_test_set(5)
    model = fitted(train, pen=0.05, weight=3, leaf_label="majority")
    np.testing.assert_array_equal(model.predict(Xt),
                                  model.predict(Xt, leaf_label="majority"))


# ------------------------------------------------------------- sklearn plumbing

def test_clone_and_get_params(train):
    model = SVRTree(pen=0.02, weight=3, max_leaf_nodes=7, split_search="histogram")
    assert clone(model).get_params() == model.get_params()


def test_works_in_cross_val_score(train):
    X, y = train
    scores = cross_val_score(SVRTree(pen=0.01, weight=2, max_leaf_nodes=8), X, y, cv=3)
    assert len(scores) == 3 and (scores > 0.5).all()


def test_works_in_grid_search(train):
    X, y = train
    grid = GridSearchCV(SVRTree(max_leaf_nodes=8),
                        {"pen": [0.0, 0.01], "weight": [1, 2]}, cv=3).fit(X, y)
    assert grid.best_score_ > 0.5
    assert set(grid.best_params_) == {"pen", "weight"}


def test_works_in_a_pipeline(train):
    X, y = train
    pipe = make_pipeline(StandardScaler(), SVRTree(pen=0.01, weight=2, max_leaf_nodes=8))
    assert pipe.fit(X, y).score(X, y) > 0.5


def test_is_reproducible(train):
    Xt, _ = stratified_test_set(5)
    a = fitted(train, split_search="histogram", random_state=4).predict(Xt)
    b = fitted(train, split_search="histogram", random_state=4).predict(Xt)
    np.testing.assert_array_equal(a, b)
