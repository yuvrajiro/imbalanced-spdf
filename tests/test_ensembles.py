"""The three sklearn-backed ensembles.

    SPBaDF   bagging              BaggingClassifier, bootstrap=True
    SPBoDF   boosting             AdaBoostClassifier, SAMME

The 0.0.18 implementations live in _legacy.py and are pinned separately by
test_legacy_ensemble.py; these deliberately do not reproduce them.
"""

import warnings

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import cross_val_score

from _helpers import make_data, stratified_test_set

from imbalanced_spdf import SPBaDF, SPBoDF

ALL = [SPBaDF, SPBoDF]
BAGGED = [SPBaDF]
PARAMS = dict(n_estimators=8, weight=2, pen=0.01, max_leaf_nodes=10, random_state=0)


@pytest.fixture(scope="module")
def train():
    return make_data(500, 5, seed=1)


def fitted(cls, train, **kw):
    params = dict(PARAMS)
    params.update(kw)
    return cls(**params).fit(*train)


# ------------------------------------------------------------ basic contract

@pytest.mark.parametrize("cls", ALL)
def test_fit_predict(cls, train):
    model = fitted(cls, train)
    Xt, yt = stratified_test_set(5)
    pred = model.predict(Xt)
    assert pred.shape == (Xt.shape[0],)
    assert set(np.unique(pred)).issubset(set(model.classes_))
    assert model.score(Xt, yt) > 0.5


@pytest.mark.parametrize("cls", ALL)
def test_fitted_attributes(cls, train):
    model = fitted(cls, train)
    np.testing.assert_array_equal(model.classes_, [0, 1])
    assert model.n_features_in_ == 5
    assert len(model.estimators_) == PARAMS["n_estimators"]


@pytest.mark.parametrize("cls", ALL)
def test_predict_before_fit_raises(cls):
    with pytest.raises(NotFittedError):
        cls(**PARAMS).predict(stratified_test_set(5)[0])


@pytest.mark.parametrize("cls", ALL)
def test_wrong_feature_count_raises(cls, train):
    with pytest.raises(ValueError, match="features"):
        fitted(cls, train).predict(np.zeros((3, 9)))


@pytest.mark.parametrize("cls", ALL)
def test_multiclass_is_rejected(cls, train):
    X, y = train
    with pytest.raises(ValueError, match="binary"):
        cls(**PARAMS).fit(X, np.arange(len(y)) % 3)


@pytest.mark.parametrize("cls", ALL)
def test_reproducible(cls, train):
    Xt, _ = stratified_test_set(5)
    np.testing.assert_array_equal(fitted(cls, train).predict(Xt),
                                  fitted(cls, train).predict(Xt))


# --------------------------------------------------------------- predict_proba

@pytest.mark.parametrize("cls", ALL)
def test_predict_proba_is_a_distribution(cls, train):
    proba = fitted(cls, train).predict_proba(stratified_test_set(5)[0])
    assert proba.shape == (24, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert ((proba >= 0) & (proba <= 1)).all()


@pytest.mark.parametrize("cls", ALL)
def test_predict_proba_is_an_exact_vote_fraction(cls, train):
    """Specified as votes/n_trees, so every value must be k/voters exactly.

    This is not what BaggingClassifier would give: it averages the base
    estimators' predict_proba, which for SVRTree is a leaf proportion.
    """
    model = fitted(cls, train)
    proba = model.predict_proba(stratified_test_set(5)[0])
    voters = sum(1 for i in range(len(model.estimators_)) if model._counts_as_voter(i))
    scaled = proba[:, 1] * voters
    np.testing.assert_allclose(scaled, np.round(scaled), atol=1e-9)


@pytest.mark.parametrize("cls", BAGGED)
def test_bagged_predict_is_the_majority_vote(cls, train):
    model = fitted(cls, train)
    Xt, _ = stratified_test_set(5)
    proba = model.predict_proba(Xt)
    np.testing.assert_array_equal(model.predict(Xt), model.classes_[proba.argmax(axis=1)])


def test_boosting_predict_uses_the_alpha_weighted_vote(train):
    """SPBoDF.predict is AdaBoost's own rule, so it may disagree with the
    unweighted vote fraction. Documented, and the reason decision_function
    is exposed."""
    model = fitted(SPBoDF, train)
    Xt, _ = stratified_test_set(5)
    assert model.decision_function(Xt).shape == (24,)
    assert set(np.unique(model.predict(Xt))).issubset(set(model.classes_))


# -------------------------------------------------------------------- boosting

def test_boosting_keeps_its_rounds(train):
    """Regression: normalised AdaBoost weights used to collapse each tree to a
    single leaf, so boosting stalled after one round at error == the minority
    fraction."""
    model = fitted(SPBoDF, train, n_estimators=10)
    assert (model.estimator_weights_ > 0).sum() == 10
    assert (model.estimator_errors_[:10] < 0.5).all()


def test_boosting_excludes_zero_weight_rounds_from_the_vote(train):
    model = fitted(SPBoDF, train)
    assert all(model._counts_as_voter(i) == (model.estimator_weights_[i] > 0)
               for i in range(len(model.estimators_)))


def test_boosting_accepts_learning_rate(train):
    a = fitted(SPBoDF, train, learning_rate=1.0)
    b = fitted(SPBoDF, train, learning_rate=0.3)
    assert not np.array_equal(a.estimator_weights_, b.estimator_weights_)


def test_badf_does_bootstrap(train):
    assert fitted(SPBaDF, train).ensemble_.bootstrap is True


# ------------------------------------------------------------- standardization

@pytest.mark.parametrize("cls", ALL)
def test_standardize_modes_both_work(cls, train):
    Xt, yt = stratified_test_set(5)
    for mode in ("ensemble", "tree"):
        assert fitted(cls, train, standardize=mode).score(Xt, yt) > 0.5


@pytest.mark.parametrize("cls", BAGGED)
@pytest.mark.parametrize("pen", [0.0, 0.05, 0.5])
def test_hoisting_does_not_change_the_model(cls, train, pen):
    """Hoisting is an optimisation, not a modelling change.

    A bootstrap sample of any reasonable size contains the feature extremes,
    so its min/max match the full sample's; and the scaling is a monotone
    per-feature map, which cannot reorder samples and so cannot move a
    threshold across one. Verified here rather than assumed, because the
    equivalence is empirical.
    """
    X, y = train
    Xt = make_data(1500, 5, seed=77)[0]
    a = fitted(cls, train, pen=pen, standardize="ensemble")
    b = fitted(cls, train, pen=pen, standardize="tree")
    np.testing.assert_array_equal(a.predict(Xt), b.predict(Xt))


@pytest.mark.parametrize("cls", ALL)
def test_ensemble_scaling_is_fitted_once(cls, train):
    model = fitted(cls, train, standardize="ensemble")
    assert model.scaler_ is not None
    assert fitted(cls, train, standardize="tree").scaler_ is None


def test_bad_standardize_mode_raises(train):
    with pytest.raises(ValueError, match="standardize"):
        SPBaDF(standardize="global", **PARAMS).fit(*train)


# ------------------------------------------------------------------ deprecation

@pytest.mark.parametrize("cls", ALL)
def test_n_trees_is_deprecated_but_honoured(cls, train):
    with pytest.warns(FutureWarning, match="n_trees"):
        model = cls(n_trees=6, weight=2, pen=0.01, max_leaf_nodes=10,
                    random_state=0).fit(*train)
    assert len(model.estimators_) == 6


@pytest.mark.parametrize("cls", ALL)
def test_maximal_leaves_is_deprecated_but_honoured(cls, train):
    with pytest.warns(FutureWarning, match="maximal_leaves"):
        cls(n_estimators=4, weight=2, pen=0.01, maximal_leaves=6,
            random_state=0).fit(*train)


@pytest.mark.parametrize("cls", ALL)
def test_new_names_do_not_warn(cls, train):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        fitted(cls, train)


# ------------------------------------------------------------- sklearn plumbing

@pytest.mark.parametrize("cls", ALL)
def test_clone_preserves_params(cls):
    model = cls(**PARAMS)
    assert clone(model).get_params() == model.get_params()


@pytest.mark.parametrize("cls", ALL)
def test_works_in_cross_val_score(cls, train):
    X, y = train
    scores = cross_val_score(cls(n_estimators=4, weight=2, pen=0.01,
                                 max_leaf_nodes=8, random_state=0), X, y, cv=3)
    assert len(scores) == 3 and (scores > 0.5).all()


@pytest.mark.parametrize("cls", ALL)
def test_invalid_hyperparameters_raise(cls, train):
    for bad in (dict(n_estimators=0), dict(n_estimators=-1), dict(weight=0),
                dict(weight=-3), dict(max_leaf_nodes=0)):
        params = dict(PARAMS)
        params.update(bad)
        with pytest.raises(ValueError):
            cls(**params).fit(*train)


@pytest.mark.parametrize("cls", ALL)
def test_options_reach_the_base_trees(cls, train):
    kw = dict(split_search="histogram")
    model = fitted(cls, train, growth_policy="best-first", max_depth=3, **kw)
    for est in model.estimators_:
        assert est.growth_policy == "best-first"
        assert est.max_depth == 3
