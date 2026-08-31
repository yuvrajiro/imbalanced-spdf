"""Characterization tests for the 0.0.18 ensemble implementations.

These pin the behaviour that shipped in 0.0.18, which is preserved in
_legacy.py. The replacements in ensemble.py are built on sklearn's
BaggingClassifier and AdaBoostClassifier and deliberately do not reproduce
these numbers -- sklearn seeds its bootstrap differently, and AdaBoost
reweights where the legacy boosting resampled. Keeping these tests green is
what lets anyone reproduce published results.

As in test_tree.py, the golden values must not be regenerated to silence a
failure.
"""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from _helpers import make_data, pred_digest, stratified_test_set

from imbalanced_spdf._legacy import SPBaDFLegacy as SPBaDF
from imbalanced_spdf._legacy import SPBoDFLegacy as SPBoDF

PARAMS = dict(n_trees=5, weight=2, pen=0.01, maximal_leaves=10, random_state=0)

SPBADF_PRED = [1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
SPBADF_DIGEST = "0f98f0767bf219a5"

SPBODF_PRED = [1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
SPBODF_DIGEST = "baee4614367ea9d5"
SPBODF_WEIGHTS = [
    1.3195286648076294,
    1.5111496504693565,
    1.623245495950587,
    1.105467437010604,
    1.317913481555118,
]


@pytest.fixture(scope="module")
def train():
    return make_data(150, 4, seed=0)


@pytest.fixture(scope="module")
def fitted_bagging(train):
    return SPBaDF(**PARAMS).fit(*train)


@pytest.fixture(scope="module")
def fitted_boosting(train):
    return SPBoDF(**PARAMS).fit(*train)


def test_bagging_golden_predictions(fitted_bagging):
    Xt, _ = stratified_test_set(4)
    np.testing.assert_array_equal(fitted_bagging.predict(Xt), SPBADF_PRED)


def test_boosting_golden_predictions(fitted_boosting):
    Xt, _ = stratified_test_set(4)
    np.testing.assert_array_equal(fitted_boosting.predict(Xt), SPBODF_PRED)


def test_bagging_prediction_digest(fitted_bagging):
    assert pred_digest(fitted_bagging, 4) == SPBADF_DIGEST


def test_boosting_prediction_digest(fitted_boosting):
    assert pred_digest(fitted_boosting, 4) == SPBODF_DIGEST


def test_boosting_estimator_weights(fitted_boosting):
    np.testing.assert_allclose(
        fitted_boosting.estimator_weights_, SPBODF_WEIGHTS, rtol=0, atol=0
    )


def test_boosting_keeps_every_round(fitted_boosting):
    """This configuration is chosen so no round hits the degenerate
    error-rate break; if that changes, the goldens above are meaningless."""
    assert len(fitted_boosting.estimators_) == PARAMS["n_trees"]


def test_bagging_trains_requested_number_of_trees(fitted_bagging):
    assert len(fitted_bagging.trees) == PARAMS["n_trees"]
    assert len(fitted_bagging.considered_features) == PARAMS["n_trees"]


@pytest.mark.parametrize("cls", [SPBaDF, SPBoDF])
def test_classes_recorded(cls, train):
    model = cls(**PARAMS).fit(*train)
    np.testing.assert_array_equal(model.classes_, [0, 1])


@pytest.mark.parametrize("cls", [SPBaDF, SPBoDF])
def test_random_state_is_reproducible(cls, train):
    Xt, _ = stratified_test_set(4)
    a = cls(**PARAMS).fit(*train).predict(Xt)
    b = cls(**PARAMS).fit(*train).predict(Xt)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("cls", [SPBaDF, SPBoDF])
def test_predict_before_fit_raises(cls):
    Xt, _ = stratified_test_set(4)
    with pytest.raises(NotFittedError):
        cls(**PARAMS).predict(Xt)


@pytest.mark.parametrize("cls", [SPBaDF, SPBoDF])
def test_clone_preserves_params(cls):
    original = cls(**PARAMS)
    assert clone(original).get_params() == original.get_params()


@pytest.mark.parametrize("cls", [SPBaDF, SPBoDF])
@pytest.mark.parametrize(
    "bad",
    [
        dict(n_trees=0),
        dict(n_trees=-1),
        dict(n_trees=2.5),
        dict(weight=0),
        dict(weight=-3),
        dict(maximal_leaves=0),
        dict(maximal_leaves=-5),
    ],
)
def test_invalid_hyperparameters_raise(cls, bad, train):
    params = {**PARAMS, **bad}
    with pytest.raises(ValueError):
        cls(**params).fit(*train)


@pytest.mark.parametrize("cls", [SPBaDF, SPBoDF])
def test_beats_chance_on_balanced_holdout(cls, train):
    """Cheap guard against a degenerate all-one-class model."""
    Xt, yt = stratified_test_set(4)
    assert (cls(**PARAMS).fit(*train).predict(Xt) == yt).mean() > 0.6


def _trees_of(model):
    return getattr(model, "trees", None) or model.estimators_


@pytest.mark.parametrize("cls", [SPBaDF, SPBoDF])
def test_ensemble_trees_release_training_data(cls, train):
    model = cls(**PARAMS).fit(*train)
    for t in _trees_of(model):
        assert t.X is None
        assert t.Y is None


@pytest.mark.parametrize("cls", [SPBaDF, SPBoDF])
def test_ensemble_size_does_not_scale_with_n(cls):
    """maximal_leaves and n_trees are fixed here, so model size should be
    roughly constant in n. Before the training data was released it grew
    proportionally -- ~50x the training set at only 10 trees."""
    import pickle

    small = len(pickle.dumps(cls(**PARAMS).fit(*make_data(150, 4, seed=0))))
    large = len(pickle.dumps(cls(**PARAMS).fit(*make_data(600, 4, seed=0))))
    assert large < 2 * small


def test_boosting_predict_returns_floats(fitted_boosting):
    """Pins a KNOWN INCONSISTENCY, it does not endorse it.

    SPBoDF.predict returns float 0.0/1.0 from ``(sign(...) + 1) / 2`` and
    ignores ``self.classes_``, whereas SPBaDF returns the original integer
    labels. Fixing that is a deliberate behaviour change; this test is here so
    the change cannot happen silently.
    """
    Xt, _ = stratified_test_set(4)
    assert fitted_boosting.predict(Xt).dtype.kind == "f"


def test_bagging_predict_returns_training_label_dtype(fitted_bagging):
    Xt, _ = stratified_test_set(4)
    assert fitted_bagging.predict(Xt).dtype.kind in "iu"
