"""Shape-penalized decision forests, built on scikit-learn's ensembles.

Two estimators over the same base tree:

    SPBaDF   bagging                (BaggingClassifier, bootstrap=True)
    SPBoDF   boosting               (AdaBoostClassifier, SAMME)

"""

import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
import sklearn
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from ._classes import SVRTree


def _parse_sklearn_version():
    parts = []
    for piece in sklearn.__version__.split(".")[:2]:
        digits = "".join(c for c in piece if c.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


_SKLEARN_VERSION = _parse_sklearn_version()
from .tree import tree

__all__ = ["SPBaDF", "SPBoDF"]


class _BaseSPDF(BaseEstimator, ClassifierMixin):
    """Shared parameter surface, scaling and voting for the three ensembles.

    Parameters
    ----------
    n_estimators : int, default 40
        Number of trees.

    weight : float, default 1
        Minority-class multiplier, ``lambda`` in the paper.

    pen : float, default 0.0
        Surface-to-volume penalty, ``alpha_n`` in the paper.

    max_leaf_nodes : int or None, default None
        Leaf budget per tree. None reproduces the historical default of
        ``int(2 * sqrt(n_samples) * 0.3333)``.

    standardize : {'ensemble', 'tree'}, default 'ensemble'
        Where the unit-box scaling happens. 'ensemble' scales once in fit;
        'tree' scales inside each tree, as 0.0.18 did.

        This is a pure optimisation worth roughly 9-11%, not a modelling
        choice. Measured over n from 60 to 2000 and pen from 0 to 0.5 the two
        modes give identical trees: a bootstrap sample of any reasonable size
        almost always contains the feature extremes, so its min/max match the
        full sample's, and in any case the scaling is a monotone per-feature
        map, which cannot reorder samples and so cannot move a threshold from
        one side of a sample to the other. The penalty is likewise unaffected,
        being measured in the unit box either way.

        The option is kept because that equivalence is an empirical
        observation rather than a proof, and because it makes 0.0.18's scaling
        behaviour reachable.

    max_features : int, float, 'sqrt', 'log2' or None, default None
        Features considered *per split*, as in a random forest -- not column
        subsampling of the whole tree.

    n_trees, maximal_leaves : deprecated
        Old names for n_estimators and max_leaf_nodes.
    """

    _ensemble_kind = None

    def __init__(self, *, n_estimators=40, weight=1, pen=0.0, max_leaf_nodes=None,
                 max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 min_leaf_weight=None, max_features=None, split_search='exact',
                 max_bins=64,
                 growth_policy='breadth-first', leaf_label='risk',
                 standardize='ensemble', n_jobs=None, random_state=23,
                 use_cython=None, n_trees=None, maximal_leaves=None):
        self.n_estimators = n_estimators
        self.weight = weight
        self.pen = pen
        self.max_leaf_nodes = max_leaf_nodes
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_leaf_weight = min_leaf_weight
        self.max_features = max_features
        self.split_search = split_search
        self.max_bins = max_bins
        self.growth_policy = growth_policy
        self.leaf_label = leaf_label
        self.standardize = standardize
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.use_cython = use_cython
        self.n_trees = n_trees
        self.maximal_leaves = maximal_leaves

    # ------------------------------------------------------------- internals

    def _resolve_deprecated(self):
        n_estimators = self.n_estimators
        if self.n_trees is not None:
            warnings.warn("n_trees is deprecated and will be removed; use "
                          "n_estimators instead.", FutureWarning, stacklevel=3)
            n_estimators = self.n_trees
        max_leaf_nodes = self.max_leaf_nodes
        if self.maximal_leaves is not None:
            warnings.warn("maximal_leaves is deprecated and will be removed; use "
                          "max_leaf_nodes instead.", FutureWarning, stacklevel=3)
            max_leaf_nodes = self.maximal_leaves
        return n_estimators, max_leaf_nodes

    def _make_base(self, max_leaf_nodes, split_search):
        return SVRTree(
            pen=self.pen, weight=self.weight, max_leaf_nodes=max_leaf_nodes,
            max_depth=self.max_depth, min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            min_leaf_weight=self.min_leaf_weight, max_features=self.max_features,
            split_search=split_search, max_bins=self.max_bins,
            growth_policy=self.growth_policy, leaf_label=self.leaf_label,
            ## scaling already done once in fit unless the caller asked for
            ## the per-tree behaviour
            standardize=(self.standardize == 'tree'),
            random_state=self.random_state, use_cython=self.use_cython)

    def _build(self, base, n_estimators):
        raise NotImplementedError

    def _scale(self, X, fitting):
        if self.standardize == 'tree':
            return X
        if fitting:
            probe = tree()
            scaled = probe.data_standardize(X, on_constant='unit')
            self.scaler_ = probe.standardize_para
            return scaled
        shifts, multipliers = self.scaler_
        return np.matmul(X + np.reshape(shifts, (1, X.shape[1])), multipliers)

    # ------------------------------------------------------------------- API

    def fit(self, X, y, sample_weight=None):
        if self.standardize not in ('ensemble', 'tree'):
            raise ValueError("standardize must be 'ensemble' or 'tree', got %r"
                             % (self.standardize,))
        X, y = check_X_y(X, y)
        self.classes_ = unique_labels(y)
        if self.classes_.shape[0] != 2:
            raise ValueError(
                "%s supports binary classification only; got %d classes"
                % (type(self).__name__, self.classes_.shape[0]))
        self.n_features_in_ = X.shape[1]

        n_estimators, max_leaf_nodes = self._resolve_deprecated()
        if not isinstance(n_estimators, (int, np.integer)) or n_estimators <= 0:
            raise ValueError("n_estimators must be a positive integer")
        if not isinstance(self.weight, (int, float, np.number)) or self.weight <= 0:
            raise ValueError("weight must be a positive number")
        if max_leaf_nodes is not None and (
                not isinstance(max_leaf_nodes, (int, float, np.number)) or max_leaf_nodes <= 0):
            raise ValueError("max_leaf_nodes must be a positive number or None")
        if max_leaf_nodes is None:
            ## the historical per-tree default
            max_leaf_nodes = int(2 * np.sqrt(X.shape[0]) * 0.3333)

        self.scaler_ = None
        Xs = self._scale(X, fitting=True)
        self.ensemble_ = self._build(self._make_base(max_leaf_nodes, self.split_search),
                                     n_estimators)
        self.ensemble_.fit(Xs, y, sample_weight=sample_weight)
        self.estimators_ = self.ensemble_.estimators_
        return self

    def _vote_counts(self, X):
        """Hard votes per class, one vote per tree.

        BaggingClassifier would otherwise average the base estimators'
        predict_proba, which for SVRTree is a leaf proportion rather than a
        vote. The specification here is an unweighted vote fraction, so the
        votes are counted explicitly.
        """
        check_is_fitted(self, "ensemble_")
        X = check_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X has %d features, but %s was fitted with %d"
                             % (X.shape[1], type(self).__name__, self.n_features_in_))
        Xs = self._scale(X, fitting=False)

        features = getattr(self.ensemble_, 'estimators_features_', None)
        counts = np.zeros((Xs.shape[0], self.classes_.shape[0]), dtype=float)
        voters = 0
        for i, est in enumerate(self.estimators_):
            if not self._counts_as_voter(i):
                continue
            cols = features[i] if features is not None else slice(None)
            pred = np.asarray(est.predict(Xs[:, cols]))
            for k, cls in enumerate(self.classes_):
                counts[pred == cls, k] += 1.0
            voters += 1
        return counts, voters

    def _counts_as_voter(self, index):
        return True

    def predict_proba(self, X):
        """Fraction of trees voting for each class."""
        counts, voters = self._vote_counts(X)
        return counts / voters

    def predict(self, X):
        ## proba first: `self.classes_[...]` would evaluate classes_ before
        ## predict_proba runs, so an unfitted estimator would raise
        ## AttributeError instead of NotFittedError.
        proba = self.predict_proba(X)
        return self.classes_[proba.argmax(axis=1)]


class SPBaDF(_BaseSPDF):
    """Shape Penalty Bagging Decision Forest.

    Trees are grown on bootstrap samples and vote. Equivalent to
    ``BaggingClassifier(SVRTree(...), bootstrap=True)`` with an unweighted
    vote instead of averaged leaf proportions.
    """

    _ensemble_kind = 'bagging'

    def _build(self, base, n_estimators):
        return BaggingClassifier(
            estimator=base, n_estimators=n_estimators, bootstrap=True,
            bootstrap_features=False, max_features=1.0,
            n_jobs=self.n_jobs, random_state=self.random_state)


class SPBoDF(_BaseSPDF):
    """Shape Penalty Boosting Decision Forest.

    AdaBoost-SAMME over shape-penalized trees. Unlike the 0.0.18
    implementation, which resampled according to the sample weights, SAMME
    passes them to ``SVRTree.fit`` directly.

    ``predict`` uses AdaBoost's alpha-weighted vote, which is the algorithm.
    ``predict_proba`` is the unweighted vote fraction as specified, so the two
    can disagree; ``decision_function`` exposes the alpha-weighted score.
    """

    _ensemble_kind = 'boosting'

    def _counts_as_voter(self, index):
        """Exclude rounds AdaBoost gave zero weight.

        When boosting terminates early sklearn still leaves those estimators
        in estimators_, but they contribute nothing to the model. Counting
        them would dilute the vote fraction with learners the algorithm
        discarded.
        """
        return self.ensemble_.estimator_weights_[index] > 0

    def __init__(self, *, learning_rate=1.0, **kwargs):
        super().__init__(**kwargs)
        self.learning_rate = learning_rate

    def _build(self, base, n_estimators):
        kwargs = dict(estimator=base, n_estimators=n_estimators,
                      learning_rate=self.learning_rate,
                      random_state=self.random_state)
        ## `algorithm` has a three-stage history: on sklearn < 1.6 it defaults
        ## to the deprecated SAMME.R, so SAMME must be requested explicitly;
        ## 1.6 and 1.7 keep the argument but ignore it and raise a
        ## FutureWarning if it is passed; 1.8 removed it. Passing it
        ## unconditionally therefore warns on 1.6-1.7, which a try/except on
        ## TypeError does not catch.
        if _SKLEARN_VERSION < (1, 6):
            return AdaBoostClassifier(algorithm='SAMME', **kwargs)
        return AdaBoostClassifier(**kwargs)

    def predict(self, X):
        """Alpha-weighted vote, i.e. the boosting algorithm's own rule."""
        check_is_fitted(self, "ensemble_")
        X = check_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X has %d features, but SPBoDF was fitted with %d"
                             % (X.shape[1], self.n_features_in_))
        return self.ensemble_.predict(self._scale(X, fitting=False))

    def decision_function(self, X):
        check_is_fitted(self, "ensemble_")
        X = check_array(X)
        return self.ensemble_.decision_function(self._scale(X, fitting=False))

    @property
    def estimator_weights_(self):
        check_is_fitted(self, "ensemble_")
        return self.ensemble_.estimator_weights_

    @property
    def estimator_errors_(self):
        check_is_fitted(self, "ensemble_")
        return self.ensemble_.estimator_errors_
