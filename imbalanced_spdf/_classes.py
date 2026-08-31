"""scikit-learn estimators over the shape-penalized growth engine."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from .tree import tree

__all__ = ["SVRTree"]


class SVRTree(BaseEstimator, ClassifierMixin):
    """A single shape-penalized decision tree.

    Splits are chosen to minimise a global risk combining the signed Gini
    impurity with a surface-to-volume penalty on the class-1 region, so the
    tree controls the *shape* of its decision set rather than only its
    purity. That is what makes the leaf labels unusual: they come from the
    risk minimisation, not from a vote, so a leaf can be labelled 0 while most
    of the samples in it are 1.

    Parameters
    ----------
    pen : float, default 0.0
        Weight of the surface-to-volume penalty, ``alpha_n`` in the paper.
        0 recovers an ordinary weighted-Gini tree.

    weight : float, default 1
        Multiplier on the minority class, ``lambda`` in the paper.

    max_leaf_nodes : int or None, default None
        Leaf budget. None means ``floor(sqrt(n_samples))``.

    max_depth, min_samples_split, min_samples_leaf, max_features
        The usual meanings. ``max_features`` accepts an int, a float in
        (0, 1], 'sqrt', 'log2' or None, and is drawn afresh at each split.

    min_leaf_weight : float or None, default None
        Minimum *weighted* mass in a leaf, as distinct from
        ``min_samples_leaf`` which counts samples. Both apply. None means 1.

    split_search : {'exact', 'histogram'}, default 'exact'
        Which thresholds are considered; the risk at each is always exact.

    max_bins : int, default 64
        Bin count for ``split_search='histogram'``.

    growth_policy : {'breadth-first', 'depth-first', 'best-first'}
        Order in which frontier nodes are expanded. Only matters once the leaf
        or depth budget binds. 'best-first' re-scans the whole frontier each
        round, because the risk is global and a cached candidate goes stale as
        soon as another node is committed.

    standardize : bool, default True
        Scale X into the unit box internally. Set False when the caller has
        already done it -- which is what the ensembles do, so that ``pen``
        means the same shape penalty in every tree rather than being measured
        in each bootstrap sample's own coordinates.

    leaf_label : {'risk', 'majority', 'frequency'}, default 'risk'
        Which label ``predict`` reads out of a leaf. 'risk' is the tree's own,
        and the only one that reflects the penalty. See ``predict``.

    Attributes
    ----------
    tree_ : tree
        The fitted growth structure.
    classes_ : ndarray of shape (2,)
    n_features_in_ : int
    """

    def __init__(self, *, pen=0.0, weight=1, max_leaf_nodes=None, max_depth=None,
                 min_samples_split=2, min_samples_leaf=1, min_leaf_weight=None,
                 max_features=None, split_search='exact', max_bins=64,
                 growth_policy='breadth-first', standardize=True,
                 leaf_label='risk', random_state=None, use_cython=None):
        self.pen = pen
        self.weight = weight
        self.max_leaf_nodes = max_leaf_nodes
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_leaf_weight = min_leaf_weight
        self.max_features = max_features
        self.split_search = split_search
        self.max_bins = max_bins
        self.growth_policy = growth_policy
        self.standardize = standardize
        self.leaf_label = leaf_label
        self.random_state = random_state
        self.use_cython = use_cython

    def fit(self, X, y, sample_weight=None):
        """Fit the tree.

        ``sample_weight`` multiplies into ``weight``, so a sample contributes
        ``sample_weight[i] * (1 + (weight-1)*y[i])``. It exists because
        AdaBoost reweights rather than resamples.
        """
        X, y = check_X_y(X, y)
        self.classes_ = unique_labels(y)
        if self.classes_.shape[0] != 2:
            raise ValueError(
                "SVRTree supports binary classification only; got %d classes: %r"
                % (self.classes_.shape[0], list(self.classes_)))
        self.n_features_in_ = X.shape[1]

        ## The engine works in {0, 1}; classes_[1] is the positive class.
        y01 = (y == self.classes_[1]).astype(np.int64)

        self.tree_ = tree()
        self.tree_.fit_sv(
            X, y01, self.pen,
            weight=self.weight,
            ## the engine's `standardize` flag means "already standardized"
            standardize=not self.standardize,
            min_leaf_weight=self.min_leaf_weight,
            maximal_leaves=self.max_leaf_nodes,
            use_cython=self.use_cython,
            sample_weight=sample_weight,
            ## a bootstrap sample can easily make a column constant, and an
            ## estimator that raises on that cannot be driven by BaggingClassifier
            on_constant='unit',
            growth_policy=self.growth_policy,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            split_search=self.split_search,
            max_bins=self.max_bins,
        )
        return self

    def predict(self, X, leaf_label=None):
        """Predict class labels.

        ``leaf_label`` overrides the constructor setting for one call:

        - ``'risk'`` -- the tree's own label, from the global risk
          minimisation. The only one that reflects the shape penalty.
        - ``'majority'`` -- what a weight-adjusted vote in the leaf would say.
        - ``'frequency'`` -- what a raw unweighted vote would say.

        'majority' and 'frequency' can disagree with 'risk' at any leaf; that
        is the shape penalty working, not a defect. They differ from each
        other only when ``weight`` is not 1.
        """
        check_is_fitted(self, "tree_")
        X = check_array(X)
        self._check_n_features(X)
        raw = self.tree_.predict(X, leaf_label=leaf_label or self.leaf_label)
        return self.classes_[np.asarray(raw, dtype=int)]

    def predict_proba(self, X):
        """Weighted fraction of each class in the leaf a sample lands in.

        Note this need not agree with ``predict``: with the default
        ``leaf_label='risk'`` a leaf may be labelled 0 while its class-1
        proportion exceeds 0.5. Predicting with ``leaf_label='majority'``
        makes the two consistent.
        """
        check_is_fitted(self, "tree_")
        X = check_array(X)
        self._check_n_features(X)
        p1 = np.clip(self.tree_.predict_proportion(X), 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1])

    def _check_n_features(self, X):
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X has %d features, but SVRTree was fitted with %d"
                             % (X.shape[1], self.n_features_in_))

    def _more_tags(self):
        return {"binary_only": True, "allow_nan": False}

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        try:
            tags.classifier_tags.multi_class = False
        except AttributeError:      # pragma: no cover - older sklearn
            pass
        return tags
