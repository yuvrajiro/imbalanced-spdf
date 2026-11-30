Release Notes
=============

imbalanced_spdf 1.0.0
---------------------

The first stable release. The public API is now the scikit-learn one, the growth
engine has a compiled kernel, and the 0.0.18 estimators are preserved so published
results stay reproducible.

**New estimators**

- ``SVRTree`` -- a scikit-learn estimator over the shape-penalized growth
  engine, usable in ``Pipeline``, ``GridSearchCV`` and ``cross_val_score``.
- ``SPBaDF`` and ``SPBoDF`` are now built on scikit-learn's
  ``BaggingClassifier`` and ``AdaBoostClassifier``. They do not reproduce the
  0.0.18 results: scikit-learn seeds its bootstrap differently, and AdaBoost
  reweights where the old boosting resampled. Install
  ``imbalanced-spdf==0.0.18`` to reproduce published numbers; it pins
  ``numpy~=1.24`` and so needs Python 3.11 or earlier.

**New options**

- ``split_search`` in ``{'exact', 'histogram'}``. Both evaluate the risk at a
  candidate exactly; they differ only in how many candidates there are.
- ``growth_policy`` in ``{'breadth-first', 'depth-first', 'best-first'}``.
- The usual tree hyperparameters: ``max_depth``, ``min_samples_split``,
  ``min_samples_leaf``, ``max_features``, ``max_bins``, ``random_state``.
- ``sample_weight`` in ``fit``.
- ``predict_proba`` on both ensembles, as an unweighted vote fraction.
- ``predict(leaf_label=...)`` on the tree. Leaves are labelled by the global
  risk minimisation, not by a vote, so a leaf can be labelled 0 while most of
  the samples in it are 1. ``'majority'`` and ``'frequency'`` report what a
  vote would have said instead.

**Performance**

- The candidate-threshold scan is now a Cython kernel, 101-202x faster than
  0.0.18 and bit-identical to it. The package still imports and runs without
  the compiled extension.
- Fitted models no longer retain the training data. A tree used to pickle to
  roughly 5.5x the size of its own training set; an ensemble of 40 trees
  carried about 200x.

**Fixes**

- ``sample_weight`` is rescaled to mean 1. ``min_leaf_weight`` and
  ``min_split_weight`` are absolute thresholds assuming unit weights, so
  AdaBoost's normalised weights previously rejected every candidate split and
  collapsed each tree to a single leaf.
- Removed the ``pdb.set_trace()`` calls, which would drop a caller into an
  interactive debugger or hang a process with no terminal. The diagnostics
  they printed are carried in the raised exception instead.
- Constant features no longer raise; they are given a unit-width border and
  simply never produce a split. A bootstrap sample makes a column constant
  often enough that this blocked ``BaggingClassifier`` entirely.
- ``tree.VC`` referenced an undefined name and raised ``NameError`` on any
  call; it has been removed.
- ``np.core.records`` replaced with ``argsort``; the package works under
  NumPy 2.
- ``__version__`` said ``0.0.1`` while the distribution said ``0.0.18``.

**Packaging**

- Dependency bounds are now lower bounds. ``numpy~=1.24.0`` was a patch-range
  pin meaning ``<1.25``, which blocked NumPy 2 and Python 3.12.
- ``pandas`` dropped; it was declared and imported but never used.
- ``imbalanced_spdf/main.py`` (IDE boilerplate) and ``imbalanced_spdf/utils.py``
  removed. The latter was unreferenced and contained indentation bugs that made
  ``weight_update`` and ``penalty`` return wrong results.
- Publishing moved from every push to published GitHub Releases.

**Deprecations**

- ``n_trees`` becomes ``n_estimators`` and ``maximal_leaves`` becomes
  ``max_leaf_nodes``. The old names still work and emit a ``FutureWarning``.

imbalanced_spdf 0.0.1 (2025-01-27)
----------------------------------

The initial release of imbalanced_spdf.

- Established the package imbalanced_spdf on PyPI.
- Established documentation on ReadTheDocs.
