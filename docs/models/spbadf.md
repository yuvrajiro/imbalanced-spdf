# SPBaDF · Bagging

**Shape Penalty Bagging Decision Forest.** Trees are grown on bootstrap samples and
aggregated by an unweighted vote. The general-purpose choice of the three.

```python
from imbalanced_spdf import SPBaDF

model = SPBaDF(n_estimators=40, weight=2, pen=0.01, random_state=0).fit(X, y)
model.predict(X)
model.predict_proba(X)
```

Built on scikit-learn's `BaggingClassifier` with `bootstrap=True`, over
{doc}`SVRTree <svrtree>` as the base learner. That brings `n_jobs`, `max_samples` and
`warm_start` along for free.

## Aggregation

`predict_proba` is the **unweighted vote fraction** — trees voting for a class divided by
trees voting — so every value is exactly `k / n_estimators`. `predict` is its argmax,
i.e. a majority vote, which matches what 0.0.18 did with `most_common_label`.

:::{admonition} This is not BaggingClassifier's default
:class: note
`BaggingClassifier` averages the base estimators' `predict_proba` when they have one.
For `SVRTree` that is a *leaf proportion*, not a vote, so the votes are counted
explicitly instead.
:::

## Parameters

Everything in the {doc}`shared reference <../models>`, plus `n_estimators`,
`standardize`, `n_jobs`.

`max_features` is per-split, as in a random forest — not column subsampling of the whole
tree. The ensemble does not subsample columns.

## Reproducing 0.0.18

This does not reproduce the old `SPBaDF`: scikit-learn seeds its bootstrap differently.
The original is preserved:

```python
from imbalanced_spdf import SPBaDFLegacy

old = SPBaDFLegacy(n_trees=40, weight=2, pen=0.01, random_state=23).fit(X, y)
```
