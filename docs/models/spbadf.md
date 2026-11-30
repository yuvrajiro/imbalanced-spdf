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

The current ensembles do **not** reproduce 0.0.18: scikit-learn seeds its bootstrap
differently, and AdaBoost reweights where the old boosting resampled. To reproduce
published numbers, install the original release:

```bash
pip install imbalanced-spdf==0.0.18
```

It pins `numpy~=1.24`, which has no wheels for Python 3.12 or later, so use a
Python 3.11 or earlier environment.
