# SPBoDF · Boosting

**Shape Penalty Boosting Decision Forest.** AdaBoost-SAMME over shape-penalized trees:
each round reweights the training set so later trees concentrate on what earlier ones got
wrong. Usually the strongest of the three on hard minorities.

```python
from imbalanced_spdf import SPBoDF

model = SPBoDF(n_estimators=40, weight=2, pen=0.01, random_state=0).fit(X, y)
model.predict(X)              # alpha-weighted vote (the boosting rule)
model.predict_proba(X)        # unweighted vote fraction
model.decision_function(X)    # the alpha-weighted score
```

Built on scikit-learn's `AdaBoostClassifier` with `algorithm='SAMME'`, over
{doc}`SVRTree <svrtree>`.

## Reweighting, not resampling

The 0.0.18 implementation **resampled** according to the sample weights, drawing a new
training set each round. SAMME instead passes `sample_weight` straight to
`SVRTree.fit`. That is a different estimator, not a reimplementation, so it does not
reproduce the 0.0.18 numbers.

:::{admonition} A bug this surfaced
:class: note
`min_leaf_weight` and `min_split_weight` are absolute thresholds that assume unit sample
weights. AdaBoost normalises its weights to sum to 1, so `wleft` never reached
`min_leaf_weight`, every candidate split was rejected, and each tree collapsed to a single
leaf — boosting stalled after one round at an error exactly equal to the minority
fraction.

Sample weights are now rescaled to mean 1 internally. The risk is invariant to a uniform
rescaling, so this only fixes the guards.
:::

## predict and predict_proba answer different questions

`predict` uses AdaBoost's **alpha-weighted** vote, which *is* the boosting algorithm.
`predict_proba` is the **unweighted** vote fraction, as specified for both ensembles.
The two can disagree, and that is intentional; `decision_function` exposes the weighted
score if you want the quantity `predict` is thresholding.

Rounds that AdaBoost gives zero weight are excluded from the vote count — scikit-learn
leaves them in `estimators_`, but they contribute nothing to the model.

## Extra parameters

`learning_rate` (default `1.0`) shrinks each round's contribution, on top of everything
in the {doc}`shared reference <../models>`.

Two fitted attributes come from AdaBoost:

| attribute | meaning |
|---|---|
| `estimator_weights_` | per-round $\alpha$ |
| `estimator_errors_` | per-round weighted error |

## Reproducing 0.0.18

The current ensembles do **not** reproduce 0.0.18: scikit-learn seeds its bootstrap
differently, and AdaBoost reweights where the old boosting resampled. To reproduce
published numbers, install the original release:

```bash
pip install imbalanced-spdf==0.0.18
```

It pins `numpy~=1.24`, which has no wheels for Python 3.12 or later, so use a
Python 3.11 or earlier environment.
