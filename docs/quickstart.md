# Quickstart

One example per public class. The full script is in
[`examples/quickstart.py`](https://github.com/yuvrajiro/imbalanced-spdf/blob/main/examples/quickstart.py).

```python
import numpy as np

def make_imbalanced(n=800, d=5, minority=0.15, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.rand(n, d)
    score = X[:, 0] + X[:, 1] - 0.5 * X[:, 2]
    return X, (score > np.quantile(score, 1 - minority)).astype(int)

X, y = make_imbalanced()
Xtr, Xte, ytr, yte = X[:600], X[600:], y[:600], y[600:]
```

## A single tree

```python
from imbalanced_spdf import SVRTree

tree = SVRTree(pen=0.01, weight=2, max_leaf_nodes=12).fit(Xtr, ytr)
tree.score(Xte, yte)
```

`pen` is the shape penalty and `weight` the minority-class multiplier. At `pen=0` you get
an ordinary weighted-Gini tree; raising it trades purity for a simpler decision region.

## Bagging — `SPBaDF`

```python
from imbalanced_spdf import SPBaDF

bag = SPBaDF(n_estimators=40, weight=2, pen=0.01, random_state=0).fit(Xtr, ytr)
bag.predict(Xte)
bag.predict_proba(Xte)      # vote fraction, exactly k / n_estimators
```

## Boosting — `SPBoDF`

```python
from imbalanced_spdf import SPBoDF

boost = SPBoDF(n_estimators=40, weight=2, pen=0.01, random_state=0).fit(Xtr, ytr)
boost.predict(Xte)              # alpha-weighted vote (AdaBoost's own rule)
boost.predict_proba(Xte)        # unweighted vote fraction
boost.decision_function(Xte)    # the alpha-weighted score
```

:::{admonition} `predict` and `predict_proba` can disagree here
:class: caution
For the bagged pair, `predict` is the argmax of the vote fraction, so the two always
agree. `SPBoDF.predict` uses AdaBoost's alpha-weighted rule — which *is* the boosting
algorithm — while `predict_proba` is the unweighted vote fraction. They are answering
different questions, and can differ.
:::

## Reading a different leaf label

```python
tree.predict(Xte)                            # 'risk' — the tree's own label
tree.predict(Xte, leaf_label='majority')     # weight-adjusted vote
tree.predict(Xte, leaf_label='frequency')    # raw unweighted vote
```

At `pen=0.05, weight=3` the risk label differs from the majority at 3 of 11 leaves; at
`pen=0, weight=1` all three coincide. See {doc}`models` for why.

## With scikit-learn

Everything is a normal estimator:

```python
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

grid = GridSearchCV(SVRTree(max_leaf_nodes=10),
                    {"pen": [0.0, 0.01, 0.05], "weight": [1, 2, 3]},
                    cv=5).fit(Xtr, ytr)
grid.best_params_

pipe = make_pipeline(StandardScaler(), SPBaDF(n_estimators=40, pen=0.01))
pipe.fit(Xtr, ytr).score(Xte, yte)
```

## Reproducing 0.0.18

The current ensembles do **not** reproduce 0.0.18: scikit-learn seeds its bootstrap
differently, and AdaBoost reweights where the old boosting resampled. To reproduce
published numbers, install the original release:

```bash
pip install imbalanced-spdf==0.0.18
```

It pins `numpy~=1.24`, which has no wheels for Python 3.12 or later, so use a
Python 3.11 or earlier environment.
