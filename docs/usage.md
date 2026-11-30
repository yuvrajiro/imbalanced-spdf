# Usage

{doc}`quickstart` shows each estimator on its own. This page runs the two
ensembles together on a harder, genuinely imbalanced problem, so the numbers
mean something.

Two interleaved spirals, thinned to an 8:1 imbalance — a boundary no axis-aligned
tree fits trivially.

```python
import numpy as np
from sklearn.metrics import f1_score
from imbalanced_spdf import SPBaDF, SPBoDF

def make_spiral(n_per_class=400, noise=0.28, turns=1.6, seed=0):
    rng = np.random.RandomState(seed)
    X, y = [], []
    for cls in (0, 1):
        t = np.sqrt(rng.rand(n_per_class)) * turns * np.pi
        r = t + noise * rng.randn(n_per_class)
        theta = t + cls * np.pi
        X.append(np.c_[r * np.cos(theta), r * np.sin(theta)])
        y.append(np.full(n_per_class, cls))
    return np.vstack(X), np.concatenate(y)

def imbalance(X, y, ratio, seed=0):
    rng = np.random.RandomState(seed)
    keep = np.r_[np.flatnonzero(y == 0),
                 rng.choice(np.flatnonzero(y == 1),
                            int((y == 1).sum() / ratio), replace=False)]
    return X[keep], y[keep]

X, y = imbalance(*make_spiral(), ratio=8)
Xte, yte = make_spiral(seed=99)

for name, model in (("SPBaDF", SPBaDF(n_estimators=30, pen=0.01, weight=8,
                                      max_leaf_nodes=14, random_state=0)),
                    ("SPBoDF", SPBoDF(n_estimators=30, pen=0.01, weight=8,
                                      max_leaf_nodes=14, random_state=0))):
    model.fit(X, y)
    print(f"{name}  F1 {f1_score(yte, model.predict(Xte)):.3f}   "
          f"trees {len(model.estimators_)}")
```

```text
train: 450 samples, 11.1% minority
SPBaDF  F1 0.986   trees 30
SPBoDF  F1 0.998   trees 26
```

Note the tree counts. `SPBaDF` fits all 30; `SPBoDF` stopped at 26 because AdaBoost
ends a run once a round's error crosses its threshold, so for boosting
`n_estimators` is an upper bound rather than a count.

## Where to go next

- {doc}`models` for the full option reference and what the shape penalty does.
- {doc}`api` for the complete signatures.
