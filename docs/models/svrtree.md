# SVRTree

A single shape-penalized decision tree, and the base learner both ensembles are
built from. It is a scikit-learn estimator in its own right — usable in `Pipeline`,
`GridSearchCV` and `cross_val_score`, and accepting `sample_weight`.

```python
from imbalanced_spdf import SVRTree

model = SVRTree(pen=0.01, weight=2, max_leaf_nodes=12).fit(X, y)
model.predict(X)
model.predict_proba(X)
```

## What makes it different

Splits are chosen to minimise a **global** risk — signed impurity plus
$\alpha_n \, S(T)/V(T)$ — rather than a local impurity decrease. Two consequences follow
that a CART user will not expect:

**Leaf labels come from the risk minimisation, not a vote.** See {doc}`../models`. Read
out the alternatives with `predict(X, leaf_label='majority')` or `'frequency'`.

**The risk is not decomposable over nodes**, which is why the growth engine is
hand-written rather than a scikit-learn `Criterion`. A `Criterion` sees only `y` and the
sample indices — never `X`, the split threshold, or the node's bounding box — and all
three are needed to evaluate a surface.

## predict_proba

Returns the leaf's **weighted class-1 proportion**, not a hard label.

```python
proba = model.predict_proba(X)   # (n_samples, 2), rows sum to 1
```

:::{admonition} It need not agree with predict
:class: caution
`argmax(predict_proba)` equals `predict(leaf_label='majority')` exactly — both are
frequency-based. It does **not** have to equal the default `predict(leaf_label='risk')`,
because the risk label is not a vote.

This breaks scikit-learn's usual `predict == classes_[argmax(predict_proba)]` convention.
That is deliberate: making `predict_proba` a degenerate 0/1 would restore the convention
but throw away the only calibrated quantity the tree produces.
:::

## Prescaled input

`standardize=False` skips the internal unit-box scaling, for callers who have already
done it. This is the path the ensembles use.

```python
SVRTree(standardize=False).fit(X_already_in_unit_box, y)
```

## Constant features

A column with a single distinct value is given a unit-width border and simply never
produces a split, rather than raising. Bootstrap samples make columns constant often
enough that the alternative would break `BaggingClassifier` outright.

## Choosing the backend

```python
SVRTree(use_cython=None)    # auto: compiled kernel if built (default)
SVRTree(use_cython=False)   # force the pure-NumPy scan
SVRTree(use_cython=True)    # require the kernel; raises if absent
```

Both paths produce bit-identical trees; the test suite asserts it on random problems.
