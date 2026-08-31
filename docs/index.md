<img src="_static/banner.svg" alt="imbalanced-spdf" class="hero-banner">

# Shape Penalized Decision Forests

:::{div} hero-eyebrow
IMBALANCED CLASSIFICATION · SURFACE-TO-VOLUME REGULARIZATION
:::

A tree ensemble for imbalanced classification that penalizes the **surface-to-volume ratio**
of the predicted minority region, so the decision set is regularized by its *geometry* rather
than only by its purity. Two ensembles — {doc}`bagging and boosting <models>` —
are built on scikit-learn over a shared {doc}`SVRTree <models>` base learner. A **Cython** kernel
makes the split search fast, and a NumPy fallback keeps it portable.

```bash
pip install imbalanced-spdf
```

## Meet the ensembles

::::{grid} 1 3 3 3
:gutter: 3
:class-container: model-cards

:::{grid-item-card} SPBaDF · Bagging
:class-card: model-card model-card-bag
:link: models
:link-type: doc

`BaggingClassifier, bootstrap=True`

Trees grown on bootstrap samples, aggregated by an unweighted vote. The
general-purpose choice.
:::

:::{grid-item-card} SPBoDF · Boosting
:class-card: model-card model-card-boost
:link: models
:link-type: doc

`AdaBoostClassifier, SAMME`

Sequential reweighting, so later trees concentrate on the samples earlier ones got
wrong. Usually the strongest on hard minorities.
:::

::::

::::{grid} 1 1 3 3
:gutter: 3

:::{grid-item-card} 📐 Shape, not just purity
The risk adds `α · S(T)/V(T)` to the signed impurity, so a fragmented, high-surface
minority region is penalized even when it fits the training data perfectly.
:::

:::{grid-item-card} ⚡ Fast kernel
The candidate-threshold scan runs as a Cython extension, with a NumPy fallback
verified to produce bit-identical trees.
:::

:::{grid-item-card} 🧩 scikit-learn native
`SVRTree` and both ensembles work in `Pipeline`, `GridSearchCV` and
`cross_val_score`, and accept `sample_weight`.
:::

::::

## Performance

The candidate-threshold scan is where tree growth spends its time. Moving it into Cython,
without changing a single arithmetic expression, leaves the fitted model bit-identical.

::::{grid} 1 3 3 3
:gutter: 3
:class-container: perf-cards

:::{grid-item-card}
:class-card: perf-card
:class-body: perf-body

**101–202×**
^^^
faster than 0.0.18, across problem sizes
:::

:::{grid-item-card}
:class-card: perf-card
:class-body: perf-body

**0**
^^^
predictions changed — trees are bit-identical
:::

:::{grid-item-card}
:class-card: perf-card
:class-body: perf-body

**~30×**
^^^
smaller fitted models, training data no longer retained
:::

::::

```{list-table} Tree fit time, 0.0.18 vs this release (lower is better)
:header-rows: 1
:widths: 18 12 24 24 22
:class: perf-table

* - n
  - d
  - 0.0.18
  - this release
  - speedup
* - 400
  - 5
  - 0.802 s
  - 0.008 s
  - **101×**
* - 800
  - 10
  - 3.396 s
  - 0.021 s
  - **165×**
* - 3200
  - 5
  - 8.997 s
  - 0.047 s
  - **190×**
* - 6400
  - 10
  - 51.837 s
  - 0.257 s
  - **202×**
```

:::{admonition} Leaf labels are not votes
:class: important
Every non-root leaf takes its label from the **global risk minimisation** over the four
child-label assignments, not from a majority vote. A leaf can therefore be labelled `0`
while most of the samples in it are `1` — whenever that lowers the shape penalty. Use
`predict(X, leaf_label='majority')` to read out what a vote would have said instead. See
{doc}`models`.
:::

## Quickstart

```python
import numpy as np
from imbalanced_spdf import SPBaDF

rng = np.random.RandomState(0)
X = rng.rand(600, 5)
y = (X[:, 0] + X[:, 1] - 0.5 * X[:, 2] > 1.05).astype(int)   # ~15% minority

model = SPBaDF(n_estimators=40, weight=2, pen=0.01, random_state=0).fit(X, y)
model.predict(X)          # class labels
model.predict_proba(X)    # vote fraction: k / n_estimators, exactly
```

See {doc}`quickstart` for one example per class and {doc}`models` for the full option
reference.

## Authors

- [**Rahul Goswami**](https://www.statml.in) | **Aindrila Garai** | **Payel Sadhukhan** | [**Palash Ghosh**](https://sites.google.com/site/palashghoshstat/home) | [**Tanujit Chakraborty**](https://www.ctanujit.org/)

If you use imbalanced-spdf in your research, please cite it (see `CITATION.cff` in the
repository). Released under the MIT License.

```{toctree}
:hidden:

installation
quickstart
usage
models
api
cite
release_notes
```
