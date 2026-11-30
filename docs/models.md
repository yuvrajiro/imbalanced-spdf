# Models

## The idea

An ordinary decision tree asks whether a leaf is *pure*. This one also asks whether the
region it carves out is *shaped* like something real. Growth minimises

$$
\mathrm{Risk}(T) \;=\; \underbrace{\sum_{\ell \in \text{leaves}} \tilde{I}_\ell \frac{w_\ell}{w}}_{\text{signed impurity}}
\;+\; \alpha_n \cdot \underbrace{\frac{S(T)}{V(T)}}_{\text{surface-to-volume}}
$$

where $S(T)$ and $V(T)$ are the surface area and volume of the union of leaf rectangles
labelled class 1. A fragmented minority region has a large surface for its volume, so it
is penalized even when it fits the training data perfectly — which on imbalanced problems
is exactly where overfitting hides.

`pen` is $\alpha_n$ and `weight` is $\lambda$, the minority-class multiplier.

## The three estimators

::::{grid} 1 2 2 2
:gutter: 3
:class-container: model-cards

:::{grid-item-card} SVRTree
:class-card: model-card model-card-bag
:link: models/svrtree
:link-type: doc

`a single shape-penalized tree`

The base learner. A scikit-learn estimator in its own right.
:::

:::{grid-item-card} SPBaDF · Bagging
:class-card: model-card model-card-bag
:link: models/spbadf
:link-type: doc

`BaggingClassifier, bootstrap=True`

Trees on bootstrap samples, aggregated by an unweighted vote.
:::

:::{grid-item-card} SPBoDF · Boosting
:class-card: model-card model-card-boost
:link: models/spbodf
:link-type: doc

`AdaBoostClassifier, SAMME`

Sequential reweighting toward the hard samples.
:::

::::

## Leaf labels are not votes

This is the part that surprises people, so it is worth stating plainly.

In CART a leaf is labelled by majority vote. Here the label is chosen **jointly with the
split**: at every candidate threshold the four assignments `[1,1]`, `[0,0]`, `[0,1]`,
`[1,0]` are evaluated, and the one minimising the *global* risk wins. A leaf can
therefore be labelled `0` while most of the samples in it are `1`, whenever that lowers
the shape penalty.

That is what makes the *signed* impurity meaningful, and it has no counterpart in
scikit-learn's tree API — which is why this package carries its own growth engine rather
than a custom `Criterion`.

Each leaf records all three readings:

| `leaf_label` | what it reports |
|---|---|
| `'risk'` (default) | the tree's own label, from the global risk minimisation |
| `'majority'` | what a **weight-adjusted** vote would say, `wy/wn >= 0.5` |
| `'frequency'` | what a **raw** unweighted vote would say |

`'majority'` and `'frequency'` differ from each other only when `weight != 1`. Measured
at `pen=0.05, weight=3`: the risk label differs from the majority at 3 of 11 leaves. At
`pen=0, weight=1` all three coincide, as they must — nothing is left to disagree about.

## Split search

All three modes evaluate the risk at a candidate **exactly**. They differ only in how
many candidates exist, so this is a speed/coverage knob, not a different objective.

| `split_search` | candidates | notes |
|---|---|---|
| `'exact'` | every midpoint between distinct values | the default; matches the paper |
| `'histogram'` | bin boundaries only, ≈`max_bins` per feature | candidates stop tracking `n` |

Measured on `n=3200, d=10`, 20 leaves:

| mode | fit | accuracy |
|---|---|---|
| `exact` | 0.038 s | 0.912 |
| `histogram`, `max_bins=64` | 0.027 s | 0.896 |
| `histogram`, `max_bins=16` | 0.024 s | 0.906 |

## Growth policy

Which frontier node is expanded next. It only matters once a budget binds
(`max_leaf_nodes` or `max_depth`) — with no budget every policy eventually expands every
node and the tree is the same.

At a 12-leaf budget on the same data: breadth-first reaches depth 4, best-first 6,
depth-first 8.

:::{admonition} Why best-first is more expensive here
:class: note
scikit-learn's `BestFirstTreeBuilder` evaluates a node's split when it is *inserted* into
the frontier and keys a heap on the result. That is sound only for a locally decomposable
criterion. Here the risk is **global**, so a cached candidate goes stale the moment any
other node is committed.

`growth_policy='best-first'` therefore re-scans the whole frontier each round and commits
only the winner — O(frontier) scans per split rather than one. It costs about 4× a
breadth-first fit, which is affordable only because the Cython kernel made a single scan
cheap.
:::

## Standardization

The engine works in the unit box, so `X` is scaled before growth. `standardize` controls
where that happens: `'ensemble'` (default) once in `fit`, or `'tree'` inside each tree as
0.0.18 did.

These give **identical models**, verified across `n` from 60 to 2000 and `pen` from 0 to
0.5. A bootstrap sample of any reasonable size contains the feature extremes, so its
min/max match the full sample's; and the scaling is a monotone per-feature map, which
cannot reorder samples and so cannot move a threshold across one. So the default is a
~9–11% optimisation, not a modelling choice. The option is kept because that equivalence
is an empirical observation rather than a proof.

## Parameter reference

Shared by `SVRTree` and both ensembles.

| parameter | controls | options | default |
|---|---|---|---|
| `pen` | shape penalty $\alpha_n$ | float ≥ 0 | `0.0` |
| `weight` | minority multiplier $\lambda$ | float > 0 | `1` |
| `max_leaf_nodes` | leaf budget | int or `None` | `int(2·√n·0.3333)` |
| `max_depth` | maximum depth | int or `None` | `None` |
| `min_samples_split` | minimum samples to expand a node | int | `2` |
| `min_samples_leaf` | minimum **samples** each side of a split | int | `1` |
| `min_leaf_weight` | minimum **weighted mass** in a leaf | float or `None` | `1` |
| `max_features` | features considered per split | int, float, `'sqrt'`, `'log2'`, `None` | `None` |
| `split_search` | candidate generation | `'exact'`, `'histogram'` | `'exact'` |
| `max_bins` | bins when `split_search='histogram'` | int ≥ 2 | `64` |
| `growth_policy` | frontier expansion order | `'breadth-first'`, `'depth-first'`, `'best-first'` | `'breadth-first'` |
| `leaf_label` | which label `predict` reads | `'risk'`, `'majority'`, `'frequency'` | `'risk'` |
| `random_state` | seed | int, `Generator`, `None` | `None` / `23` |
| `use_cython` | force a scan backend | `None`, `True`, `False` | `None` |

`min_samples_leaf` and `min_leaf_weight` both apply. The first counts samples, the second
weighted mass — they differ as soon as `weight != 1` or `sample_weight` is supplied.

Ensemble-only:

| parameter | controls | default |
|---|---|---|
| `n_estimators` | number of trees | `40` |
| `standardize` | where unit-box scaling happens | `'ensemble'` |
| `n_jobs` | parallel tree fitting | `None` |
| `learning_rate` | boosting shrinkage (`SPBoDF` only) | `1.0` |

:::{admonition} n_jobs is not always a win
:class: note
The Cython kernel made a single tree fit take milliseconds, so joblib's process-spawn
overhead can exceed the work itself on small problems — `n_jobs=4` measured *slower* than
`n_jobs=1` on a 16-tree, n=2000 fit. It pays off as `n` and `n_estimators` grow. Measure
before setting it.
:::

### Deprecated names

| old | new | status |
|---|---|---|
| `n_trees` | `n_estimators` | works, emits `FutureWarning` |
| `maximal_leaves` | `max_leaf_nodes` | works, emits `FutureWarning` |

### sample_weight

`fit(X, y, sample_weight=...)` is supported on `SVRTree` and both ensembles. A sample
contributes `sample_weight[i] * (1 + (weight-1)*y[i])`.

Weights are rescaled to mean 1 internally. `min_leaf_weight` and `min_split_weight` are
absolute thresholds that assume unit weights, so weights on a different scale would
otherwise silently disable splitting altogether — AdaBoost normalises its weights to sum
to 1, which used to reject every candidate split and collapse each tree to a single leaf.
The risk itself is invariant to a uniform rescaling, so the normalisation only fixes the
guards.

### Attributes after `fit`

| attribute | on | meaning |
|---|---|---|
| `classes_` | all | the two class labels, in sorted order |
| `n_features_in_` | all | number of features seen |
| `tree_` | `SVRTree` | the fitted growth structure |
| `estimators_` | ensembles | the fitted base trees |
| `scaler_` | ensembles | `(shifts, multipliers)`, or `None` under `standardize='tree'` |
| `estimator_weights_` | `SPBoDF` | AdaBoost's per-round $\alpha$ |
| `estimator_errors_` | `SPBoDF` | AdaBoost's per-round weighted error |

Per-leaf attributes on a fitted `tree_`: `class_label`, `majority_label`,
`frequency_label`, `leaf_proportion`, `n_node_samples`, `n_ones`.

### Paper ↔ code

| paper | meaning | code |
|---|---|---|
| $\alpha_n$ | weight of the shape penalty | `pen` |
| $\lambda$ | minority-class multiplier | `weight` |
| $S(T)/V(T)$ | surface-to-volume ratio | `tree.sv_regular` |
| $\tilde{I}$ | signed impurity | `tree.Compute_SignImpu` |
| $\mathrm{Risk}(T)$ | $\tilde{I} + \alpha_n \, S/V$ | minimised by `tree.fit_sv` |

## What is next

A future release will add an **extremely randomized** variant of the bagged forest.
Instead of searching every candidate threshold, each split threshold is drawn at
random, which is the same change that separates `ExtraTreesClassifier` from a random
forest.

Two benefits are expected. Randomizing the split search perturbs how each tree is
built, so the trees in an ensemble end up less alike, and an ensemble of less
correlated trees can be more accurate than the sum of its individually weaker
members. It is also cheaper to fit, since the candidate scan is the expensive part of
growing a shape-penalized tree.

Whether that trade pays off depends on the problem, and quantifying when it does is
the subject of work accompanying the next release. It is not part of 1.0.0.

```{toctree}
:hidden:

models/svrtree
models/spbadf
models/spbodf
```
