```{raw} html
<style>.content .section > h1:first-of-type, article > section > h1:first-of-type { position:absolute;width:1px;height:1px;margin:-1px;padding:0;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap;border:0; }</style>
```

# Shape Penalized Decision Forests

```{raw} html
<div class="ed-hero">
  <span class="ed-eyebrow">
    <span class="ed-ver">v1.0.0</span> Shape Penalized Decision Forests · IEEE Access 2025
  </span>
  <h2 class="ed-title">
    Regularize the shape of a decision set,<br>
    <em>not only its purity.</em>
  </h2>
  <p class="ed-lead">
    A tree ensemble for imbalanced classification that penalizes the
    surface-to-volume ratio of the predicted minority region. Fragmented,
    high-surface decision sets are charged for their geometry, so the model
    prefers compact minority regions over ones that merely fit.
  </p>
  <div class="ed-actions">
    <a class="ed-btn ed-btn-solid" href="quickstart.html">Get started</a>
    <a class="ed-btn ed-btn-ghost" href="#how-it-works">How it works</a>
    <span class="ed-pill-code">$ pip install imbalanced-spdf</span>
  </div>
</div>

<div class="ed-cards">

  <div class="ed-card">
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none"
         stroke="currentColor" stroke-width="1.5" stroke-linecap="round"
         stroke-linejoin="round" aria-hidden="true">
      <path d="M3 17.5 9.5 11l4 4L21 7.5"/>
      <path d="M3 21h18"/><path d="M3 3v18"/>
    </svg>
    <h3>Shape, not just purity</h3>
    <p>The risk adds <code>α·S(T)/V(T)</code> to the signed impurity, so a
    high-surface minority region is penalized even when it fits the training
    data perfectly.</p>
  </div>

  <div class="ed-card">
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none"
         stroke="currentColor" stroke-width="1.5" stroke-linecap="round"
         stroke-linejoin="round" aria-hidden="true">
      <path d="M13 2 4.5 13.5H11L10 22l8.5-11.5H12z"/>
    </svg>
    <h3>Compiled split search</h3>
    <p>The candidate-threshold scan runs as a Cython extension, with a NumPy
    fallback asserted to produce bit-identical trees. 69–142× faster than
    0.0.18, and the margin grows with <em>n</em>.</p>
  </div>

  <div class="ed-card">
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none"
         stroke="currentColor" stroke-width="1.5" stroke-linecap="round"
         stroke-linejoin="round" aria-hidden="true">
      <path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>
    </svg>
    <h3>Probabilities that are vote fractions</h3>
    <p><code>predict_proba</code> is the share of trees voting for a class —
    exactly <code>k/n</code>, not an average of leaf proportions the way
    <code>BaggingClassifier</code> would give you.</p>
  </div>

  <div class="ed-card">
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none"
         stroke="currentColor" stroke-width="1.5" stroke-linecap="round"
         stroke-linejoin="round" aria-hidden="true">
      <rect x="3" y="3" width="7" height="7" rx="1.5"/>
      <rect x="14" y="3" width="7" height="7" rx="1.5"/>
      <rect x="3" y="14" width="7" height="7" rx="1.5"/>
      <path d="M17.5 14v7M14 17.5h7"/>
    </svg>
    <h3>scikit-learn native</h3>
    <p><code>SVRTree</code> and both ensembles drop into <code>Pipeline</code>,
    <code>GridSearchCV</code> and <code>cross_val_score</code>, and accept
    <code>sample_weight</code>.</p>
  </div>

</div>
```

## How it works

```{raw} html
<div class="ed-steps">
  <div class="ed-step">
    <span class="ed-step-n">01</span>
    <h4>Scan</h4>
    <p>Every candidate threshold is scored exactly, in a compiled kernel.</p>
  </div>
  <div class="ed-step">
    <span class="ed-step-n">02</span>
    <h4>Score globally</h4>
    <p>Each split is judged by the whole tree's risk, not its own node's gain.</p>
  </div>
  <div class="ed-step">
    <span class="ed-step-n">03</span>
    <h4>Charge geometry</h4>
    <p>The surface-to-volume ratio of the positive region enters that risk.</p>
  </div>
  <div class="ed-step">
    <span class="ed-step-n">04</span>
    <h4>Aggregate</h4>
    <p>Bagging or boosting over the trees, with votes as probabilities.</p>
  </div>
</div>
```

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

See {doc}`quickstart` for one example per estimator, and {doc}`models` for the
full option reference.

## What the penalty does

```{raw} html
<figure class="ed-figure">
  <img src="_static/shape-penalty.svg"
       alt="Predicted minority region without and with the shape penalty.">
  <figcaption>
    Two minority components plus isolated single points. Without the penalty the
    tree carves thin slivers out to reach the isolated points — four fragments,
    S/V = 36.7. At α = 0.008 the slivers stop paying for themselves and only the
    two compact components survive, with agreement against the truth slightly
    improved. Past α ≈ 0.012 the two merge into one box and that agreement
    collapses, so the penalty is a parameter to tune, not to maximize.
  </figcaption>
</figure>
```

:::{admonition} Leaf labels are not votes
:class: important
Every non-root leaf takes its label from the **global risk minimisation** over
the four child-label assignments, not from a majority vote. A leaf can be
labelled `0` while most of the samples in it are `1` — whenever that lowers the
shape penalty. Use `predict(X, leaf_label='majority')` to read out what a vote
would have said. See {doc}`models`.
:::

## Citation

```{raw} html
<div class="ed-cite">
  R. Goswami, A. Garai, P. Sadhukhan, P. Ghosh and T. Chakraborty,
  “Shape Penalized Decision Forests for Imbalanced Data Classification,”
  <em>IEEE Access</em>, vol. 13, pp. 86380–86395, 2025.
  <span class="ed-cite-meta">doi:10.1109/ACCESS.2025.3569523 · MIT License</span>
</div>
```

BibTeX and the underlying surface-to-volume reference are on the {doc}`cite`
page.

```{toctree}
:hidden:
:caption: Guide

installation
quickstart
usage
models
```

```{toctree}
:hidden:
:caption: Reference

api
cite
release_notes
```
