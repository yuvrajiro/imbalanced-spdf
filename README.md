# 🌲 imbalanced-spdf: Shape Penalized Decision Forests
**Decision Forests that Regularize the *Shape* of the Decision Set** 📐✨

[![PyPI](https://img.shields.io/pypi/v/imbalanced-spdf?logo=pypi&logoColor=white)](https://pypi.org/project/imbalanced-spdf/)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)](https://python.org)
[![NumPy](https://img.shields.io/badge/NumPy-powered-013243?logo=numpy&logoColor=white)](https://numpy.org)
[![Cython](https://img.shields.io/badge/Cython-accelerated-ffd43b?logo=cython&logoColor=black)](https://cython.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-compatible-f7931e?logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
[![Docs](https://img.shields.io/readthedocs/imbalanced-spdf?logo=readthedocs&logoColor=white)](https://imbalanced-spdf.readthedocs.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/yuvrajiro/imbalanced-spdf/blob/main/LICENSE)

**Shape Penalized Decision Forests for Imbalanced Data Classification**

A tree ensemble for imbalanced classification that penalizes the **surface-to-volume
ratio** of the predicted minority region, so the decision set is regularized by its
*geometry* rather than only by its purity. Two ensembles — **bagging** (`SPBaDF`)
and **boosting** (`SPBoDF`) — are built on scikit-learn, over a shared `SVRTree`
base learner. A **Cython** kernel makes the
split search fast; a pure-NumPy fallback keeps it portable.

> An ordinary tree only asks whether a leaf is *pure*. This one also asks whether the
> region it carves out is *shaped* like something real — a fragmented, high-surface
> minority region is penalized even when it fits the training data perfectly. On
> imbalanced problems that is exactly where overfitting hides.

## Class hierarchy

```
tree                          the growth engine (nodes + fit_sv)
│
SVRTree                       scikit-learn estimator over the engine
│
├── SPBaDF                    bagging          BaggingClassifier, bootstrap=True
└── SPBoDF                    boosting         AdaBoostClassifier, SAMME

SPBaDFLegacy / SPBoDFLegacy   the 0.0.18 implementations, kept verbatim
```

`SVRTree` is a full scikit-learn estimator — it works in `Pipeline`, `GridSearchCV`
and `cross_val_score`, and accepts `sample_weight`. The three ensembles share one
parameter surface and all expose `predict_proba` as an **unweighted vote fraction**
(trees voting for a class ÷ trees voting).

## The leaf labels are not votes

This is the one thing that surprises people. In CART a leaf is labelled by majority
vote. Here every leaf takes its label from the **global risk minimisation** over the
four child-label assignments, so a leaf can be labelled `0` while most of the samples
in it are `1` — whenever that lowers the shape penalty. That is the penalty working,
not a defect.

`predict` can report either:

```python
tree_model.predict(X)                          # 'risk'      — the tree's own label
tree_model.predict(X, leaf_label='majority')   # weight-adjusted vote, wy/wn >= 0.5
tree_model.predict(X, leaf_label='frequency')  # raw unweighted vote
```

At `pen=0.1, weight=3` the risk label disagrees with the majority at 3 of 11 leaves.
At `pen=0, weight=1` all three coincide, as they must.

## Install

```bash
pip install imbalanced-spdf
```

From a checkout:

```bash
pip install -e .                       # installs deps; builds the Cython kernel if a
                                       # C compiler is available
python setup.py build_ext --inplace    # or build the fast kernel in place
```

The compiled kernel is **optional** — a pure-NumPy fallback is used automatically when
it is not present. Check which is active:

```python
import imbalanced_spdf as isp
isp.HAVE_CYTHON_KERNEL
```

**Dependencies:** numpy, scikit-learn.

## Quickstart

```python
import numpy as np
from imbalanced_spdf import SPBaDF, SPBoDF, SVRTree

rng = np.random.RandomState(0)
X = rng.rand(600, 5)
y = (X[:, 0] + X[:, 1] - 0.5 * X[:, 2] > 1.05).astype(int)   # ~15% minority

# A single tree
tree_model = SVRTree(pen=0.01, weight=2, max_leaf_nodes=10).fit(X, y)

# Bagging
bag = SPBaDF(n_estimators=40, weight=2, pen=0.01, random_state=0).fit(X, y)

# Boosting
boost = SPBoDF(n_estimators=40, weight=2, pen=0.01, random_state=0).fit(X, y)

bag.predict(X)              # class labels
bag.predict_proba(X)        # vote fraction: k / n_estimators, exactly
```

See [`examples/quickstart.py`](https://github.com/yuvrajiro/imbalanced-spdf/blob/main/examples/quickstart.py) for one example per class.

## Split search

All three modes evaluate the risk at a candidate **exactly**; they differ only in how
many candidates exist.

| `split_search` | candidates considered | use it for |
|---|---|---|
| `exact` (default) | every midpoint between distinct values | fidelity to the paper |
| `histogram` | bin boundaries only, capped near `max_bins` per feature | large `n` |

Measured on `n=3200, d=10`, 20 leaves:

| mode | fit | accuracy |
|---|---|---|
| `exact` | 0.038 s | 0.912 |
| `histogram`, `max_bins=64` | 0.027 s | 0.896 |
| `histogram`, `max_bins=16` | 0.024 s | 0.906 |

## Growth policy

```python
SVRTree(growth_policy='breadth-first')   # default
SVRTree(growth_policy='depth-first')
SVRTree(growth_policy='best-first')      # re-scans the frontier each round
```

Only matters once a budget binds (`max_leaf_nodes` or `max_depth`). At a 12-leaf
budget: breadth-first reaches depth 4, best-first 6, depth-first 8.

`best-first` cannot cache candidates the way scikit-learn's `BestFirstTreeBuilder`
does, because the risk here is **global** — a candidate goes stale the moment another
node is committed. It therefore re-scans the whole frontier each round and commits
only the winner, which costs O(frontier) scans per split.

## Hyperparameters

| parameter | controls | default |
|---|---|---|
| `pen` | surface-to-volume penalty (`α_n`) | `0.0` |
| `weight` | minority-class multiplier (`λ`) | `1` |
| `max_leaf_nodes` | leaf budget per tree | `int(2·√n·0.3333)` |
| `max_depth` | maximum depth | `None` |
| `min_samples_split` | minimum samples to expand a node | `2` |
| `min_samples_leaf` | minimum samples per side of a split | `1` |
| `min_leaf_weight` | minimum *weighted* mass per leaf | `1` |
| `max_features` | features considered per split | `None` (all) |
| `split_search` | candidate generation | `'exact'` |
| `max_bins` | bins for `split_search='histogram'` | `64` |
| `growth_policy` | frontier expansion order | `'breadth-first'` |
| `leaf_label` | which label `predict` reads | `'risk'` |
| `n_estimators` | trees in the ensemble | `40` |
| `standardize` | where unit-box scaling happens | `'ensemble'` |
| `n_jobs` | parallel tree fitting | `None` |

## Paper ↔ code notation

| paper | meaning | code |
|---|---|---|
| `α_n` | shape-penalty weight | `pen` |
| `λ` | minority-class weight | `weight` |
| `S(T)/V(T)` | surface-to-volume ratio of the class-1 region | `sv_regular` |
| `Risk(T)` | signed impurity + `α_n · S/V` | minimised by `fit_sv` |

Leaf labels are chosen jointly with the split, over the four assignments
`[1,1], [0,0], [0,1], [1,0]`, which is what makes the *signed* impurity meaningful.

## Speed-up kernel

`imbalanced_spdf/_scan.pyx` is a faithful Cython port of the candidate-threshold scan,
written so that every arithmetic expression keeps the same order as the Python loop —
the two produce **bit-identical trees**, and the test suite asserts it.

| n | d | 0.0.18 | this release | speedup |
|---|---|---|---|---|
| 400 | 5 | 0.802 s | 0.008 s | **101×** |
| 800 | 10 | 3.396 s | 0.021 s | **165×** |
| 3200 | 5 | 8.997 s | 0.047 s | **190×** |
| 6400 | 10 | 51.837 s | 0.257 s | **202×** |

Fitted models also no longer retain their training data. A tree used to pickle to
roughly 5.5× the size of its own training set; an ensemble of 40 trees carried about
200×.

## Tests

```bash
pip install pytest
python -m pytest tests/          # run from the project root
```

275 tests, including golden values pinning the 0.0.18 model output, Cython-vs-NumPy
equivalence checks, and the full `growth_policy × split_search` matrix. The suite is
verified on Python 3.9 / NumPy 1.24 / scikit-learn 1.5 and on Python 3.11 / NumPy 2.4 /
scikit-learn 1.9.

## Repository layout

```
imbalanced_spdf/       the package (import as `imbalanced_spdf`)
  tree.py              the growth engine: nodes, fit_sv, surface_funs
  _classes.py          SVRTree
  ensemble.py          SPBaDF, SPBoDF
  _legacy.py           the 0.0.18 implementations
  _scan.pyx            Cython kernel for the threshold scan
examples/quickstart.py
tests/                 242 tests
docs/                  Sphinx sources (ReadTheDocs)
setup.py               builds the Cython extension
```

## Reproducing 0.0.18

The new ensembles do **not** reproduce 0.0.18: scikit-learn seeds its bootstrap
differently, and AdaBoost reweights where the old boosting resampled. The original
implementations are preserved verbatim:

```python
from imbalanced_spdf import SPBaDFLegacy, SPBoDFLegacy
```

## Dataset details

| Dataset | Available at | Comments (if any) |
|---|---|---|
| Appendicitis | https://github.com/ZixiaoShen/Datasets/blob/master/UCI/C2_F7_S106_Appendicitis/Appendicitis.csv | |
| Data User Modelling | http://archive.ics.uci.edu/ml/machine-learning-databases/00257/Data_User_Modeling_Dataset_Hamdi%20Tolga%20KAHRAMAN.xls | |
| Ecoli | https://raw.githubusercontent.com/jbrownlee/Datasets/master/ecoli.csv | `pp` is class 1; `cp, im, om, omL, imL, imU` are class 0 |
| Ecoli-0-6-7-vs-5 | https://github.com/w4k2/umce/blob/master/datasets/imb_IRhigherThan9p2/ecoli-0-6-7_vs_5/ecoli-0-6-7_vs_5.dat | |
| Estate | https://github.com/MKLab-ITI/Posterior-Rebalancing/blob/1a0b561e6418e9df25a75006206598bff2babe2c/data/hddt/imbalanced/estate.data#L4 | |
| Fertility Diagnosis | https://archive.ics.uci.edu/ml/machine-learning-databases/00244/fertility_Diagnosis.txt | |
| Imbalance-scale | https://archive.ics.uci.edu/ml/machine-learning-databases/balance-scale/balance-scale.data | `B` is class 1, otherwise 0 |
| Oil | https://github.com/MKLab-ITI/Posterior-Rebalancing/blob/1a0b561e6418e9df25a75006206598bff2babe2c/data/hddt/imbalanced/oil.data | |
| Page-blocks0 | https://github.com/w4k2/DSE/blob/ac0e824d3a7507fe9d57356150cef0def5c4a36d/streams/real/page-blocks0.arff#L4 | |
| Winequality-red | https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv | |
| Yeast-0-3-5-9-vs-7-8 | https://github.com/w4k2/DSE/blob/ac0e824d3a7507fe9d57356150cef0def5c4a36d/streams/real/yeast-0-3-5-9_vs_7-8.arff | |
| car-vgood | https://archive.ics.uci.edu/ml/machine-learning-databases/car/car.data | 0 if `negative`, otherwise 1 |
| cleveland_0_vs_4 | https://github.com/Jaga7/Metody-Sztucznej-Inteligencji/blob/d46ae0c897b5524d5e0c9b9b800e190b9727fd52/PROJEKT/datasets/cleveland_0_vs_4.csv#L4 | |
| haberman | https://archive.ics.uci.edu/ml/machine-learning-databases/haberman/haberman.data | |
| led7digit-0-2-4-5-6-7-8-9_vs_1 | https://github.com/ikurek/PWr-Uczenie-Maszyn/blob/f9561a959c49229f22e489b17ccb23b52e99d2a2/data/led7digit-0-2-4-5-6-7-8-9_vs_1.dat#L4 | |
| new-thyroid1 | https://github.com/jamesrobertlloyd/dataset-space/blob/d195fd8748ba8def627ae2e727395aee608952ec/data/class/raw/keel/new-thyroid1.dat#L4 | |
| page-blocks-1-3_vs_4 | https://github.com/ikurek/PWr-Uczenie-Maszyn/blob/f9561a959c49229f22e489b17ccb23b52e99d2a2/data/page-blocks-1-3_vs_4.dat | |
| shuttle-c0-vs-c4 | https://github.com/ikurek/PWr-Uczenie-Maszyn/blob/f9561a959c49229f22e489b17ccb23b52e99d2a2/data/shuttle-c0-vs-c4.dat | |
| vehicle3 | https://github.com/jamesrobertlloyd/dataset-space/blob/d195fd8748ba8def627ae2e727395aee608952ec/data/class/raw/keel/vehicle3.dat | |
| yeast-2_vs_8 | https://github.com/jamesrobertlloyd/dataset-space/blob/d195fd8748ba8def627ae2e727395aee608952ec/data/class/raw/keel/yeast-2_vs_8.dat | |

## Authors

- [**Rahul Goswami**](https://www.statml.in) | **Aindrila Garai** | **Payel Sadhukhan** | [**Palash Ghosh**](https://sites.google.com/site/palashghoshstat/home) | [**Tanujit Chakraborty**](https://www.ctanujit.org/)

## Citation

If you use imbalanced-spdf in your research, please cite the paper:

> R. Goswami, A. Garai, P. Sadhukhan, P. Ghosh and T. Chakraborty, "Shape Penalized
> Decision Forests for Imbalanced Data Classification," *IEEE Access*, vol. 13,
> pp. 86380–86395, 2025, doi: [10.1109/ACCESS.2025.3569523](https://doi.org/10.1109/ACCESS.2025.3569523).

```bibtex
@article{goswami2025shape,
  author  = {Goswami, Rahul and Garai, Aindrila and Sadhukhan, Payel
             and Ghosh, Palash and Chakraborty, Tanujit},
  title   = {Shape Penalized Decision Forests for Imbalanced Data Classification},
  journal = {IEEE Access},
  volume  = {13},
  pages   = {86380--86395},
  year    = {2025},
  doi     = {10.1109/ACCESS.2025.3569523},
}
```

See also [`CITATION.cff`](https://github.com/yuvrajiro/imbalanced-spdf/blob/main/CITATION.cff), which GitHub reads for its "Cite this
repository" button.

## References

- Zhu, Y., Li, C., & Dunson, D. B. (2023). *Classification Trees for Imbalanced Data:
  Surface-to-Volume Regularization.* Journal of the American Statistical Association.

## License

MIT — see [`LICENSE`](https://github.com/yuvrajiro/imbalanced-spdf/blob/main/LICENSE).
