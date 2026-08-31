# Installation

```bash
pip install imbalanced-spdf
```

**Requires** Python 3.9+, numpy and scikit-learn. That is the whole runtime dependency
list — the package does not pull in pandas, scipy or a plotting stack.

## From a checkout

```bash
git clone https://github.com/yuvrajiro/imbalanced-spdf.git
cd imbalanced-spdf
pip install -e .
```

That installs the dependencies and builds the Cython kernel if a C compiler is
available. To build the kernel in place afterwards:

```bash
python setup.py build_ext --inplace
```

## The compiled kernel is optional

`imbalanced_spdf/_scan.pyx` accelerates the candidate-threshold scan. If it is not
built, the package falls back to a pure-NumPy scan automatically — slower, but
producing **bit-identical** trees, which the test suite asserts.

Check which path is active:

```python
import imbalanced_spdf as isp
isp.HAVE_CYTHON_KERNEL
```

You can also force either path per call, which is mainly useful when debugging:

```python
from imbalanced_spdf import SVRTree

SVRTree(use_cython=None)    # auto: kernel if available (default)
SVRTree(use_cython=False)   # force the NumPy scan
SVRTree(use_cython=True)    # require the kernel; raises if it is not built
```

:::{admonition} Why a fallback at all
:class: note
Users on unusual platforms install from the source distribution, and not all of them
have a compiler. Failing to install would be worse than running slower, so `setup.py`
degrades rather than erroring.
:::

## Development install

```bash
pip install -e ".[dev]"
python -m pytest tests -q
```

## Building the documentation

```bash
pip install -r docs/requirements.txt
sphinx-build -b html docs docs/_build/html
```
