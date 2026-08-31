"""Build the optional Cython kernel.

The package is importable without it: imbalanced_spdf/tree.py falls back to
the pure-Python scan when imbalanced_spdf._scan is missing, so a source
checkout without a compiler still works.
"""

from setuptools import Extension, setup

try:
    from Cython.Build import cythonize
except ImportError:  # pragma: no cover - only hit in a Cython-less build
    cythonize = None

import numpy as np

if cythonize is None:
    ext_modules = []
else:
    ext_modules = cythonize(
        [
            Extension(
                "imbalanced_spdf._scan",
                sources=["imbalanced_spdf/_scan.pyx"],
                include_dirs=[np.get_include()],
                define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
            )
        ],
        compiler_directives={"language_level": "3"},
    )

setup(ext_modules=ext_modules)
