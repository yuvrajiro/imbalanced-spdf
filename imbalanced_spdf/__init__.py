"""imbalanced_spdf is a python package for imbalanced_spdf data handling in machine learning."""

__author__ = """Rahul Goswami, Aindrila Garai, Payel Sadhukhan, Palash Ghosh, Tanujit Chakraborty"""
__email__ = 'yuvrajiro@gmail.com'
__version__ = '1.0.0'

from ._classes import SVRTree
from ._legacy import SPBaDFLegacy, SPBoDFLegacy
from .ensemble import SPBaDF, SPBoDF
from .tree import HAVE_CYTHON_KERNEL, tree

__all__ = ["SVRTree", "SPBaDF", "SPBoDF",
           "SPBaDFLegacy", "SPBoDFLegacy", "tree",
           "HAVE_CYTHON_KERNEL"]
