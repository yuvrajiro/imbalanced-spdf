API reference
=============

The full public API, generated from the source docstrings.

.. currentmodule:: imbalanced_spdf

Overview
--------

.. autosummary::
   :nosignatures:

   SVRTree
   SPBaDF
   SPBoDF

Tree
----

.. autoclass:: SVRTree
   :members:
   :inherited-members:

Ensembles
---------

.. autoclass:: SPBaDF
   :members:
   :show-inheritance:

.. autoclass:: SPBoDF
   :members:
   :show-inheritance:

Growth engine
-------------

``SVRTree`` is a thin scikit-learn estimator over this class, which implements the
actual growth. Most users will not need it directly, but it is what ``tree_`` holds
after a fit, and it is where ``leaf_label`` and the per-leaf attributes live.

.. autoclass:: tree
   :members: fit_sv, predict, predict_proportion, surface_funs, data_standardize
   :undoc-members:

Compiled kernel
---------------

The Cython kernel is selected automatically, with a NumPy fallback. Check which path
is active:

.. code-block:: python

   import imbalanced_spdf as isp
   isp.HAVE_CYTHON_KERNEL

Both paths are asserted to produce bit-identical trees; see
``tests/test_cython_kernel.py``.
