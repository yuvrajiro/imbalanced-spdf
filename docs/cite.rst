Citation and contributing
=========================

If you use **imbalanced-spdf** in your research, please cite the paper:

   R. Goswami, A. Garai, P. Sadhukhan, P. Ghosh and T. Chakraborty,
   "Shape Penalized Decision Forests for Imbalanced Data Classification,"
   *IEEE Access*, vol. 13, pp. 86380–86395, 2025,
   doi: `10.1109/ACCESS.2025.3569523 <https://doi.org/10.1109/ACCESS.2025.3569523>`_.

BibTeX
------

.. code-block:: bibtex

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

The repository also carries a ``CITATION.cff``, which GitHub reads to offer a
"Cite this repository" button and which most reference managers import directly.

Underlying method
-----------------

The surface-to-volume regularization that the shape penalty is built on comes from:

   Y. Zhu, C. Li and D. B. Dunson, "Classification Trees for Imbalanced Data:
   Surface-to-Volume Regularization," *Journal of the American Statistical
   Association*, 2023.

.. code-block:: bibtex

   @article{zhu2023classification,
     author  = {Zhu, Yichen and Li, Cheng and Dunson, David B.},
     title   = {Classification Trees for Imbalanced Data:
                Surface-to-Volume Regularization},
     journal = {Journal of the American Statistical Association},
     year    = {2023},
   }

Contributing
------------

Thank you for your interest in contributing to **Shape Penalized Decision Forests**.
The package is still in an early phase of development, and contributions are welcomed
and greatly appreciated — whether bug reports, feature suggestions, or code.

There are no formal contributing guidelines at this stage. We encourage potential
contributors to get in touch with the maintainers to discuss any ideas before
proceeding, so that the work can be aligned with the project's direction.

- **Rahul Goswami**, Senior Research Fellow,
  Department of Mathematics, IIT Guwahati —
  `rahul.goswami@iitg.ac.in <mailto:rahul.goswami@iitg.ac.in>`_

If you are contributing code, the test suite is the fastest way to check nothing has
moved::

   pip install -e ".[dev]"
   python -m pytest tests -q

The golden values in ``tests/test_tree.py`` and ``tests/test_legacy_ensemble.py`` pin
the fitted model output. A change there means the model changed — which is either a bug
or a deliberate decision that belongs in the release notes, never something to
regenerate away.

We look forward to collaborating with you.
