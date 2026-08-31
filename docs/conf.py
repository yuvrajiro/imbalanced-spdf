"""Sphinx configuration for the imbalanced-spdf documentation."""

import os
import sys
from datetime import datetime

# Make the package importable for autodoc (repo root is one level up).
sys.path.insert(0, os.path.abspath(".."))

import imbalanced_spdf  # noqa: E402

# -- Project information -----------------------------------------------------
project = "imbalanced-spdf"
author = ("Rahul Goswami, Aindrila Garai, Payel Sadhukhan, "
          "Palash Ghosh, Tanujit Chakraborty")
copyright = f"{datetime.now():%Y}, the imbalanced-spdf authors"
version = imbalanced_spdf.__version__
release = version

# -- General configuration ---------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",       # NumPy-style docstrings
    "sphinx.ext.viewcode",       # [source] links
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "myst_nb",                   # Markdown pages + stored-output .ipynb
    "sphinx_design",             # grids / cards
    "sphinx_copybutton",         # copy button on code blocks
]

templates_path = ["_templates"]
exclude_patterns = [
    "_build", "Thumbs.db", ".DS_Store", "examples/.ipynb_checkpoints",
    # Scratch notebooks that were never tracked; they live on beside the two
    # curated ones in examples/ and would otherwise be picked up by the glob.
    "user_guide",
]
# .rst stays default; myst_nb registers .md and .ipynb.

# -- MyST-NB (notebooks) -----------------------------------------------------
# The example notebooks are committed with their outputs, so the docs build
# renders the stored results instead of re-running them.
nb_execution_mode = "off"
nb_merge_streams = True

# -- Autodoc / autosummary ---------------------------------------------------
autosummary_generate = True
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
    "undoc-members": False,
}
napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_rtype = False
napoleon_use_param = True

# -- MyST (Markdown) ---------------------------------------------------------
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist", "substitution"]
myst_heading_anchors = 3

# -- Intersphinx -------------------------------------------------------------
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "sklearn": ("https://scikit-learn.org/stable/", None),
}

# -- HTML output (pydata-sphinx-theme) ---------------------------------------
html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_title = "imbalanced-spdf"
html_show_sourcelink = False
pygments_style = "friendly"

html_theme_options = {
    "logo": {
        "image_light": "_static/logo.svg",
        "image_dark": "_static/logo.svg",
        "text": "imbalanced-spdf",
    },
    "github_url": "https://github.com/yuvrajiro/imbalanced-spdf",
    "icon_links": [
        {"name": "PyPI", "url": "https://pypi.org/project/imbalanced-spdf/",
         "icon": "fa-brands fa-python"},
    ],
    "navbar_start": ["navbar-logo"],
    "navbar_center": ["navbar-nav"],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "navbar_persistent": ["search-button"],
    # Show every page in the top nav (no "More" dropdown).
    "header_links_before_dropdown": 10,
    "show_prev_next": True,
    "show_toc_level": 2,
    "pygments_light_style": "friendly",
    "pygments_dark_style": "monokai",
    "footer_start": ["copyright"],
    "footer_end": ["theme-version"],
}

html_context = {"default_mode": "auto"}
# Top navbar + on-page table of contents provide navigation.
html_sidebars = {"**": []}
