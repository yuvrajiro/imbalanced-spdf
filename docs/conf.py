"""Sphinx configuration for the imbalanced-spdf documentation.

Monochrome editorial: Furo plus one small CSS layer in _static/custom.css.
No second theme, no CSS framework. Typography does the work -- Instrument
Serif for display, Inter for text, JetBrains Mono for code -- and every colour
is routed through Furo's own CSS variables so dark mode follows for free.
"""

import os
import sys
from datetime import datetime

# Make the package importable for autodoc (repo root is one level up).
sys.path.insert(0, os.path.abspath(".."))
# Local Pygments styles (not a Sphinx extension, just importable).
sys.path.insert(0, os.path.abspath("_ext"))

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
    "sphinx_design",             # grids / cards on the interior pages
    "sphinx_copybutton",         # copy button on code blocks
]

templates_path = ["_templates"]
exclude_patterns = [
    "_build", "Thumbs.db", ".DS_Store", "examples/.ipynb_checkpoints",
    # Scratch notebooks that were never tracked; they live on beside the two
    # curated ones in examples/ and would otherwise be picked up by the glob.
    "user_guide",
    # Figure-generation script, not a document.
    "_figures",
    "_ext",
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
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist",
                          "substitution", "html_image"]
myst_heading_anchors = 3

# -- Intersphinx -------------------------------------------------------------
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "sklearn": ("https://scikit-learn.org/stable/", None),
}

# -- HTML output (Furo) ------------------------------------------------------
# Two hosts serve these sources: GitHub Pages at imbalanced-spdf.statml.in and
# ReadTheDocs. _extra/CNAME is copied verbatim into the output, which is what
# Pages needs for the custom domain and which RTD simply ignores.
#
# html_baseurl must differ per host: pointing RTD's canonical at the Pages
# domain would tell search engines RTD's own pages are duplicates. RTD sets
# READTHEDOCS=True in its build environment, so key off that.
html_extra_path = ["_extra"]
if os.environ.get("READTHEDOCS") == "True":
    html_baseurl = "https://imbalanced-spdf.readthedocs.io/en/latest/"
else:
    html_baseurl = "https://imbalanced-spdf.statml.in/"

html_theme = "furo"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_title = "imbalanced-spdf"
html_show_sourcelink = False
html_copy_source = False

# Every shipped Pygments theme separates tokens by hue. These do it with the
# grey ramp and font weight instead, so code stays inside the palette.
pygments_style = "monochrome.MonochromeLight"
pygments_dark_style = "monochrome.MonochromeDark"

_GITHUB_SVG = """
<svg stroke="currentColor" fill="currentColor" stroke-width="0"
     viewBox="0 0 16 16" height="1em" width="1em"
     xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <path fill-rule="evenodd" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47
  7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09
  -.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21
  1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59
  .82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0
  1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82
  2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0
  .21.15.46.55.38A8.012 8.012 0 0 0 16 8c0-4.42-3.58-8-8-8z"></path>
</svg>
"""

html_theme_options = {
    # Brand colour is ink, not an accent: the palette is black / white / grey.
    "light_css_variables": {
        "color-brand-primary": "#111111",
        "color-brand-content": "#111111",
        "color-brand-visited": "#111111",
        "color-background-primary": "#ffffff",
        "color-background-secondary": "#fafafa",
        "color-foreground-primary": "#111111",
        "color-foreground-secondary": "#5c5c5c",
        "color-foreground-muted": "#767676",
        "color-background-border": "#e4e4e4",
        "color-foreground-border": "#e4e4e4",
        "color-api-background": "#fafafa",
        "font-stack": "Inter, ui-sans-serif, system-ui, sans-serif",
        "font-stack--monospace": "'JetBrains Mono', ui-monospace, monospace",
    },
    "dark_css_variables": {
        "color-brand-primary": "#f2f2f2",
        "color-brand-content": "#f2f2f2",
        "color-brand-visited": "#f2f2f2",
        "color-background-primary": "#0d0d0d",
        "color-background-secondary": "#141414",
        "color-foreground-primary": "#f2f2f2",
        "color-foreground-secondary": "#a3a3a3",
        "color-foreground-muted": "#8a8a8a",
        "color-background-border": "#2a2a2a",
        "color-foreground-border": "#2a2a2a",
        "color-api-background": "#141414",
    },
    "footer_icons": [
        {
            "name": "GitHub",
            "url": "https://github.com/yuvrajiro/imbalanced-spdf",
            "html": _GITHUB_SVG,
            "class": "",
        },
    ],
    "source_repository": "https://github.com/yuvrajiro/imbalanced-spdf/",
    "source_branch": "main",
    "source_directory": "docs/",
}
