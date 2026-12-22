"""Sphinx configuration for the sbikit documentation (sbikit.readthedocs.io)."""

import os
import sys

sys.path.insert(0, os.path.abspath("../src"))

import sbikit  # noqa: E402

project = "sbikit"
author = "David Gebauer"
copyright = "2026, David Gebauer"
release = sbikit.__version__
version = ".".join(release.split(".")[:2])

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_design",
]

# Markdown everywhere; the docstrings are Google style (napoleon).
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist", "fieldlist"]
myst_heading_anchors = 3

napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_param = True
napoleon_use_rtype = False
# "Attributes:" sections become fields of the class, not separate entries: several classes list
# attributes there that are also documented as properties.
napoleon_use_ivar = True
autodoc_member_order = "bysource"
autodoc_typehints = "description"
# types are added to the arguments a docstring describes; the config dataclasses describe their
# fields under "Attributes:" and show the defaults in the signature
autodoc_typehints_description_target = "documented"
autodoc_default_options = {"members": True, "undoc-members": False}
autosummary_generate = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "torch": ("https://docs.pytorch.org/docs/stable", None),
    "optuna": ("https://optuna.readthedocs.io/en/stable", None),
}

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "furo"
html_title = f"sbikit {release}"
html_static_path = ["_static"]
html_theme_options = {
    "source_repository": "https://github.com/D-Gebauer/sbikit",
    "source_branch": "main",
    "source_directory": "docs/",
    "light_css_variables": {"color-brand-primary": "#1e66f5", "color-brand-content": "#1e66f5"},
    "dark_css_variables": {"color-brand-primary": "#89b4fa", "color-brand-content": "#89b4fa"},
}
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True
