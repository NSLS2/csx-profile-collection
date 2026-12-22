"""Sphinx configuration for the CSX beamline guide and package reference."""

import sys
from importlib.metadata import version as _version
from pathlib import Path

# autodoc2 imports its docstring parser by module name.
sys.path.insert(0, str(Path(__file__).resolve().parent / "_ext"))

project = "csx-tools"
copyright = "2021-2026, Brookhaven National Laboratory"
author = "Brookhaven National Laboratory"
release = _version("csx-tools")
version = ".".join(release.split(".")[:2])

extensions = [
    "myst_parser",
    "autodoc2",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinxcontrib.mermaid",
]

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
# autodoc2 always writes api/index.rst, even with the myst render plugin
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}

myst_heading_anchors = 4
myst_enable_extensions = [
    "attrs_inline",
    "colon_fence",
    "strikethrough",
    "deflist",
    "fieldlist",
    "tasklist",
    "dollarmath",
    "linkify",
]
# Bare ```mermaid fences render in both Sphinx and editor Markdown previews
myst_fence_as_directive = ["mermaid"]

suppress_warnings = [
    "myst.strikethrough",  # only relevant if building non-html docs
]

# API reference is generated into docs/api/ by static analysis of the source.
autodoc2_packages = [
    {
        "path": "../src/csx_tools",
        "exclude_files": ["_version.py"],
    },
]
autodoc2_output_dir = "api"
autodoc2_render_plugin = "myst"
autodoc2_docstring_parser_regexes = [(r".*", "numpy_docstring")]
autodoc2_hidden_objects = {"private", "dunder", "inherited"}
python_maximum_signature_line_length = 88

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
}

html_theme = "pydata_sphinx_theme"
html_title = "CSX beamline guide"
html_theme_options = {
    "github_url": "https://github.com/NSLS2/csx-profile-collection",
    "use_edit_page_button": True,
}
# Source location for the "Edit on GitHub" button
html_context = {
    "github_user": "NSLS2",
    "github_repo": "csx-profile-collection",
    "github_version": "main",
    "doc_path": "docs",
}


def _hide_edit_button_on_api_pages(app, pagename, templatename, context, doctree):
    # API pages are generated; they have no Markdown source on GitHub to edit.
    if pagename.startswith("api/"):
        context["theme_use_edit_page_button"] = False


def setup(app):
    """Register project-specific Sphinx event handlers."""
    # Run before the theme decides which secondary sidebar items to render
    app.connect("html-page-context", _hide_edit_button_on_api_pages, priority=400)
