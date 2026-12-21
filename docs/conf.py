"""Sphinx configuration for the CSX beamline guide and package reference."""

from importlib.metadata import version as _version

project = "csx-tools"
copyright = "2021-2026, Brookhaven National Laboratory"
author = "Brookhaven National Laboratory"
release = _version("csx-tools")
version = ".".join(release.split(".")[:2])

extensions = [
    "myst_parser",
    "autodoc2",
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
# The profiles are not a package (no __init__.py); they are documented by hand
# in docs/profiles/.
autodoc2_packages = [
    {
        "path": "../src/csx_tools",
        "exclude_files": ["_version.py"],
    },
]
autodoc2_output_dir = "api"
autodoc2_render_plugin = "myst"

repository_url = "https://github.com/NSLS2/csx-profile-collection"
html_theme = "shibuya"
html_title = "CSX beamline guide"
html_theme_options = {
    "accent_color": "blue",
    "github_url": repository_url,
    "show_ai_links": False,
}
html_context = {
    "source_edit_template": repository_url + "/edit/main/docs/{}",
}
# API pages are generated; there is no corresponding Markdown file to edit on GitHub.
html_sidebars = {"api/**": ["sidebars/localtoc.html"]}
