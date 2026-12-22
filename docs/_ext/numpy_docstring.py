"""Docutils parser for autodoc2's NumPy-style docstrings."""

from docutils import nodes
from docutils.parsers.rst import Parser as RstParser
from sphinx.ext.napoleon.docstring import NumpyDocstring


class Parser(RstParser):
    """Convert NumPy sections to reStructuredText fields before parsing."""

    def parse(self, inputstring: str, document: nodes.document) -> None:
        super().parse(str(NumpyDocstring(inputstring)), document)
