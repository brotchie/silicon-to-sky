"""Deterministic offline results synthesizer and crisp light-mode static site generator."""

from .aggregate import synthesize_results
from .site import render_light_docs_html

__all__ = ["render_light_docs_html", "synthesize_results"]
