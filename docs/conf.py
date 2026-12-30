"""Sphinx configuration for the PLIMA documentation."""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
from sphinx.application import Sphinx

from plima import style

matplotlib.use("Agg")

warnings.filterwarnings(
    "ignore",
    category=SyntaxWarning,
    module=r"colorspacious\.comparison",
)


# -----------------------------------------------------------------------------
# PLIMA palette
# -----------------------------------------------------------------------------

PLIMA_PURPLE, PLIMA_BLUE, PLIMA_TEAL, PLIMA_MINT, PLIMA_GREEN = style.palette

PLIMA_DARK_PURPLE = style.pastelize(PLIMA_PURPLE, 0.25)
PLIMA_DARK_BLUE = style.pastelize(PLIMA_BLUE, 0.25)
PLIMA_DARK_TEAL = style.pastelize(PLIMA_TEAL, 0.25)
PLIMA_DARK_MINT = style.pastelize(PLIMA_MINT, 0.25)
PLIMA_DARK_GREEN = style.pastelize(PLIMA_GREEN, 0.25)

PLIMA_THEME_COLORS = {
    "purple": (PLIMA_PURPLE, PLIMA_DARK_PURPLE),
    "blue": (PLIMA_BLUE, PLIMA_DARK_BLUE),
    "teal": (PLIMA_TEAL, PLIMA_DARK_TEAL),
    "mint": (PLIMA_MINT, PLIMA_DARK_MINT),
    "green": (PLIMA_GREEN, PLIMA_DARK_GREEN),
}


def write_plima_palette_css(
    app: Sphinx,
    exception: Exception | None,
) -> None:
    """Generate the documentation CSS palette from PLIMA colors."""
    if exception is not None or app.builder.format != "html":
        return

    css = ":root {\n"
    css += "  color-scheme: light dark;\n"
    css += "\n".join(
        f"  --plima-{name}: light-dark({', '.join(colors)});"
        for name, colors in PLIMA_THEME_COLORS.items()
    )
    css += "\n}\n"

    css += (
        "[data-theme='light'] {\n"
        "  color-scheme: light;\n"
        "}\n"
        "[data-theme='dark'] {\n"
        "  color-scheme: dark;\n"
        "}\n"
    )

    output = Path(app.outdir) / "_static" / "plima-palette.css"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(css, encoding="utf-8")


def setup(app: Sphinx) -> None:
    """Register the generated PLIMA palette."""
    app.connect("build-finished", write_plima_palette_css)


# -----------------------------------------------------------------------------
# Project information
# -----------------------------------------------------------------------------

project = "PLIMA"
author = "Nikolina Šarčević"
copyright = "2026, Nikolina Šarčević"

html_title = "PLIMA Documentation"


# -----------------------------------------------------------------------------
# General configuration
# -----------------------------------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.doctest",
    "sphinx.ext.githubpages",
    "sphinx.ext.mathjax",
    "sphinx_design",
    "sphinxcontrib.bibtex",
    "sphinx_multiversion",
    "sphinx_copybutton",
    "matplotlib.sphinxext.plot_directive",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]


# -----------------------------------------------------------------------------
# Autodoc / autosummary
# -----------------------------------------------------------------------------

autosummary_generate = True
autodoc_typehints = "description"

napoleon_google_docstring = True
napoleon_numpy_docstring = False

autoclass_content = "both"

autodoc_default_options = {
    "members": True,
}


# -----------------------------------------------------------------------------
# Doctest configuration
# -----------------------------------------------------------------------------

doctest_global_setup = r"""
import numpy as np
np.set_printoptions(precision=12, suppress=True)
"""


# -----------------------------------------------------------------------------
# Matplotlib plot directive
# -----------------------------------------------------------------------------

plot_basedir = str(Path(__file__).resolve().parent)
plot_formats = [("png", style.DPI)]
plot_html_show_source_link = False
plot_html_show_formats = False

plot_pre_code = """
import matplotlib
matplotlib.use("Agg")

import numpy as np
import matplotlib.pyplot as plt
"""

plot_rcparams = style.rcparams.copy()


# -----------------------------------------------------------------------------
# Copybutton configuration
# -----------------------------------------------------------------------------

copybutton_prompt_text = r">>> |\.\.\. "
copybutton_prompt_is_regexp = True
copybutton_copy_empty_lines = False


# -----------------------------------------------------------------------------
# Sidebar layout
# -----------------------------------------------------------------------------

html_sidebars = {
    "**": [
        "sidebar/brand.html",
        "sidebar/search.html",
        "sidebar/variant-selector.html",
        "sidebar/scroll-start.html",
        "sidebar/navigation.html",
        "sidebar/scroll-end.html",
    ],
}


# -----------------------------------------------------------------------------
# Sphinx multiversion
# -----------------------------------------------------------------------------

smv_tag_whitelist = r"^v\d+\.\d+\.\d+$"
smv_branch_whitelist = r"^main$"
smv_remote_whitelist = r"^origin$"
smv_released_pattern = r"^refs/tags/v\d+\.\d+\.\d+$"
smv_outputdir_format = "{ref.name}"
smv_site_url = "https://cosmology-kit.github.io/plima/"


# -----------------------------------------------------------------------------
# HTML output
# -----------------------------------------------------------------------------

html_baseurl = "https://cosmology-kit.github.io/plima/"
html_theme = "furo"
html_favicon = "_static/plima_icon.svg"
html_permalinks_icon = "<span>#</span>"

html_theme_options = {
    "source_repository": "https://github.com/cosmology-kit/plima/",
    "source_branch": "main",
    "source_directory": "docs/",
    "light_logo": "plima_icon.svg",
    "dark_logo": "plima_icon.svg",
    "sidebar_hide_name": False,
    "footer_icons": [
        {
            "name": "GitHub",
            "url": "https://github.com/cosmology-kit/plima",
            "html": """
                <svg stroke="currentColor" fill="currentColor"
                     stroke-width="0" viewBox="0 0 16 16">
                    <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54
                    2.29 6.53 5.47 7.59.4.07.55-.17.55-.38
                    0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94
                    -.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53
                    .63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66
                    .07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95
                    0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12
                    0 0 .67-.21 2.2.82A7.65 7.65 0 0 1 8 3.87
                    c.68 0 1.36.09 2 .26 1.53-1.04 2.2-.82 2.2-.82
                    .44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15
                    0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48
                    0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38
                    A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z">
                    </path>
                </svg>
            """,
            "class": "",
        },
    ],
    "light_css_variables": {
        "color-brand-primary": PLIMA_PURPLE,
        "color-brand-content": PLIMA_PURPLE,
        "color-link": PLIMA_PURPLE,
        "color-link--hover": PLIMA_TEAL,
        "color-link--visited": PLIMA_PURPLE,
    },
    "dark_css_variables": {
        "color-brand-primary": PLIMA_DARK_PURPLE,
        "color-brand-content": PLIMA_DARK_PURPLE,
        "color-link": PLIMA_DARK_PURPLE,
        "color-link--hover": PLIMA_DARK_TEAL,
        "color-link--visited": PLIMA_DARK_PURPLE,
    },
}

html_static_path = ["_static"]

html_css_files = [
    "plima-palette.css",
    "plima.css",
]

# Scientific references
bibtex_bibfiles = ["references.bib"]
bibtex_reference_style = "plima"
bibtex_default_style = "plima"

from pybtex.plugin import register_plugin
from pybtex.style.formatting.plain import Style
from pybtex.style.template import tag


class BibliographyStyle(Style):
    """Bibliography with emphasized paper titles."""

    def format_title(self, e, which_field, as_sentence=True):
        """Format paper titles in bold."""
        return tag("strong")[
            super().format_title(e, which_field, as_sentence)
        ]


register_plugin(
    "pybtex.style.formatting",
    "plima",
    BibliographyStyle,
)


from sphinxcontrib.bibtex.plugin import (
    register_plugin as register_reference_plugin,
)
from sphinxcontrib.bibtex.style.referencing import (
    BracketStyle,
    GroupReferenceStyle,
)
from sphinxcontrib.bibtex.style.referencing.author_year import (
    AuthorYearReferenceStyle,
)
from sphinxcontrib.bibtex.style.referencing.basic_author_year import (
    BasicAuthorYearTextualReferenceStyle,
)
from sphinxcontrib.bibtex.style.template import (
    join,
    join2,
    post_text,
    pre_text,
    reference,
    year,
)


class TextualReferenceStyle(BasicAuthorYearTextualReferenceStyle):
    """Textual citations with fully linked author and year."""

    def inner(self, role_name):
        """Format a fully linked textual citation."""
        return reference[
            join(sep=self.text_reference_sep)[
                self.person.author_or_editor_or_title(
                    full="s" in role_name
                ),
                join[
                    self.bracket.left,
                    join2(
                        sep1=self.pre_text_sep,
                        sep2=self.post_text_sep,
                    )[
                        pre_text,
                        year,
                        post_text,
                    ],
                    self.bracket.right,
                ],
            ]
        ]


class ReferenceStyle(AuthorYearReferenceStyle):
    """Author-year citations with fully linked textual references."""

    def __post_init__(self):
        """Replace the default textual citation style."""
        super().__post_init__()

        for i, style in enumerate(self.styles):
            if isinstance(style, BasicAuthorYearTextualReferenceStyle):
                self.styles[i] = TextualReferenceStyle(
                    bracket=BracketStyle(left="(", right=")"),
                    person=style.person,
                    text_reference_sep=style.text_reference_sep,
                    pre_text_sep=style.pre_text_sep,
                    post_text_sep=style.post_text_sep,
                )

        GroupReferenceStyle.__post_init__(self)


register_reference_plugin(
    "sphinxcontrib.bibtex.style.referencing",
    "plima",
    ReferenceStyle,
)

# Display plot source code in collapsed dropdowns.
from matplotlib.sphinxext.plot_directive import TEMPLATE

plot_template = TEMPLATE.replace("{{ source_code }}", "") + """
{% if source_code %}

.. dropdown:: Python example
   :icon: code

{{ source_code | indent(3, true) }}

{% endif %}
"""
