.. _contributing:

Contributing
============

Contributions in any shape or form are appreciated.
Below are some minimal guidelines to get started.

Development of PLIMA is organised around the
`GitHub repository <https://github.com/cosmology-kit/plima>`__.

When submitting contributions, please write in clear and correct
English using full sentences. Be concise and avoid unnecessarily
formulaic descriptions.

Submitting bugs or code
-----------------------

Bug reports and feature requests can be submitted by
`opening an issue <https://github.com/cosmology-kit/plima/issues/new/choose>`__.

When reporting a bug, please include:

- The expected and actual behaviour.
- The PLIMA version and relevant environment details.
- A minimal reproducible example, where possible.

When requesting a feature, describe the proposed functionality
and its motivation.

Code contributions can be submitted by
`opening a pull request <https://github.com/cosmology-kit/plima/compare>`__.
Please describe what the contribution implements, why it is needed,
and reference any related issues.

New scientific models should include appropriate references,
documentation and numerical validation.

Development setup
-----------------

Clone the repository and install PLIMA in editable mode with
the development and documentation dependencies:

.. code-block:: bash

   git clone https://github.com/cosmology-kit/plima.git
   cd plima
   pip install -e ".[dev,docs]"

PLIMA uses `tox <https://tox.wiki>`__ to run its development
workflows locally.

Linting
-------

Code must comply with `PEP 8 <https://peps.python.org/pep-0008/>`__
and use `Google-style docstrings <https://google.github.io/styleguide/pyguide.html#s3.8-comments-and-docstrings>`__.

PLIMA uses `Ruff <https://docs.astral.sh/ruff/>`__ for linting:

.. code-block:: bash

   tox -e lint

To automatically address fixable linting errors:

.. code-block:: bash

   tox -e lint -- --fix

Testing
-------

Code contributions must include appropriate tests in the
``tests`` directory. Test docstrings should be concise,
single-line descriptions starting with "Tests that".

Run the test suite across the supported Python versions:

.. code-block:: bash

   tox -m test

To test against a specific Python version:

.. code-block:: bash

   tox -e py312

Slow tests and benchmarks are excluded from the default test suite.

Documentation
-------------

Documentation is written in
`reStructuredText <https://docutils.sourceforge.io/rst.html>`__
and built using `Sphinx <https://www.sphinx-doc.org/>`__.

To build the documentation:

.. code-block:: bash

   tox -e docs

The generated HTML documentation is placed in ``docs/_build/html``.
New documentation pages should be added to the appropriate
table of contents.

To run doctests, build and open the documentation on macOS:

.. code-block:: bash

   tox -e do

To build the documentation for the main branch and release tags:

.. code-block:: bash

   tox -e docs-releases
