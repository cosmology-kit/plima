Installation
============

PLIMA requires Python 3.11 or newer, with test environments
configured for Python 3.11, 3.12, 3.13 and 3.14.

Install from PyPI:

.. code-block:: bash

   pip install plima

For optional tomography support through Binny:

.. code-block:: bash

   pip install "plima[tomography]"

To install the latest development version:

.. code-block:: bash

   pip install git+https://github.com/cosmology-kit/plima.git

Dependencies
------------

All required dependencies are installed automatically with PLIMA,
including the three cosmological backends.

PLIMA uses:

- NumPy (>= 1.23), SciPy and Astropy for numerical and scientific calculations.
- CCL (``pyccl``), CAMB (>= 2.0.4) and CLASS (``classy`` >= 3.4.5.0)
  for cosmological calculations.
- FAST-PT (``fast-pt``) for perturbation theory calculations.
- LFKit (``py-lfkit`` >= 1.3.0) for galaxy population modeling.
- Matplotlib and CMasher for plotting.

Binny (``pybinny``) is an optional dependency for tomography.
