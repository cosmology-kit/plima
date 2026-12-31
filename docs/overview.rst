Overview
========

PLIMA models galaxy intrinsic alignments through physical amplitude
parameterizations and their corresponding three-dimensional power
spectra.

Supported models
----------------

* Linear alignment (LA).
* Nonlinear linear alignment (NLA).
* Tidal alignment (TA).
* Tidal torquing (TT).
* Tidal alignment and tidal torquing (TATT).
* Full and windowed halo model prescriptions.

LA and NLA support constant, redshift-dependent, luminosity-dependent,
halo mass-dependent and galaxy population-dependent amplitudes.

Architecture
------------

PLIMA separates physical modelling from numerical calculations.

.. list-table::
   :header-rows: 1
   :widths: 25 75
   :class: plima-table

   * - Component
     - Responsibility
   * - ``models``
     - Physical amplitude parameterizations and model registration.
   * - ``backends``
     - Cosmological quantities and intrinsic alignment power spectra.
   * - ``utils``
     - Shared constants, coordinate conversions and numerical validation.
   * - ``style``
     - Color palettes, colormaps and plotting defaults.

The public interface provides two main entry points:

* :func:`plima.ia_amp` evaluates intrinsic alignment amplitudes.
* :func:`plima.ia_pk` computes intrinsic alignment power spectra.

Models are registered independently of the cosmological backend.
This allows physical parameterizations to be reused across CCL,
CAMB and CLASS.

Scope
-----

PLIMA focuses on intrinsic alignment modelling rather than complete
cosmological analysis pipelines. Luminosity functions and tomographic
galaxy distributions can be supplied through LFKit and Binny,
respectively.
