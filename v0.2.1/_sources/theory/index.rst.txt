Theory
======

Intrinsic alignments
--------------------

Weak gravitational lensing is a powerful probe of cosmology,
sensitive to both the geometry of the Universe and the growth
of large-scale structure. Gravitational deflections of light by
the intervening matter distribution coherently distort the
apparent shapes of distant galaxies.

If galaxy orientations were intrinsically random, averaging over
a sufficiently large population of galaxies would suppress their
intrinsic shape contributions, allowing the underlying gravitational
shear signal to be recovered statistically.

However, galaxy orientations are not entirely random. The
gravitational tidal fields of the large-scale structure influence
galaxy formation, angular momentum and subsequent evolution,
producing statistical correlations between galaxy shapes and
their surrounding matter distribution.

These intrinsic alignments introduce additional correlations into
the observed galaxy shape field that cannot be removed simply
by averaging over more galaxies. Without appropriate modelling,
these correlations contaminate weak gravitational lensing
measurements and can bias cosmological parameter inference.

At leading order, the observed galaxy ellipticity can be written as

.. math::

   \epsilon^{\mathrm{obs}} \simeq
   \gamma^{\mathrm{G}}+\epsilon^{\mathrm{I}},

where :math:`\gamma^{\mathrm{G}}` is the gravitational shear and
:math:`\epsilon^{\mathrm{I}}` is the intrinsic ellipticity.

The observed angular shape power spectrum consequently contains

.. math::

   C_\ell^{\mathrm{obs}} =
   C_\ell^{\mathrm{GG}}
   +C_\ell^{\mathrm{GI}}
   +C_\ell^{\mathrm{IG}}
   +C_\ell^{\mathrm{II}},

where GG describes gravitational lensing, GI and IG describe
correlations between gravitational shear and intrinsic shapes,
and II describes correlations between intrinsic shapes.

Although intrinsic alignments are often treated as a contaminant
of weak lensing, they also provide an independent probe of the tidal
field, galaxy evolution and cosmology.

Modelling approaches
--------------------

Different physical mechanisms and spatial scales motivate different
intrinsic alignment prescriptions. Linear tidal response models
provide a simple description on large scales, perturbative models
include higher-order tidal contributions, and halo models describe
alignments associated with central and satellite galaxies.

PLIMA implements these approaches through the three-dimensional
matter-intrinsic and intrinsic-intrinsic power spectra. Their
projection into angular observables is left to downstream
cosmological analysis tools.

.. toctree::
   :maxdepth: 1

   alignment
   tatt
   halo

Recommended reading
-------------------

* :cite:t:`lamman2024`: a practical guide to intrinsic alignments
  notation, estimators and modelling formalisms.
* :cite:t:`chisari2025`: a comprehensive modern review of theoretical,
  observational and simulation developments.
* :cite:t:`joachimi2015`: an overview of galaxy alignments.
* :cite:t:`kiessling2015`: theoretical models and simulations.
* :cite:t:`kirk2015`: observational constraints and cosmological impact.
* :cite:t:`troxel2015`: intrinsic alignments in weak gravitational
  lensing and precision cosmology.
