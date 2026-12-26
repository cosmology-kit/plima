LA and NLA
==========

Physical motivation
-------------------

The linear alignment (LA) model assumes that galaxy shapes respond
linearly to the gravitational tidal field
:cite:p:`catelan2001,hirata2004`. It is motivated by the tendency
of pressure-supported galaxies to align with their surrounding
large-scale gravitational environment.

The nonlinear linear alignment (NLA) model extends this prescription
by replacing the linear matter power spectrum with the nonlinear
matter power spectrum :cite:p:`bridle2007`.

NLA retains the linear tidal response of LA. It does not introduce
explicit quadratic tidal operators or a physical description of
galaxy alignments inside individual halos.

Power spectra
-------------

Both models use the normalized alignment response

.. math::

   F(z)=-A(z)
   \frac{C_1\rho_{\mathrm{crit},0}\Omega_{\mathrm{m}}}{D(z)},

where :math:`A(z)` is the effective alignment amplitude and
:math:`D(z)` is the normalized linear growth factor.

The corresponding power spectra are

.. math::

   P_{\delta I}(k,z)&=F(z)P_{\delta\delta}(k,z),\\
   P_{II}(k,z)&=F^2(z)P_{\delta\delta}(k,z).

LA uses linear matter power, while NLA uses nonlinear matter power.
Positive alignment amplitudes produce a negative matter-intrinsic
cross-spectrum under this convention.

Galaxy-dependent amplitudes
---------------------------

Intrinsic alignment strength depends on galaxy properties and
sample selection. A single constant amplitude may therefore be
insufficient to describe heterogeneous galaxy populations or
samples spanning a broad redshift range.

PLIMA separates these amplitude parameterizations from the matter
power spectrum prescription. Every amplitude model below is
available for both LA and NLA.

.. list-table::
   :header-rows: 1
   :widths: 30 70
   :class: plima-table

   * - Function
     - Description
   * - :func:`plima.ia_const_amp`
     - Constant alignment amplitude.
   * - :func:`plima.ia_z_amp`
     - Linear evolution with scale factor relative to a pivot.
   * - :func:`plima.ia_z_powlaw_amp`
     - Power-law redshift evolution.
   * - :func:`plima.ia_lum_amp`
     - Power-law luminosity and redshift dependence.
   * - :func:`plima.ia_lum_broken_amp`
     - Continuous broken luminosity power law, allowing different
       alignment trends for faint and bright galaxies.
   * - :func:`plima.ia_mass_amp`
     - Halo mass dependence with optional red galaxy weighting.
   * - :func:`plima.ia_mass_z_amp`
     - Halo mass dependence with redshift-dependent normalization
       and mass exponent.
   * - :func:`plima.ia_lumfunc_amp`
     - Effective amplitude incorporating luminosity function
       weighting, red galaxy fractions and redshift evolution.
   * - :func:`plima.ia_pop_amp`
     - Effective amplitude of multiple galaxy populations.

A commonly used luminosity and redshift parameterization is
:cite:p:`joachimi2011`

.. math::

   A(L,z)=A_0
   \left(\frac{L}{L_0}\right)^\beta
   \left(\frac{1+z}{1+z_{\mathrm{p}}}\right)^\eta,

where the luminosity and redshift exponents control the
dependence on galaxy brightness and cosmic time.

Population-dependent prescriptions allow these relations to be
extended to mixed galaxy samples. Luminosity function weights
and population fractions are supplied externally, for example
using LFKit.

The mixed population prescription assumes deterministic alignment
responses to a common tidal field. It does not include stochastic
shape correlations or independent satellite alignment contributions.

Applicability
-------------

LA and NLA provide computationally inexpensive baseline models
for cosmological analyses. Their accuracy depends on the galaxy
sample, redshift range and spatial scales considered.

Neither prescription explicitly describes quadratic tidal
responses, intrinsic B-modes or small-scale satellite alignments.
These require more general modelling approaches.
