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

Luminosity function dependent alignment
---------------------------------------

In a magnitude-limited survey, the observed galaxy population
changes with redshift. Both the fraction of red galaxies and their
luminosity distribution depend on the survey selection and the
evolution of the underlying galaxy population.

The luminosity function dependent alignment prescription of
:cite:t:`krause2016` accounts for these effects by combining
luminosity-dependent alignment, galaxy population fractions and
redshift evolution.

Let :math:`\phi_{\mathrm{red}}(M,z)` and
:math:`\phi_{\mathrm{tot}}(M,z)` denote the luminosity functions
of red galaxies and the full galaxy population, respectively.
The red galaxy fraction is

.. math::

   f_{\mathrm{red}}(z)=
   \frac{
       \int_{M_{\mathrm{bright}}}^{M_{\mathrm{faint}}(z)}
       \phi_{\mathrm{red}}(M,z)\,\mathrm{d}M
   }{
       \int_{M_{\mathrm{bright}}}^{M_{\mathrm{faint}}(z)}
       \phi_{\mathrm{tot}}(M,z)\,\mathrm{d}M
   }.

The faint absolute magnitude limit depends on redshift, survey
depth and the adopted photometric corrections.

Assuming a power-law luminosity dependence, the mean alignment
weight of the red galaxy population is

.. math::

   W_{\mathrm{red}}(z)=
   \frac{
       \int_{M_{\mathrm{bright}}}^{M_{\mathrm{faint}}(z)}
       \phi_{\mathrm{red}}(M,z)
       \left(\frac{L(M)}{L_0}\right)^\beta
       \,\mathrm{d}M
   }{
       \int_{M_{\mathrm{bright}}}^{M_{\mathrm{faint}}(z)}
       \phi_{\mathrm{red}}(M,z)\,\mathrm{d}M
   },

where the luminosity ratio can be expressed in terms of absolute
magnitudes as

.. math::

   \frac{L(M)}{L_0}=10^{-0.4(M-M_0)}.

The effective alignment amplitude of the full galaxy sample is

.. math::

   A_{\mathrm{eff}}(z)=
   A_0 f_{\mathrm{red}}(z) W_{\mathrm{red}}(z)
   \left(\frac{1+z}{1+z_{\mathrm{low}}}\right)^{\eta_{\mathrm{low}}}
   R_{\mathrm{high}}(z),

with an additional high-redshift evolution term

.. math::

   R_{\mathrm{high}}(z)=
   \begin{cases}
       1, & z\leq z_{\mathrm{high}},\\
       \left(\frac{1+z}{1+z_{\mathrm{high}}}\right)^{
           \eta_{\mathrm{high}}
       }, & z>z_{\mathrm{high}}.
   \end{cases}

Here, :math:`A_0` controls the overall alignment normalization,
:math:`\beta` controls the luminosity dependence,
:math:`\eta_{\mathrm{low}}` describes the baseline redshift
evolution, and :math:`\eta_{\mathrm{high}}` introduces additional
evolution above :math:`z_{\mathrm{high}}`.

The baseline redshift evolution applies at all redshifts.
The high-redshift term modifies this evolution continuously
above its pivot. The default pivot redshifts in PLIMA are
:math:`z_{\mathrm{low}}=0.30` and
:math:`z_{\mathrm{high}}=0.75`.

This prescription assumes that blue galaxies do not contribute
to the intrinsic alignment signal. Their presence dilutes the
effective alignment amplitude through the red galaxy fraction.

The amplitude is implemented in :func:`plima.ia_lumfunc_amp`
and is available through the ``la_lumfunc`` and ``nla_lumfunc``
models. LFKit provides the luminosity function integration,
population fractions and luminosity-weighted averages.

Joint modelling with redshift distributions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:cite:t:`sarcevic2025jmas` extends this framework by using a
shared luminosity function to model both intrinsic alignment
and the redshift distribution of a magnitude-limited sample.

For a purely magnitude-limited selection, the redshift
distribution is proportional to

.. math::

   \frac{\mathrm{d}N}{\mathrm{d}z\,\mathrm{d}\Omega}
   =
   \frac{\mathrm{d}V_{\mathrm{c}}}
        {\mathrm{d}z\,\mathrm{d}\Omega}
   \int_{M_{\mathrm{bright}}}^{M_{\mathrm{faint}}(z)}
   \phi_{\mathrm{tot}}(M,z)\,\mathrm{d}M,

where :math:`V_{\mathrm{c}}` is the comoving volume and
:math:`\Omega` denotes solid angle.

The same luminosity function parameters therefore determine
the abundance and composition of the source sample, its
redshift distribution and its effective alignment amplitude.
This introduces a physical connection between two systematic
effects that are conventionally modelled independently.

PLIMA provides the intrinsic alignment component of this
framework, while LFKit provides the luminosity function
quantities required by both models.

See :doc:`../examples/populations` for an illustration using
LSST Y1 and Y10 galaxy populations.

Applicability
-------------

LA and NLA provide computationally inexpensive baseline models
for cosmological analyses. Their accuracy depends on the galaxy
sample, redshift range and spatial scales considered.

Neither prescription explicitly describes quadratic tidal
responses, intrinsic B-modes or small-scale satellite alignments.
These require more general modelling approaches.
