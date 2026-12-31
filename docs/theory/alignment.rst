LA and NLA
==========

Linear and nonlinear alignment
------------------------------

The linear alignment (LA) model describes galaxy shapes as a
linear response to the gravitational tidal field
:cite:p:`catelan2001,hirata2004`. The nonlinear linear alignment
(NLA) model extends this prescription by replacing the linear
matter power spectrum with the nonlinear matter power spectrum
:cite:p:`bridle2007`.

Both models use the same alignment response

.. math::

   F(z) = -A(z)
   \frac{C_1\rho_{\mathrm{crit},0}\Omega_{\mathrm{m}}}{D(z)},

where :math:`z` is redshift, :math:`A(z)` is the effective
alignment amplitude, :math:`C_1` is the conventional alignment
normalization, :math:`\rho_{\mathrm{crit},0}` is the present-day
critical density, :math:`\Omega_{\mathrm{m}}` is the present-day
matter density fraction, and :math:`D(z)` is the linear growth
factor normalized to unity at :math:`z=0`.

The matter-intrinsic and intrinsic-intrinsic power spectra are

.. math::

   P_{\delta I}(k,z) &= F(z)P_{\delta\delta}(k,z),\\
   P_{II}(k,z) &= F^2(z)P_{\delta\delta}(k,z).

Here, :math:`k` is the comoving wavenumber,
:math:`P_{\delta\delta}` is the matter power spectrum,
:math:`P_{\delta I}` is the matter-intrinsic cross-spectrum,
and :math:`P_{II}` is the intrinsic-intrinsic auto-spectrum.

The distinction between LA and NLA is therefore entirely in
the matter power spectrum:

.. math::

   P_{\delta\delta}(k,z) =
   \begin{cases}
       P_{\mathrm{lin}}(k,z), & \mathrm{LA},\\
       P_{\mathrm{nl}}(k,z), & \mathrm{NLA}.
   \end{cases}

Here, :math:`P_{\mathrm{lin}}` and :math:`P_{\mathrm{nl}}`
denote the linear and nonlinear matter power spectra,
respectively.

Under this convention, positive alignment amplitudes produce
a negative matter-intrinsic cross-spectrum.

PLIMA separates the alignment amplitude from the matter power
spectrum prescription. All amplitude models described below
are available for both LA and NLA.

Constant amplitude
------------------

The simplest prescription assumes a constant alignment amplitude,

.. math::

   A(z) = A_0.

Here, :math:`A_0` is the constant, dimensionless alignment
amplitude.

Although the amplitude is constant, the alignment response
retains its cosmological and redshift dependence through
the matter density and linear growth factor.

Implemented in :func:`plima.ia_const_amp`.

Models: ``la``, ``nla``.

Redshift dependence
-------------------

Galaxy alignments may evolve with cosmic time. PLIMA provides
two parameterizations of this evolution.

Linear scale factor dependence
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The alignment amplitude evolves linearly with the scale factor,

.. math::

   A(z) = A_0 + B
   \left(\frac{a(z)}{a_{\mathrm{p}}}-1\right),

where :math:`a(z)=(1+z)^{-1}` is the scale factor,
:math:`a_{\mathrm{p}}=(1+z_{\mathrm{p}})^{-1}` is the scale
factor at the pivot redshift :math:`z_{\mathrm{p}}`,
:math:`A_0` is the amplitude at the pivot, and :math:`B`
controls the linear scale factor dependence.

Implemented in :func:`plima.ia_z_amp`.

Models: ``la_z``, ``nla_z``.

Power-law redshift dependence
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An alternative prescription describes redshift evolution
through a power law,

.. math::

   A(z) = A_0
   \left(\frac{1+z}{1+z_{\mathrm{p}}}\right)^\eta,

where :math:`A_0` is the amplitude at the pivot redshift
:math:`z_{\mathrm{p}}` and :math:`\eta` is the redshift
power-law exponent :cite:p:`joachimi2011`.

Implemented in :func:`plima.ia_z_powlaw_amp`.

Models: ``la_z_powlaw``, ``nla_z_powlaw``.

Luminosity dependence
---------------------

Galaxy luminosity is an observable tracer of galaxy properties
that can influence alignment strength. Luminosity-dependent
prescriptions account for differences between faint and bright
galaxy populations.

Power-law luminosity dependence
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The luminosity and redshift dependence can be combined as
:cite:p:`joachimi2011`

.. math::

   A(L,z) = A_0
   \left(\frac{L}{L_0}\right)^\beta
   \left(\frac{1+z}{1+z_{\mathrm{p}}}\right)^\eta,

where :math:`L` is the galaxy luminosity, :math:`L_0` is
the reference luminosity, and :math:`\beta` is the luminosity
power-law exponent. The normalization :math:`A_0` is the
amplitude at the reference luminosity and pivot redshift.

The luminosity ratio can also be expressed in terms of
absolute magnitudes,

.. math::

   \frac{L}{L_0} = 10^{-0.4(M-M_0)}.

Here, :math:`M` and :math:`M_0` are the absolute magnitudes
corresponding to :math:`L` and :math:`L_0`, respectively.

Implemented in :func:`plima.ia_lum_amp`.

Models: ``la_lum``, ``nla_lum``.

Broken luminosity power law
~~~~~~~~~~~~~~~~~~~~~~~~~~~

A single power law need not describe alignment strength across
the full luminosity range. A continuous broken power law allows
different slopes below and above a characteristic luminosity,

.. math::

   A(L,z) = A_0
   \left(\frac{1+z}{1+z_{\mathrm{p}}}\right)^\eta
   \begin{cases}
       \left(\frac{L}{L_{\mathrm{b}}}\right)^{\beta_{\mathrm{low}}},
       & L < L_{\mathrm{b}},\\
       \left(\frac{L}{L_{\mathrm{b}}}\right)^{\beta_{\mathrm{high}}},
       & L \geq L_{\mathrm{b}}.
   \end{cases}

Here, :math:`L_{\mathrm{b}}` is the break luminosity,
:math:`\beta_{\mathrm{low}}` and :math:`\beta_{\mathrm{high}}`
are the luminosity power-law exponents below and above the
break, respectively, and :math:`A_0` is the amplitude at
the break and pivot redshift.

Implemented in :func:`plima.ia_lum_broken_amp`.

Models: ``la_lum_broken``, ``nla_lum_broken``.

Halo mass dependence
--------------------

The strength of galaxy alignments may depend on the mass of
the host dark matter halo. These prescriptions introduce halo
mass dependence into the LA and NLA amplitudes without
explicitly modelling one-halo alignment correlations.

Power-law mass dependence
~~~~~~~~~~~~~~~~~~~~~~~~~

The alignment amplitude is parameterized as

.. math::

   A(M_{\mathrm{h}}) =
   A_0 f_{\mathrm{red}}
   \left(\frac{M_{\mathrm{h}}}{M_{\mathrm{p}}}\right)^\beta,

where :math:`M_{\mathrm{h}}` is the host halo mass,
:math:`M_{\mathrm{p}}` is the pivot halo mass,
:math:`A_0` is the amplitude of the red galaxy population
at the pivot mass, and :math:`\beta` is the halo mass
power-law exponent.

The optional red galaxy fraction :math:`f_{\mathrm{red}}`
accounts for dilution by an unaligned blue galaxy population.

Implemented in :func:`plima.ia_mass_amp`.

Models: ``la_m``, ``nla_m``.

Mass and redshift dependence
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Both the normalization and mass dependence may evolve with
redshift,

.. math::

   A(M_{\mathrm{h}},z) =
   f_{\mathrm{red}}(z)\,\alpha(z)
   \left(\frac{M_{\mathrm{h}}}{M_{\mathrm{p}}}\right)^{\beta(z)},

where :math:`\alpha(z)` is the redshift-dependent amplitude
normalization, :math:`\beta(z)` is the redshift-dependent
mass exponent, and :math:`f_{\mathrm{red}}(z)` is the red
galaxy fraction.

Both the normalization and exponent follow quadratic
redshift evolution,

.. math::

   \alpha(z) &= \alpha_0+\alpha_1z+\alpha_2z^2,\\
   \beta(z) &= \beta_0+\beta_1z+\beta_2z^2.

The coefficients :math:`\alpha_0`, :math:`\alpha_1` and
:math:`\alpha_2` control the constant, linear and quadratic
terms of the amplitude normalization, while
:math:`\beta_0`, :math:`\beta_1` and :math:`\beta_2`
control the corresponding terms of the mass exponent.

This prescription allows the alignment strength and its
dependence on halo mass to evolve independently.

Implemented in :func:`plima.ia_mass_z_amp`.

Models: ``la_m_z``, ``nla_m_z``.

See :doc:`../examples/populations/mass_dependence` for applications to
galaxy populations with different host halo mass distributions.

Luminosity function dependence
------------------------------

In a magnitude-limited survey, the luminosity distribution
and composition of the observed galaxy population evolve
with redshift. The luminosity function dependent prescription
of :cite:t:`krause2016` accounts for these effects through
a population-averaged alignment amplitude.

Let :math:`\phi_{\mathrm{red}}(M,z)` and
:math:`\phi_{\mathrm{tot}}(M,z)` denote the luminosity
functions of red galaxies and the full galaxy population,
respectively, expressed per unit absolute magnitude.

For a sample with bright and faint absolute magnitude limits
:math:`M_{\mathrm{bright}}` and :math:`M_{\mathrm{faint}}(z)`,
respectively, the red galaxy fraction is

.. math::

   f_{\mathrm{red}}(z) =
   \frac{\int \phi_{\mathrm{red}}(M,z)\,\mathrm{d}M}
        {\int \phi_{\mathrm{tot}}(M,z)\,\mathrm{d}M},

and the luminosity-weighted alignment contribution is

.. math::

   W_{\mathrm{red}}(z) =
   \frac{
       \int \phi_{\mathrm{red}}(M,z)
       \left(\frac{L(M)}{L_0}\right)^\beta\,\mathrm{d}M
   }{
       \int \phi_{\mathrm{red}}(M,z)\,\mathrm{d}M
   }.

Here, :math:`W_{\mathrm{red}}(z)` is the mean luminosity
weight of the selected red galaxy population. All integrals
are evaluated between the bright and faint magnitude limits.

The effective alignment amplitude is

.. math::

   A_{\mathrm{eff}}(z) =
   A_0 f_{\mathrm{red}}(z) W_{\mathrm{red}}(z)
   \left(\frac{1+z}{1+z_{\mathrm{low}}}\right)^{\eta_{\mathrm{low}}}
   R_{\mathrm{high}}(z),

where :math:`A_0` is the overall alignment normalization,
:math:`\eta_{\mathrm{low}}` is the baseline redshift exponent,
and :math:`z_{\mathrm{low}}` is its pivot redshift.
The additional high-redshift evolution factor is

.. math::

   R_{\mathrm{high}}(z) =
   \begin{cases}
       1, & z\leq z_{\mathrm{high}},\\
       \left(\frac{1+z}{1+z_{\mathrm{high}}}\right)^{
           \eta_{\mathrm{high}}
       }, & z>z_{\mathrm{high}}.
   \end{cases}

Here, :math:`z_{\mathrm{high}}` is the redshift above which
the additional evolution is applied, and
:math:`\eta_{\mathrm{high}}` is its power-law exponent.

The baseline redshift evolution applies at all redshifts,
while the additional high-redshift term modifies the evolution
above its pivot. The default pivots are
:math:`z_{\mathrm{low}}=0.30` and
:math:`z_{\mathrm{high}}=0.75`.

PLIMA evaluates the alignment amplitude from externally
supplied red galaxy fractions and luminosity-weighted averages.
These quantities can be computed using LFKit.

A shared luminosity function can also be used to jointly model
intrinsic alignments and galaxy redshift distributions,
as demonstrated by :cite:t:`sarcevic2025jmas`. This connects
the alignment amplitude to the abundance, composition and
redshift distribution of the observed galaxy population.

Implemented in :func:`plima.ia_lumfunc_amp`.

Models: ``la_lumfunc``, ``nla_lumfunc``.

See :doc:`../examples/populations/luminosity_dependence` for applications to
magnitude-limited galaxy samples.

Mixed galaxy populations
------------------------

A galaxy sample may contain several populations with different
alignment strengths, luminosities, morphologies or host halo
masses.

For populations responding deterministically to the same
tidal field, the effective alignment amplitude is

.. math::

   A_{\mathrm{eff}}(z) =
   \sum_i f_i(z) A_i(z),

where the index :math:`i` runs over all galaxy populations,
:math:`A_i(z)` is the alignment amplitude of population
:math:`i`, and :math:`f_i(z)` is its relative contribution
to the combined shape sample, satisfying

.. math::

   \sum_i f_i(z) = 1.

Each population amplitude can be evaluated using any of the
prescriptions described above. The resulting effective amplitude
enters the common LA or NLA alignment response.

Implemented in :func:`plima.ia_pop_amp`.

Models: ``la_pop``, ``nla_pop``.

Applicability
-------------

LA and NLA provide computationally inexpensive prescriptions
for modelling intrinsic alignments in cosmological analyses.
The amplitude models account for different galaxy properties
and population selection effects while retaining the same
underlying tidal response.

Neither LA nor NLA explicitly describes higher-order tidal
operators, intrinsic B-modes, stochastic alignment correlations
or independent satellite alignment contributions.

These effects require more general approaches, described in
:doc:`tatt` and :doc:`halo`.
