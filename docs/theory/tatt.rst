TA, TT and TATT
===============

Physical motivation
-------------------

The LA and NLA models describe intrinsic alignments through
a linear response to the gravitational tidal field. More
general descriptions allow galaxy shapes to respond to
higher-order combinations of the tidal field and the
surrounding matter density.

Tidal alignment (TA) describes the tendency of galaxy shapes
to align with the surrounding tidal field. Tidal torquing (TT)
is motivated by the generation of galaxy angular momentum
through gravitational torques and introduces a quadratic
dependence on the tidal field.

The tidal alignment and tidal torquing (TATT) model combines
these mechanisms within a perturbative description of
intrinsic alignments :cite:p:`blazek2019`.

Tidal expansion
---------------

The intrinsic shape tensor is expanded as

.. math::

   \gamma^I_{ij} =
   c_1 s_{ij}
   +c_2\left(
       s_{ik}s_{kj}
       -\frac{1}{3}\delta_{ij}s_{kl}s_{kl}
   \right)
   +c_\delta\delta s_{ij},

where :math:`\gamma^I_{ij}` is the intrinsic shape tensor,
:math:`s_{ij}` is the traceless tidal tensor,
:math:`\delta` is the matter overdensity, and
:math:`\delta_{ij}` is the Kronecker delta.
The indices denote spatial components, with repeated
indices summed over.

The tidal tensor is defined as

.. math::

   s_{ij} =
   \left(
       \frac{\partial_i\partial_j}{\nabla^2}
       -\frac{1}{3}\delta_{ij}
   \right)\delta,

where :math:`\partial_i` denotes a spatial derivative and
:math:`\nabla^2` is the Laplacian.

The three coefficients control distinct contributions:

* :math:`c_1`: linear tidal alignment.
* :math:`c_2`: quadratic tidal torquing.
* :math:`c_\delta`: density weighting of the intrinsic shape field.

Density weighting arises because galaxy shapes are sampled
at galaxy positions rather than uniformly throughout space.
The product of the matter overdensity and the tidal field
introduces an additional quadratic contribution.

Alignment amplitudes
--------------------

PLIMA separates the physical alignment amplitudes from
their cosmological normalization and the perturbation
theory power spectrum calculation.

The dimensionless amplitudes :math:`A_1`, :math:`A_2`
and :math:`A_{1\delta}` control tidal alignment, tidal
torquing and density weighting, respectively.

Each amplitude can evolve independently with redshift,

.. math::

   A_1(z) &=
   A_{1,0}
   \left(\frac{1+z}{1+z_{\mathrm{p}}}\right)^{\eta_1},\\
   A_2(z) &=
   A_{2,0}
   \left(\frac{1+z}{1+z_{\mathrm{p}}}\right)^{\eta_2},\\
   A_{1\delta}(z) &=
   A_{1\delta,0}
   \left(\frac{1+z}{1+z_{\mathrm{p}}}\right)^{\eta_{1\delta}}.

Here, :math:`z` is redshift and :math:`z_{\mathrm{p}}`
is the pivot redshift. The quantities :math:`A_{1,0}`,
:math:`A_{2,0}` and :math:`A_{1\delta,0}` are the
respective amplitudes at the pivot, while :math:`\eta_1`,
:math:`\eta_2` and :math:`\eta_{1\delta}` are their
redshift power-law exponents.

The default pivot redshift is :math:`z_{\mathrm{p}}=0.62`.
Setting the evolution exponents to zero gives constant
amplitudes when the input amplitudes are scalars.

More generally, the alignment amplitude prescriptions
described in :doc:`alignment` are also applicable to TA,
TT and TATT. Each amplitude can independently incorporate
redshift, luminosity, halo mass or galaxy population
dependence.

The resulting effective amplitudes can be supplied as
redshift-dependent arrays through ``a1``, ``a2`` and
``a1delta``. The internal redshift evolution exponents
can be set to zero when this dependence is already
included in the supplied amplitudes.

Density weighting
~~~~~~~~~~~~~~~~~

Density weighting can be specified independently through
:math:`A_{1\delta}(z)` or related to the tidal alignment
amplitude through

.. math::

   A_{1\delta}(z) = b_{\mathrm{TA}}(z) A_1(z),

where :math:`b_{\mathrm{TA}}(z)` is an effective density
weighting parameter that may be constant or redshift dependent.

Although motivated by the sampling of the intrinsic shape
field at galaxy positions, this parameter need not be
identical to the galaxy clustering bias.

The two parameterizations are mutually exclusive in PLIMA.
When using ``b_ta``, neither an independent ``a1delta``
amplitude nor a nonzero ``eta1delta`` should be supplied.

Density weighting is zero by default.

Cosmological normalization
~~~~~~~~~~~~~~~~~~~~~~~~~~

The amplitudes are converted into normalized coefficients
that multiply the tidal operators,

.. math::

   c_1(z) &=
   -A_1(z)
   \frac{C_1\rho_{\mathrm{crit},0}\Omega_{\mathrm{m}}}
        {D(z)},\\
   c_2(z) &=
   5A_2(z)
   \frac{C_1\rho_{\mathrm{crit},0}\Omega_{\mathrm{m}}}
        {D^2(z)},\\
   c_\delta(z) &=
   -A_{1\delta}(z)
   \frac{C_1\rho_{\mathrm{crit},0}\Omega_{\mathrm{m}}}
        {D(z)}.

Here, :math:`C_1` is the conventional alignment normalization,
:math:`\rho_{\mathrm{crit},0}` is the present-day critical
density, :math:`\Omega_{\mathrm{m}}` is the present-day
matter density fraction, and :math:`D(z)` is the linear
growth factor normalized to unity at :math:`z=0`.

The linear and density weighting coefficients scale with
the inverse growth factor, while the quadratic tidal
torquing coefficient scales with its inverse square.

An alternative normalization of the quadratic coefficient
is also supported,

.. math::

   c_2(z) =
   5A_2(z)
   \frac{C_1\rho_{\mathrm{crit},0}\Omega_{\mathrm{m}}^2}
        {\Omega_{\mathrm{m,fid}}D^2(z)},

where :math:`\Omega_{\mathrm{m,fid}}` is a reference matter
density fraction, with a default value of 0.3.

This convention is selected using
``use_omega_m_squared_for_c2=True``. The two conventions
coincide when :math:`\Omega_{\mathrm{m}}`
equals :math:`\Omega_{\mathrm{m,fid}}`.

The normalized coefficients are evaluated using
:func:`plima.tatt_coeffs`.

Tidal alignment
---------------

The TA prescription retains the linear tidal response
and optionally includes density weighting, while excluding
tidal torquing,

.. math::

   \gamma^I_{ij} =
   c_1s_{ij}+c_\delta\delta s_{ij}.

The corresponding amplitude restriction is

.. math::

   A_2(z)=0.

When density weighting is also zero, the intrinsic shape
field reduces to a purely linear tidal response. Its power
spectra then recover the LA or NLA form when the corresponding
linear or nonlinear matter power spectrum is used.

With nonzero density weighting, TA includes additional
quadratic contributions beyond LA and NLA.

Implemented in :func:`plima.ta_amps`.

Model: ``ta``.

Tidal torquing
--------------

The TT prescription isolates the quadratic tidal response,

.. math::

   \gamma^I_{ij} =
   c_2\left(
       s_{ik}s_{kj}
       -\frac{1}{3}\delta_{ij}s_{kl}s_{kl}
   \right).

Both the linear alignment and density weighting amplitudes
are set to zero,

.. math::

   A_1(z)=A_{1\delta}(z)=0.

Unlike a purely linear tidal response, tidal torquing
generates additional scale dependence and can produce
intrinsic *B*-mode power.

Implemented in :func:`plima.tt_amps`.

Model: ``tt``.

Tidal alignment and tidal torquing
----------------------------------

The full TATT prescription retains all three contributions
to the intrinsic shape field,

.. math::

   \gamma^I_{ij} =
   c_1s_{ij}
   +c_2\left(
       s_{ik}s_{kj}
       -\frac{1}{3}\delta_{ij}s_{kl}s_{kl}
   \right)
   +c_\delta\delta s_{ij}.

The amplitudes :math:`A_1(z)`, :math:`A_2(z)` and
:math:`A_{1\delta}(z)` can be specified independently,
or density weighting can be tied to the tidal alignment
amplitude through :math:`b_{\mathrm{TA}}(z)`.

The TA and TT prescriptions are therefore restricted cases
of the same underlying TATT model.

Implemented in :func:`plima.tatt_amps`.

Model: ``tatt``.

Power spectra
-------------

The tidal expansion generates correlations between the
linear and quadratic tidal operators. Consequently, the
intrinsic alignment power spectra contain contributions
beyond those proportional to the matter power spectrum.

PLIMA evaluates the perturbation theory integrals using
FAST-PT. The perturbative templates are calculated from
the present-day linear matter power spectrum and evolved
using the linear growth factor.

The leading matter power contribution can use linear,
nonlinear or one-loop perturbation theory matter power.
Nonlinear matter power is the default.

An optional exponential cutoff suppresses the power
spectra on small scales.

*E*- and *B*-mode power spectra
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The intrinsic ellipticity field is a spin-2 field that can
be decomposed into parity-even *E*-modes and parity-odd *B*-modes.
*E*-modes describe gradient-like patterns, while *B*-modes
describe curl-like patterns.

.. figure:: ../_static/animations/eb_modes.gif
   :alt: Animated radial, tangential and rotated ellipticity fields.
   :align: center
   :width: 100%

   Radial and tangential *E*-mode patterns and the corresponding
   *B*-mode pattern. The lower panels illustrate the local
   coherent shape distortions.

LA and NLA generate only intrinsic *E*-modes. The quadratic
contributions from tidal torquing and density weighting
can also generate intrinsic *B*-modes
:cite:p:`blazek2019`.

The matter-intrinsic and intrinsic-intrinsic power spectra
refer to the *E*-mode contributions,

.. math::

   P_{\delta I}(k,z) &= P_{\delta E}(k,z),\\
   P_{II}(k,z) &= P_{EE}(k,z),

where :math:`k` is the comoving wavenumber,
:math:`P_{\delta E}` is the cross-power spectrum between
the matter overdensity and intrinsic *E*-mode fields, and
:math:`P_{EE}` is the intrinsic *E*-mode auto-power spectrum.

The intrinsic *B*-mode auto-power spectrum is denoted by

.. math::

   P_{BB}(k,z).

For a statistically isotropic and parity-symmetric field,
the matter--*B*-mode and *E*--*B*-mode cross-power spectra vanish,

.. math::

   P_{\delta B}(k,z) = P_{EB}(k,z) = 0.

Computing the power spectra
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The power spectra for all three model variants are
evaluated using :func:`plima.ia_pk`.

By default, PLIMA returns the matter-intrinsic cross-power
spectrum and intrinsic *E*-mode auto-power spectrum.
Setting ``return_ia_bb=True`` additionally returns the
intrinsic *B*-mode auto-power spectrum.

.. list-table::
   :header-rows: 1
   :class: plima-table

   * - Output key
     - Power spectrum
   * - ``matter_intrinsic``
     - :math:`P_{\delta E}`
   * - ``intrinsic_intrinsic``
     - :math:`P_{EE}`
   * - ``intrinsic_intrinsic_bb``
     - :math:`P_{BB}`

See :doc:`../examples/power_spectra/tatt` for examples of the individual
model contributions, parameter dependence and *E*- and *B*-mode
power spectra.

Applicability
-------------

TA, TT and TATT provide a perturbative extension of the
linear tidal response used in LA and NLA. Their additional
tidal operators allow more general scale and redshift
dependence of intrinsic alignments.

However, these models remain perturbative descriptions.
Using nonlinear matter power or introducing a small-scale
cutoff does not guarantee their validity on strongly
nonlinear scales.

Explicit contributions from central and satellite galaxies
within dark matter halos are described separately in
:doc:`halo`.
