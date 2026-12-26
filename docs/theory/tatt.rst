TA, TT and TATT
===============

Physical motivation
-------------------

Galaxy shapes can respond to their gravitational environment
through mechanisms beyond a linear tidal response.

Tidal alignment describes the leading-order response of galaxy
shapes to the surrounding tidal field. Tidal torquing is motivated
by the generation of galaxy angular momentum through gravitational
torques, introducing quadratic tidal contributions.

The tidal alignment and tidal torquing (TATT) model combines these
contributions within a perturbative description of intrinsic
alignment :cite:p:`blazek2019`.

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

where :math:`s_{ij}` is the traceless tidal tensor and
:math:`\delta` is the matter overdensity.

The three contributions describe:

* Linear tidal alignment, controlled by :math:`c_1`.
* Quadratic tidal alignment associated with tidal torquing,
  controlled by :math:`c_2`.
* Density weighting of the intrinsic shape field,
  controlled by :math:`c_\delta`.

Density weighting arises because galaxy shapes are sampled at
galaxy positions rather than uniformly throughout the matter
distribution.

Amplitudes and normalization
----------------------------

PLIMA parameterizes these contributions through the amplitudes
:math:`A_1`, :math:`A_2` and :math:`A_{1\delta}`, respectively.
Each amplitude may be constant or redshift dependent.

The normalized coefficients are

.. math::

   c_1&=-A_1
   \frac{C_1\rho_{\mathrm{crit},0}\Omega_{\mathrm{m}}}{D},\\
   c_2&=5A_2
   \frac{C_1\rho_{\mathrm{crit},0}\Omega_{\mathrm{m}}}{D^2},\\
   c_\delta&=-A_{1\delta}
   \frac{C_1\rho_{\mathrm{crit},0}\Omega_{\mathrm{m}}}{D}.

An alternative convention for the matter density dependence
of the quadratic coefficient is also supported.

Density weighting can be specified independently or tied to
the linear alignment amplitude through
:math:`A_{1\delta}=b_{\mathrm{TA}}A_1`.

The effective density weighting parameter
:math:`b_{\mathrm{TA}}` need not be identical to the galaxy
clustering bias.

Model variants
--------------

.. list-table::
   :header-rows: 1
   :class: plima-table

   * - Model
     - Contributions
     - Function
   * - TA
     - Linear tidal alignment and optional density weighting.
     - :func:`plima.ta_amps`
   * - TT
     - Quadratic tidal torquing only.
     - :func:`plima.tt_amps`
   * - TATT
     - Combined tidal alignment, tidal torquing and density weighting.
     - :func:`plima.tatt_amps`

Power spectrum calculation
--------------------------

PLIMA evaluates the perturbation theory integrals using FAST-PT.
The templates are calculated from the present-day linear matter
power spectrum and evolved using the linear growth factor.

Unlike LA and NLA, the quadratic contributions generate additional
scale dependence and can produce intrinsic B-mode correlations.

The leading matter power contribution can use linear, nonlinear
or one-loop perturbation theory matter power. Nonlinear matter
power is the default.

An optional exponential cutoff suppresses the spectra on small
scales, and intrinsic B-mode power can be returned explicitly.

Applicability
-------------

TATT provides a more flexible description of intrinsic alignment
than LA or NLA, particularly when higher-order tidal contributions
are relevant.

However, it remains a perturbative model. Its validity on strongly
nonlinear scales is not guaranteed by using nonlinear matter power
or introducing a small-scale cutoff.


E- and B-mode power spectra
---------------------------

The intrinsic ellipticity field is a spin-2 field that can be
decomposed into parity-even E-modes and parity-odd B-modes.
E-modes describe gradient-like patterns, while B-modes describe
curl-like patterns.

The LA and NLA models generate only E-modes. The quadratic
contributions in TATT, including tidal torquing and density
weighting, can also generate intrinsic alignment B-modes
:cite:p:`blazek2019`.

The intrinsic alignment power spectra are therefore

.. math::

   P_{\delta I} = P_{\delta E},
   \qquad
   P_{II} = P_{EE},

with an additional B-mode auto-power spectrum,

.. math::

   P_{BB}(k,z).

For a statistically isotropic and parity-symmetric field,
the matter–B-mode and E–B-mode cross-power spectra vanish:

.. math::

   P_{\delta B} = P_{EB} = 0.

By default, PLIMA returns the matter–intrinsic and intrinsic
E-mode auto-power spectra. Set ``return_ia_bb=True`` to also
compute the intrinsic B-mode auto-power spectrum.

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

See :doc:`../examples/tatt` for examples of the E- and B-mode
power spectra and their redshift evolution.
