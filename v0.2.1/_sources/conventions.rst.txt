Conventions
===========

Coordinates and units
---------------------

* Wavenumbers :math:`k` are in :math:`\mathrm{Mpc}^{-1}`.
* Power spectra are in :math:`\mathrm{Mpc}^{3}`.
* Redshift :math:`z` is the primary coordinate used throughout PLIMA.
* Scale factor :math:`a=(1+z)^{-1}` is supported as an alternative
  and is converted internally to redshift.
* Supply exactly one of ``z`` or ``a``.
* Power spectrum grids require increasing :math:`k` and :math:`z`,
  or decreasing :math:`a`.
* Redshift-dependent parameters follow the supplied grid ordering.
* Mass and luminosity ratios must use consistent units.

Normalization
-------------

PLIMA adopts the conventional normalization
:cite:p:`bridle2007`,

.. math::

   C_1 = 5\times10^{-14}\,
   h^{-2}\mathrm{M}_{\odot}^{-1}\mathrm{Mpc}^{3},

with :math:`C_1\rho_{\mathrm{crit},0}\simeq 0.0134`.

The linear growth factor satisfies :math:`D(0)=1`, and
:math:`\Omega_{\mathrm{m}}` denotes the present-day matter density
fraction.

Power spectra
-------------

.. list-table::
   :header-rows: 1
   :class: plima-table

   * - Output key
     - Spectrum
   * - ``matter_intrinsic``
     - Matter-intrinsic cross-spectrum, :math:`P_{\delta I}`
   * - ``intrinsic_intrinsic``
     - Intrinsic-intrinsic auto-spectrum, :math:`P_{II}`

Positive LA/NLA amplitudes produce negative matter-intrinsic
cross-spectra. TATT optionally returns the intrinsic B-mode spectrum
``intrinsic_intrinsic_bb``.

CCL returns ``Pk2D`` objects and requires at least four points per
grid. CAMB and CLASS return arrays of shape
``(n_z, n_k)``.

Halo model calculations require at least four wavenumbers and
redshifts for every backend.
