Halo model
==========

Physical motivation
-------------------

The halo model describes the matter distribution in terms of
dark matter halos and their spatial correlations.

For intrinsic alignments, it provides a framework for
distinguishing the alignment of central galaxies with
large-scale tidal fields from the alignment of satellite
galaxies within their host halos.

Satellite galaxies may exhibit preferential radial orientations
towards their host halo centres, introducing small-scale
correlations that are not explicitly described by LA, NLA
or perturbative tidal models.

PLIMA implements an effective central and satellite alignment
model, including a windowed prescription motivated by
:cite:t:`fortuna2021halo`.


Central and satellite alignments
--------------------------------

Central galaxies
~~~~~~~~~~~~~~~~

Central galaxy alignments are described through the signed
linear alignment response introduced in :doc:`alignment`,

.. math::

   F_{\mathrm{c}}(z) =
   -A_{\mathrm{IA}}(z)
   \frac{C_1\rho_{\mathrm{crit},0}\Omega_{\mathrm{m}}}
        {D(z)},

where :math:`A_{\mathrm{IA}}(z)` is the effective central
alignment amplitude, :math:`C_1` is the conventional
alignment normalization, :math:`\rho_{\mathrm{crit},0}`
is the present-day critical density,
:math:`\Omega_{\mathrm{m}}` is the matter density fraction,
and :math:`D(z)` is the normalized linear growth factor.

Central galaxies contribute through their correlations
with the large-scale matter and satellite alignment fields.


Satellite galaxies
~~~~~~~~~~~~~~~~~~

Satellite alignments are described through a radial shear
profile with a power-law radial dependence,

.. math::

   \gamma_{\mathrm{s}}(r,z)
   \propto A_{\mathrm{1h}}(z)r^b,

where :math:`r` is the radial distance from the halo centre,
:math:`A_{\mathrm{1h}}(z)` controls the satellite alignment
amplitude, and :math:`b` controls the radial slope.

The precise radial normalization, truncation and Fourier
transform conventions are inherited from the CCL
``SatelliteShearHOD`` implementation.

The satellite shear profile is combined with a halo
occupation distribution (HOD), which describes how galaxies
populate halos of different masses.

The mean galaxy occupation can be decomposed into central
and satellite contributions,

.. math::

   \langle N_{\mathrm{g}}|M\rangle =
   \langle N_{\mathrm{c}}|M\rangle
   +\langle N_{\mathrm{s}}|M\rangle,

where :math:`M` is halo mass and
:math:`N_{\mathrm{c}}` and :math:`N_{\mathrm{s}}`
denote the central and satellite galaxy occupations.

The corresponding mean galaxy number density is

.. math::

   \bar{n}_{\mathrm{g}}(z) =
   \int \mathrm{d}M\,
   \frac{\mathrm{d}n}{\mathrm{d}M}(M,z)
   \langle N_{\mathrm{g}}|M\rangle,

where :math:`\mathrm{d}n/\mathrm{d}M` is the halo mass
function.

The satellite profile and its galaxy number density
normalization are evaluated internally by CCL.


Alignment amplitudes
--------------------

The central and satellite alignment amplitudes can evolve
independently with redshift,

.. math::

   A_{\mathrm{IA}}(z) &=
   A_{\mathrm{IA},0}
   \left(\frac{1+z}{1+z_{\mathrm{p}}}\right)^{\eta_{\mathrm{IA}}},\\
   A_{\mathrm{1h}}(z) &=
   A_{\mathrm{1h},0}
   \left(\frac{1+z}{1+z_{\mathrm{p}}}\right)^{\eta_{\mathrm{1h}}}.

Here, :math:`z_{\mathrm{p}}` is the pivot redshift,
:math:`A_{\mathrm{IA},0}` and :math:`A_{\mathrm{1h},0}`
are the respective amplitudes at the pivot, and
:math:`\eta_{\mathrm{IA}}` and :math:`\eta_{\mathrm{1h}}`
are their redshift evolution exponents.

The satellite radial slope :math:`b` is independent
of redshift.

.. list-table::
   :header-rows: 1
   :class: plima-table compact

   * - Parameter
     - Argument
     - Default
   * - :math:`A_{\mathrm{IA},0}`
     - ``a_ia``
     - 1.0
   * - :math:`\eta_{\mathrm{IA}}`
     - ``eta_ia``
     - 0.0
   * - :math:`A_{\mathrm{1h},0}`
     - ``a1h``
     - 0.001
   * - :math:`\eta_{\mathrm{1h}}`
     - ``eta_1h``
     - 0.0
   * - :math:`b`
     - ``b``
     - -2.0
   * - :math:`z_{\mathrm{p}}`
     - ``z_pivot``
     - 0.62

The default amplitudes are illustrative model parameters
rather than universal observational calibrations.

More general amplitude prescriptions, including luminosity,
halo mass and galaxy population dependence, can be incorporated
into effective redshift-dependent amplitudes using the
modelling framework described in :doc:`alignment`.

The default parameterization is implemented in
:func:`plima.halo_params`. Alternative parameterizations
can be supplied through registered halo models.


Full prescription
-----------------

The full prescription explicitly separates correlations
within the same halo (one-halo terms) from correlations
between different halos (two-halo terms).


Halo integrals
~~~~~~~~~~~~~~

For two halo profiles :math:`u_X` and :math:`u_Y`, the
one-halo contribution can be written schematically as

.. math::

   P_{XY}^{\mathrm{1h}}(k,z) =
   \frac{1}{\mathcal{N}_X(z)\mathcal{N}_Y(z)}
   \int \mathrm{d}M\,
   \frac{\mathrm{d}n}{\mathrm{d}M}(M,z)
   \langle u_X(k|M,z)u_Y(k|M,z)\rangle,

where :math:`k` is the comoving wavenumber,
:math:`u_X` and :math:`u_Y` are the Fourier-space halo
profiles, and :math:`\mathcal{N}_X` and
:math:`\mathcal{N}_Y` are their normalization factors.

For the matter profile, the normalization is the mean
comoving matter density. For the satellite alignment
profile, the normalization is determined by the galaxy
occupation.

The corresponding bias-weighted profile integral is

.. math::

   B_X(k,z) =
   \frac{1}{\mathcal{N}_X(z)}
   \int \mathrm{d}M\,
   \frac{\mathrm{d}n}{\mathrm{d}M}(M,z)
   b_{\mathrm{h}}(M,z)u_X(k|M,z),

where :math:`b_{\mathrm{h}}(M,z)` is the halo bias.

The two-halo contribution is then

.. math::

   P_{XY}^{\mathrm{2h}}(k,z) =
   B_X(k,z)B_Y(k,z)P_{\mathrm{m}}(k,z),

where :math:`P_{\mathrm{m}}` is the matter power spectrum
used for the two-halo calculation.

The satellite-satellite one-halo contribution uses the
HOD two-point profile implemented by CCL, rather than
assuming that the occupation-weighted profile product
factorizes.


Matter-intrinsic power spectrum
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The matter-intrinsic power spectrum combines the satellite
one-halo and two-halo contributions with the central
two-halo contribution,

.. math::

   P_{\delta I}(k,z) =
   P_{\delta I,\mathrm{s}}^{\mathrm{1h}}(k,z)
   +P_{\delta I,\mathrm{s}}^{\mathrm{2h}}(k,z)
   +P_{\delta I,\mathrm{c}}^{\mathrm{2h}}(k,z).

The explicit two-halo terms are

.. math::

   P_{\delta I,\mathrm{s}}^{\mathrm{2h}}
   &= B_{\mathrm{m}}B_{\mathrm{s}}P_{\mathrm{m}},\\
   P_{\delta I,\mathrm{c}}^{\mathrm{2h}}
   &= F_{\mathrm{c}}P_{\mathrm{m}},

where :math:`B_{\mathrm{m}}` and :math:`B_{\mathrm{s}}`
are the normalized bias-weighted matter and satellite
alignment profile integrals.

The central contribution retains the signed linear
alignment response, while the satellite contributions
retain the native CCL Fourier sign convention.


Intrinsic-intrinsic power spectrum
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The intrinsic-intrinsic power spectrum combines
satellite-satellite, central-satellite and central-central
correlations,

.. math::

   P_{II}(k,z) =
   P_{II,\mathrm{ss}}^{\mathrm{1h}}(k,z)
   +P_{II,\mathrm{ss}}^{\mathrm{2h}}(k,z)
   +2P_{II,\mathrm{cs}}^{\mathrm{2h}}(k,z)
   +P_{II,\mathrm{cc}}^{\mathrm{2h}}(k,z).

The two-halo contributions are

.. math::

   P_{II,\mathrm{ss}}^{\mathrm{2h}}
   &= B_{\mathrm{s}}^2P_{\mathrm{m}},\\
   P_{II,\mathrm{cs}}^{\mathrm{2h}}
   &= F_{\mathrm{c}}B_{\mathrm{s}}P_{\mathrm{m}},\\
   P_{II,\mathrm{cc}}^{\mathrm{2h}}
   &= F_{\mathrm{c}}^2P_{\mathrm{m}}.

Equivalently, the total intrinsic-intrinsic spectrum
can be written as

.. math::

   P_{II}(k,z) =
   P_{II,\mathrm{ss}}^{\mathrm{1h}}(k,z)
   +\left[F_{\mathrm{c}}(z)+B_{\mathrm{s}}(k,z)\right]^2
   P_{\mathrm{m}}(k,z).

The factor of two accounts for both central-satellite
cross-correlations.

Explicit central-satellite one-halo correlations are
not included in this prescription.

Linear matter power is used for the two-halo terms by
default. Nonlinear matter power can be selected using
``use_linear_2h=False``.

Individual contributions can be obtained through
:func:`plima.halo_pk_components`.


Windowed prescription
---------------------

The windowed prescription combines satellite one-halo
correlations with a damped NLA contribution, following
the transition scheme of :cite:t:`fortuna2021halo`.

Unlike the full prescription, it does not explicitly
calculate the satellite two-halo or central-satellite
two-halo contributions.

The matter-intrinsic spectrum is

.. math::

   P_{\delta I}(k,z) =
   W_{\mathrm{2h}}(k)F_{\mathrm{c}}(z)
   P_{\mathrm{nl}}(k,z)
   +W_{\mathrm{1h}}(k)
   P_{\delta I,\mathrm{s}}^{\mathrm{1h}}(k,z),

and the intrinsic-intrinsic spectrum is

.. math::

   P_{II}(k,z) =
   W_{\mathrm{2h}}(k)F_{\mathrm{c}}^2(z)
   P_{\mathrm{nl}}(k,z)
   +W_{\mathrm{1h}}(k)
   P_{II,\mathrm{ss}}^{\mathrm{1h}}(k,z),

where :math:`P_{\mathrm{nl}}` is the nonlinear matter
power spectrum.

The transition windows are

.. math::

   W_{\mathrm{1h}}(k) &=
   1-\exp\left[-\left(\frac{k}{k_{\mathrm{1h}}}\right)^2\right],\\
   W_{\mathrm{2h}}(k) &=
   \exp\left[-\left(\frac{k}{k_{\mathrm{2h}}}\right)^2\right].

The one-halo window suppresses satellite contributions
on large scales, while the two-halo window suppresses
the NLA contribution on small scales.

In the large-scale limit,

.. math::

   W_{\mathrm{1h}}(k)\rightarrow 0,
   \qquad
   W_{\mathrm{2h}}(k)\rightarrow 1,

and the spectra recover the NLA prescription.

In the small-scale limit,

.. math::

   W_{\mathrm{1h}}(k)\rightarrow 1,
   \qquad
   W_{\mathrm{2h}}(k)\rightarrow 0,

and the spectra approach the satellite one-halo
contributions.

The default transition scales are

.. math::

   k_{\mathrm{1h}}=4h\,\mathrm{Mpc}^{-1},
   \qquad
   k_{\mathrm{2h}}=6h\,\mathrm{Mpc}^{-1},

where :math:`h` is the dimensionless Hubble parameter.

The two windows are independent damping functions and
do not generally sum to unity.

Alternative transition scales can be supplied through
``k_1h`` and ``k_2h`` in units of
:math:`\mathrm{Mpc}^{-1}`.

The individual windowed contributions can be evaluated
using :func:`plima.halo_windowed_pk`.


Numerical implementation
------------------------

Halo profiles, mass functions, halo bias, galaxy occupation
and halo integrals are evaluated using CCL.

The default halo model ingredients are:

.. list-table::
   :header-rows: 1
   :class: plima-table compact

   * - Ingredient
     - Default
   * - Mass definition
     - 200 times the mean matter density (``200m``)
   * - Halo mass function
     - Tinker (2010)
   * - Halo bias
     - Tinker (2010)
   * - Concentration relation
     - Duffy (2008)
   * - Matter profile
     - Truncated NFW
   * - Satellite alignment profile
     - ``SatelliteShearHOD``
   * - Satellite two-point profile
     - ``Profile2ptHOD``

Alternative halo model ingredients can be supplied through
``mass_def``, ``hmc`` and ``concentration``. Additional
galaxy occupation and satellite profile parameters can be
specified through ``hod_kwargs``.

All halo model ingredients must use a consistent halo
mass definition.


Computing the power spectra
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The halo model spectra are evaluated using
:func:`plima.ia_pk` with model ``halo``.

The ``prescription`` argument selects either ``full`` or
``windowed``, with the latter used by default.

.. list-table::
   :header-rows: 1
   :class: plima-table compact

   * - Output key
     - Power spectrum
   * - ``matter_intrinsic``
     - :math:`P_{\delta I}`
   * - ``intrinsic_intrinsic``
     - :math:`P_{II}`

Wavenumbers are supplied in comoving units of
:math:`\mathrm{Mpc}^{-1}`, and power spectra are returned
in :math:`\mathrm{Mpc}^3`.

The CCL, CAMB and CLASS cosmological backends are supported.
For CAMB and CLASS, the cosmological inputs are transferred
to a CCL cosmology calculator for the halo integrations.

The CCL backend returns ``Pk2D`` objects, while CAMB and
CLASS return arrays indexed by redshift and wavenumber.


Applicability
-------------

The halo model is particularly useful for investigating
small-scale intrinsic alignments and satellite galaxy
contributions.

The PLIMA implementation is an effective prescription rather
than a complete population-dependent galaxy alignment model.
Galaxy fractions and luminosity dependence may be incorporated
through effective amplitudes but are not calculated internally.

Predictions depend on the adopted galaxy occupation, satellite
shear profile, halo model ingredients and alignment amplitudes.

The windowed prescription additionally depends on the
phenomenological transition scales.


Interactive halo alignment
--------------------------

The interactive illustration below connects central and satellite
galaxy alignments to their impact on the observed cosmic shear
angular power spectrum.

The central amplitude :math:`A_{\rm IA}` controls the tidal
alignment response, while the satellite amplitude :math:`a_{\rm 1h}`
controls radial alignments within halos, with :math:`b=-2`.

The angular power spectra are calculated using the full PLIMA halo
model and projected using CCL,

.. math::

   C_\ell^{\rm obs}
   = C_\ell^{GG} + 2C_\ell^{GI} + C_\ell^{II}.

The galaxy orientation changes are exaggerated for visual clarity.
The angular power spectra are evaluated using the physical model
parameters, including central, satellite and mixed contributions.

.. raw:: html

   <iframe
       src="../_static/interactive/alignment.html"
       title="Interactive halo model intrinsic alignment"
       loading="lazy"
       style="display:block;width:100%;max-width:680px;height:800px;margin:0 auto;border:0;">
   </iframe>
