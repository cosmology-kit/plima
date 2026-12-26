Halo model
==========

Physical motivation
-------------------

The halo model describes the matter distribution in terms of
dark matter halos and their spatial correlations.

For intrinsic alignment, it provides a framework for distinguishing
the alignment of central galaxies with large-scale tidal fields
from the alignment of satellite galaxies within their host halos.

Satellite galaxies may exhibit preferential radial orientations
towards their host halo centres. These alignments introduce
small-scale correlations that are not explicitly described by
LA, NLA or perturbative tidal models.

PLIMA implements an effective central and satellite alignment
model, including a windowed prescription motivated by
:cite:t:`fortuna2021halo`.

Central and satellite alignments
--------------------------------

Central galaxies are described through the signed linear
alignment response.

Satellite galaxies are described through a radial shear profile
combined with a halo occupation distribution (HOD). The HOD
determines how galaxies populate halos of different masses.

The central alignment amplitude, satellite alignment amplitude
and satellite radial slope are controlled by ``a_ia``, ``a1h``
and ``b``, respectively.

The two amplitudes can evolve with redshift, while the radial
slope remains constant.

Full prescription
-----------------

The full prescription explicitly separates correlations within
the same halo (one-halo terms) from correlations between
different halos (two-halo terms).

The matter-intrinsic spectrum contains satellite one-halo and
two-halo contributions, together with the central two-halo term.

The intrinsic-intrinsic spectrum combines satellite-satellite,
central-satellite and central-central contributions:

.. math::

   P_{II} =
   P_{II,\mathrm{ss}}^{\mathrm{1h}}
   +P_{II,\mathrm{ss}}^{\mathrm{2h}}
   +2P_{II,\mathrm{cs}}^{\mathrm{2h}}
   +P_{II,\mathrm{cc}}^{\mathrm{2h}}.

Linear matter power is used for the two-halo terms by default,
with nonlinear matter power available as an alternative.

Individual contributions can be obtained through
:func:`plima.halo_pk_components`.

Windowed prescription
---------------------

The windowed prescription replaces the explicit two-halo
calculation with a damped NLA contribution and combines it
with the satellite one-halo spectrum.

For either the matter-intrinsic or intrinsic-intrinsic spectrum,

.. math::

   P(k,z)=
   W_{\mathrm{2h}}(k)P^{\mathrm{NLA}}(k,z)
   +W_{\mathrm{1h}}(k)P_{\mathrm{sat}}^{\mathrm{1h}}(k,z),

with transition windows

.. math::

   W_{\mathrm{1h}}(k)&=
   1-\exp[-(k/k_{\mathrm{1h}})^2],\\
   W_{\mathrm{2h}}(k)&=
   \exp[-(k/k_{\mathrm{2h}})^2].

These windows suppress satellite one-halo contributions on
large scales and damp the NLA contribution on small scales.

The default transition scales are
:math:`k_{\mathrm{1h}}=4h\,\mathrm{Mpc}^{-1}` and
:math:`k_{\mathrm{2h}}=6h\,\mathrm{Mpc}^{-1}`.

Numerical implementation
------------------------

Halo profiles, mass functions, halo bias, galaxy occupation
and halo integrals are evaluated using CCL.

The default ingredients are a Tinker (2010) mass function
and halo bias, a Duffy (2008) concentration relation, and
the ``200m`` mass definition.

Alternative halo model ingredients and HOD parameters can
be supplied by the user.

All three cosmological backends are supported. For CAMB and
CLASS, the cosmological inputs are transferred to a CCL
cosmology calculator for the halo integrations.

Applicability
-------------

The halo model is particularly useful for investigating
small-scale intrinsic alignment and satellite galaxy contributions.

The PLIMA implementation is an effective prescription rather
than a complete population-dependent galaxy alignment model.
Galaxy fractions and luminosity dependence may be incorporated
through the effective amplitudes but are not calculated
internally.

Predictions depend on the adopted galaxy occupation, satellite
shear profile and halo model ingredients.
