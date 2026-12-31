Halo mass population modelling
==============================

The intrinsic alignment amplitude can depend on the mass of the host
halo. Since a galaxy sample contains a distribution of host masses,
its effective alignment response depends on both the underlying
alignment prescription and the selection of galaxies.

These examples explore mass-dependent alignment amplitudes and their
propagation into NLA power spectra. For the separate one-halo and
two-halo treatment, see :doc:`../power_spectra/halo`.


Mass and redshift dependence
----------------------------

PLIMA provides mass-dependent alignment prescriptions with either
a fixed power-law relation or a redshift-dependent normalisation
and mass exponent.

The parameter values used here and throughout the following
examples are illustrative.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np

   from plima import ia_mass_amp, ia_mass_z_amp, style

   style.apply()

   mass = np.geomspace(1e12, 1e15, 200)
   z = np.linspace(0, 1.5, 150)
   pivot_mass = 10**13.5

   params = {
       "alpha0": 5.0,
       "alpha1": 4.0,
       "beta0": 0.5,
       "beta1": -0.2,
       "pivot_halo_mass": pivot_mass,
   }

   fig, axes = plt.subplots(1, 2, figsize=(11, 5))

   reference = ia_mass_amp(
       halo_mass=mass,
       a_ia=5.0,
       beta=0.5,
       pivot_halo_mass=pivot_mass,
   )

   axes[0].loglog(
       mass, reference,
       color="grey", linestyle="--",
       label="Fixed relation",
   )

   for color, zi in zip(
       style.get_colors(3), [0.5, 1.0, 1.5],
   ):
       amplitude = ia_mass_z_amp(
           z=zi, halo_mass=mass, **params,
       )

       axes[0].loglog(
           mass, amplitude,
           color=color, label=fr"$z={zi:g}$",
       )

   for color, mi in zip(
       style.get_colors(3), [1e13, pivot_mass, 1e14],
   ):
       amplitude = ia_mass_z_amp(
           z=z, halo_mass=mi, **params,
       )

       axes[1].plot(
           z, amplitude,
           color=color,
           label=fr"$\log_{{10}}(M/M_\odot)={np.log10(mi):g}$",
       )

   axes[0].axvline(
       pivot_mass, color="grey",
       linestyle=":", linewidth=1,
   )

   axes[0].set_xlabel(r"$M\ [M_\odot]$")
   axes[1].set_xlabel("Redshift")

   for ax in axes:
       ax.set_ylabel(r"$A_{\rm IA}$")
       ax.legend()

   fig.tight_layout()
   plt.show()

At the pivot mass, only the evolving normalisation contributes to
the redshift dependence. Away from the pivot, evolution of the
mass exponent introduces an additional mass-dependent response.

Measurements at a single host mass cannot independently determine
the normalisation and mass exponent. Comparing galaxies across
different host masses and redshifts can help distinguish these
contributions.


Host halo mass distributions and selection
------------------------------------------

For a deterministic NLA response, the effective alignment amplitude
of a galaxy sample is

.. math::

   A_{\rm eff}(z) =
   \frac{
       \int \mathrm{d}\log_{10}(M/M_\odot)\,
       w(M,z) A_{\rm IA}(M,z)
   }{
       \int \mathrm{d}\log_{10}(M/M_\odot)\,w(M,z)
   },

where

.. math::

   w(M,z)=
   \frac{\mathrm{d}n_h}{\mathrm{d}\log_{10}(M/M_\odot)}
   N_c(M,z).

Here we use a Tinker halo mass function and compare sharp and
smooth central galaxy selections. At most one central galaxy
is selected per halo.

All masses in these population examples use the 200m mass
definition and physical solar mass units.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from scipy.special import erf
   from plima import ia_mass_amp, style

   style.apply()

   cosmo = ccl.CosmologyVanillaLCDM()
   hmf = ccl.halos.MassFuncTinker08(mass_def="200m")

   log_mass = np.linspace(11, 15.5, 600)
   mass = 10**log_mass

   z = np.linspace(0.1, 1.5, 50)
   z_ref = 0.5

   abundance = np.array([
       hmf(cosmo, mass, 1 / (1 + zi))
       for zi in z
   ])

   abundance_ref = hmf(
       cosmo, mass, 1 / (1 + z_ref),
   )

   amplitude = ia_mass_amp(
       halo_mass=mass, a_ia=5.0, beta=0.5,
   )

   selections = {
       "Sharp threshold": (mass >= 1e13).astype(float),
       "Narrow transition": 0.5 * (
           1 + erf(np.log(mass / 1e13) / 0.4)
       ),
       "Wide transition": 0.5 * (
           1 + erf(np.log(mass / 1e13) / 1.0)
       ),
   }

   fig, axes = plt.subplots(2, 2, figsize=(11, 8))

   for color, (label, occupation) in zip(
       style.get_colors(3), selections.items(),
   ):
       weight = abundance * occupation
       weight_ref = abundance_ref * occupation

       density = np.trapezoid(
           weight, log_mass, axis=1,
       )

       effective = np.trapezoid(
           weight * amplitude, log_mass, axis=1,
       ) / density

       pdf = weight_ref / np.trapezoid(
           weight_ref, log_mass,
       )

       contribution = pdf * amplitude
       contribution /= np.trapezoid(contribution, log_mass)

       axes[0, 0].plot(
           log_mass, occupation,
           color=color, label=label,
       )

       axes[0, 1].plot(
           log_mass, pdf,
           color=color, label=label,
       )

       axes[1, 0].plot(
           log_mass, contribution,
           color=color, label=label,
       )

       axes[1, 1].plot(
           z, effective,
           color=color, label=label,
       )

   axes[0, 0].set_ylabel("Central occupation")
   axes[0, 1].set_ylabel("Normalised host mass distribution")
   axes[1, 0].set_ylabel("Normalised IA contribution")
   axes[1, 1].set_ylabel(r"$A_{\rm eff}(z)$")

   for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
       ax.set_xlabel(r"$\log_{10}(M/M_\odot)$")

   axes[1, 1].set_xlabel("Redshift")

   for ax in axes.flat:
       ax.legend()

   fig.tight_layout()
   plt.show()

The host mass distribution and alignment contribution are evaluated
at :math:`z=0.5`. Massive haloes can contribute disproportionately
to the alignment response even when they are relatively rare.

Changing the central occupation modifies the host mass distribution
and hence the effective alignment amplitude. Redshift evolution
arises here entirely from the evolving halo population.

Uncertainty in galaxy occupation can therefore mimic changes in
alignment strength or redshift evolution. Independent constraints
on host masses and galaxy occupation, for example from galaxy
clustering or galaxy--galaxy lensing, can help distinguish these effects.


Scatter and representative mass
-------------------------------

Evaluating an alignment prescription at a representative halo mass
does not generally recover the population-averaged amplitude.

For a power-law mass dependence and a lognormal host mass
distribution, the ratio between the population-averaged amplitude
and the amplitude evaluated at the median mass is

.. math::

   \frac{\langle A_{\rm IA}\rangle}
        {A_{\rm IA}(M_{\rm median})}
   =
   \exp\left[
       \frac{1}{2}
       \beta^2(\ln 10)^2\sigma_{\log_{10}M}^2
   \right].

We vary the scatter at fixed median mass and compare the full
population average with the arithmetic and geometric mean
mass approximations.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np

   from plima import ia_mass_amp, style

   style.apply()

   log_mass = np.linspace(9, 18, 1500)
   mass = 10**log_mass

   median = 13.5
   scatter = np.linspace(0.02, 0.6, 100)

   pdf = np.exp(
       -0.5 * (
           (log_mass[None, :] - median)
           / scatter[:, None]
       )**2
   )

   pdf /= np.trapezoid(
       pdf, log_mass, axis=1,
   )[:, None]

   mean_mass = np.trapezoid(
       pdf * mass, log_mass, axis=1,
   )

   geometric_mass = 10**np.trapezoid(
       pdf * log_mass, log_mass, axis=1,
   )

   fig, axes = plt.subplots(1, 2, figsize=(11, 5))

   for color, beta in zip(
       style.get_colors(3), [0.44, 1.0, 1.5],
   ):
       params = {
           "a_ia": 5.0,
           "beta": beta,
           "pivot_halo_mass": 10**median,
       }

       amplitude = ia_mass_amp(
           halo_mass=mass, **params,
       )

       effective = np.trapezoid(
           pdf * amplitude, log_mass, axis=1,
       )

       arithmetic = ia_mass_amp(
           halo_mass=mean_mass, **params,
       )

       geometric = ia_mass_amp(
           halo_mass=geometric_mass, **params,
       )

       label = fr"$\beta={beta:g}$"

       axes[0].plot(
           scatter,
           100 * (arithmetic / effective - 1),
           color=color, label=label,
       )

       axes[1].plot(
           scatter,
           100 * (geometric / effective - 1),
           color=color, label=label,
       )

       analytic = 100 * (
           np.exp(
               -0.5 * (beta * np.log(10) * scatter)**2
           ) - 1
       )

       axes[1].plot(
           scatter[::10], analytic[::10],
           linestyle="none",
           marker="o",
           markerfacecolor="none",
           color=color,
       )

   axes[0].set_title("Arithmetic mean mass")
   axes[1].set_title("Geometric mean mass")

   for ax in axes:
       ax.axhline(0, color="grey", linewidth=1)
       ax.set(
           xlabel="Host mass scatter [dex]",
           ylabel="Relative amplitude error [%]",
       )
       ax.legend()

   fig.tight_layout()
   plt.show()

For a positive amplitude normalisation, the arithmetic mean mass
overestimates the population average when :math:`0<\beta<1` and
underestimates it when :math:`\beta>1`. It is exact for
:math:`\beta=1`.

The geometric mean mass underestimates the population average
for a nonzero power-law exponent. The open markers show the
analytic lognormal prediction.

For a pure mass power law, an exact alignment-equivalent mass
can instead be defined as

.. math::

   M_{\rm IA} =
   \left\langle M^\beta\right\rangle^{1/\beta},
   \qquad \beta\ne 0.

This effective mass depends on the alignment prescription itself.
An independently measured mean mass is therefore not sufficient
to determine the effective alignment amplitude when the mass
dependence is nonlinear.

Uncertainty in the width of the host mass distribution can mimic
changes in the mass exponent or overall alignment normalisation.
Knowledge of the full mass distribution provides additional
information for distinguishing these effects.


Galaxy type dependence
----------------------

The fraction of aligned galaxies can depend on host mass.
If blue galaxies have negligible intrinsic alignments, the
effective population amplitude becomes

.. math::

   A_{\rm eff}(z) =
   \left\langle
       f_{\rm red}(M,z) A_{\rm red}(M,z)
   \right\rangle.

Here we vary the characteristic mass at which the red galaxy
fraction reaches one half.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from plima import ia_mass_amp, style

   style.apply()

   cosmo = ccl.CosmologyVanillaLCDM()
   hmf = ccl.halos.MassFuncTinker08(mass_def="200m")

   log_mass = np.linspace(12, 15.5, 512)
   mass = 10**log_mass

   z = np.linspace(0.1, 1.5, 50)

   weight = np.array([
       hmf(cosmo, mass, 1 / (1 + zi))
       for zi in z
   ])

   density = np.trapezoid(weight, log_mass, axis=1)

   fig, axes = plt.subplots(1, 2, figsize=(11, 5))

   for color, transition in zip(
       style.get_colors(3), [12.5, 13.0, 13.5],
   ):
       fraction = 1 / (
           1 + np.exp(-(log_mass - transition) / 0.3)
       )

       amplitude = ia_mass_amp(
           halo_mass=mass,
           a_ia=5.0,
           beta=0.5,
           red_frac=fraction,
       )

       effective = np.trapezoid(
           weight * amplitude, log_mass, axis=1,
       ) / density

       label = (
           fr"$\log_{{10}}(M_t/M_\odot)={transition:g}$"
       )

       axes[0].plot(
           log_mass, fraction,
           color=color, label=label,
       )

       axes[1].plot(
           z, effective,
           color=color, label=label,
       )

   axes[0].set(
       xlabel=r"$\log_{10}(M/M_\odot)$",
       ylabel="Red galaxy fraction",
   )

   axes[1].set(
       xlabel="Redshift",
       ylabel=r"$A_{\rm eff}(z)$",
   )

   for ax in axes:
       ax.legend()

   fig.tight_layout()
   plt.show()

When red fraction and alignment strength are correlated through
host mass, their product must be averaged over the population.
Multiplying their separate averages generally gives a different
result.

A mass-independent red fraction is exactly degenerate with the
overall alignment normalisation under the assumption of negligible
blue galaxy alignments. A mass-dependent fraction can additionally
mimic changes in the alignment mass exponent.

Measurements of the red fraction as a function of host mass can
help distinguish these effects. The analogous luminosity-dependent
case is explored in :doc:`luminosity_dependence`.


Population and intrinsic evolution
----------------------------------

Redshift evolution of the effective alignment amplitude can
arise from evolution of the host halo population, evolution
of the underlying alignment relation, or both.

We isolate these contributions by fixing either the population
or the alignment relation at a reference redshift of 0.5.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from scipy.special import erf
   from plima import ia_mass_z_amp, style

   style.apply()

   cosmo = ccl.CosmologyVanillaLCDM()
   hmf = ccl.halos.MassFuncTinker08(mass_def="200m")

   z = np.linspace(0, 1.5, 151)
   z_ref = 0.5
   ref = np.argmin(np.abs(z - z_ref))

   log_mass = np.linspace(12, 15.5, 512)
   mass = 10**log_mass

   occupation = 0.5 * (
       1 + erf(np.log(mass / 1e13) / 0.4)
   )

   weight = np.array([
       hmf(cosmo, mass, 1 / (1 + zi)) * occupation
       for zi in z
   ])

   pdf = weight / np.trapezoid(
       weight, log_mass, axis=1,
   )[:, None]

   params = {
       "alpha0": 5.0,
       "alpha1": 4.0,
       "beta0": 0.6,
       "beta1": -0.2,
       "pivot_halo_mass": 10**13.5,
   }

   amplitude = np.array([
       ia_mass_z_amp(
           z=zi, halo_mass=mass, **params,
       )
       for zi in z
   ])

   population_only = np.trapezoid(
       pdf * amplitude[ref], log_mass, axis=1,
   )

   alignment_only = np.trapezoid(
       pdf[ref] * amplitude, log_mass, axis=1,
   )

   combined = np.trapezoid(
       pdf * amplitude, log_mass, axis=1,
   )

   reference = combined[ref]

   population_shift = population_only - reference
   alignment_shift = alignment_only - reference

   interaction = (
       combined - population_only - alignment_only + reference
   )

   fig, axes = plt.subplots(1, 2, figsize=(11, 5))

   for values, label in [
       (population_only, "Population evolution"),
       (alignment_only, "Alignment evolution"),
       (combined, "Combined evolution"),
   ]:
       axes[0].plot(z, values, label=label)

   for values, label in [
       (population_shift, "Population"),
       (alignment_shift, "Alignment"),
       (interaction, "Interaction"),
   ]:
       axes[1].plot(z, values, label=label)

   axes[0].set_ylabel(r"$A_{\rm eff}(z)$")
   axes[1].set_ylabel(r"$\Delta A_{\rm eff}$")
   axes[1].axhline(0, color="grey", linewidth=1)

   for ax in axes:
       ax.axvline(
           z_ref, color="grey",
           linestyle="--", linewidth=1,
       )
       ax.set_xlabel("Redshift")
       ax.legend()

   fig.tight_layout()
   plt.show()

The three amplitude curves coincide at the reference redshift.
Away from it, population evolution and intrinsic alignment
evolution produce different responses.

The total change also contains an interaction term,

.. math::

   \Delta A_{\rm interaction}(z) =
   \int \mathrm{d}\log_{10}(M/M_\odot)\,
   [p(M,z)-p(M,z_{\rm ref})]
   [A(M,z)-A(M,z_{\rm ref})].

The interaction term captures the coupling between the evolving
host mass distribution and the evolving alignment relation.
It quantifies how changes in the abundance of different halo
masses modify the contribution of their changing alignment
strengths.

It vanishes when either the population or the alignment relation
remains fixed. A positive interaction enhances the combined
response relative to the sum of the individual contributions,
while a negative interaction suppresses it.

Consequently, population and alignment evolution cannot generally
be treated as independent additive corrections.

Different redshift responses can help distinguish their
contributions, provided the population and alignment prescriptions
are sufficiently constrained. Redshift dependence alone does not
guarantee that the two effects can be independently recovered.


Mass and alignment degeneracies
-------------------------------

Changes in the selected host mass distribution can mimic changes
in the intrinsic alignment mass exponent.

Here we vary the minimum host mass :math:`M_{\rm min}` and the
alignment mass exponent :math:`\beta`, keeping the underlying
cosmology and other alignment parameters fixed.

.. plot::
   :include-source: True
   :align: center

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from matplotlib.colors import TwoSlopeNorm
   from plima import ia_mass_amp, style

   style.apply()

   cosmo = ccl.CosmologyVanillaLCDM()
   hmf = ccl.halos.MassFuncTinker08(mass_def="200m")

   z = np.array([0.5, 1.5])

   log_mass = np.linspace(12, 15.5, 701)
   mass = 10**log_mass

   weight = np.array([
       hmf(cosmo, mass, 1 / (1 + zi))
       for zi in z
   ])

   beta_values = np.linspace(0.2, 1.0, 41)
   thresholds = np.arange(100, 341, 10)
   threshold_values = log_mass[thresholds]

   beta_fid = 0.5
   threshold_fid = 13.0

   amplitude = np.array([
       ia_mass_amp(
           halo_mass=mass,
           a_ia=5.0,
           beta=beta,
       )
       for beta in beta_values
   ])

   effective = np.empty((
       z.size, thresholds.size, beta_values.size,
   ))

   for i, index in enumerate(thresholds):
       density = np.trapezoid(
           weight[:, index:],
           log_mass[index:],
           axis=1,
       )

       effective[:, i, :] = np.trapezoid(
           weight[:, None, index:] * amplitude[None, :, index:],
           log_mass[index:],
           axis=-1,
       ) / density[:, None]

   i_fid = np.argmin(
       np.abs(threshold_values - threshold_fid),
   )

   j_fid = np.argmin(
       np.abs(beta_values - beta_fid),
   )

   fiducial = effective[:, i_fid, j_fid]
   delta = effective / fiducial[:, None, None] - 1

   vmax = np.max(np.abs(delta[-1]))

   norm = TwoSlopeNorm(
       vmin=-vmax, vcenter=0, vmax=vmax,
   )

   fig, ax = plt.subplots(figsize=(7, 5))

   image = ax.pcolormesh(
       beta_values,
       threshold_values,
       delta[-1],
       cmap=style.cmap,
       norm=norm,
       shading="auto",
   )

   for i, zi in enumerate(z):
       linestyle = ["--", "-"][i]

       ax.contour(
           beta_values,
           threshold_values,
           delta[i],
           levels=[0.0],
           colors="white",
           linestyles=linestyle,
           linewidths=2.5,
       )

       ax.plot(
           [], [],
           color="white",
           linestyle=linestyle,
           label=fr"$z={zi:g}$",
       )

   ax.scatter(
       beta_fid, threshold_fid,
       marker="o",
       facecolor="white",
       edgecolor="black",
       s=90,
       label="Fiducial",
       zorder=5,
   )

   ax.set(
       xlabel=r"IA mass exponent $\beta$",
       ylabel=r"$\log_{10}(M_{\rm min}/M_\odot)$",
   )

   ax.legend(loc="upper left", facecolor="0.6")

   fig.colorbar(
       image,
       ax=ax,
       label=r"$\Delta_A(z=1.5)$",
   )

   fig.tight_layout()
   plt.show()

The colour map shows the fractional deviation from the fiducial
effective amplitude at :math:`z=1.5`,

.. math::

   \Delta_A(z) =
   \frac{A_{\rm eff}(z)-A_{\rm eff}^{\rm fid}(z)}
        {A_{\rm eff}^{\rm fid}(z)}.

The contours connect parameter combinations that reproduce
the fiducial amplitude at each redshift.

At a single redshift, combinations along the same contour
are indistinguishable in the effective amplitude. Since the
halo mass distribution evolves, the equal-amplitude conditions
can change with redshift.

Combining redshift and host mass information can therefore
potentially break this degeneracy. Its practical resolution
depends on measurement precision and additional free parameters.

These contours represent equal-amplitude conditions rather
than statistical confidence regions.


Impact on intrinsic alignment power spectra
-------------------------------------------

PLIMA accepts an externally calculated effective amplitude
directly. This allows galaxy population modelling to remain
independent of the power spectrum calculation.

Here we compare galaxy samples selected using different
minimum host masses and propagate their effective amplitudes
into the NLA power spectra.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from plima import ia_mass_amp, ia_pk, style

   style.apply()

   cosmo = ccl.CosmologyVanillaLCDM()
   hmf = ccl.halos.MassFuncTinker08(mass_def="200m")

   z = np.linspace(0.1, 1.5, 40)
   k = np.geomspace(1e-3, 10, 128)

   log_mass = np.linspace(12, 15.5, 701)
   mass = 10**log_mass

   weight = np.array([
       hmf(cosmo, mass, 1 / (1 + zi))
       for zi in z
   ])

   amplitude = ia_mass_amp(
       halo_mass=mass,
       a_ia=5.0,
       beta=0.5,
   )

   fig, axes = plt.subplots(1, 2, figsize=(11, 5))

   for color, threshold in zip(
       style.get_colors(3), [12, 13, 14],
   ):
       selected = log_mass >= threshold

       w = weight[:, selected]
       x = log_mass[selected]

       effective = np.trapezoid(
           w * amplitude[selected], x, axis=1,
       ) / np.trapezoid(w, x, axis=1)

       spectra = ia_pk(
           cosmo, "nla",
           k=k, z=z, amplitude=effective,
       )

       a = 1 / 1.7

       label = (
           fr"$\log_{{10}}(M_{{\rm min}}/M_\odot)={threshold}$"
       )

       axes[0].loglog(
           k, -spectra["matter_intrinsic"](k, a),
           color=color, label=label,
       )

       axes[1].loglog(
           k, spectra["intrinsic_intrinsic"](k, a),
           color=color, label=label,
       )

   axes[0].set_ylabel(
       r"$-P_{\delta I}\ [\mathrm{Mpc}^3]$"
   )

   axes[1].set_ylabel(
       r"$P_{II}\ [\mathrm{Mpc}^3]$"
   )

   for ax in axes:
       ax.set_xlabel(r"$k\ [\mathrm{Mpc}^{-1}]$")
       ax.legend()

   fig.tight_layout()
   plt.show()

At redshift :math:`z=0.7`, the matter--intrinsic power spectrum
scales linearly with the effective alignment amplitude, while
the intrinsic--intrinsic spectrum scales quadratically.

Mass selection changes the normalisation but not the scale
dependence within the NLA prescription. Consequently, measuring
both spectra does not by itself break degeneracies between
population models that predict identical effective amplitudes.

The averaging assumes a common deterministic tidal response
and does not describe independent satellite alignments or
stochastic contributions.

See :doc:`../../theory/alignment` for the alignment prescriptions
and :doc:`../power_spectra/halo` for the halo model treatment.
