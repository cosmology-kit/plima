Halo mass population modelling
==============================

The intrinsic alignment amplitude can depend on the mass of the host
halo. A galaxy sample contains a distribution of host masses, so its
alignment signal depends on both the mass scaling and the selection of
galaxies. These examples explore this dependence within the NLA
prescription, rather than separating one-halo and two-halo alignment
contributions.


Mass-dependent alignment in cosmic shear surveys
------------------------------------------------

The KiDS-Legacy analysis adopts a mass-dependent NLA model. Here we
use the six tomographic sample properties in Table 5 of
`Wright et al. (2025) <https://arxiv.org/abs/2503.19441>`_ and the
central calibration values of `Fortuna and Dvornik et al. (2025)
<https://arxiv.org/abs/2409.15416>`_. The effective masses and pivot
are both expressed in inverse-h solar masses, so their ratio is
independent of the choice of h.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np

   from plima import ia_mass_amp, style

   style.apply()

   bins = np.arange(1, 7)
   mass = 10**np.array([
       11.69, 12.46, 12.76, 12.93, 13.08, 13.21,
   ])
   fraction = np.array([
       0.15, 0.20, 0.17, 0.24, 0.19, 0.03,
   ])

   params = {
       "a_ia": 5.74,
       "beta": 0.44,
       "pivot_halo_mass": 10**13.5,
   }

   red = ia_mass_amp(halo_mass=mass, **params)
   effective = ia_mass_amp(
       halo_mass=mass, red_frac=fraction, **params,
   )

   fig, axes = plt.subplots(1, 3, figsize=(12, 4))

   axes[0].plot(bins, np.log10(mass), marker="o")
   axes[1].plot(bins, fraction, marker="o")
   axes[2].plot(
       bins, red, marker="o", label="Red population",
   )
   axes[2].plot(
       bins, effective, marker="o", label="Full sample",
   )

   axes[0].set_ylabel(
       r"$\log_{10}(M_{\rm eff}/(h^{-1}M_\odot))$"
   )
   axes[1].set_ylabel(r"$f_{\rm red}$")
   axes[2].set_ylabel(r"$A_{\rm IA}$")
   axes[2].legend()

   for ax in axes:
       ax.set(xlabel="Tomographic bin", xticks=bins)

   fig.tight_layout()
   plt.show()

The effective host mass increases across the bins, but the red fraction
falls sharply in the final bin. The resulting full-sample amplitude is
therefore not monotonic. The calculation illustrates the published
amplitude prescription at fixed parameters, not a cosmological fit.
The first two masses are below the range of the combined Fortuna fit.

The first two panels describe the galaxy populations, while the final
panel shows how these properties combine to determine their alignment
amplitudes. The difference between the two curves in the final panel
illustrates the dilution of the alignment signal when blue galaxies
are assumed to have zero alignment amplitude.


Host halo mass distributions
----------------------------

A representative mass does not describe the full distribution of
host masses. For a deterministic NLA response, the effective amplitude
is the average of the individual amplitudes, weighted by the galaxy
sample distribution.

Here we illustrate this with a Tinker halo mass function and a simple
central galaxy selection. We use at most one selected central per halo
and a common illustrative mass scaling throughout this and the
following population examples.

The masses are physical solar masses with the 200m overdensity
definition. The illustrative alignment parameters are not a published
calibration for that mass definition.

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
   \frac{\mathrm{d}n_h}{\mathrm{d}\log_{10}(M/M_\odot)}N_c(M,z).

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

   log_mass = np.linspace(12, 15.5, 512)
   mass = 10**log_mass

   occupation = 0.5 * (
       1 + erf(np.log(mass / 1e13) / 0.4)
   )

   amplitude = ia_mass_amp(
       halo_mass=mass, a_ia=5, beta=0.5,
   )

   fig, axes = plt.subplots(1, 2, figsize=(10, 4))

   for i, z in enumerate([0.3, 0.7, 1.2]):
       weight = hmf(cosmo, mass, 1 / (1 + z)) * occupation

       pdf = weight / np.trapezoid(weight, log_mass)

       contribution = pdf * amplitude
       contribution /= np.trapezoid(contribution, log_mass)

       axes[0].plot(
           log_mass, pdf,
           color=style.palette[i], label=fr"$z={z}$",
       )
       axes[1].plot(
           log_mass, contribution,
           color=style.palette[i], label=fr"$z={z}$",
       )

   axes[0].set_ylabel("Normalised host mass distribution")
   axes[1].set_ylabel("Normalised IA contribution")

   for ax in axes:
       ax.set_xlabel(r"$\log_{10}(M/M_\odot)$")
       ax.legend()

   fig.tight_layout()
   plt.show()

The left panel describes the host halo mass distribution of the
selected galaxies. The right panel weights the same galaxies by
their alignment amplitude.

Massive haloes can contribute disproportionately to the effective
alignment amplitude even when they are rare. Comparing the two
panels reveals which halo masses dominate the galaxy counts and
which dominate the alignment response.

Both distributions are normalised separately, so the curves describe
relative contributions rather than absolute alignment strength.


Halo mass selection
-------------------

Changing the minimum host mass changes the population being averaged.
We compare sharp mass thresholds at several redshifts, keeping the
underlying alignment relation fixed. Each selected halo is assumed
to host one galaxy.

The upper integration limit is held fixed at the same mass in all
cases.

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

   amplitude = ia_mass_amp(
       halo_mass=mass, a_ia=5, beta=0.5,
   )

   thresholds = np.arange(0, 400, 4)

   fig, axes = plt.subplots(1, 2, figsize=(10, 4))

   for i, z in enumerate([0.3, 0.7, 1.2]):
       weight = hmf(cosmo, mass, 1 / (1 + z))

       density = np.array([
           np.trapezoid(weight[j:], log_mass[j:])
           for j in thresholds
       ])

       effective = np.array([
           np.trapezoid(
               (weight * amplitude)[j:], log_mass[j:],
           )
           for j in thresholds
       ]) / density

       axes[0].semilogy(
           log_mass[thresholds], density,
           color=style.palette[i], label=fr"$z={z}$",
       )
       axes[1].plot(
           log_mass[thresholds], effective,
           color=style.palette[i], label=fr"$z={z}$",
       )

   axes[0].set_ylabel(
       r"Number density $[\mathrm{Mpc}^{-3}]$"
   )
   axes[1].set_ylabel(r"$A_{\rm eff}$")

   for ax in axes:
       ax.set_xlabel(r"$\log_{10}(M_{\rm min}/M_\odot)$")
       ax.legend()

   fig.tight_layout()
   plt.show()

The left panel shows the loss of galaxies as the threshold increases.
The right panel shows the corresponding change in alignment strength.
A sample with stronger alignments need not have a higher number density.

Differences between redshifts arise here entirely from the evolving
halo abundance, not from explicit evolution of the alignment relation.
This illustrates how an evolving galaxy population can produce
redshift-dependent intrinsic alignments even when the underlying
mass-dependent prescription has no explicit redshift dependence.


Scatter in host halo mass
-------------------------

Even at fixed mean logarithmic mass, the width of the host mass
distribution can change the effective alignment amplitude. We use
illustrative lognormal distributions with the same median mass and
vary their scatter in dex.

For a power-law mass dependence and a lognormal mass distribution,
the ratio between the population-averaged amplitude and the amplitude
evaluated at the median mass is

.. math::

   \frac{\langle A_{\rm IA}\rangle}
        {A_{\rm IA}(M_{\rm median})}
   =
   \exp\left[
       \frac{1}{2}
       \beta^2(\ln 10)^2\sigma_{\log_{10}(M/M_\odot)}^2
   \right].

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np

   from plima import ia_mass_amp, style

   style.apply()

   log_mass = np.linspace(10, 17, 1000)
   mass = 10**log_mass
   median = 13.5
   pivot_mass = 10**median
   scatter = np.linspace(0.01, 0.6, 100)

   fig, axes = plt.subplots(1, 2, figsize=(10, 4))

   for i, sigma in enumerate([0.1, 0.3, 0.6]):
       pdf = np.exp(
           -0.5 * ((log_mass - median) / sigma)**2
       )
       pdf /= np.trapezoid(pdf, log_mass)

       axes[0].plot(
           log_mass, pdf,
           color=style.palette[i],
           label=f"{sigma} dex",
       )

   for i, beta in enumerate([0.0, 0.44, 0.88]):
       amplitude = ia_mass_amp(
           halo_mass=mass,
           a_ia=1.0,
           beta=beta,
           pivot_halo_mass=pivot_mass,
       )

       reference = ia_mass_amp(
           halo_mass=pivot_mass,
           a_ia=1.0,
           beta=beta,
           pivot_halo_mass=pivot_mass,
       )

       pdf = np.exp(
           -0.5 * (
               (log_mass[None, :] - median)
               / scatter[:, None]
           )**2
       )
       pdf /= np.trapezoid(
           pdf, log_mass, axis=1,
       )[:, None]

       ratio = np.trapezoid(
           pdf * amplitude, log_mass, axis=1,
       ) / reference

       analytic = np.exp(
           0.5 * (beta * np.log(10) * scatter)**2
       )

       axes[1].plot(
           scatter, ratio,
           color=style.palette[i],
           label=fr"$\beta={beta}$",
       )
       axes[1].plot(
           scatter[::10], analytic[::10],
           linestyle="none",
           marker="o",
           markerfacecolor="none",
           color=style.palette[i],
       )

   axes[0].set(
       xlabel=r"$\log_{10}(M/M_\odot)$",
       ylabel="Probability density",
       xlim=(11.5, 15.5),
   )

   axes[1].set(
       xlabel="Scatter [dex]",
       ylabel=r"$\langle A\rangle/A(M_{\rm median})$",
   )

   for ax in axes:
       ax.legend()

   fig.tight_layout()
   plt.show()

The left panel shows three host mass distributions with identical
median masses but different widths. The right panel shows the population-averaged amplitude computed
using PLIMA for different mass power-law exponents. The open
markers show the analytic lognormal prediction, providing an
independent check of the numerical integration.

A broader distribution increases the average of a positive mass
power law relative to its value at the median mass. The effect
becomes stronger as the mass dependence becomes steeper.

This comparison holds the median, not the arithmetic mean, fixed.
It illustrates why a representative mass cannot generally replace
an average over the full distribution.


Galaxy occupation sensitivity
-----------------------------

The occupation of central galaxies need not be a sharp mass threshold.
A smooth transition allows galaxies to occupy haloes across a range
of masses around the characteristic selection mass.

We vary the width of a smooth central occupation, using the same
error-function form as CCL's halo occupation distribution. No
satellites are included here.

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

   log_mass = np.linspace(11, 15.5, 512)
   mass = 10**log_mass
   z = np.linspace(0.1, 1.5, 40)

   abundance = np.array([
       hmf(cosmo, mass, 1 / (1 + zi))
       for zi in z
   ])

   amplitude = ia_mass_amp(
       halo_mass=mass, a_ia=5, beta=0.5,
   )

   fig, axes = plt.subplots(1, 2, figsize=(10, 4))

   for i, width in enumerate([0.2, 0.5, 1.0]):
       occupation = 0.5 * (
           1 + erf(np.log(mass / 1e13) / width)
       )

       weight = abundance * occupation

       effective = np.trapezoid(
           weight * amplitude, log_mass, axis=1,
       )
       effective /= np.trapezoid(
           weight, log_mass, axis=1,
       )

       label = fr"$\sigma_{{\ln(M/M_\odot)}}={width}$"

       axes[0].plot(
           log_mass, occupation,
           color=style.palette[i], label=label,
       )
       axes[1].plot(
           z, effective,
           color=style.palette[i], label=label,
       )

   axes[0].set(
       xlabel=r"$\log_{10}(M/M_\odot)$",
       ylabel="Central occupation",
   )

   axes[1].set(
       xlabel="Redshift",
       ylabel=r"$A_{\rm eff}$",
   )

   for ax in axes:
       ax.legend()

   fig.tight_layout()
   plt.show()

The left panel shows the mean occupation of central galaxies as a
function of halo mass. The right panel shows the effective alignment
amplitude of each resulting galaxy sample.

A wider transition allows more low-mass haloes to host selected
centrals. Because low-mass haloes are abundant, even a small occupation
there can substantially change the sample average.

The occupation parameters are illustrative, not fitted to a particular
survey. The example demonstrates how uncertainty in galaxy occupation
can propagate into uncertainty in intrinsic alignment predictions.


Galaxy type dependence
----------------------

The red fraction may itself depend on host mass. We illustrate this
using smooth transitions from predominantly blue to predominantly red
populations. Blue galaxies are assumed to have zero alignment response.

The characteristic transition mass determines where the red fraction
reaches one half. Changing this mass modifies the relative abundance
of aligned galaxies without changing the underlying alignment relation
of the red population.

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
   z = np.linspace(0.1, 1.5, 40)

   weight = np.array([
       hmf(cosmo, mass, 1 / (1 + zi))
       for zi in z
   ])

   fig, axes = plt.subplots(1, 2, figsize=(10, 4))

   for i, transition in enumerate([12.5, 13.0, 13.5]):
       fraction = 1 / (
           1 + np.exp(-(log_mass - transition) / 0.3)
       )

       amplitude = ia_mass_amp(
           halo_mass=mass,
           a_ia=5,
           beta=0.5,
           red_frac=fraction,
       )

       effective = np.trapezoid(
           weight * amplitude, log_mass, axis=1,
       )
       effective /= np.trapezoid(
           weight, log_mass, axis=1,
       )

       label = fr"$\log_{{10}}(M_t/M_\odot)={transition}$"

       axes[0].plot(
           log_mass, fraction,
           color=style.palette[i], label=label,
       )
       axes[1].plot(
           z, effective,
           color=style.palette[i], label=label,
       )

   axes[0].set(
       xlabel=r"$\log_{10}(M/M_\odot)$",
       ylabel="Red fraction",
   )

   axes[1].set(
       xlabel="Redshift",
       ylabel=r"$A_{\rm eff}$",
   )

   for ax in axes:
       ax.legend()

   fig.tight_layout()
   plt.show()

The left panel shows the assumed red fractions. The right panel shows
how the mass-dependent dilution changes the effective alignment of the
full sample.

The red fraction and mass scaling must be averaged together when
they are correlated. Multiplying their separate averages generally
gives a different result.

This is analogous to the luminosity-dependent population modelling
discussed in :doc:`populations`, where the composition of the galaxy
sample and the properties of its aligned population jointly determine
the effective alignment amplitude.


Impact on intrinsic alignment power spectra
-------------------------------------------

We now propagate the population average into the NLA power spectra.
The samples differ only in their minimum host mass. The same cosmology
and illustrative alignment relation are used throughout.

PLIMA accepts a redshift-dependent effective amplitude directly,
allowing the galaxy population modelling to remain independent of
the power spectrum calculation.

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
       halo_mass=mass, a_ia=5, beta=0.5,
   )

   fig, axes = plt.subplots(1, 2, figsize=(10, 4))

   for i, threshold in enumerate([12, 13, 14]):
       selected = log_mass >= threshold

       w = weight[:, selected]
       x = log_mass[selected]

       effective = np.trapezoid(
           w * amplitude[selected], x, axis=1,
       )
       effective /= np.trapezoid(w, x, axis=1)

       spectra = ia_pk(
           cosmo, "nla",
           k=k, z=z, amplitude=effective,
       )

       a = 1 / 1.7
       label = fr"$\log_{{10}}(M_{{\rm min}}/M_\odot)={threshold}$"

       axes[0].loglog(
           k, -spectra["matter_intrinsic"](k, a),
           color=style.palette[i], label=label,
       )
       axes[1].loglog(
           k, spectra["intrinsic_intrinsic"](k, a),
           color=style.palette[i], label=label,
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

At redshift 0.7, the matter--intrinsic spectrum scales linearly with
the effective amplitude and the intrinsic--intrinsic spectrum scales
quadratically. The sign of the matter--intrinsic spectrum is reversed
for logarithmic plotting.

The mass selection changes the normalisation but not the scale
dependence within this NLA prescription. Consequently, the differences
between galaxy populations are more pronounced in the
intrinsic--intrinsic spectrum.

This averaging assumes a common deterministic tidal response and
does not describe independent satellite alignment or stochastic
contributions.

See :doc:`../theory/alignment` for the alignment prescription and
:doc:`power_spectra/halo` for the separate halo model treatment.


Redshift evolution of mass-dependent alignments
-----------------------------------------------

The normalisation and slope of the halo mass dependence can both
evolve with redshift. Herle et al. (2026) propose a parametrisation
based on central luminous red galaxies in the FLAMINGO simulations:

.. math::

   A_{\rm IA}(M,z) =
   \alpha_M(z)
   \left(\frac{M}{M_{\rm pivot}}\right)^{\beta_M(z)},

where

.. math::

   \alpha_M(z) = \alpha_0 + \alpha_1 z + \alpha_2 z^2,

   \beta_M(z) = \beta_0 + \beta_1 z + \beta_2 z^2.

We use the coefficients from
`Herle et al. (2026) <https://arxiv.org/abs/2607.00785>`_
and restrict the example to the approximate mass and redshift
range of the simulation calibration.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np

   from plima import ia_mass_z_amp, style

   style.apply()

   z = np.linspace(0, 1.5, 150)
   mass = np.geomspace(1e13, 3e14, 150)

   params = {
       "alpha0": 6.64,
       "alpha1": 12.69,
       "alpha2": -2.18,
       "beta0": 0.88,
       "beta1": -0.50,
       "beta2": 0.26,
       "pivot_halo_mass": 10**13.5,
   }

   fig, axes = plt.subplots(1, 2, figsize=(10, 4))

   for i, zi in enumerate([0, 0.5, 1.0, 1.5]):
       amplitude = ia_mass_z_amp(
           z=zi, halo_mass=mass, **params,
       )

       axes[0].loglog(
           mass, amplitude,
           color=style.palette[i],
           label=fr"$z={zi}$",
       )

   for i, mi in enumerate([1e13, 10**13.5, 1e14, 3e14]):
       amplitude = ia_mass_z_amp(
           z=z, halo_mass=mi, **params,
       )

       axes[1].plot(
           z, amplitude,
           color=style.palette[i],
           label=fr"$\log_{{10}}(M/M_\odot)={np.log10(mi):.2f}$",
       )

   axes[0].set_xlabel(r"$M\ [M_\odot]$")
   axes[1].set_xlabel("Redshift")

   for ax in axes:
       ax.set_ylabel(r"$A_{\rm IA}$")
       ax.legend()

   fig.tight_layout()
   plt.show()

The left panel shows how the mass dependence changes with redshift.
The right panel shows the redshift evolution at fixed host mass.

At the pivot mass, the amplitude is determined entirely by the
evolving normalisation. Away from the pivot, the evolving slope
introduces an additional mass-dependent redshift response.

This prescription is calibrated for central luminous red galaxies
and should not be interpreted as a universal alignment relation
for all galaxy populations.


Population and intrinsic evolution
----------------------------------

Redshift evolution of the effective alignment amplitude can arise
from two distinct sources: evolution of the host halo population
and evolution of the underlying alignment relation.

We separate these effects by considering three cases:

* An evolving population with a fixed alignment relation.
* A fixed population with an evolving alignment relation.
* An evolving population with an evolving alignment relation.

We use illustrative alignment coefficients and a common 200m halo
mass definition throughout this example. The fixed population and
fixed alignment relation are evaluated at a reference redshift of
0.5.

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

   log_mass = np.linspace(12, 15.5, 512)
   mass = 10**log_mass

   occupation = 0.5 * (
       1 + erf(np.log(mass / 1e13) / 0.4)
   )

   weight = np.array([
       hmf(cosmo, mass, 1 / (1 + zi)) * occupation
       for zi in z
   ])

   weight_ref = (
       hmf(cosmo, mass, 1 / (1 + z_ref)) * occupation
   )

   pdf = weight / np.trapezoid(
       weight, log_mass, axis=1,
   )[:, None]

   pdf_ref = weight_ref / np.trapezoid(
       weight_ref, log_mass,
   )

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

   amplitude_ref = ia_mass_z_amp(
       z=z_ref, halo_mass=mass, **params,
   )

   population_only = np.trapezoid(
       pdf * amplitude_ref, log_mass, axis=1,
   )

   alignment_only = np.trapezoid(
       pdf_ref * amplitude, log_mass, axis=1,
   )

   combined = np.trapezoid(
       pdf * amplitude, log_mass, axis=1,
   )

   reference = np.trapezoid(
       pdf_ref * amplitude_ref, log_mass,
   )

   fig, axes = plt.subplots(1, 2, figsize=(10, 4))

   for values, label in [
       (population_only, "Population evolution"),
       (alignment_only, "Alignment evolution"),
       (combined, "Combined evolution"),
   ]:
       axes[0].plot(z, values, label=label)

   population_shift = population_only - reference
   alignment_shift = alignment_only - reference

   interaction = (
       combined - population_only
       - alignment_only + reference
   )

   axes[1].plot(
       z, population_shift,
       label="Population",
   )
   axes[1].plot(
       z, alignment_shift,
       label="Alignment",
   )
   axes[1].plot(
       z, interaction,
       label="Interaction",
   )

   axes[0].set_ylabel(r"$A_{\rm eff}$")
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

All three curves in the left panel coincide at the reference
redshift. Away from this redshift, the evolving halo abundance
and alignment relation produce different responses.

The right panel separates the changes relative to the reference
amplitude into population, alignment and interaction contributions.

The interaction term is

.. math::

   \Delta A_{\rm interaction}(z) =
   \int \mathrm{d}\log_{10}(M/M_\odot)\,
   \left[p(M,z)-p(M,z_{\rm ref})\right]
   \left[A(M,z)-A(M,z_{\rm ref})\right].

The total change in effective amplitude is the sum of these three
contributions. The interaction term accounts for the fact that
the evolving alignment relation is averaged over an evolving
host mass distribution.

Consequently, an observed redshift dependence of intrinsic
alignments cannot generally be attributed to evolution of the
underlying alignment physics alone.


Representative mass approximation
---------------------------------

Instead of integrating over the full host mass distribution, one
can evaluate the alignment relation at a representative mass.
Here we compare three choices:

* The arithmetic mean host mass.
* The geometric mean host mass.
* The full population average.

The arithmetic and geometric means are defined as

.. math::

   \overline{M} =
   \int \mathrm{d}\log_{10}(M/M_\odot)\,p(M,z)M,

   M_{\rm geom} =
   M_\odot\,10^{\int \mathrm{d}\log_{10}(M/M_\odot)\,
   p(M,z)\log_{10}(M/M_\odot)}.

We use a smooth central occupation and vary the exponent of the
mass-dependent alignment relation.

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

   z = np.linspace(0, 1.5, 100)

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

   mean_mass = np.trapezoid(
       pdf * mass, log_mass, axis=1,
   )

   geometric_mass = 10**np.trapezoid(
       pdf * log_mass, log_mass, axis=1,
   )

   fig, axes = plt.subplots(1, 2, figsize=(10, 4))

   for i, beta in enumerate([0.44, 0.88, 1.5]):
       amplitude = ia_mass_amp(
           halo_mass=mass, a_ia=5, beta=beta,
       )

       effective = np.trapezoid(
           pdf * amplitude, log_mass, axis=1,
       )

       mean_amplitude = ia_mass_amp(
           halo_mass=mean_mass,
           a_ia=5,
           beta=beta,
       )

       geometric_amplitude = ia_mass_amp(
           halo_mass=geometric_mass,
           a_ia=5,
           beta=beta,
       )

       label = fr"$\beta={beta}$"

       axes[0].plot(
           z,
           100 * (mean_amplitude / effective - 1),
           color=style.palette[i],
           label=label,
       )

       axes[1].plot(
           z,
           100 * (geometric_amplitude / effective - 1),
           color=style.palette[i],
           label=label,
       )

   axes[0].set_title("Arithmetic mean mass")
   axes[1].set_title("Geometric mean mass")

   for ax in axes:
       ax.axhline(0, color="grey", linewidth=1)
       ax.set(
           xlabel="Redshift",
           ylabel="Relative amplitude error [%]",
       )
       ax.legend()

   fig.tight_layout()
   plt.show()

The two panels show the fractional error introduced by replacing
the full population average with a representative mass.

For a positive amplitude normalisation and a mass exponent
between zero and one, the mass dependence is concave. Evaluating
the amplitude at the arithmetic mean mass therefore overestimates
the population average. For an exponent greater than one, the
opposite holds.

The geometric mean mass generally underestimates the population
average for a nonzero power-law exponent, since the amplitude
is a convex function of logarithmic mass.

For a pure mass power law with a nonzero exponent, an exact
alignment-weighted effective mass can instead be defined as

.. math::

   M_{\rm IA} =
   \left\langle M^\beta\right\rangle^{1/\beta}.

Unlike the arithmetic or geometric mean, this effective mass
depends explicitly on the alignment prescription.

The example illustrates why the representative mass appropriate
for one observable need not be appropriate for another.
