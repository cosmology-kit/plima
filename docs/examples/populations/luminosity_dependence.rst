Luminosity-dependent galaxy populations
=======================================

The intrinsic alignment signal of a galaxy sample depends on
its composition, luminosity distribution and redshift evolution.
These properties are described by luminosity functions and
the selection criteria of the survey.

The following examples combine `LFKit
<https://cosmology-kit.github.io/lfkit/>`_ and PLIMA to explore
how galaxy population modelling affects intrinsic alignments
predictions.

Luminosity function modelling in surveys
----------------------------------------

The intrinsic alignment signal of a galaxy sample depends on
which galaxies are observed and how their properties evolve
with redshift. A magnitude-limited survey selects different
galaxy populations at different redshifts, changing both the
fraction of red galaxies and their luminosity distribution.

This example follows the joint modelling framework of
:cite:t:`sarcevic2025jmas`, using the LSST Year 1 and Year 10
source samples. LFKit describes the evolving galaxy populations
and their magnitude selection, while PLIMA converts these
quantities into intrinsic alignment amplitudes and power spectra.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from lfkit.corrections import make_poggianti_corrections
   from lfkit.lf import (
       lf_weighted_average,
       luminosity_weight,
       red_fraction,
   )
   from lfkit.models import evolving_schechter
   from lfkit.photometry import absolute_magnitude
   from plima import ia_lumfunc_amp, ia_pk, style

   style.apply()

   cosmo = ccl.Cosmology(
       Omega_c=0.3156 - 0.0491685,
       Omega_b=0.0491685,
       sigma8=0.831,
       n_s=0.9645,
       h=0.6727,
       transfer_function="eisenstein_hu",
       matter_power_spectrum="halofit",
   )

   z = np.arange(0.01, 3.01, 0.01)
   k = np.geomspace(1e-3, 10, 128)

   k_func, e_func = make_poggianti_corrections(
       band="r",
       gal_type="E",
       original_z_for_e=True,
   )

   corrections = {
       "h": cosmo["h"],
       "k_correction": k_func(z),
       "e_correction": e_func(z),
   }

   total = {
       "phi_kwargs": {"phi_0_star": 0.0094, "p": -0.3},
       "m_star_kwargs": {"m_0_star": -20.70, "q": 1.23},
       "alpha_kwargs": {"alpha": -1.23},
   }

   ia_params = {
       "a_ia": 5.92,
       "eta_low_z": -0.47,
       "eta_high_z": 0.0,
       "low_z_pivot": 0.3,
       "high_z_pivot": 0.75,
   }

   fig, axes = plt.subplots(2, 2, figsize=(11, 8))

   for i, (year, limit, p, q) in enumerate(
       [
           ("Y1", 24.1, -3.0, 2.8),
           ("Y10", 25.3, -2.1, 2.0),
       ]
   ):
       red = {
           "phi_kwargs": {"phi_0_star": 0.0111, "p": p},
           "m_star_kwargs": {"m_0_star": -20.34, "q": q},
           "alpha_kwargs": {"alpha": -0.8},
       }

       m = np.arange(0.0, limit + 0.1, 0.1)

       bounds = {
           "m_bright": absolute_magnitude(
               cosmo, z, m[0], **corrections,
           ),
           "m_faint": absolute_magnitude(
               cosmo, z, m[-1], **corrections,
           ),
           "n_m": m.size,
       }

       fraction = red_fraction(
           z, evolving_schechter, evolving_schechter,
           red_lf_kwargs=red,
           total_lf_kwargs=total,
           **bounds,
       )

       average = lf_weighted_average(
           z, evolving_schechter,
           lf_kwargs=red,
           weight=luminosity_weight,
           weight_kwargs={"m_reference": -22.0, "beta": 1.1},
           **bounds,
       )

       params = {
           **ia_params,
           "red_frac": fraction,
           "luminosity_weighted_average": average,
       }

       amplitude = ia_lumfunc_amp(z=z, **params)

       spectra = ia_pk(
           cosmo, "nla_lumfunc",
           k=k, z=z, **params,
       )

       color = style.palette[i]

       axes[0, 0].plot(
           z, fraction, color=color, label=year,
       )

       axes[0, 1].plot(
           z, average, color=color, label=year,
       )

       axes[1, 0].plot(
           z, amplitude, color=color, label=year,
       )

       axes[1, 1].loglog(
           k, -spectra["matter_intrinsic"](k, 0.5),
           color=color, label=year,
       )

   axes[0, 0].set_ylabel(r"$f_{\rm red}(z)$")
   axes[0, 1].set_ylabel(
       r"$\langle (L/L_0)^\beta\rangle_{\rm red}$"
   )
   axes[1, 0].set_ylabel(r"$A_{\rm IA}(z)$")

   for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
       ax.set_xlabel("Redshift")
       ax.set_xlim(0, 3)

   axes[1, 1].set(
       xlabel=r"$k\ [\mathrm{Mpc}^{-1}]$",
       ylabel=r"$-P_{\delta I}\ [\mathrm{Mpc}^3]$",
   )

   for ax in axes.flat:
       ax.legend()

   fig.tight_layout()
   plt.show()

The upper left panel shows the red galaxy fraction within each
survey sample. The upper right panel shows the average
luminosity-dependent alignment weight of the selected red
galaxies. These two quantities describe different effects:
the abundance of aligned galaxies and their relative alignment
strength.

The lower left panel combines these quantities with the explicit
redshift evolution of the alignment model. The resulting amplitude
is non-monotonic even though the additional high-redshift evolution
exponent is zero. The turnover therefore arises from the evolution
and selection of the galaxy population together with the baseline
redshift dependence.

The lower right panel shows the matter--intrinsic power spectra
at redshift :math:`z=1`. Since both samples use the same cosmology and
NLA prescription, their different alignment amplitudes change
the normalisation of the spectra rather than their scale
dependence. The sign is reversed for logarithmic plotting.

Photometric band dependence
---------------------------

Galaxy luminosity depends on the photometric band in which it
is measured. Different bands sample different parts of the galaxy
spectrum and consequently provide different descriptions of the
luminosity distribution and its evolution.

Here we use the evolving Schechter luminosity functions for red
galaxies in the five optical GAMA bands from Table 5 of
`Loveday et al. (2012) <https://arxiv.org/abs/1111.0166>`_.
We adopt the same intrinsic alignment prescription and reference
magnitude across all bands to isolate the effect of the different
luminosity functions and magnitude ranges.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from lfkit.lf import (
       lf_weighted_average,
       luminosity_weight,
   )
   from lfkit.models import evolving_schechter
   from plima import ia_lumfunc_amp, ia_pk, style

   style.apply()

   cosmo = ccl.CosmologyVanillaLCDM()
   z = np.linspace(0.01, 3.0, 300)
   k = np.geomspace(1e-3, 10, 128)

   # Table 5: phi_star, M_star, alpha, Q, P, M_bright, M_faint.
   red_lfs = {
       "u": (0.0428, -17.32, -0.14, 6.4, -8.1, -23, -15),
       "g": (0.0126, -19.30, -0.43, 3.6, -3.9, -24, -16),
       "r": (0.0111, -20.34, -0.57, 1.8, -1.2, -24, -16),
       "i": (0.0116, -20.73, -0.54, 2.0, -1.8, -25, -17),
       "z": (0.0132, -20.97, -0.49, 2.4, -2.7, -25, -17),
   }

   ia_params = {
       "a_ia": 5.92,
       "eta_low_z": -0.47,
       "eta_high_z": 0.0,
   }

   fig, axes = plt.subplot_mosaic(
       [
           ["amp", "amp", "amp", "amp"],
           ["gi", "gi", "ii", "ii"],
       ],
       figsize=(11, 8),
   )

   for i, (band, values) in enumerate(red_lfs.items()):
       phi, m_star, alpha, q, p, bright, faint = values

       red = {
           "phi_kwargs": {"phi_0_star": phi, "p": p},
           "m_star_kwargs": {"m_0_star": m_star, "q": q},
           "alpha_kwargs": {"alpha": alpha},
       }

       average = lf_weighted_average(
           z, evolving_schechter,
           lf_kwargs=red,
           m_bright=bright,
           m_faint=faint,
           weight=luminosity_weight,
           weight_kwargs={
               "m_reference": -22.0,
               "beta": 1.1,
           },
       )

       amplitude = ia_lumfunc_amp(
           z=z,
           luminosity_weighted_average=average,
           red_frac=1.0,
           **ia_params,
       )

       color = style.palette[i]

       # Indicate the less reliable redshift ranges.
       z_max = {"u": 0.2, "g": 0.3}.get(band, 0.5)
       valid = z <= z_max

       axes["amp"].plot(
           z[valid], amplitude[valid],
           color=color, label=band,
       )

       if not np.all(valid):
           axes["amp"].plot(
               z[~valid], amplitude[~valid],
               color=color, linestyle="--",
           )

       spectra = ia_pk(
           cosmo, "nla_lumfunc",
           k=k, z=z,
           luminosity_weighted_average=average,
           red_frac=1.0,
           **ia_params,
       )

       axes["gi"].loglog(
           k, -spectra["matter_intrinsic"](k, 0.5),
           color=color, label=band,
       )

       axes["ii"].loglog(
           k, spectra["intrinsic_intrinsic"](k, 0.5),
           color=color, label=band,
       )

   axes["amp"].set(
       xlabel="Redshift",
       ylabel=r"$A_{\rm IA}(z)$",
       xlim=(0, 3),
   )

   axes["gi"].set(
       xlabel=r"$k\ [\mathrm{Mpc}^{-1}]$",
       ylabel=r"$-P_{\delta I}\ [\mathrm{Mpc}^3]$",
   )

   axes["ii"].set(
       xlabel=r"$k\ [\mathrm{Mpc}^{-1}]$",
       ylabel=r"$P_{II}\ [\mathrm{Mpc}^3]$",
   )

   for ax in axes.values():
       ax.legend(title="Photometric band")

   fig.tight_layout()
   plt.show()

The upper panel shows the effective alignment amplitude for a
purely red galaxy sample in each photometric band. With no
dilution from blue galaxies, the differences arise from the
shape of the luminosity function, its luminosity evolution and
the selected magnitude range. The luminosity function
normalisation cancels in the weighted average.

The lower panels show the corresponding
matter--intrinsic and intrinsic--intrinsic power spectra
at redshift :math:`z=1`. Within the NLA model, the former scales
linearly with the effective alignment amplitude, whereas
the latter scales quadratically. Differences between
photometric bands therefore have a stronger relative
effect on the intrinsic--intrinsic power spectrum.

The dashed curves indicate extrapolation beyond the reliable
redshift ranges of the GAMA fits. The power spectra are also
evaluated in this extrapolated regime. These results illustrate
sensitivity to the luminosity proxy rather than a calibrated
physical wavelength dependence of intrinsic alignments.


Comparison of alignment prescriptions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Different intrinsic alignment prescriptions assign different
alignment strengths to galaxies of a given luminosity and
redshift. Averaging these prescriptions over the same galaxy
luminosity function allows us to compare their effective
alignment amplitudes.

For each photometric band, we calculate

.. math::

   A_{\rm eff}(z) =
   \frac{
       \int \phi_{\rm red}(M,z) A_{\rm IA}(M,z)\,\mathrm{d}M
   }{
       \int \phi_{\rm red}(M,z)\,\mathrm{d}M
   }.

We compare a single luminosity power law, a broken luminosity
power law and a luminosity function dependent prescription
with additional high-redshift evolution.

All prescriptions use the same reference magnitude, amplitude
normalisation and baseline redshift evolution. The parameter
values are illustrative rather than observational best fits.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np

   from lfkit.lf import lf_weighted_average, luminosity_weight
   from lfkit.models import evolving_schechter
   from lfkit.photometry.luminosities import luminosity_ratio
   from plima import (
       ia_lum_amp,
       ia_lum_broken_amp,
       ia_lumfunc_amp,
       style,
   )

   style.apply()
   colors = style.get_colors(3)

   z = np.linspace(0.01, 3.0, 300)

   # Table 5 of Loveday et al. (2012).
   red_lfs = {
       "g": (0.0126, -19.30, -0.43, 3.6, -3.9, -24, -16),
       "r": (0.0111, -20.34, -0.57, 1.8, -1.2, -24, -16),
       "i": (0.0116, -20.73, -0.54, 2.0, -1.8, -25, -17),
   }

   m_reference = -22.0
   a_ia = 5.92
   eta = -0.47
   pivot = 0.3
   beta = 1.1

   fig, axes = plt.subplots(
       1, 3, figsize=(14, 4.5),
       sharex=True, sharey=True,
   )

   for ax, (band, values) in zip(axes, red_lfs.items()):
       phi, m_star, alpha, q, p, bright, faint = values

       red = {
           "phi_kwargs": {"phi_0_star": phi, "p": p},
           "m_star_kwargs": {"m_0_star": m_star, "q": q},
           "alpha_kwargs": {"alpha": alpha},
       }

       bounds = {
           "lf_kwargs": red,
           "m_bright": bright,
           "m_faint": faint,
       }

       single = lf_weighted_average(
           z, evolving_schechter,
           weight=lambda m, z: ia_lum_amp(
               z=z,
               a_ia=a_ia,
               luminosity_ratio=luminosity_ratio(m, m_reference),
               beta=beta,
               eta=eta,
               pivot_redshift=pivot,
           ),
           **bounds,
       )

       broken = lf_weighted_average(
           z, evolving_schechter,
           weight=lambda m, z: ia_lum_broken_amp(
               z=z,
               a_ia=a_ia,
               luminosity_ratio=luminosity_ratio(m, m_reference),
               break_ratio=1.0,
               beta_low=0.0,
               beta_high=beta,
               eta=eta,
               pivot_redshift=pivot,
           ),
           **bounds,
       )

       average = lf_weighted_average(
           z, evolving_schechter,
           weight=luminosity_weight,
           weight_kwargs={
               "m_reference": m_reference,
               "beta": beta,
           },
           **bounds,
       )

       lumfunc = ia_lumfunc_amp(
           z=z,
           a_ia=a_ia,
           luminosity_weighted_average=average,
           red_frac=1.0,
           eta_low_z=eta,
           eta_high_z=1.0,
           low_z_pivot=pivot,
           high_z_pivot=0.75,
       )

       amplitudes = {
           "Single power law": single,
           "Broken power law": broken,
           "LF dependent": lumfunc,
       }

       z_max = 0.3 if band == "g" else 0.5
       valid = z <= z_max

       for color, (label, amplitude) in zip(
           colors, amplitudes.items(),
       ):
           ax.plot(
               z[valid], amplitude[valid],
               color=color, label=label,
           )

           start = np.flatnonzero(valid)[-1]

           ax.plot(
               z[start:], amplitude[start:],
               color=color, linestyle="--",
           )

       ax.set(
           title=f"{band}-band",
           xlabel="Redshift",
           xlim=(0, 3),
       )

   axes[0].set_ylabel(r"$A_{\rm IA}(z)$")
   axes[0].legend()

   fig.tight_layout()
   plt.show()

Each panel compares the effective alignment amplitudes
obtained using the same red galaxy luminosity function.

The single power law assigns progressively smaller alignment
weights to fainter galaxies. The broken power law instead
assumes a constant alignment strength below the reference
luminosity, increasing the relative contribution of faint
galaxies.

The luminosity function dependent prescription coincides
with the single power law below the high-redshift pivot
but introduces additional redshift evolution above it.

Differences between photometric bands reflect the interplay
between the luminosity distribution and the adopted alignment
prescription. The dashed curves indicate extrapolation beyond
the reliable redshift ranges of the luminosity function fits.

These comparisons illustrate model sensitivity rather than
a calibrated wavelength dependence of intrinsic alignments.

Luminosity function parameter sensitivity
-----------------------------------------

An evolving Schechter luminosity function is described by
five parameters that control the luminosity distribution,
number density and redshift evolution of a galaxy population.

Here we vary each parameter of the red galaxy luminosity
function independently, keeping the remaining parameters,
blue galaxy luminosity function, magnitude selection and
intrinsic alignment prescription fixed. The total galaxy
population is constructed as the sum of the red and blue
populations, ensuring a physically consistent red galaxy
fraction.

The parameter ranges are chosen to illustrate their individual
effects on the effective alignment amplitude. They are not
intended to represent observational constraints.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from lfkit.corrections import make_poggianti_corrections
   from lfkit.lf import (
       lf_weighted_average,
       luminosity_weight,
       integrated_number_density,
   )
   from lfkit.models import evolving_schechter
   from lfkit.photometry import absolute_magnitude
   from plima import ia_lumfunc_amp, style

   style.apply()
   colors = style.get_colors(3)

   cosmo = ccl.Cosmology(
       Omega_c=0.3156 - 0.0491685,
       Omega_b=0.0491685,
       sigma8=0.831,
       n_s=0.9645,
       h=0.6727,
       transfer_function="eisenstein_hu",
       matter_power_spectrum="halofit",
   )

   red = {
       "phi_kwargs": {"phi_0_star": 0.0111, "p": -2.1},
       "m_star_kwargs": {"m_0_star": -20.34, "q": 2.0},
       "alpha_kwargs": {"alpha": -0.8},
   }

   blue = {
       "phi_kwargs": {"phi_0_star": 0.0094, "p": -0.3},
       "m_star_kwargs": {"m_0_star": -20.70, "q": 1.23},
       "alpha_kwargs": {"alpha": -1.23},
   }

   ia_params = {
       "a_ia": 5.92,
       "eta_low_z": -0.47,
       "eta_high_z": 0.0,
   }

   z = np.linspace(0.01, 3.0, 300)

   k_func, e_func = make_poggianti_corrections(
       band="r",
       gal_type="E",
       original_z_for_e=True,
   )

   corrections = {
       "h": cosmo["h"],
       "k_correction": k_func(z),
       "e_correction": e_func(z),
   }

   bounds = {
       "m_bright": absolute_magnitude(
           cosmo, z, 0.0, **corrections,
       ),
       "m_faint": absolute_magnitude(
           cosmo, z, 25.3, **corrections,
       ),
   }

   blue_density = integrated_number_density(
       z, evolving_schechter,
       lf_kwargs=blue,
       **bounds,
   )

   variations = [
       ("alpha_kwargs", "alpha", [-1.0, -0.75, -0.5], r"\alpha"),
       ("m_star_kwargs", "m_0_star", [-19, -20, -21], r"M_0^\star"),
       ("m_star_kwargs", "q", [1.5, 2.0, 2.5], "Q"),
       ("phi_kwargs", "p", [-2.5, -2.1, -1.7], "P"),
       ("phi_kwargs", "phi_0_star", [0.005, 0.010, 0.015], r"\phi_0^\star"),
   ]

   fig, axes = plt.subplot_mosaic(
       [
           ["a", "a", "b", "b", "c", "c"],
           [".", "d", "d", "e", "e", "."],
       ],
       figsize=(14, 8),
   )

   for ax, (group, parameter, values, symbol) in zip(
       axes.values(), variations,
   ):

       for i, value in enumerate(values):
           params = {
               **red,
               group: {**red[group], parameter: value},
           }

           average = lf_weighted_average(
               z, evolving_schechter,
               lf_kwargs=params,
               weight=luminosity_weight,
               weight_kwargs={"m_reference": -22.0, "beta": 1.1},
               **bounds,
           )

           red_density = integrated_number_density(
               z, evolving_schechter,
               lf_kwargs=params,
               **bounds,
           )

           fraction = red_density / (red_density + blue_density)

           amplitude = ia_lumfunc_amp(
               z=z,
               red_frac=fraction,
               luminosity_weighted_average=average,
               **ia_params,
           )

           ax.plot(
               z, amplitude,
               color=colors[i],
               label=fr"${symbol}={value:g}$",
           )

       ax.set(
           xlabel="Redshift",
           ylabel=r"$A_{\rm IA}(z)$",
           xlim=(0, 3),
       )
       ax.legend(loc="upper left")

   fig.tight_layout()
   plt.show()

The first three panels show the effects of the faint-end slope
:math:`\alpha`, the characteristic magnitude :math:`M_0^\star`
and the luminosity evolution parameter :math:`Q`. These parameters
change the relative abundance of galaxies at different
luminosities and therefore affect the luminosity-weighted
alignment response. They can also change the red galaxy
fraction in the full sample.

The next two panels show the effects of the density evolution
parameter :math:`P` and the characteristic number density
:math:`\phi_0^\star`. These parameters change the abundance
of red galaxies without changing the shape of their luminosity
function at a given redshift.

For a purely red galaxy sample, the luminosity function
normalisation cancels in the weighted average. Density evolution
affects the effective amplitude through population mixing instead.
Independent measurements of galaxy number densities and population
fractions can therefore help distinguish density evolution from
changes in intrinsic alignment strength.

Survey depth
------------

The limiting apparent magnitude of a survey determines the
faintest galaxies that enter its observed sample. At a given
redshift, a deeper survey includes galaxies with lower intrinsic
luminosities than a shallower survey.

Because galaxy luminosity and colour are related to intrinsic
alignment strength, changing the survey depth can alter the
effective alignment signal even when the underlying galaxy
population and alignment prescription remain unchanged. Here
we compare four apparent magnitude limits using the same
evolving red and total galaxy luminosity functions.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from lfkit.corrections import make_poggianti_corrections
   from lfkit.lf import (
       lf_weighted_average,
       luminosity_weight,
       red_fraction,
   )
   from lfkit.models import evolving_schechter
   from lfkit.photometry import absolute_magnitude
   from plima import ia_lumfunc_amp, style

   style.apply()
   colors = style.get_colors(4)

   cosmo = ccl.Cosmology(
       Omega_c=0.3156 - 0.0491685,
       Omega_b=0.0491685,
       sigma8=0.831,
       n_s=0.9645,
       h=0.6727,
       transfer_function="eisenstein_hu",
       matter_power_spectrum="halofit",
   )

   red = {
       "phi_kwargs": {"phi_0_star": 0.0111, "p": -2.1},
       "m_star_kwargs": {"m_0_star": -20.34, "q": 2.0},
       "alpha_kwargs": {"alpha": -0.8},
   }

   total = {
       "phi_kwargs": {"phi_0_star": 0.0094, "p": -0.3},
       "m_star_kwargs": {"m_0_star": -20.70, "q": 1.23},
       "alpha_kwargs": {"alpha": -1.23},
   }

   ia_params = {
       "a_ia": 5.92,
       "eta_low_z": -0.47,
       "eta_high_z": 0.0,
   }

   z = np.linspace(0.01, 3.0, 300)

   k_func, e_func = make_poggianti_corrections(
       band="r",
       gal_type="E",
       original_z_for_e=True,
   )

   corrections = {
       "h": cosmo["h"],
       "k_correction": k_func(z),
       "e_correction": e_func(z),
   }

   fig, axes = plt.subplots(1, 2, figsize=(11, 5))

   for i, limit in enumerate([23.0, 24.1, 25.3, 26.5]):
       bounds = {
           "m_bright": absolute_magnitude(
               cosmo, z, 0.0, **corrections,
           ),
           "m_faint": absolute_magnitude(
               cosmo, z, limit, **corrections,
           ),
       }

       fraction = red_fraction(
           z, evolving_schechter, evolving_schechter,
           red_lf_kwargs=red,
           total_lf_kwargs=total,
           **bounds,
       )

       average = lf_weighted_average(
           z, evolving_schechter,
           lf_kwargs=red,
           weight=luminosity_weight,
           weight_kwargs={"m_reference": -22.0, "beta": 1.1},
           **bounds,
       )

       amplitude = ia_lumfunc_amp(
           z=z,
           red_frac=fraction,
           luminosity_weighted_average=average,
           **ia_params,
       )

       label = fr"$m_{{\rm lim}}={limit:g}$"

       axes[0].plot(
           z, fraction,
           color=colors[i], label=label,
       )
       axes[1].plot(
           z, amplitude,
           color=colors[i], label=label,
       )

   axes[0].set_ylabel(r"$f_{\rm red}(z)$")
   axes[1].set_ylabel(r"$A_{\rm IA}(z)$")

   for ax in axes:
       ax.set(xlabel="Redshift", xlim=(0, 3))
       ax.legend()

   fig.tight_layout()
   plt.show()

The left panel shows how the fraction of red galaxies changes
with redshift as the magnitude limit is varied. The right panel
shows the resulting effective intrinsic alignment amplitude.

A deeper survey does not necessarily produce a stronger
alignment signal simply because it detects more galaxies.
Additional faint galaxies can change both the red galaxy
fraction and the average luminosity-dependent alignment weight.

Changing survey depth modifies both population composition
and luminosity weighting. Comparing samples with different magnitude
limits can therefore help distinguish selection effects from
explicit alignment evolution, provided their luminosity functions
and selection criteria are consistently modelled.


Red galaxy fraction
-------------------

The effective intrinsic alignment amplitude of a galaxy sample
depends on the relative abundance of its constituent populations.
If blue galaxies have negligible intrinsic alignments, their
presence dilutes the alignment signal of the red galaxy population.

In this limit, the effective alignment amplitude is

.. math::

   A_{\rm IA}(z) = f_{\rm red}(z) A_{\rm red}(z),

where :math:`A_{\rm red}(z)` includes the luminosity dependence
and explicit redshift evolution of the red galaxy alignment
amplitude.

Here we compare four illustrative red galaxy fraction
prescriptions while keeping the red galaxy luminosity function,
magnitude range and intrinsic alignment parameters fixed.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np

   from lfkit.lf import lf_weighted_average, luminosity_weight
   from lfkit.models import evolving_schechter
   from plima import ia_lumfunc_amp, style

   style.apply()
   colors = style.get_colors(4)

   z = np.linspace(0.01, 3.0, 300)

   red = {
       "phi_kwargs": {"phi_0_star": 0.0111, "p": -1.2},
       "m_star_kwargs": {"m_0_star": -20.34, "q": 1.8},
       "alpha_kwargs": {"alpha": -0.57},
   }

   average = lf_weighted_average(
       z, evolving_schechter,
       lf_kwargs=red,
       m_bright=-24,
       m_faint=-16,
       weight=luminosity_weight,
       weight_kwargs={
           "m_reference": -22.0,
           "beta": 1.1,
       },
   )

   fractions = {
       "Purely red": np.ones_like(z),
       "Constant": np.full_like(z, 0.5),
       "Slow evolution": 0.8 * np.exp(-0.5 * z),
       "Fast evolution": 0.8 * np.exp(-1.5 * z),
   }

   fig, axes = plt.subplots(1, 2, figsize=(11, 5))

   for color, (label, fraction) in zip(
       colors, fractions.items(),
   ):
       amplitude = ia_lumfunc_amp(
           z=z,
           a_ia=5.92,
           red_frac=fraction,
           luminosity_weighted_average=average,
           eta_low_z=-0.47,
           eta_high_z=0.0,
       )

       axes[0].plot(
           z, fraction,
           color=color, label=label,
       )

       valid = z <= 0.5
       start = np.flatnonzero(valid)[-1]

       axes[1].plot(
           z[valid], amplitude[valid],
           color=color, label=label,
       )

       axes[1].plot(
           z[start:], amplitude[start:],
           color=color, linestyle="--",
       )

   axes[0].set_ylabel(r"$f_{\rm red}(z)$")
   axes[0].set_ylim(0, 1.05)

   axes[1].set_ylabel(r"$A_{\rm IA}(z)$")

   for ax in axes:
       ax.set(xlabel="Redshift", xlim=(0, 3))
       ax.legend()

   fig.tight_layout()
   plt.show()

The left panel shows the assumed red galaxy fractions.
The right panel shows their effect on the effective
intrinsic alignment amplitude.

A constant red galaxy fraction is exactly degenerate with
the overall alignment normalisation. A redshift-dependent fraction
can additionally mimic explicit alignment redshift evolution.
Whether this degeneracy can be broken depends on the functional
forms of the two evolution prescriptions. Independent measurements
of population fractions provide additional information.

The red galaxy luminosity function corresponds to the
GAMA r-band fit used in the preceding photometric band
example. Dashed amplitude curves indicate extrapolation
beyond its reliable redshift range.

The red galaxy fractions are illustrative and are not
derived from observationally calibrated galaxy populations.


Population and alignment degeneracies
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Population evolution can mimic both the normalisation and
redshift dependence of the intrinsic alignment amplitude.

Consider a red galaxy fraction described by

.. math::

   f_{\rm red}(z) =
   f_0 \left(\frac{1+z}{1+z_0}\right)^\gamma,

where :math:`f_0` is the red galaxy fraction at the pivot
redshift and :math:`\gamma` describes its evolution.

Using the same pivot for the explicit alignment redshift
dependence, and neglecting additional high-redshift evolution,
the effective amplitude becomes

.. math::

   A_{\rm IA}(z) =
   A_0 f_0
   \left(\frac{1+z}{1+z_0}\right)^{\eta+\gamma}
   \left\langle
       \left(\frac{L}{L_0}\right)^\beta
   \right\rangle_{\rm red}.

The effective amplitude therefore depends on the product
:math:`A_0 f_0` and the sum :math:`\eta+\gamma`, rather than
on the four parameters independently.

.. plot::
   :include-source: True
   :align: center

   import matplotlib.pyplot as plt
   import numpy as np

   from matplotlib.colors import TwoSlopeNorm

   from lfkit.lf import lf_weighted_average, luminosity_weight
   from lfkit.models import evolving_schechter
   from plima import ia_lumfunc_amp, style

   style.apply()

   z = np.array([0.5, 1.5])
   pivot = 0.3

   red = {
       "phi_kwargs": {"phi_0_star": 0.0111, "p": -1.2},
       "m_star_kwargs": {"m_0_star": -20.34, "q": 1.8},
       "alpha_kwargs": {"alpha": -0.57},
   }

   average = lf_weighted_average(
       z, evolving_schechter,
       lf_kwargs=red,
       m_bright=-24,
       m_faint=-16,
       weight=luminosity_weight,
       weight_kwargs={
           "m_reference": -22.0,
           "beta": 1.1,
       },
   )

   a_fid = 5.92
   f_fid = 0.5
   eta_fid = -0.47
   gamma_fid = -1.0

   x = (1 + z) / (1 + pivot)

   fiducial = ia_lumfunc_amp(
       z=z,
       a_ia=a_fid,
       red_frac=f_fid * x**gamma_fid,
       luminosity_weighted_average=average,
       eta_low_z=eta_fid,
       low_z_pivot=pivot,
   )

   a_values = np.linspace(2.0, 10.0, 81)
   f_values = np.linspace(0.2, 0.8, 81)

   eta_values = np.linspace(-1.5, 0.5, 81)
   gamma_values = np.linspace(-2.0, 0.0, 81)

   normalisation = np.empty(
       (f_values.size, a_values.size, z.size),
   )

   evolution = np.empty(
       (gamma_values.size, eta_values.size, z.size),
   )

   for i, fraction in enumerate(f_values):
       for j, amplitude in enumerate(a_values):
           normalisation[i, j] = ia_lumfunc_amp(
               z=z,
               a_ia=amplitude,
               red_frac=fraction * x**gamma_fid,
               luminosity_weighted_average=average,
               eta_low_z=eta_fid,
               low_z_pivot=pivot,
           )

   for i, gamma in enumerate(gamma_values):
       for j, eta in enumerate(eta_values):
           evolution[i, j] = ia_lumfunc_amp(
               z=z,
               a_ia=a_fid,
               red_frac=f_fid * x**gamma,
               luminosity_weighted_average=average,
               eta_low_z=eta,
               low_z_pivot=pivot,
           )

   results = [
       (
           a_values, f_values,
           normalisation / fiducial - 1,
           a_fid, f_fid,
           r"IA amplitude $A_0$",
           r"Red galaxy fraction $f_0$",
       ),
       (
           eta_values, gamma_values,
           evolution / fiducial - 1,
           eta_fid, gamma_fid,
           r"IA redshift evolution $\eta$",
           r"Red fraction evolution $\gamma$",
       ),
   ]

   vmax = np.percentile(
       np.abs([result[2][:, :, -1] for result in results]),
       90,
   )

   norm = TwoSlopeNorm(
       vmin=-vmax, vcenter=0, vmax=vmax,
   )

   fig, axes = plt.subplots(
       1, 2, figsize=(12, 5),
       layout="constrained",
   )

   for ax, result in zip(axes, results):
       xx, yy, delta, x_fid, y_fid, xlabel, ylabel = result

       image = ax.pcolormesh(
           xx, yy, delta[:, :, -1],
           cmap=style.cmap,
           norm=norm,
           shading="auto",
       )

       for i, zi in enumerate(z[::-1]):
           index = z.size - i - 1

           ax.contour(
               xx, yy, delta[:, :, index],
               levels=[0.0],
               colors=["white", "black"][i],
               linestyles=["-", "--"][i],
               linewidths=[3, 1.5][i],
           )

           ax.plot(
               [], [],
               color=["white", "black"][i],
               linestyle=["-", "--"][i],
               label=fr"$z={zi:g}$",
           )

       ax.scatter(
           x_fid, y_fid,
           marker="o",
           facecolor="white",
           edgecolor="black",
           linewidth=1.0,
           s=90,
           label="Fiducial",
           zorder=5,
       )

       ax.set(xlabel=xlabel, ylabel=ylabel)
       ax.legend(loc="lower left", facecolor="0.7")

   fig.colorbar(
       image,
       ax=axes,
       label=r"$\Delta_A(z=1.5)$",
       ticks=np.linspace(-vmax, vmax, 5),
       extend="both",
   )

   plt.show()

The colour map shows the fractional deviation from the
fiducial alignment amplitude at :math:`z=1.5`.

The left panel illustrates the degeneracy between the
intrinsic alignment normalisation and the red galaxy fraction.
The equal-amplitude contours follow

.. math::

   A_0 f_0 = A_0^{\rm fid} f_0^{\rm fid}.

The right panel illustrates the degeneracy between population
evolution and explicit alignment redshift evolution. The
equal-amplitude contours follow

.. math::

   \eta+\gamma = \eta^{\rm fid}+\gamma^{\rm fid}.

In both panels, the contours at different redshifts overlap.
Unlike degeneracies involving luminosity evolution, these
degeneracies cannot be broken by measuring the effective
alignment amplitude at additional redshifts alone.

Independent information about galaxy population composition
or alignment strength is therefore required to distinguish
these effects.

These are exact degeneracies within the assumed power-law
population model, with a fixed luminosity-weighted response
and negligible blue galaxy alignments. More general population
models need not exhibit the same exact degeneracies.

The luminosity function is extrapolated beyond its calibrated
redshift range for the illustrative calculation at
:math:`z=1.5`. The contours represent equal-amplitude
conditions rather than statistical confidence regions.

Luminosity dependence
---------------------

The luminosity dependence of intrinsic alignments is commonly
modelled as a power law in the ratio between a galaxy's luminosity
and a reference luminosity. The exponent :math:`\beta` controls
the strength of this dependence.

Positive values give greater relative alignment weight to
brighter galaxies. Increasing the exponent strengthens this
contrast between bright and faint galaxies. Here we vary
:math:`\beta` while keeping the galaxy luminosity functions,
magnitude selection and remaining alignment parameters fixed.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from lfkit.corrections import make_poggianti_corrections
   from lfkit.lf import (
       lf_weighted_average,
       luminosity_weight,
       red_fraction,
   )
   from lfkit.models import evolving_schechter
   from lfkit.photometry import absolute_magnitude
   from plima import ia_lumfunc_amp, style

   style.apply()
   colors = style.get_colors(4)

   cosmo = ccl.Cosmology(
       Omega_c=0.3156 - 0.0491685,
       Omega_b=0.0491685,
       sigma8=0.831,
       n_s=0.9645,
       h=0.6727,
       transfer_function="eisenstein_hu",
       matter_power_spectrum="halofit",
   )

   red = {
       "phi_kwargs": {"phi_0_star": 0.0111, "p": -2.1},
       "m_star_kwargs": {"m_0_star": -20.34, "q": 2.0},
       "alpha_kwargs": {"alpha": -0.8},
   }

   total = {
       "phi_kwargs": {"phi_0_star": 0.0094, "p": -0.3},
       "m_star_kwargs": {"m_0_star": -20.70, "q": 1.23},
       "alpha_kwargs": {"alpha": -1.23},
   }

   ia_params = {
       "a_ia": 5.92,
       "eta_low_z": -0.47,
       "eta_high_z": 0.0,
   }

   z = np.linspace(0.01, 3.0, 300)

   k_func, e_func = make_poggianti_corrections(
       band="r",
       gal_type="E",
       original_z_for_e=True,
   )

   corrections = {
       "h": cosmo["h"],
       "k_correction": k_func(z),
       "e_correction": e_func(z),
   }

   bounds = {
       "m_bright": absolute_magnitude(
           cosmo, z, 0.0, **corrections,
       ),
       "m_faint": absolute_magnitude(
           cosmo, z, 25.3, **corrections,
       ),
   }

   fraction = red_fraction(
       z, evolving_schechter, evolving_schechter,
       red_lf_kwargs=red,
       total_lf_kwargs=total,
       **bounds,
   )

   fig, axes = plt.subplots(1, 2, figsize=(11, 5))

   for i, beta in enumerate([0.0, 0.5, 1.0, 1.5]):
       average = lf_weighted_average(
           z, evolving_schechter,
           lf_kwargs=red,
           weight=luminosity_weight,
           weight_kwargs={"m_reference": -22.0, "beta": beta},
           **bounds,
       )

       amplitude = ia_lumfunc_amp(
           z=z,
           red_frac=fraction,
           luminosity_weighted_average=average,
           **ia_params,
       )

       label = fr"$\beta={beta:g}$"

       axes[0].plot(
           z, average,
           color=colors[i], label=label,
       )
       axes[1].plot(
           z, amplitude,
           color=colors[i], label=label,
       )

   axes[0].set_ylabel(r"$\langle(L/L_0)^\beta\rangle_{\rm red}$")
   axes[1].set_ylabel(r"$A_{\rm IA}(z)$")

   for ax in axes:
       ax.set(xlabel="Redshift", xlim=(0, 3))
       ax.legend()

   fig.tight_layout()
   plt.show()

The left panel shows the luminosity-weighted average of
:math:`(L/L_0)^\beta` over the selected red galaxy population.
When :math:`\beta=0`, this factor is independent of luminosity
and the weighted average equals unity wherever the red sample
is nonempty.

The right panel shows how the changing luminosity dependence
propagates into the effective alignment amplitude. Even when
the exponent is zero, the amplitude can still evolve with
redshift because the red galaxy fraction and explicit alignment
redshift evolution remain present.

The effect of increasing :math:`\beta` is not simply an overall
rescaling of the amplitude because the selected luminosity
distribution evolves with redshift. Luminosity evolution can
therefore mimic changes in :math:`\beta`. Comparing samples
selected by luminosity or redshift can help distinguish these
effects.

Photometric corrections
-----------------------

Luminosity functions are typically expressed in terms of
rest-frame absolute magnitude, whereas galaxy selection is
often defined using observed apparent magnitude. Connecting
these quantities requires a distance modulus and, where
appropriate, photometric corrections.

The k-correction accounts for the redshifting of the galaxy
spectrum through the observed photometric band. The e-correction
accounts for the evolution of the galaxy luminosity and
spectrum. Here we use the Poggianti corrections provided by
LFKit and compare predictions obtained with and without
these corrections.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from lfkit.corrections import make_poggianti_corrections
   from lfkit.lf import (
       lf_weighted_average,
       luminosity_weight,
       red_fraction,
   )
   from lfkit.models import evolving_schechter
   from lfkit.photometry import absolute_magnitude
   from plima import ia_lumfunc_amp, style

   style.apply()

   cosmo = ccl.Cosmology(
       Omega_c=0.3156 - 0.0491685,
       Omega_b=0.0491685,
       sigma8=0.831,
       n_s=0.9645,
       h=0.6727,
       transfer_function="eisenstein_hu",
       matter_power_spectrum="halofit",
   )

   red = {
       "phi_kwargs": {"phi_0_star": 0.0111, "p": -2.1},
       "m_star_kwargs": {"m_0_star": -20.34, "q": 2.0},
       "alpha_kwargs": {"alpha": -0.8},
   }

   total = {
       "phi_kwargs": {"phi_0_star": 0.0094, "p": -0.3},
       "m_star_kwargs": {"m_0_star": -20.70, "q": 1.23},
       "alpha_kwargs": {"alpha": -1.23},
   }

   ia_params = {
       "a_ia": 5.92,
       "eta_low_z": -0.47,
       "eta_high_z": 0.0,
   }

   z = np.linspace(0.01, 3.0, 300)

   k_func, e_func = make_poggianti_corrections(
       band="r",
       gal_type="E",
       original_z_for_e=True,
   )

   kc = k_func(z)
   ec = e_func(z)

   fig, axes = plt.subplots(1, 2, figsize=(11, 5))

   for i, (label, values) in enumerate([
       ("k-correction", kc),
       ("e-correction", ec),
       ("Combined", kc + ec),
   ]):
       axes[0].plot(
           z, values,
           color=style.palette[i], label=label,
       )

   for i, (label, kcorr, ecorr) in enumerate([
       ("No corrections", None, None),
       ("With corrections", kc, ec),
   ]):
       corrections = {
           "h": cosmo["h"],
           "k_correction": kcorr,
           "e_correction": ecorr,
       }

       bounds = {
           "m_bright": absolute_magnitude(
               cosmo, z, 0.0, **corrections,
           ),
           "m_faint": absolute_magnitude(
               cosmo, z, 25.3, **corrections,
           ),
       }

       fraction = red_fraction(
           z, evolving_schechter, evolving_schechter,
           red_lf_kwargs=red,
           total_lf_kwargs=total,
           **bounds,
       )

       average = lf_weighted_average(
           z, evolving_schechter,
           lf_kwargs=red,
           weight=luminosity_weight,
           weight_kwargs={"m_reference": -22.0, "beta": 1.1},
           **bounds,
       )

       amplitude = ia_lumfunc_amp(
           z=z,
           red_frac=fraction,
           luminosity_weighted_average=average,
           **ia_params,
       )

       axes[1].plot(
           z, amplitude,
           color=style.palette[i], label=label,
       )

   axes[0].set_ylabel("Magnitude correction [mag]")
   axes[1].set_ylabel(r"$A_{\rm IA}(z)$")

   for ax in axes:
       ax.set(xlabel="Redshift", xlim=(0, 3))
       ax.legend()

   fig.tight_layout()
   plt.show()

The left panel shows the individual k- and e-corrections and
their combined contribution. Their sum determines the shift
in the absolute magnitude corresponding to a given apparent
magnitude limit.

The right panel shows the effective intrinsic alignment
amplitude calculated with and without these corrections.
The underlying luminosity functions and alignment parameters
are identical in both cases. The differences arise because
the corrections change which part of the galaxy luminosity
function enters the observed sample.

Photometric corrections influence intrinsic alignment
predictions through population fractions and luminosity weighting.
Errors in these corrections can therefore mimic alignment evolution.
Independent photometric calibration helps distinguish selection
effects from physical alignment evolution.

Luminosity function and alignment degeneracies
----------------------------------------------

Changes in galaxy population modelling can mimic changes
in the intrinsic alignment prescription. This is particularly
important when luminosity function parameters and intrinsic
alignment parameters are varied simultaneously in cosmological
inference.

Here we investigate the degeneracies between the alignment
luminosity exponent :math:`\beta` and the two luminosity
function evolution parameters :math:`Q` and :math:`P`.
The former describes luminosity evolution, while the latter
describes number density evolution. Both can affect the
effective alignment amplitude through different physical
mechanisms.

.. plot::
   :include-source: True
   :align: center

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from matplotlib.colors import TwoSlopeNorm

   from lfkit.corrections import make_poggianti_corrections
   from lfkit.lf import (
       lf_weighted_average,
       luminosity_weight,
       red_fraction,
   )
   from lfkit.models import evolving_schechter
   from lfkit.photometry import absolute_magnitude
   from plima import ia_lumfunc_amp, style

   style.apply()

   cosmo = ccl.Cosmology(
       Omega_c=0.3156 - 0.0491685,
       Omega_b=0.0491685,
       sigma8=0.831,
       n_s=0.9645,
       h=0.6727,
       transfer_function="eisenstein_hu",
       matter_power_spectrum="halofit",
   )

   red = {
       "phi_kwargs": {"phi_0_star": 0.0111, "p": -2.1},
       "m_star_kwargs": {"m_0_star": -20.34, "q": 2.0},
       "alpha_kwargs": {"alpha": -0.8},
   }

   total = {
       "phi_kwargs": {"phi_0_star": 0.0094, "p": -0.3},
       "m_star_kwargs": {"m_0_star": -20.70, "q": 1.23},
       "alpha_kwargs": {"alpha": -1.23},
   }

   ia_params = {
       "a_ia": 5.92,
       "eta_low_z": -0.47,
       "eta_high_z": 0.0,
   }

   z = np.array([0.5, 1.5])

   k_func, e_func = make_poggianti_corrections(
       band="r",
       gal_type="E",
       original_z_for_e=True,
   )

   corrections = {
       "h": cosmo["h"],
       "k_correction": k_func(z),
       "e_correction": e_func(z),
   }

   bounds = {
       "m_bright": absolute_magnitude(
           cosmo, z, 0.0, **corrections,
       ),
       "m_faint": absolute_magnitude(
           cosmo, z, 25.3, **corrections,
       ),
   }

   beta_values = np.linspace(0.5, 1.7, 31)

   variations = [
       ("m_star_kwargs", "q", np.linspace(1.5, 2.5, 31), 2.0,
        r"LF luminosity evolution $Q$"),
       ("phi_kwargs", "p", np.linspace(-2.5, -1.7, 31), -2.1,
        r"LF density evolution $P$"),
   ]

   fig, axes = plt.subplots(
       1, 2, figsize=(12, 5), layout="constrained",
   )

   results = []

   for group, parameter, values, fiducial, ylabel in variations:
       amplitudes = np.empty((values.size, beta_values.size, z.size))

       for i, value in enumerate(values):
           params = {
               **red,
               group: {**red[group], parameter: value},
           }

           fraction = red_fraction(
               z, evolving_schechter, evolving_schechter,
               red_lf_kwargs=params,
               total_lf_kwargs=total,
               **bounds,
           )

           for j, beta in enumerate(beta_values):
               average = lf_weighted_average(
                   z, evolving_schechter,
                   lf_kwargs=params,
                   weight=luminosity_weight,
                   weight_kwargs={"m_reference": -22.0, "beta": beta},
                   **bounds,
               )

               amplitudes[i, j] = ia_lumfunc_amp(
                   z=z,
                   red_frac=fraction,
                   luminosity_weighted_average=average,
                   **ia_params,
               )

       ratio = amplitudes / amplitudes[15, 15]
       results.append(ratio)

   deviations = np.array([ratio[:, :, -1] - 1 for ratio in results])
   vmax = np.percentile(np.abs(deviations), 90)
   norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)

   for ax, variation, ratio in zip(axes, variations, results):
       _, _, values, fiducial, ylabel = variation

       image = ax.pcolormesh(
           beta_values, values, ratio[:, :, -1] - 1,
           cmap=style.cmap, norm=norm, shading="auto",
       )

       for i, zi in enumerate(z):
           contours = ax.contour(
               beta_values, values, ratio[:, :, i],
               levels=[1.0],
               colors="white",
               linestyles=["--", "-"][i],
               linewidths=2,
           )

           ax.clabel(
               contours,
               fmt={1.0: fr"$z={zi:g}$"},
               inline=True,
               fontsize=14,
               manual=[
                   (0.55 if i == 0 else 1.55, fiducial),
               ],
           )

       ax.scatter(
           1.1, fiducial,
           marker="o",
           facecolor="white",
           edgecolor="black",
           linewidth=1.0,
           s=90,
           label="Fiducial",
           zorder=5,
       )

       ax.set(
           xlabel=r"IA luminosity exponent $\beta$",
           ylabel=ylabel,
       )
       ax.legend(loc="upper left")

   fig.colorbar(
       image,
       ax=axes,
       label=r"$\Delta_A(z=1.5)$",
       ticks=np.linspace(-vmax, vmax, 5),
       extend="both",
   )
   plt.show()

The colour map shows the fractional deviation of the effective
alignment amplitude from its fiducial value at :math:`z=1.5`,

.. math::

   \Delta_A(z) =
   \frac{A_{\rm IA}(z)-A_{\rm IA}^{\rm fid}(z)}
        {A_{\rm IA}^{\rm fid}(z)}.

Both panels share the same colour scale, centred on zero.
The white circles mark the fiducial model. The dashed and solid
contours connect parameter combinations that reproduce the
fiducial alignment amplitude at :math:`z=0.5` and
:math:`z=1.5`, respectively.

The left panel illustrates the degeneracy between luminosity
evolution and the alignment luminosity dependence. The right
panel illustrates the corresponding degeneracy with number
density evolution.

While :math:`Q` changes both the luminosity distribution and
the red galaxy fraction, :math:`P` changes the red galaxy
fraction without affecting the normalised luminosity
distribution at a given redshift.

At a single redshift, parameter combinations along each contour
are indistinguishable in the effective alignment amplitude.
The contours change with redshift, indicating that joint
measurements at multiple redshifts can potentially break these
degeneracies.

These are equal-amplitude contours, not statistical confidence
regions. Whether the degeneracies can be resolved in practice
depends on the observables, measurement precision and covariance.

Luminosity contributions to intrinsic alignments
------------------------------------------------

The galaxies that dominate the number counts of a sample
need not be the galaxies that contribute most strongly to
its intrinsic alignment amplitude. When alignment strength
depends on luminosity, a relatively small population of bright
galaxies can contribute disproportionately to the effective
alignment response.

Here we compare the normalised luminosity distribution of
selected red galaxies with their differential contribution
to the effective intrinsic alignment amplitude,

.. math::

   \frac{\mathrm{d}A_{\rm IA}(z)}{\mathrm{d}M}
   =
   A_{\rm IA}(z)
   \frac{\phi_{\rm red}(M,z)(L/L_0)^\beta}
        {\int_{M_{\rm bright}}^{M_{\rm faint}}
         \phi_{\rm red}(M',z)(L'/L_0)^\beta\,\mathrm{d}M'}.

Integrating this contribution over the selected magnitude
range recovers the effective alignment amplitude. We evaluate
both quantities at three different redshifts.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from lfkit.corrections import make_poggianti_corrections
   from lfkit.lf import (
       lf_weighted_average,
       luminosity_weight,
       integrated_number_density,
       red_fraction,
   )
   from lfkit.models import evolving_schechter
   from lfkit.photometry import absolute_magnitude
   from plima import ia_lumfunc_amp, style

   style.apply()
   colors = style.get_colors(3)

   cosmo = ccl.Cosmology(
       Omega_c=0.3156 - 0.0491685,
       Omega_b=0.0491685,
       sigma8=0.831,
       n_s=0.9645,
       h=0.6727,
       transfer_function="eisenstein_hu",
       matter_power_spectrum="halofit",
   )

   red = {
       "phi_kwargs": {"phi_0_star": 0.0111, "p": -2.1},
       "m_star_kwargs": {"m_0_star": -20.34, "q": 2.0},
       "alpha_kwargs": {"alpha": -0.8},
   }

   total = {
       "phi_kwargs": {"phi_0_star": 0.0094, "p": -0.3},
       "m_star_kwargs": {"m_0_star": -20.70, "q": 1.23},
       "alpha_kwargs": {"alpha": -1.23},
   }

   ia_params = {
       "a_ia": 5.92,
       "eta_low_z": -0.47,
       "eta_high_z": 0.0,
   }

   z = np.array([0.5, 1.0, 2.0])

   k_func, e_func = make_poggianti_corrections(
       band="r",
       gal_type="E",
       original_z_for_e=True,
   )

   corrections = {
       "h": cosmo["h"],
       "k_correction": k_func(z),
       "e_correction": e_func(z),
   }

   bounds = {
       "m_bright": absolute_magnitude(
           cosmo, z, 0.0, **corrections,
       ),
       "m_faint": absolute_magnitude(
           cosmo, z, 25.3, **corrections,
       ),
   }

   density = integrated_number_density(
       z, evolving_schechter,
       lf_kwargs=red,
       **bounds,
   )

   average = lf_weighted_average(
       z, evolving_schechter,
       lf_kwargs=red,
       weight=luminosity_weight,
       weight_kwargs={"m_reference": -22.0, "beta": 1.1},
       **bounds,
   )

   fraction = red_fraction(
       z, evolving_schechter, evolving_schechter,
       red_lf_kwargs=red,
       total_lf_kwargs=total,
       **bounds,
   )

   amplitude = ia_lumfunc_amp(
       z=z,
       red_frac=fraction,
       luminosity_weighted_average=average,
       **ia_params,
   )

   fig, axes = plt.subplots(1, 2, figsize=(11, 5))

   for i, zi in enumerate(z):
       m = np.linspace(
           bounds["m_bright"][i],
           bounds["m_faint"][i],
           512,
       )

       lf = evolving_schechter(m, zi, **red)
       weight = luminosity_weight(
           m, m_reference=-22.0, beta=1.1,
       )

       number_pdf = lf / density[i]
       alignment_contribution = (
           amplitude[i] * number_pdf * weight / average[i]
       )

       label = fr"$z={zi:g}$"

       axes[0].plot(
           m, number_pdf,
           color=colors[i], label=label,
       )

       axes[1].plot(
           m, alignment_contribution,
           color=colors[i], label=label,
       )

   axes[0].set_ylabel("Normalised number density")
   axes[1].set_ylabel(
       r"$\mathrm{d}A_{\rm IA}/\mathrm{d}M\ [\mathrm{mag}^{-1}]$"
   )

   for ax in axes:
       ax.set(
           xlabel=r"$M-5\log_{10}h$",
           xlim=(-28, -14),
       )
       ax.legend()

   fig.tight_layout()
   plt.show()

The left panel shows the normalised red galaxy luminosity
function, describing the relative abundance of galaxies at
each absolute magnitude. The right panel shows their
differential contribution to the effective intrinsic alignment
amplitude for :math:`\beta=1.1`.

More negative absolute magnitudes correspond to brighter
galaxies. Comparing the two panels reveals how luminosity
weighting shifts the alignment contribution towards brighter
galaxies relative to the number distribution.

Unlike the number distribution, the alignment contribution
is not normalised to unity. Its integral over the selected
magnitude range gives :math:`A_{\rm IA}(z)`, preserving the
differences in effective alignment strength between redshifts.

The redshift dependence reflects the combined effects of
luminosity function evolution, magnitude selection, red galaxy
fraction and the explicit redshift evolution of the intrinsic
alignment prescription.

See :doc:`../../theory/alignment` for the mathematical prescription.
