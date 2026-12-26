Galaxy populations
==================

The intrinsic alignment signal depends on the luminosity and
composition of the galaxy sample. This example combines LFKit
and PLIMA using the LSST Y1 and Y10 parameters from
:cite:t:`sarcevic2025jmas`.

Luminosity function modelling
-----------------------------

The evolving Schechter luminosity functions determine the abundance
of red galaxies relative to the full galaxy population.
The survey magnitude limit determines which galaxies enter the sample.

The following example compares the luminosity functions, red galaxy
fractions, luminosity-weighted alignment responses and effective IA
amplitudes for LSST Y1 and Y10. It also shows how these differences
propagate into the matter-intrinsic and intrinsic-intrinsic spectra.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from lfkit.lf import lf_weighted_average, red_fraction
   from lfkit.lf.models.schechter import evolving_schechter
   from lfkit.photometry.luminosities import luminosity_ratio
   from lfkit.photometry.magnitudes import absolute_magnitude

   from plima import ia_lum_amp, ia_lumfunc_amp, ia_pk, style

   style.apply()

   cosmo = ccl.Cosmology(
       Omega_c=0.3156 - 0.0491685,
       Omega_b=0.0491685,
       h=0.6727,
       sigma8=0.831,
       n_s=0.9645,
   )

   z = np.linspace(0.01, 3.0, 200)
   k = np.geomspace(1e-3, 10, 128)
   magnitude = np.linspace(-23, -17, 200)

   total_params = {
       "phi_kwargs": {"phi_0_star": 0.0094, "p": 1.8},
       "m_star_kwargs": {"m_0_star": -20.70, "q": 0.7},
       "alpha_kwargs": {"alpha": -1.23},
   }

   red_params = {
       "Y1": {
           "phi_kwargs": {"phi_0_star": 0.0111, "p": -2.20},
           "m_star_kwargs": {"m_0_star": -20.34, "q": 1.20},
           "alpha_kwargs": {"alpha": -0.98},
       },
       "Y10": {
           "phi_kwargs": {"phi_0_star": 0.0111, "p": -1.85},
           "m_star_kwargs": {"m_0_star": -20.34, "q": 1.80},
           "alpha_kwargs": {"alpha": -1.10},
       },
   }

   ia_params = {
       "a_ia": 5.92,
       "eta_low_z": -0.47,
       "eta_high_z": 0.0,
       "low_z_pivot": 0.30,
       "high_z_pivot": 0.75,
   }

   magnitude_limits = {"Y1": 24.1, "Y10": 25.3}
   z_eval = 1.0

   fig, axes = plt.subplots(
       2, 2, figsize=(9, 7), constrained_layout=True,
   )

   fig_pk, axes_pk = plt.subplots(
       1, 2, figsize=(9, 4), constrained_layout=True,
   )

   axes[0, 0].plot(
       magnitude,
       evolving_schechter(magnitude, z_eval, **total_params),
       color=style.palette[2],
       label="All galaxies",
   )

   for i, (year, params) in enumerate(red_params.items()):
       color = style.palette[i]

       m_faint = absolute_magnitude(
           cosmo, z, magnitude_limits[year], h=cosmo["h"],
       )

       fraction = red_fraction(
           z,
           evolving_schechter,
           evolving_schechter,
           m_bright=-30.0,
           m_faint=m_faint,
           red_lf_kwargs=params,
           total_lf_kwargs=total_params,
       )

       average = lf_weighted_average(
           z,
           evolving_schechter,
           m_bright=-30.0,
           m_faint=m_faint,
           lf_kwargs=params,
           weight=lambda m, z: ia_lum_amp(
               z=z,
               a_ia=1.0,
               luminosity_ratio=luminosity_ratio(m, -22.0),
               beta=1.10,
           ),
       )

       amplitude = ia_lumfunc_amp(
           z=z,
           red_frac=fraction,
           luminosity_weighted_average=average,
           **ia_params,
       )

       axes[0, 0].plot(
           magnitude,
           evolving_schechter(magnitude, z_eval, **params),
           color=color,
           label=f"Red {year}",
       )

       axes[0, 1].plot(
           z, fraction, color=color, label=year,
       )

       axes[1, 0].plot(
           z, average, color=color, label=year,
       )

       axes[1, 1].plot(
           z, amplitude, color=color, label=year,
       )

       spectra = ia_pk(
           cosmo,
           "nla_lumfunc",
           k=k,
           z=z,
           red_frac=fraction,
           luminosity_weighted_average=average,
           **ia_params,
       )

       a_eval = 1.0 / (1.0 + z_eval)

       axes_pk[0].plot(
           k,
           -spectra["matter_intrinsic"](k, a_eval),
           color=color,
           label=year,
       )

       axes_pk[1].plot(
           k,
           spectra["intrinsic_intrinsic"](k, a_eval),
           color=color,
           label=year,
       )

   axes[0, 0].set(
       xlabel="Absolute magnitude",
       ylabel=r"$\phi(M,z)$",
       yscale="log",
       title=fr"$z={z_eval}$",
   )
   axes[0, 0].invert_xaxis()

   axes[0, 1].set(
       xlabel="Redshift",
       ylabel=r"$f_{\rm red}$",
   )

   axes[1, 0].set(
       xlabel="Redshift",
       ylabel=r"$\langle (L/L_0)^\beta \rangle_{\rm red}$",
   )

   axes[1, 1].set(
       xlabel="Redshift",
       ylabel="Effective IA amplitude",
   )

   for ax in axes.flat:
       ax.legend()

   axes_pk[0].set_ylabel(
       r"$-P_{\delta I}(k)\ [\mathrm{Mpc}^3]$"
   )
   axes_pk[1].set_ylabel(
       r"$P_{II}(k)\ [\mathrm{Mpc}^3]$"
   )

   for ax in axes_pk:
       style.loglog(ax)
       ax.set_xlabel(r"$k\ [\mathrm{Mpc}^{-1}]$")
       ax.legend()

   plt.show()

The red fraction describes the abundance of potentially aligned
galaxies, while the luminosity-weighted response describes their
relative alignment strength. The effective amplitude combines both
effects with the intrinsic redshift evolution.

The matter-intrinsic and intrinsic-intrinsic spectra respond linearly
and quadratically, respectively, to this effective amplitude.
The sign of the matter-intrinsic spectrum is reversed for logarithmic
plotting.

Photometric k-corrections and evolutionary corrections are omitted
for simplicity.

Mixed galaxy populations
------------------------

Different galaxy populations can also be assigned independent
alignment prescriptions. Their amplitudes are combined using
their relative contributions to the shape sample.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np

   from plima import ia_pop_amp, ia_z_powlaw_amp, style

   style.apply()

   z = np.linspace(0, 3, 200)

   red = ia_z_powlaw_amp(z=z, a_ia=2.0, eta=0.8)
   blue = ia_z_powlaw_amp(z=z, a_ia=-0.3, eta=0.2)

   fig, ax = plt.subplots(figsize=(7, 4))

   for fraction in np.linspace(0, 1, 5):
       amplitude = ia_pop_amp(
           amps=[red, blue],
           fracs=[fraction, 1.0 - fraction],
       )

       ax.plot(
           z, amplitude,
           label=fr"$f_{{\rm red}}={fraction:g}$",
       )

   ax.set(
       xlabel="Redshift",
       ylabel="Effective IA amplitude",
   )
   ax.axhline(0, color=style.palette[0], linewidth=0.8)
   ax.legend()

   plt.tight_layout()
   plt.show()

These illustrative population amplitudes demonstrate how populations
with opposing alignment responses can partially cancel each other.
For a realistic sample, the fractions can instead be obtained from
luminosity functions using LFKit, as demonstrated above.

See :doc:`../theory/alignment` for the model assumptions.
