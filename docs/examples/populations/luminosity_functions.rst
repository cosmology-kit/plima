Luminosity function models
==========================

Intrinsic alignment prescriptions can be combined with different
luminosity function models. The luminosity function determines
the relative abundance of faint and bright galaxies, while the
alignment prescription determines their relative alignment strengths.

PLIMA separates these two ingredients, allowing different
luminosity function models to be passed without modifying the
intrinsic alignment prescription.


Dependence on luminosity function shape
---------------------------------------

We compare three illustrative luminosity function models:

* Schechter luminosity function.
* A composite luminosity function of two Schechter components.
* Lognormal luminosity function.

All models use the same magnitude selection and characteristic
magnitude evolution. Their different shapes describe different
distributions of galaxy luminosities.

For each luminosity function, we calculate

.. math::

   A_{\rm eff}(z) =
   \frac{
       \int \phi(M,z) A_{\rm IA}(M,z)\,\mathrm{d}M
   }{
       \int \phi(M,z)\,\mathrm{d}M
   }.

We consider a purely red galaxy sample to isolate luminosity
function shape from population dilution.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np

   from lfkit.lf import (
       conditional_number_density,
       conditional_weighted_density,
       evaluate_conditional_lf,
       luminosity_weight,
   )
   from lfkit.models import (
       composite_lf,
       lognormal_lf,
       make_conditional_lf,
       schechter,
   )
   from lfkit.photometry.luminosities import luminosity_ratio
   from plima import (
       ia_lum_amp,
       ia_lum_broken_amp,
       ia_lumfunc_amp,
       style,
   )

   style.apply()

   z = np.linspace(0, 2, 101)
   magnitude = np.linspace(-25, -17, 512)

   reference_magnitude = -22.0
   beta = 1.1
   a_ia = 5.0
   eta = -0.47
   pivot = 0.3

   models = {
       "Schechter": (
           make_conditional_lf(schechter),
           {
               "phi_star": 0.01,
               "m_star": lambda z: -20.5 - z,
               "alpha": -0.8,
           },
       ),
       "Composite Schechter": (
           make_conditional_lf(composite_lf),
           {
               "components": [
                   (
                       schechter,
                       {
                           "phi_star": 0.008,
                           "m_star": lambda z: -20.5 - z,
                           "alpha": -0.5,
                       },
                   ),
                   (
                       schechter,
                       {
                           "phi_star": 0.004,
                           "m_star": lambda z: -19.5 - z,
                           "alpha": -1.3,
                       },
                   ),
               ],
           },
       ),
       "Lognormal": (
           make_conditional_lf(lognormal_lf),
           {
               "amplitude": 0.01,
               "mean_absolute_mag": lambda z: -20.5 - z,
               "sigma_log_luminosity": 0.35,
           },
       ),
   }

   fig, axes = plt.subplots(2, 2, figsize=(11, 8))

   for color, (label, (model, params)) in zip(
       style.get_colors(3), models.items(),
   ):
       bounds = {
           "conditional_lf": model,
           "conditional_lf_kwargs": params,
           "m_bright": magnitude[0],
           "m_faint": magnitude[-1],
       }

       density = conditional_number_density(z, **bounds)

       single = conditional_weighted_density(
           z,
           weight=lambda m, z: ia_lum_amp(
               z=z,
               a_ia=a_ia,
               luminosity_ratio=luminosity_ratio(
                   m, reference_magnitude,
               ),
               beta=beta,
               eta=eta,
               pivot_redshift=pivot,
           ),
           **bounds,
       ) / density

       broken = conditional_weighted_density(
           z,
           weight=lambda m, z: ia_lum_broken_amp(
               z=z,
               a_ia=a_ia,
               luminosity_ratio=luminosity_ratio(
                   m, reference_magnitude,
               ),
               break_ratio=1.0,
               beta_low=0.0,
               beta_high=beta,
               eta=eta,
               pivot_redshift=pivot,
           ),
           **bounds,
       ) / density

       average = conditional_weighted_density(
           z,
           weight=lambda m, z: luminosity_weight(
               m,
               m_reference=reference_magnitude,
               beta=beta,
           ),
           **bounds,
       ) / density

       lumfunc = ia_lumfunc_amp(
           z=z,
           a_ia=a_ia,
           red_frac=1.0,
           luminosity_weighted_average=average,
           eta_low_z=eta,
           eta_high_z=1.0,
           low_z_pivot=pivot,
           high_z_pivot=0.75,
       )

       phi = evaluate_conditional_lf(
           magnitude, 1.0,
           conditional_lf=model,
           conditional_lf_kwargs=params,
       )

       axes[0, 0].plot(
           magnitude, phi / density[50],
           color=color, label=label,
       )

       for ax, amplitude in zip(
           [axes[0, 1], axes[1, 0], axes[1, 1]],
           [single, broken, lumfunc],
       ):
           ax.plot(
               z, amplitude,
               color=color, label=label,
           )

   axes[0, 0].set(
       title=r"Luminosity functions at $z=1$",
       xlabel="Absolute magnitude",
       ylabel="Normalised luminosity distribution",
   )

   axes[0, 1].set_title("Single luminosity power law")
   axes[1, 0].set_title("Broken luminosity power law")
   axes[1, 1].set_title("LF-dependent alignment")

   for ax in (axes[0, 1], axes[1, 0], axes[1, 1]):
       ax.set(
           xlabel="Redshift",
           ylabel=r"$A_{\rm IA}(z)$",
       )

   for ax in axes.flat:
       ax.legend()

   fig.tight_layout()
   plt.show()

The upper left panel compares the normalised luminosity
distributions. The remaining panels show how the different
luminosity functions propagate into the three intrinsic
alignment prescriptions.

A luminosity function with a larger relative contribution from
bright galaxies generally produces a stronger effective alignment
amplitude for a positive luminosity exponent.

The broken power law changes the relative sensitivity to faint
galaxies, while the LF-dependent prescription introduces additional
high-redshift evolution.

For a purely red galaxy sample, the overall luminosity function
normalisation cancels in the weighted average. Differences between
the predictions therefore arise from the distribution of luminosities
rather than the total number density.

Changes in luminosity function shape can mimic changes in the
intrinsic alignment luminosity exponent. Independent measurements
of the luminosity distribution or alignment measurements across
different luminosity selections can help distinguish these effects.

The luminosity function parameters are illustrative and do not
represent fits to a common observational galaxy sample. The
comparison isolates model dependence rather than establishing
which luminosity function provides a better physical description.

See :doc:`luminosity_dependence` for population evolution and survey selection,
and :doc:`../custom_models` for conditional luminosity functions.
