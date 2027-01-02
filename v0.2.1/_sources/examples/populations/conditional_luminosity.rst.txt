Conditional luminosity functions
================================


Custom models can also combine intrinsic alignment prescriptions
with conditional galaxy population models.

A conditional luminosity function describes the luminosity
distribution of galaxies at a given host halo mass,

.. math::

   \Phi(M\mid M_h).

Here we use the central and satellite conditional luminosity
functions provided by LFKit.

For a luminosity-dependent alignment response, the effective
amplitude at fixed host mass is

.. math::

   A_{\rm eff}(M_h,z) =
   \frac{
       \int \Phi(M\mid M_h)A_{\rm IA}(M,z)\,\mathrm{d}M
   }{
       \int \Phi(M\mid M_h)\,\mathrm{d}M
   }.

The full galaxy population is obtained by additionally integrating
over the halo mass function.

We register a custom alignment model that combines the
luminosity-weighted galaxy occupation with the evolving
halo abundance.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from matplotlib.colors import LogNorm

   from lfkit.lf import (
       conditional_number_density,
       conditional_weighted_density,
       evaluate_conditional_lf,
       luminosity_weight,
   )
   from lfkit.models import (
       cacciato_central_clf,
       cacciato_satellite_clf,
       cacciato_clf,
   )
   from plima import (
       ia_amp,
       ia_lumfunc_amp,
       register_ia_model,
       style,
   )


   @register_ia_model("nla_clf", family="nla")
   def clf_amp(
       z,
       *,
       log_mass,
       halo_abundance,
       occupation,
       weighted_occupation,
       a_ia=1.0,
   ):
       """Return the population-averaged CLF alignment amplitude."""
       density = np.trapezoid(
           halo_abundance * occupation,
           log_mass,
           axis=-1,
       )

       weighted_density = np.trapezoid(
           halo_abundance * weighted_occupation,
           log_mass,
           axis=-1,
       )

       return ia_lumfunc_amp(
           z=z,
           a_ia=a_ia,
           luminosity_weighted_average=weighted_density / density,
       )


   style.apply()

   cosmo = ccl.CosmologyVanillaLCDM()
   hmf = ccl.halos.MassFuncTinker08(mass_def="200m")

   z = np.linspace(0.1, 1.5, 50)

   log_mass = np.linspace(12, 15, 200)
   mass = 10**log_mass

   # Convert physical masses to inverse-h solar mass units.
   clf_mass = mass * cosmo["h"]

   magnitude = np.linspace(-26, -18, 512)

   abundance = np.array([
       hmf(cosmo, mass, 1 / (1 + zi))
       for zi in z
   ])

   models = {
       "Centrals": cacciato_central_clf,
       "Satellites": cacciato_satellite_clf,
       "Combined": cacciato_clf,
   }

   # Illustrative magnitude zero point and alignment parameters.
   clf_params = {"m_reference": 4.65}
   a_ia = 5.0
   beta = 1.1

   fig, axes = plt.subplots(
       1, 3, figsize=(15, 5),
       layout="constrained",
   )

   phi = evaluate_conditional_lf(
       magnitude[None, :],
       clf_mass[:, None],
       conditional_lf=cacciato_clf,
       conditional_lf_kwargs=clf_params,
   )

   image = axes[0].pcolormesh(
       log_mass, magnitude, phi.T,
       cmap=style.cmap,
       norm=LogNorm(vmin=1e-3),
       shading="auto",
   )

   fig.colorbar(
       image,
       ax=axes[0],
       label=r"$\Phi(M\mid M_h)\ [\mathrm{mag}^{-1}]$",
   )

   for color, (label, model) in zip(
       style.get_colors(3), models.items(),
   ):
       bounds = {
           "conditional_lf": model,
           "conditional_lf_kwargs": clf_params,
           "m_bright": magnitude[0],
           "m_faint": magnitude[-1],
       }

       occupation = conditional_number_density(
           clf_mass, **bounds,
       )

       weighted = conditional_weighted_density(
           clf_mass,
           weight=lambda m, mass: luminosity_weight(
               m, m_reference=-22.0, beta=beta,
           ),
           **bounds,
       )

       average = np.divide(
           weighted,
           occupation,
           out=np.full_like(weighted, np.nan),
           where=occupation > 0,
       )

       effective = ia_amp(
           "nla_clf",
           z=z,
           log_mass=log_mass,
           halo_abundance=abundance,
           occupation=occupation,
           weighted_occupation=weighted,
           a_ia=a_ia,
       )

       axes[1].plot(
           log_mass, a_ia * average,
           color=color, label=label,
       )

       axes[2].plot(
           z, effective,
           color=color, label=label,
       )

   axes[0].set(
       xlabel=r"$\log_{10}(M_h/M_\odot)$",
       ylabel=r"$M-5\log_{10}h$",
   )

   axes[1].set(
       xlabel=r"$\log_{10}(M_h/M_\odot)$",
       ylabel=r"$A_{\rm eff}(M_h)$",
   )

   axes[2].set(
       xlabel="Redshift",
       ylabel=r"$A_{\rm eff}(z)$",
   )

   for ax in axes[1:]:
       ax.legend()

   plt.show()

The first panel shows the combined conditional luminosity
function. The luminosity distribution and galaxy occupation
both depend on host halo mass.

The second panel shows the luminosity-weighted alignment
amplitude at fixed halo mass. The central and satellite
populations have different luminosity distributions and
therefore different effective alignment amplitudes, despite
using the same underlying alignment prescription.

The final panel integrates these populations over the evolving
halo mass function. The redshift dependence arises entirely
from changes in halo abundance in this example.

Changes in the conditional luminosity function can mimic
an explicit halo mass or redshift dependence of the alignment
prescription. Joint measurements of galaxy luminosities,
halo masses and population fractions can help distinguish
these contributions.

This example assumes a common deterministic alignment response
for centrals and satellites. It does not describe independent
radial satellite alignments or separate one-halo IA contributions.

The magnitude zero point, alignment parameters and halo mass
definition are illustrative. No conversion between the mass
definition of the conditional luminosity function calibration
and 200m is performed.

The registered model can also be passed directly to
:func:`plima.ia_pk` using the same population inputs.
