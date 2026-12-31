Custom IA models
================

PLIMA allows users to define and register their own intrinsic
alignment prescriptions without modifying the package source code.

For LA and NLA models, a custom prescription only needs to
return an alignment amplitude. PLIMA handles the corresponding
power spectrum calculation.


Registering a custom model
--------------------------

As an example, consider an alignment amplitude with a redshift
dependence that approaches a constant at high redshift,

.. math::

   A_{\rm IA}(z) =
   A_0 \left(1+\alpha\frac{z}{1+z}\right).

We define this prescription as a Python function and register it
using :func:`plima.register_ia_model`.

.. code-block:: python

   from plima import register_ia_model


   @register_ia_model("nla_saturating", family="nla")
   def saturating_amp(z, *, a_ia=1.0, alpha=1.0):
       """Return a saturating redshift-dependent IA amplitude."""
       return a_ia * (1 + alpha * z / (1 + z))

The decorator associates the function with a unique model name
and a power spectrum family.

For an amplitude-based prescription, use ``family="la"`` or
``family="nla"`` to select the linear or nonlinear alignment
power spectrum calculation, respectively.

The function is now accessible through the same public interface
as the built-in PLIMA models.

.. code-block:: python

   from plima import get_model, get_model_family, list_models

   print("nla_saturating" in list_models())
   print(get_model_family("nla_saturating"))
   print(get_model("nla_saturating"))

Model registration applies to the current Python session.
The module defining the custom model must be imported before
the registered model is used. Model names must be unique.


Evaluating amplitudes and power spectra
---------------------------------------

Registered custom models can be evaluated using
:func:`plima.ia_amp` and passed directly to :func:`plima.ia_pk`.

The custom function receives the supplied physical parameters
and returns the alignment amplitude evaluated at the requested
redshifts.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from plima import ia_amp, ia_pk, register_ia_model, style


   @register_ia_model("nla_saturating", family="nla")
   def saturating_amp(z, *, a_ia=1.0, alpha=1.0):
       """Return a saturating redshift-dependent IA amplitude."""
       return a_ia * (1 + alpha * z / (1 + z))


   style.apply()

   cosmo = ccl.CosmologyVanillaLCDM()

   z = np.linspace(0, 3, 100)
   k = np.geomspace(1e-3, 10, 128)

   fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

   for color, alpha in zip(
       style.get_colors(3), [-0.5, 0.0, 1.0],
   ):
       params = {
           "a_ia": 1.0,
           "alpha": alpha,
       }

       amplitude = ia_amp(
           "nla_saturating", z=z, **params,
       )

       spectra = ia_pk(
           cosmo, "nla_saturating",
           k=k, z=z, **params,
       )

       label = fr"$\alpha={alpha:g}$"

       axes[0].plot(
           z, amplitude,
           color=color, label=label,
       )

       axes[1].loglog(
           k, -spectra["matter_intrinsic"](k, 0.5),
           color=color, label=label,
       )

       axes[2].loglog(
           k, spectra["intrinsic_intrinsic"](k, 0.5),
           color=color, label=label,
       )

   axes[0].set(
       xlabel="Redshift",
       ylabel=r"$A_{\rm IA}(z)$",
   )

   axes[1].set(
       xlabel=r"$k\ [\mathrm{Mpc}^{-1}]$",
       ylabel=r"$-P_{\delta I}\ [\mathrm{Mpc}^3]$",
   )

   axes[2].set(
       xlabel=r"$k\ [\mathrm{Mpc}^{-1}]$",
       ylabel=r"$P_{II}\ [\mathrm{Mpc}^3]$",
   )

   for ax in axes:
       ax.legend()

   fig.tight_layout()
   plt.show()

The first panel shows the custom alignment amplitude.
The remaining panels show the corresponding NLA power
spectra at redshift one.

Only the amplitude prescription is defined by the user.
The cosmological calculations, growth factors, normalisation
and power spectrum construction are handled by PLIMA.

The same approach can be used to incorporate externally
calculated galaxy population properties or alternative
alignment prescriptions.

Custom amplitude models should return finite numerical
values that are compatible with the supplied redshift grid.
Any additional physical parameters are passed to the
registered function as keyword arguments.

For a more advanced example combining custom alignment
prescriptions with luminosity and halo mass distributions,
see :doc:`populations/conditional_luminosity`.
