TA, TT and TATT power spectra
=============================

Explore tidal alignment (TA), tidal torquing (TT) and their
combined TATT model.

See :doc:`../../theory/tatt` for the model definitions and
parameter conventions.

The matter–intrinsic spectrum is shown as :math:`-P_{\delta I}`.
Symmetric logarithmic axes preserve sign changes.

The matter–intrinsic spectrum is shown as :math:`-P_{\delta I}`.
Symmetric logarithmic axes preserve sign changes.

Comparing alignment models
--------------------------

Compare the scale dependence of the matter–intrinsic and
intrinsic–intrinsic spectra across alignment models.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from plima import ia_pk, style

   style.apply()

   cosmo = ccl.CosmologyVanillaLCDM()

   k = np.geomspace(1e-3, 10, 300)
   z = np.linspace(0, 3, 30)
   a = 1 / (1 + 0.5)

   models = {
       "la": {"a_ia": 1.0},
       "nla": {"a_ia": 1.0},
       "ta": {"a1": 1.0, "b_ta": 1.0},
       "tt": {"a2": 1.0},
       "tatt": {"a1": 1.0, "a2": 1.0, "b_ta": 1.0},
   }

   fig, axes = plt.subplots(
       1, 2, figsize=(10, 4), sharex=True,
   )

   for model, params in models.items():
       spectra = ia_pk(
           cosmo, model, k=k, z=z, **params,
       )

       axes[0].plot(
           k, -spectra["matter_intrinsic"](k, a),
           label=model.upper(),
       )
       axes[1].plot(
           k, spectra["intrinsic_intrinsic"](k, a),
           label=model.upper(),
       )

   axes[0].set(
       ylabel=r"$-P_{\delta I}(k)\ [\mathrm{Mpc}^3]$",
       title="Matter–intrinsic",
   )
   axes[1].set(
       ylabel=r"$P_{II}^{EE}(k)\ [\mathrm{Mpc}^3]$",
       title="Intrinsic–intrinsic",
   )

   for ax in axes:
       ax.set_xlabel(r"$k\ [\mathrm{Mpc}^{-1}]$")
       ax.axhline(0, color="0.6", linewidth=0.8)
       ax.legend()

   for ax in axes:
       style.symlog(ax, linthresh=1e-5)

   plt.tight_layout()
   plt.show()


Tidal torquing amplitude
------------------------

Vary the tidal torquing amplitude while keeping the tidal
alignment amplitude fixed.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from plima import ia_pk, style

   style.apply()

   cosmo = ccl.CosmologyVanillaLCDM()

   k = np.geomspace(1e-3, 10, 300)
   z = np.linspace(0, 3, 30)
   a = 1 / (1 + 0.5)

   fig, axes = plt.subplots(
       1, 3, figsize=(13, 4), sharex=True,
   )

   keys = [
       "matter_intrinsic",
       "intrinsic_intrinsic",
       "intrinsic_intrinsic_bb",
   ]

   for a2 in [-2.0, -1.0, 0.0, 1.0, 2.0]:
       spectra = ia_pk(
           cosmo,
           "tatt",
           return_ia_bb=True,
           k=k,
           z=z,
           a1=1.0,
           a2=a2,
           b_ta=1.0,
       )

       for ax, key in zip(axes, keys):
           power = spectra[key](k, a)
           if key == "matter_intrinsic":
               power = -power
           ax.plot(
               k, power,
               label=fr"$A_2={a2}$",
           )

   labels = [
       r"$-P_{\delta I}$",
       r"$P_{II}^{EE}$",
       r"$P_{II}^{BB}$",
   ]

   for ax, label in zip(axes, labels):
       ax.set(
           xlabel=r"$k\ [\mathrm{Mpc}^{-1}]$",
           ylabel=label + r"$\ [\mathrm{Mpc}^3]$",
       )
       ax.axhline(0, color="0.6", linewidth=0.8)

   axes[0].legend()
   for ax in axes:
       style.symlog(ax, linthresh=1e-5)

   plt.tight_layout()
   plt.show()


Tidal alignment density weighting
---------------------------------

Explore the effect of the density weighting parameter
while holding the other amplitudes fixed.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from plima import ia_pk, style

   style.apply()

   cosmo = ccl.CosmologyVanillaLCDM()

   k = np.geomspace(1e-3, 10, 300)
   z = np.linspace(0, 3, 30)
   a = 1 / (1 + 0.5)

   fig, axes = plt.subplots(
       1, 3, figsize=(13, 4), sharex=True,
   )

   keys = [
       "matter_intrinsic",
       "intrinsic_intrinsic",
       "intrinsic_intrinsic_bb",
   ]

   for b_ta in [0.0, 0.5, 1.0, 1.5, 2.0]:
       spectra = ia_pk(
           cosmo,
           "tatt",
           return_ia_bb=True,
           k=k,
           z=z,
           a1=1.0,
           a2=1.0,
           b_ta=b_ta,
       )

       for ax, key in zip(axes, keys):
           power = spectra[key](k, a)
           if key == "matter_intrinsic":
               power = -power
           ax.plot(
               k, power,
               label=fr"$b_{{\rm TA}}={b_ta}$",
           )

   labels = [
       r"$-P_{\delta I}$",
       r"$P_{II}^{EE}$",
       r"$P_{II}^{BB}$",
   ]

   for ax, label in zip(axes, labels):
       ax.set(
           xlabel=r"$k\ [\mathrm{Mpc}^{-1}]$",
           ylabel=label + r"$\ [\mathrm{Mpc}^3]$",
       )
       ax.axhline(0, color="0.6", linewidth=0.8)

   axes[0].legend()
   for ax in axes:
       style.symlog(ax, linthresh=1e-5)

   plt.tight_layout()
   plt.show()

Alternatively, specify the density weighting amplitude
directly using ``a1delta`` instead of ``b_ta``.


Intrinsic E-modes and B-modes
-----------------------------

Compare the redshift evolution of the intrinsic E-mode
and B-mode power spectra.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from plima import ia_pk, style

   style.apply()

   cosmo = ccl.CosmologyVanillaLCDM()

   k = np.geomspace(1e-3, 10, 300)
   z = np.linspace(0, 3, 30)

   spectra = ia_pk(
       cosmo,
       "tatt",
       return_ia_bb=True,
       k=k,
       z=z,
       a1=1.0,
       a2=1.0,
       b_ta=1.0,
       eta1=0.5,
       eta2=1.0,
   )

   fig, axes = plt.subplots(
       1, 2, figsize=(10, 4), sharex=True,
   )

   for redshift in [0.0, 0.5, 1.0, 1.5, 2.0]:
       a = 1 / (1 + redshift)
       label = fr"$z={redshift}$"

       axes[0].plot(
           k, spectra["intrinsic_intrinsic"](k, a),
           label=label,
       )
       axes[1].plot(
           k, spectra["intrinsic_intrinsic_bb"](k, a),
           label=label,
       )

   axes[0].set(
       ylabel=r"$P_{II}^{EE}(k)\ [\mathrm{Mpc}^3]$",
       title="E-modes",
   )
   axes[1].set(
       ylabel=r"$P_{II}^{BB}(k)\ [\mathrm{Mpc}^3]$",
       title="B-modes",
   )

   for ax in axes:
       ax.set_xlabel(r"$k\ [\mathrm{Mpc}^{-1}]$")
       ax.legend()

   for ax in axes:
       style.symlog(ax, linthresh=1e-5)

   plt.tight_layout()
   plt.show()

