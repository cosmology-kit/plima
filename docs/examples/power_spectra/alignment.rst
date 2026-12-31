LA and NLA power spectra
========================

Compute linear alignment (LA) and nonlinear alignment
(NLA) power spectra using a CCL cosmology.

See :doc:`../../theory/alignment` for the model definitions.

Matter and intrinsic alignment power spectra
--------------------------------------------

Compare the matter power spectrum with the matter–intrinsic
and intrinsic–intrinsic power spectra at a fixed redshift.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from plima import ia_pk, style

   style.apply()

   cosmo = ccl.CosmologyVanillaLCDM()

   k = np.geomspace(1e-3, 10, 300)
   z = np.linspace(0, 3, 40)
   a = 1 / (1 + 0.5)

   spectra = ia_pk(
       cosmo, "nla", k=k, z=z, a_ia=1.0,
   )

   p_mm = ccl.nonlin_matter_power(cosmo, k, a)
   p_mi = spectra["matter_intrinsic"](k, a)
   p_ii = spectra["intrinsic_intrinsic"](k, a)

   fig, ax = plt.subplots(figsize=(7, 4))

   ax.loglog(k, p_mm, label=r"$P_{\delta\delta}$")
   ax.loglog(k, -p_mi, label=r"$-P_{\delta I}$")
   ax.loglog(k, p_ii, label=r"$P_{II}$")

   ax.set(
       xlabel=r"$k\ [\mathrm{Mpc}^{-1}]$",
       ylabel=r"$P(k)\ [\mathrm{Mpc}^3]$",
       title=r"$z=0.5$",
   )
   ax.legend()
   plt.tight_layout()
   plt.show()

The negative matter–intrinsic spectrum is plotted with its
sign reversed to allow a logarithmic vertical axis.

Within NLA, all three spectra have the same scale dependence
at fixed redshift. Their relative normalisations are determined
by the intrinsic alignment response, which enters linearly in
the matter--intrinsic spectrum and quadratically in the
intrinsic--intrinsic spectrum.


LA versus NLA
-------------

Compare the scale dependence of LA and NLA for the same
alignment amplitude.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from plima import ia_pk, style

   style.apply()

   cosmo = ccl.CosmologyVanillaLCDM()

   k = np.geomspace(1e-3, 10, 300)
   z = np.linspace(0, 3, 40)
   a = 1 / (1 + 0.5)

   fig, axes = plt.subplots(
       1, 2, figsize=(10, 4), sharex=True,
   )

   for model in ["la", "nla"]:
       spectra = ia_pk(
           cosmo, model, k=k, z=z, a_ia=1.0,
       )

       axes[0].loglog(
           k, -spectra["matter_intrinsic"](k, a),
           label=model.upper(),
       )
       axes[1].loglog(
           k, spectra["intrinsic_intrinsic"](k, a),
           label=model.upper(),
       )

   axes[0].set(
       ylabel=r"$-P_{\delta I}(k)\ [\mathrm{Mpc}^3]$",
       title="Matter–intrinsic",
   )
   axes[1].set(
       ylabel=r"$P_{II}(k)\ [\mathrm{Mpc}^3]$",
       title="Intrinsic–intrinsic",
   )

   for ax in axes:
       ax.set_xlabel(r"$k\ [\mathrm{Mpc}^{-1}]$")
       ax.legend()

   plt.tight_layout()
   plt.show()

LA uses the linear matter power spectrum, whereas NLA replaces
it with the nonlinear matter power spectrum. The predictions
therefore approach one another on large scales and differ as
nonlinear matter clustering becomes important.

Changing the alignment amplitude rescales the spectra but
cannot generally reproduce the scale-dependent difference
between LA and NLA.


Redshift evolution
------------------

Evaluate the NLA spectra at several redshifts using a
single power spectrum calculation.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from plima import ia_pk, style

   style.apply()

   cosmo = ccl.CosmologyVanillaLCDM()

   k = np.geomspace(1e-3, 10, 300)
   z = np.linspace(0, 3, 40)

   spectra = ia_pk(
       cosmo,
       "nla_z_powlaw",
       k=k,
       z=z,
       a_ia=1.0,
       eta=1.0,
   )

   fig, axes = plt.subplots(
       1, 2, figsize=(10, 4), sharex=True,
   )

   for redshift in [0.0, 0.5, 1.0, 1.5, 2.0]:
       a = 1 / (1 + redshift)
       label = fr"$z={redshift}$"

       axes[0].loglog(
           k, -spectra["matter_intrinsic"](k, a),
           label=label,
       )
       axes[1].loglog(
           k, spectra["intrinsic_intrinsic"](k, a),
           label=label,
       )

   axes[0].set_ylabel(
       r"$-P_{\delta I}(k)\ [\mathrm{Mpc}^3]$"
   )
   axes[1].set_ylabel(
       r"$P_{II}(k)\ [\mathrm{Mpc}^3]$"
   )

   for ax in axes:
       ax.set_xlabel(r"$k\ [\mathrm{Mpc}^{-1}]$")
       ax.legend()

   plt.tight_layout()
   plt.show()

The redshift evolution reflects three ingredients: the evolving
matter power spectrum, the growth-dependent alignment response
and the explicit redshift dependence of the alignment amplitude.

Consequently, evolution of the IA power spectra cannot be
attributed solely to the explicit redshift exponent. Measurements
across redshift can help distinguish these effects when the
underlying cosmology is independently constrained.


Alignment amplitude dependence
------------------------------

Explore how the amplitude changes both the magnitude and
sign of the intrinsic alignment spectra.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from plima import ia_pk, style

   style.apply()

   cosmo = ccl.CosmologyVanillaLCDM()

   k = np.geomspace(1e-3, 10, 300)
   z = np.linspace(0, 3, 40)
   a = 1 / (1 + 0.5)

   fig, axes = plt.subplots(
       1, 2, figsize=(10, 4), sharex=True,
   )

   for amplitude in [-2.0, -1.0, 0.0, 1.0, 2.0]:
       spectra = ia_pk(
           cosmo,
           "nla",
           k=k,
           z=z,
           a_ia=amplitude,
       )

       label = fr"$A_{{\rm IA}}={amplitude}$"

       axes[0].plot(
           k, spectra["matter_intrinsic"](k, a),
           label=label,
       )
       axes[1].plot(
           k, spectra["intrinsic_intrinsic"](k, a),
           label=label,
       )

   axes[0].set(
       ylabel=r"$P_{\delta I}(k)\ [\mathrm{Mpc}^3]$",
   )
   axes[1].set(
       ylabel=r"$P_{II}(k)\ [\mathrm{Mpc}^3]$",
   )

   for ax in axes:
       style.symlog(ax, linthresh=1e-5)
       ax.set_xlabel(r"$k\ [\mathrm{Mpc}^{-1}]$")
       ax.axhline(0, color="0.6", linewidth=0.8)
       ax.legend()

   plt.tight_layout()
   plt.show()

Positive and negative amplitudes of equal magnitude produce
identical intrinsic–intrinsic spectra in LA and NLA.

The matter--intrinsic spectrum retains information about the
sign of the alignment response, whereas the intrinsic--intrinsic
spectrum is insensitive to its sign.

Combining the two spectra can therefore resolve this sign
ambiguity in principle. However, population models producing
identical effective alignment amplitudes remain indistinguishable
within the same LA or NLA prescription.
