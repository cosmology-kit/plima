Alignment amplitudes
====================

Examples of intrinsic alignment amplitude dependence on redshift,
galaxy luminosity and halo mass. All parameter values are illustrative.
See :doc:`../theory/alignment` for the model definitions.


Available amplitude models
--------------------------

The registered LA and NLA amplitude prescriptions can be
listed using the model registry.

.. code-block:: python

   from plima import list_models

   models = [
       name for name in list_models()
       if name.startswith(("la", "nla"))
   ]

   print(models)


Redshift evolution
------------------

This example compares three prescriptions for redshift evolution
using the same reference amplitude. The constant model provides
a baseline, while the linear scale factor and redshift power-law
models illustrate decreasing and increasing amplitudes, respectively.
The differences become more pronounced away from the reference
redshift.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np

   from plima import ia_const_amp, ia_z_amp, ia_z_powlaw_amp, style

   style.apply()

   z = np.linspace(0, 3, 300)

   fig, ax = plt.subplots(figsize=(7, 4))

   ax.plot(
       z,
       ia_const_amp(z=z, a_ia=1.0),
       label="Constant",
   )
   ax.plot(
       z,
       ia_z_amp(z=z, a_ia=1.0, b_ia=0.8),
       label="Linear in scale factor",
   )
   ax.plot(
       z,
       ia_z_powlaw_amp(z=z, a_ia=1.0, eta=1.0),
       label="Redshift power law",
   )

   ax.set(xlabel=r"Redshift $z$", ylabel=r"IA amplitude $A_{\mathrm{IA}}$")
   ax.legend()
   plt.tight_layout()
   plt.show()


Redshift power-law evolution
----------------------------

The redshift power-law index :math:`\eta` is varied between
-2 and 2, keeping the reference amplitude fixed to unity.
Positive indices produce increasing amplitudes towards higher
redshift, while negative indices produce decreasing amplitudes.
All curves intersect at the pivot redshift :math:`z_{\mathrm{ref}}=0.62`,
indicated by the dotted line.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np

   from plima import ia_z_powlaw_amp, style

   style.apply()

   z = np.linspace(0, 3, 300)
   pivot_redshift = 0.62

   fig, ax = plt.subplots(figsize=(7, 4))

   values = [-2, -1, 0, 1, 2]
   colors = style.cmap(np.linspace(0.25, 0.95, len(values)))

   for eta, color in zip(values, colors):
       amplitude = ia_z_powlaw_amp(
           z=z,
           a_ia=1.0,
           eta=eta,
           pivot_redshift=pivot_redshift,
       )
       ax.plot(z, amplitude, color=color, label=fr"$\eta={eta}$")

   ax.axvline(
       pivot_redshift,
       color="0.5",
       linestyle=":",
       label=r"$z_{\mathrm{ref}}=0.62$",
   )

   ax.set(xlabel=r"Redshift $z$", ylabel=r"IA amplitude $A_{\mathrm{IA}}$")
   ax.legend(ncol=2)
   plt.tight_layout()
   plt.show()


Linear evolution in scale factor
--------------------------------

The scale factor slope :math:`b_{\mathrm{IA}}` is varied between
-1 and 1 at fixed reference amplitude. Since the scale factor
decreases with increasing redshift, positive slopes produce
decreasing amplitudes and negative slopes produce increasing
amplitudes. The horizontal curve corresponds to no evolution.
Unlike the power-law prescription, the curves flatten towards
higher redshift.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np

   from plima import ia_z_amp, style

   style.apply()

   z = np.linspace(0, 3, 300)

   fig, ax = plt.subplots(figsize=(7, 4))

   values = [-1, -0.5, 0, 0.5, 1]
   colors = style.cmap(np.linspace(0.25, 0.95, len(values)))

   for b_ia, color in zip(values, colors):
       amplitude = ia_z_amp(
           z=z,
           a_ia=1.0,
           b_ia=b_ia,
       )
       ax.plot(z, amplitude, color=color, label=fr"$b_{{\mathrm{{IA}}}}={b_ia}$")

   ax.set(xlabel=r"Redshift $z$", ylabel=r"IA amplitude $A_{\mathrm{IA}}$")
   ax.legend()
   plt.tight_layout()
   plt.show()


Luminosity dependence
---------------------

The alignment amplitude is evaluated as a function of relative
luminosity for different power-law indices :math:`\beta` at
fixed redshift :math:`z=0.62`. Increasing the index strengthens
the alignments of brighter galaxies and suppresses those of
fainter galaxies relative to the reference luminosity.
All curves intersect at :math:`L/L_{\mathrm{ref}}=1`, while
:math:`\beta=0` removes the luminosity dependence.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np

   from lfkit.photometry.luminosities import luminosity_ratio
   from plima import ia_lum_amp, style

   style.apply()

   magnitude = np.linspace(-18.5, -23.5, 300)
   pivot_magnitude = -21.0
   luminosity = luminosity_ratio(magnitude, pivot_magnitude)

   fig, ax = plt.subplots(figsize=(7, 4))

   values = [0.0, 0.5, 1.0, 1.5]
   colors = style.cmap(np.linspace(0.25, 0.95, len(values)))

   for beta, color in zip(values, colors):
       amplitude = ia_lum_amp(
           z=0.62,
           a_ia=1.0,
           luminosity_ratio=luminosity,
           beta=beta,
       )
       ax.plot(luminosity, amplitude, color=color, label=fr"$\beta={beta}$")

   ax.axvline(
       1.0,
       color="0.5",
       linestyle=":",
       label=r"$L/L_{\mathrm{ref}}=1$",
   )

   style.loglog(ax)
   ax.set(xlabel=r"Relative luminosity $L/L_{\mathrm{ref}}$", ylabel=r"IA amplitude $A_{\mathrm{IA}}$")
   ax.legend()
   plt.tight_layout()
   plt.show()


Absolute magnitude dependence
-----------------------------

The luminosity-dependent amplitude is shown here as a function
of absolute magnitude, using a reference magnitude of
:math:`M_{\mathrm{ref}}=-21`. The horizontal axis is reversed so that
galaxies become brighter from left to right. The logarithmic
vertical axis highlights the differences in alignment amplitude
across the magnitude range. Steeper curves correspond to a
stronger luminosity dependence.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np

   from lfkit.photometry.luminosities import luminosity_ratio
   from plima import ia_lum_amp, style

   style.apply()

   magnitude = np.linspace(-24, -18, 300)
   pivot_magnitude = -21.0
   luminosity = luminosity_ratio(magnitude, pivot_magnitude)

   fig, ax = plt.subplots(figsize=(7, 4))

   values = [0.0, 0.5, 1.0, 1.5]
   colors = style.cmap(np.linspace(0.25, 0.95, len(values)))

   for beta, color in zip(values, colors):
       amplitude = ia_lum_amp(
           z=0.62,
           a_ia=1.0,
           luminosity_ratio=luminosity,
           beta=beta,
       )
       ax.plot(magnitude, amplitude, color=color, label=fr"$\beta={beta}$")

   ax.axvline(
       pivot_magnitude,
       color="0.5",
       linestyle=":",
       label=r"$M_{\mathrm{ref}}=-21$",
   )

   ax.set(
       xlabel=r"Absolute magnitude $M$",
       ylabel=r"IA amplitude $A_{\mathrm{IA}}$",
       yscale="log",
   )
   ax.invert_xaxis()
   ax.legend()
   plt.tight_layout()
   plt.show()


Broken luminosity power law
---------------------------

The faint-end slope :math:`\beta_{\mathrm{low}}` is varied
while the bright-end slope is fixed to
:math:`\beta_{\mathrm{high}}=1.5`. The curves differ below
the transition luminosity but overlap above it.
The dotted line marks the transition at :math:`L/L_{\mathrm{ref}}=1`,
while the dashed curve shows a single power law with
:math:`\beta=1` for comparison.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np

   from lfkit.photometry.luminosities import luminosity_ratio
   from plima import ia_lum_amp, ia_lum_broken_amp, style

   style.apply()

   magnitude = np.linspace(-18.5, -23.5, 300)
   pivot_magnitude = -21.0
   luminosity = luminosity_ratio(magnitude, pivot_magnitude)

   fig, ax = plt.subplots(figsize=(7, 4))

   ax.plot(
       luminosity,
       ia_lum_amp(
           z=0.62,
           a_ia=1.0,
           luminosity_ratio=luminosity,
           beta=1.0,
       ),
       linestyle="--",
       color="0.4",
       label="Single power law",
   )

   values = [0.0, 0.3, 0.6]
   colors = style.cmap(np.linspace(0.25, 0.95, len(values)))

   for beta_low, color in zip(values, colors):
       amplitude = ia_lum_broken_amp(
           z=0.62,
           a_ia=1.0,
           luminosity_ratio=luminosity,
           break_ratio=1.0,
           beta_low=beta_low,
           beta_high=1.5,
       )
       ax.plot(
           luminosity,
           amplitude,
           color=color,
           label=fr"$\beta_{{\mathrm{{low}}}}={beta_low}$",
       )

   ax.axvline(
       1.0,
       color="0.5",
       linestyle=":",
       label=r"$L_{\mathrm{break}}/L_{\mathrm{ref}}=1$",
   )

   style.loglog(ax)
   ax.set(xlabel=r"Relative luminosity $L/L_{\mathrm{ref}}$", ylabel=r"IA amplitude $A_{\mathrm{IA}}$")
   ax.legend()
   plt.tight_layout()
   plt.show()


Joint luminosity and redshift dependence
----------------------------------------

The alignment amplitude is evaluated across the magnitude-redshift
plane using :math:`\beta=1.2` and :math:`\eta=1`.
For these parameter values, brighter galaxies at higher redshifts
have larger amplitudes. White contours connect combinations of
magnitude and redshift that produce the same amplitude, illustrating
how changes in one quantity can compensate for changes in the other.
The white marker identifies the reference point
:math:`(z_{\mathrm{ref}},M_{\mathrm{ref}})=(0.62,-21)`.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np

   from matplotlib.colors import LogNorm

   from lfkit.photometry.luminosities import luminosity_ratio
   from plima import ia_lum_amp, style

   style.apply()

   z = np.linspace(0, 3, 200)
   magnitude = np.linspace(-24, -18, 200)

   pivot_redshift = 0.62
   pivot_magnitude = -21.0

   zz, mm = np.meshgrid(z, magnitude)
   luminosity = luminosity_ratio(mm, pivot_magnitude)

   amplitude = ia_lum_amp(
       z=zz,
       a_ia=1.0,
       luminosity_ratio=luminosity,
       beta=1.2,
       eta=1.0,
       pivot_redshift=pivot_redshift,
   )

   fig, ax = plt.subplots(figsize=(7, 5))

   image = ax.pcolormesh(
       z,
       magnitude,
       amplitude,
       cmap=style.cmap,
       norm=LogNorm(),
       shading="auto",
   )

   contours = ax.contour(
       z,
       magnitude,
       amplitude,
       levels=[0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32],
       colors="white",
       linewidths=1.0,
   )
   ax.clabel(contours, inline=True, fontsize=10, fmt="%g")

   ax.scatter(
       pivot_redshift,
       pivot_magnitude,
       marker="o",
       facecolor="white",
       edgecolor="0.3",
       s=45,
       zorder=5,
       label=r"$(z_{\mathrm{ref}},M_{\mathrm{ref}})$",
   )

   fig.colorbar(image, ax=ax, label=r"IA amplitude $A_{\mathrm{IA}}$")

   ax.set(
       xlabel=r"Redshift $z$",
       ylabel=r"Absolute magnitude $M$",
   )
   ax.invert_yaxis()
   ax.legend(loc="upper left")
   plt.tight_layout()
   plt.show()


Halo mass dependence
--------------------

The alignment amplitude is evaluated across a range of host halo
masses for different mass power-law indices :math:`\beta`.
Larger indices enhance the contrast between low-mass and high-mass
haloes, while :math:`\beta=0` removes the mass dependence.
All curves intersect at the reference halo mass
:math:`M_{\mathrm{h,ref}}=10^{13.5}\,M_\odot`,
indicated by the dotted line.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np

   from plima import ia_mass_amp, style

   style.apply()

   mass = np.geomspace(1e12, 1e15, 300)
   pivot_mass = 10**13.5

   fig, ax = plt.subplots(figsize=(7, 4))

   values = [0.0, 0.3, 0.6, 1.0]
   colors = style.cmap(np.linspace(0.25, 0.95, len(values)))

   for beta, color in zip(values, colors):
       amplitude = ia_mass_amp(
           a_ia=1.0,
           halo_mass=mass,
           beta=beta,
           pivot_halo_mass=pivot_mass,
       )
       ax.plot(mass, amplitude, color=color, label=fr"$\beta={beta}$")

   ax.axvline(
       pivot_mass,
       color="0.5",
       linestyle=":",
       label=r"$M_{\mathrm{h,ref}}=10^{13.5}\,M_\odot$",
   )

   style.loglog(ax)
   ax.set(
       xlabel=r"Halo mass $M_{\mathrm{h}}\,[M_\odot]$",
       ylabel=r"IA amplitude $A_{\mathrm{IA}}$",
   )
   ax.legend()
   plt.tight_layout()
   plt.show()


Redshift-dependent halo mass scaling
------------------------------------

The alignment amplitude is evaluated jointly as a function of
halo mass and redshift, allowing both the normalization and
the mass power-law index to evolve. The colour map illustrates
how the redshift evolution differs across the halo mass range,
while white contours connect points of equal amplitude.
Along the dotted reference mass line, changes in amplitude
arise solely from the evolving normalization.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np

   from matplotlib.colors import LogNorm

   from plima import ia_mass_z_amp, style

   style.apply()

   z = np.linspace(0, 1.5, 200)
   mass = np.geomspace(1e13, 3e14, 200)
   pivot_mass = 10**13.5

   zz, mm = np.meshgrid(z, mass)

   amplitude = ia_mass_z_amp(
       z=zz,
       halo_mass=mm,
       alpha0=1.0,
       alpha1=0.5,
       beta0=0.5,
       beta1=0.2,
       pivot_halo_mass=pivot_mass,
   )

   fig, ax = plt.subplots(figsize=(7, 5))

   image = ax.pcolormesh(
       z,
       mass,
       amplitude,
       cmap=style.cmap,
       norm=LogNorm(),
       shading="auto",
   )

   contours = ax.contour(
       z,
       mass,
       amplitude,
       levels=[0.5, 1, 2, 3, 4, 6, 8],
       colors="white",
       linewidths=1.0,
   )
   ax.clabel(contours, inline=True, fontsize=10, fmt="%g")

   ax.axhline(
       pivot_mass,
       color="white",
       linestyle="--",
       linewidth=1.5,
       label=r"$M_{\mathrm{h,ref}}=10^{13.5}\,M_\odot$",
   )

   fig.colorbar(image, ax=ax, label=r"IA amplitude $A_{\mathrm{IA}}$")

   ax.set(
       xlabel=r"Redshift $z$",
       ylabel=r"Halo mass $M_{\mathrm{h}}\,[M_\odot]$",
       yscale="log",
   )
   ax.legend(loc="upper left")
   plt.tight_layout()
   plt.show()
