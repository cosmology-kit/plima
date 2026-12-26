Alignment amplitudes
====================

PLIMA provides several parameterizations of the intrinsic alignment
amplitude, which can be evaluated independently of the power spectrum
calculation. These examples illustrate how the amplitude responds to
redshift, galaxy luminosity and halo mass.

The parameter values are illustrative rather than observational best
fits. See :doc:`../theory/alignment` for the model definitions.


Redshift evolution
------------------

The simplest alignment model assumes a constant amplitude at all
redshifts. More flexible models allow the amplitude to evolve linearly
with the cosmological scale factor or as a power law in redshift.
The following example compares these three parameterizations using
the same reference amplitude.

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

   ax.set(xlabel="Redshift", ylabel="IA amplitude")
   ax.legend()
   plt.tight_layout()
   plt.show()


Redshift power-law evolution
----------------------------

The redshift power-law index controls whether intrinsic alignments
become stronger or weaker towards higher redshift. Positive values
produce increasing amplitudes, negative values produce decreasing
amplitudes, and zero corresponds to no redshift evolution.

All curves intersect at the reference redshift, where the amplitude
is fixed to unity.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np

   from plima import ia_z_powlaw_amp, style

   style.apply()

   z = np.linspace(0, 3, 300)
   pivot_redshift = 0.62

   fig, ax = plt.subplots(figsize=(7, 4))

   for eta in [-2, -1, 0, 1, 2]:
       amplitude = ia_z_powlaw_amp(
           z=z,
           a_ia=1.0,
           eta=eta,
           pivot_redshift=pivot_redshift,
       )
       ax.plot(z, amplitude, label=fr"$\eta={eta}$")

   ax.axvline(
       pivot_redshift,
       color="0.5",
       linestyle=":",
       label=r"Reference $z=0.62$",
   )

   ax.set(xlabel="Redshift", ylabel="IA amplitude")
   ax.legend(ncol=2)
   plt.tight_layout()
   plt.show()


Linear evolution in scale factor
--------------------------------

An alternative parameterization describes the amplitude as a linear
function of the cosmological scale factor, rather than a power law
in redshift. The parameter controlling this evolution is a slope,
not a power-law index.

Since the scale factor decreases towards higher redshift, positive
slopes produce decreasing amplitudes when plotted against redshift,
while negative slopes produce increasing amplitudes.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np

   from plima import ia_z_amp, style

   style.apply()

   z = np.linspace(0, 3, 300)

   fig, ax = plt.subplots(figsize=(7, 4))

   for b_ia in [-1, -0.5, 0, 0.5, 1]:
       amplitude = ia_z_amp(
           z=z,
           a_ia=1.0,
           b_ia=b_ia,
       )
       ax.plot(z, amplitude, label=fr"$b_{{\rm IA}}={b_ia}$")

   ax.set(xlabel="Redshift", ylabel="IA amplitude")
   ax.legend()
   plt.tight_layout()
   plt.show()


Luminosity dependence
---------------------

The alignment amplitude may depend on galaxy luminosity.
A positive luminosity power-law index assigns stronger alignments
to brighter galaxies and weaker alignments to fainter galaxies.

Here, LFKit converts absolute magnitudes into luminosity ratios
relative to a reference magnitude of -21. The redshift is held fixed
at 0.62, and all curves have unit amplitude at the reference luminosity.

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

   for beta in [0.0, 0.5, 1.0, 1.5]:
       amplitude = ia_lum_amp(
           z=0.62,
           a_ia=1.0,
           luminosity_ratio=luminosity,
           beta=beta,
       )
       ax.plot(luminosity, amplitude, label=fr"$\beta={beta}$")

   ax.axvline(
       1.0,
       color="0.5",
       linestyle=":",
       label="Reference luminosity",
   )

   style.loglog(ax)
   ax.set(xlabel=r"$L/L_0$", ylabel="IA amplitude")
   ax.legend()
   plt.tight_layout()
   plt.show()


Absolute magnitude dependence
-----------------------------

The same luminosity-dependent model can be expressed in terms of
absolute magnitude, which is often more convenient when working with
galaxy catalogues and luminosity functions.

More negative magnitudes correspond to brighter galaxies.
The horizontal axis is reversed so that luminosity increases from
left to right. The dotted line marks the reference magnitude at
which all curves have unit amplitude.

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

   for beta in [0.0, 0.5, 1.0, 1.5]:
       amplitude = ia_lum_amp(
           z=0.62,
           a_ia=1.0,
           luminosity_ratio=luminosity,
           beta=beta,
       )
       ax.plot(magnitude, amplitude, label=fr"$\beta={beta}$")

   ax.axvline(
       pivot_magnitude,
       color="0.5",
       linestyle=":",
       label=r"Reference $M=-21$",
   )

   ax.set(
       xlabel="Absolute magnitude",
       ylabel="IA amplitude",
       yscale="log",
   )
   ax.invert_xaxis()
   ax.legend()
   plt.tight_layout()
   plt.show()


Broken luminosity power law
---------------------------

A single power law assumes that faint and bright galaxies follow
the same luminosity scaling. A broken power law allows these two
populations to have different slopes while keeping the amplitude
continuous at the transition.

In this example, the bright-end power-law index is fixed to 1.5,
while the faint-end index is varied. The curves therefore differ
below the reference luminosity but follow the same relation above it.
The dotted line marks the transition between the two regimes.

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
       label="Single power law",
   )

   for beta_low in [0.0, 0.3, 0.6]:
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
           label=fr"$\beta_{{\rm low}}={beta_low}$",
       )

   ax.axvline(
       1.0,
       color="0.5",
       linestyle=":",
       label="Transition luminosity",
   )

   style.loglog(ax)
   ax.set(xlabel=r"$L/L_0$", ylabel="IA amplitude")
   ax.legend()
   plt.tight_layout()
   plt.show()


Joint luminosity and redshift dependence
----------------------------------------

Galaxy luminosity and redshift evolution can be combined in a
single amplitude model. Here, both dependencies are positive,
so brighter galaxies at higher redshifts have larger alignment
amplitudes.

The colour map shows the amplitude across the two-dimensional
magnitude-redshift plane. White contours connect combinations
of magnitude and redshift that produce the same amplitude.
Following a contour illustrates how a change in luminosity can
compensate for a change in redshift.

The reference point marks the magnitude of -21 and redshift of
0.62, where the amplitude is unity.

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
       label="Reference point",
   )

   fig.colorbar(image, ax=ax, label="IA amplitude")

   ax.set(
       xlabel="Redshift",
       ylabel="Absolute magnitude",
   )
   ax.invert_yaxis()
   ax.legend(loc="upper right")
   plt.tight_layout()
   plt.show()


Halo mass dependence
--------------------

The alignment amplitude can also be parameterized in terms of
the mass of the host dark matter halo. Positive mass power-law
indices produce stronger alignments in more massive haloes,
while a zero index removes the mass dependence.

All curves are normalized to unit amplitude at the reference
halo mass, indicated by the dotted vertical line.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np

   from plima import ia_mass_amp, style

   style.apply()

   mass = np.geomspace(1e12, 1e15, 300)
   pivot_mass = 10**13.5

   fig, ax = plt.subplots(figsize=(7, 4))

   for beta in [0.0, 0.3, 0.6, 1.0]:
       amplitude = ia_mass_amp(
           a_ia=1.0,
           halo_mass=mass,
           beta=beta,
           pivot_halo_mass=pivot_mass,
       )
       ax.plot(mass, amplitude, label=fr"$\beta={beta}$")

   ax.axvline(
       pivot_mass,
       color="0.5",
       linestyle=":",
       label="Reference mass",
   )

   style.loglog(ax)
   ax.set(
       xlabel=r"Halo mass $[M_\odot]$",
       ylabel="IA amplitude",
   )
   ax.legend()
   plt.tight_layout()
   plt.show()


Redshift-dependent halo mass scaling
------------------------------------

A more flexible mass-dependent model allows both the amplitude
normalization and the mass power-law index to evolve with redshift.
Consequently, the strength of the redshift evolution can differ
between low-mass and high-mass haloes.

The colour map shows the resulting amplitude across the halo
mass-redshift plane. White contours connect combinations of mass
and redshift with equal alignment amplitude.

The dotted horizontal line marks the reference halo mass.
Along this line, the mass-dependent factor is unity, so changes
in amplitude arise solely from the evolving normalization.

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
       linestyle=":",
       linewidth=1.5,
       label="Reference mass",
   )

   fig.colorbar(image, ax=ax, label="IA amplitude")

   ax.set(
       xlabel="Redshift",
       ylabel=r"Halo mass $[M_\odot]$",
       yscale="log",
   )
   ax.legend(loc="upper left")
   plt.tight_layout()
   plt.show()
