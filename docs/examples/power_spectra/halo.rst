Halo model power spectra
========================

Explore intrinsic alignment contributions from central and
satellite galaxies using the halo model.

See :doc:`../../theory/halo` for the model definitions.

The matter–intrinsic spectrum is plotted as :math:`-P_{\delta I}`.
Positive plotted spectra are displayed on logarithmic axes.


Comparing halo model prescriptions
----------------------------------

Compare NLA with the full and windowed halo model prescriptions
using the same central alignment amplitude.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from plima import ia_pk, style

   style.apply()

   cosmo = ccl.CosmologyVanillaLCDM()

   k = np.geomspace(1e-3, 30, 200)
   z = np.linspace(0, 2, 8)
   a = 1 / 1.5

   models = {
       "NLA": ia_pk(
           cosmo, "nla", k=k, z=z, a_ia=1.0,
       ),
       "Full halo model": ia_pk(
           cosmo, "halo", k=k, z=z,
           a_ia=1.0, a1h=0.001, b=-2.0,
           prescription="full",
       ),
       "Windowed halo model": ia_pk(
           cosmo, "halo", k=k, z=z,
           a_ia=1.0, a1h=0.001, b=-2.0,
           prescription="windowed",
       ),
   }

   fig, axes = plt.subplots(
       2, 2,
       figsize=(11, 6),
       sharex="col",
       gridspec_kw={"height_ratios": [3, 1]},
   )

   keys = ["matter_intrinsic", "intrinsic_intrinsic"]
   signs = [-1, 1]
   labels = [
       r"$-P_{\delta I}\ [\mathrm{Mpc}^3]$",
       r"$P_{II}\ [\mathrm{Mpc}^3]$",
   ]

   for j, (key, sign, ylabel) in enumerate(
       zip(keys, signs, labels)
   ):
       reference = models["NLA"][key](k, a)

       for i, (label, spectra) in enumerate(models.items()):
           power = spectra[key](k, a)
           color = style.palette[i]
           ls = ["-", "--", "-."][i]

           axes[0, j].plot(
               k, sign * power,
               color=color, linestyle=ls, label=label,
           )

           if label != "NLA":
               axes[1, j].plot(
                   k, power / reference - 1,
                   color=color, linestyle=ls,
               )

       style.loglog(axes[0, j], numticks=7)
       axes[0, j].set_ylabel(ylabel)

       axes[1, j].set(
           xscale="log",
           xlabel=r"$k\ [\mathrm{Mpc}^{-1}]$",
           ylabel=r"$P/P_{\mathrm{NLA}}-1$",
       )
       axes[1, j].axhline(
           0, color="0.6", linewidth=0.8,
       )

   axes[0, 0].legend()
   fig.align_ylabels()
   plt.tight_layout()
   plt.show()

The halo model introduces correlations involving satellite
galaxies in addition to the large-scale alignment response.

The full prescription separates one-halo and two-halo
contributions, whereas the windowed prescription combines
a damped NLA spectrum with a windowed one-halo contribution.

The differences relative to NLA are generally scale dependent
and cannot be absorbed into a single overall alignment amplitude.


Individual halo contributions
-----------------------------

Access the individual central and satellite contributions
using ``halo_pk_components``.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from plima import halo_pk_components, style

   style.apply()

   cosmo = ccl.CosmologyVanillaLCDM()

   k = np.geomspace(1e-3, 30, 200)
   z = np.linspace(0, 2, 8)
   a = 1 / 1.5

   spectra = halo_pk_components(
       cosmo,
       k=k,
       z=z,
       a_ia=1.0,
       a1h=0.001,
       b=-2.0,
   )

   fig, axes = plt.subplots(
       1, 2, figsize=(11, 4), sharex=True,
   )

   gi_components = {
       "gi_1h_s": "1h satellite",
       "gi_2h_s": "2h satellite",
       "gi_2h_c": "2h central",
   }

   for key, label in gi_components.items():
       axes[0].plot(
           k, -spectra[key](k, a),
           label=label,
       )

   axes[0].plot(
       k, -spectra["gi_total"](k, a),
       linestyle="--", color=style.palette[-1],
       label="Total",
   )

   ii_components = {
       "ii_1h_ss": ("1h satellite–satellite", 1),
       "ii_2h_ss": ("2h satellite–satellite", 1),
       "ii_2h_cs": ("2h central–satellite", 2),
       "ii_2h_cc": ("2h central–central", 1),
   }

   for key, (label, factor) in ii_components.items():
       axes[1].plot(
           k, factor * spectra[key](k, a),
           label=label,
       )

   axes[1].plot(
       k, spectra["ii_total"](k, a),
       linestyle="--", color=style.palette[-1],
       label="Total",
   )

   axes[0].set_ylabel(
       r"$-P_{\delta I}(k)\ [\mathrm{Mpc}^3]$"
   )
   axes[1].set_ylabel(
       r"$P_{II}(k)\ [\mathrm{Mpc}^3]$"
   )

   for ax in axes:
       style.symlog(ax, linthresh=1e-5)
       ax.set_xscale("log")
       ax.axhline(0, color="0.6", linewidth=0.8)
       ax.set_xlabel(r"$k\ [\mathrm{Mpc}^{-1}]$")
       ax.legend(fontsize=9)

   plt.tight_layout()
   plt.show()

One-halo contributions describe correlations within the same
halo, while two-halo contributions describe correlations
between different haloes.

The central--satellite cross-spectrum enters the total
intrinsic--intrinsic spectrum with a factor of two, accounting
for both orderings of the correlated galaxy populations.

The relative importance of these contributions depends on
scale, galaxy occupation and the central and satellite
alignment prescriptions.


Satellite alignment amplitude
-----------------------------

Vary the satellite alignment amplitude while keeping the
central alignment amplitude and radial slope fixed.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from plima import ia_pk, style

   style.apply()

   cosmo = ccl.CosmologyVanillaLCDM()

   k = np.geomspace(1e-3, 30, 200)
   z = np.linspace(0, 2, 8)
   a = 1 / 1.5

   fig, axes = plt.subplots(
       1, 2, figsize=(10, 4), sharex=True,
   )

   for a1h in [0.0, 0.001, 0.003, 0.01]:
       spectra = ia_pk(
           cosmo,
           "halo",
           k=k,
           z=z,
           a_ia=1.0,
           a1h=a1h,
           b=-2.0,
           prescription="windowed",
       )

       label = fr"$a_{{1h}}={a1h}$"

       axes[0].plot(
           k, -spectra["matter_intrinsic"](k, a),
           label=label,
       )
       axes[1].plot(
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
       style.loglog(ax)
       ax.set_xlabel(r"$k\ [\mathrm{Mpc}^{-1}]$")
       ax.legend()

   plt.tight_layout()
   plt.show()

Increasing the satellite alignment amplitude changes the
relative importance of satellite and central contributions.

Satellite shape correlations enter linearly in the one-halo
matter--intrinsic spectrum and quadratically in the one-halo
satellite--satellite spectrum. The total spectra also contain
other contributions.

Uncertainty in satellite occupation can mimic changes in
satellite alignment strength. Independent constraints on galaxy
occupation can help distinguish these effects.


Satellite radial dependence
---------------------------

Explore how the satellite shear radial slope affects
the one-halo contributions.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from plima import halo_pk_components, style

   style.apply()

   cosmo = ccl.CosmologyVanillaLCDM()

   k = np.geomspace(1e-3, 30, 200)
   z = np.linspace(0, 2, 8)
   a = 1 / 1.5

   fig, axes = plt.subplots(
       1, 2, figsize=(10, 4), sharex=True,
   )

   for b in [-2.5, -2.0, -1.5, -1.0]:
       spectra = halo_pk_components(
           cosmo,
           k=k,
           z=z,
           a1h=0.001,
           b=b,
           include_2h=False,
       )

       axes[0].plot(
           k, -spectra["gi_1h_s"](k, a),
           label=fr"$b={b}$",
       )
       axes[1].plot(
           k, spectra["ii_1h_ss"](k, a),
           label=fr"$b={b}$",
       )

   axes[0].set_ylabel(
       r"$-P_{\delta I}^{1h}(k)\ [\mathrm{Mpc}^3]$"
   )
   axes[1].set_ylabel(
       r"$P_{II}^{1h}(k)\ [\mathrm{Mpc}^3]$"
   )

   for ax in axes:
       style.loglog(ax)
       ax.set_xlabel(r"$k\ [\mathrm{Mpc}^{-1}]$")
       ax.legend()

   plt.tight_layout()
   plt.show()

The radial slope controls how satellite alignment strength
varies with distance from the halo centre. Its Fourier-space
response therefore changes the scale dependence of the
one-halo spectra.

The radial slope and satellite alignment amplitude can be
partially degenerate over a restricted range of wavenumbers.
Measurements over a wider range of scales can help distinguish
the profile shape from its overall normalisation.


Windowed halo contributions
---------------------------

Inspect the damped NLA and windowed one-halo contributions
separately using ``halo_windowed_pk``.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from plima import halo_pk_components, halo_windowed_pk, style

   style.apply()

   cosmo = ccl.CosmologyVanillaLCDM()

   k = np.geomspace(1e-3, 30, 200)
   z = np.linspace(0, 2, 8)
   a = 1 / 1.5

   components = halo_pk_components(
       cosmo,
       k=k,
       z=z,
       a1h=0.001,
       b=-2.0,
       include_2h=False,
   )

   spectra = halo_windowed_pk(
       cosmo,
       k=k,
       z=z,
       ia_pk=components,
       a_ia=1.0,
       k_1h=4 * cosmo["h"],
       k_2h=6 * cosmo["h"],
   )

   fig, axes = plt.subplots(
       1, 2, figsize=(10, 4), sharex=True,
   )

   for suffix, label in [
       ("_nla", "Damped NLA"),
       ("_1h", "Windowed one-halo"),
       ("", "Total"),
   ]:
       axes[0].plot(
           k, -spectra["gi" + suffix](k, a),
           label=label,
       )
       axes[1].plot(
           k, spectra["ii" + suffix](k, a),
           label=label,
       )

   axes[0].set_ylabel(
       r"$-P_{\delta I}(k)\ [\mathrm{Mpc}^3]$"
   )
   axes[1].set_ylabel(
       r"$P_{II}(k)\ [\mathrm{Mpc}^3]$"
   )

   for ax in axes:
       style.loglog(ax)
       ax.set_xlabel(r"$k\ [\mathrm{Mpc}^{-1}]$")
       ax.legend()

   plt.tight_layout()
   plt.show()

The window functions suppress the one-halo contribution on
large scales and damp the NLA contribution on small scales.
They control the transition between the two descriptions.

The transition scales are modelling parameters rather than
independent alignment amplitudes. Their variation can mimic
changes in the relative strength of the NLA and one-halo
contributions around the transition region.


Angular power spectra
---------------------

Project the three-dimensional intrinsic alignment spectra into
angular power spectra using CCL weak lensing tracers.

The intrinsic alignment response is already included in the
PLIMA power spectra. We use :func:`plima.make_ccl_ia_tracer`
to construct an intrinsic-only tracer with unit alignment bias,
avoiding double counting of the alignment response.

.. plot::
   :include-source: True

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from plima import ia_pk, make_ccl_ia_tracer, style

   style.apply()

   cosmo = ccl.CosmologyVanillaLCDM()

   k = np.geomspace(1e-3, 1e2, 128)
   z = np.linspace(0, 3, 24)
   ell = np.geomspace(10, 5000, 100)

   z_source = np.linspace(0, 3, 256)
   z0 = 0.3

   nz = (z_source / z0)**2 * np.exp(-z_source / z0)
   nz /= np.trapezoid(nz, z_source)

   wl_tracer = ccl.WeakLensingTracer(
       cosmo,
       dndz=(z_source, nz),
   )

   ia_tracer = make_ccl_ia_tracer(
       cosmo, z_source, nz,
   )

   models = {
       "NLA": ia_pk(
           cosmo, "nla", k=k, z=z, a_ia=1.0,
       ),
       "Full halo": ia_pk(
           cosmo, "halo", k=k, z=z,
           a_ia=1.0, a1h=0.001, b=-2.0,
           prescription="full",
       ),
       "Windowed halo": ia_pk(
           cosmo, "halo", k=k, z=z,
           a_ia=1.0, a1h=0.001, b=-2.0,
           prescription="windowed",
       ),
   }

   fig, axes = plt.subplots(
       1, 2, figsize=(10, 4), sharex=True,
   )

   for (label, spectra), ls in zip(
       models.items(), ["-", "--", "-."]
   ):
       cl_gi = ccl.angular_cl(
           cosmo,
           wl_tracer,
           ia_tracer,
           ell,
           p_of_k_a=spectra["matter_intrinsic"],
       )

       cl_ii = ccl.angular_cl(
           cosmo,
           ia_tracer,
           ia_tracer,
           ell,
           p_of_k_a=spectra["intrinsic_intrinsic"],
       )

       axes[0].loglog(
           ell, -cl_gi, label=label, linestyle=ls,
       )
       axes[1].loglog(
           ell, cl_ii, label=label, linestyle=ls,
       )

   axes[0].set_ylabel(r"$-C_\ell^{GI}$")
   axes[1].set_ylabel(r"$C_\ell^{II}$")

   for ax in axes:
       style.loglog(ax)
       ax.set_xlabel(r"$\ell$")
       ax.legend()

   plt.tight_layout()
   plt.show()

Projection combines contributions from a range of physical
scales and redshifts according to the tracer kernels.
Consequently, differences in the three-dimensional spectra
need not appear at a single corresponding angular scale.

Measurements using different tomographic selections probe
different combinations of these contributions and can help
distinguish the alignment prescriptions.

The matter--intrinsic projection shown here represents one
GI ordering, rather than the sum of the GI and IG contributions
to the full cosmic shear spectrum.
