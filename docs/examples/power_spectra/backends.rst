Cosmological backends
=====================

PLIMA supports CAMB, CLASS and CCL as sources of cosmological
quantities. The intrinsic alignment prescriptions are independent
of the selected cosmological backend.

All three backends use the same public power spectrum interface,
:func:`plima.ia_pk`.

.. list-table::
   :header-rows: 1
   :class: plima-table

   * - Backend
     - Cosmology input
     - Power spectrum output
   * - CAMB
     - Computed ``CAMBdata``
     - NumPy arrays
   * - CLASS
     - Computed ``classy.Class``
     - NumPy arrays
   * - CCL
     - ``pyccl.Cosmology``
     - ``pyccl.Pk2D`` objects

Wavenumbers are supplied in inverse Mpc and power spectra
are returned in Mpc cubed. Numerical arrays returned by
CAMB and CLASS follow the shape ``(n_z, n_k)``.


Comparing cosmological backends
-------------------------------

We compare LA, NLA and TATT predictions using the same
cosmological and intrinsic alignment parameters.

The cosmologies share the same primordial amplitude, matter
densities and effective number of relativistic species.
Massive neutrinos are omitted to simplify the comparison
of growth conventions.

For the nonlinear calculations, we use Halofit wherever
applicable in each cosmological backend.

.. plot::
   :include-source: True

   import camb
   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from classy import Class
   from plima import ia_pk, style

   style.apply()

   h = 0.67
   omega_c = 0.265
   omega_b = 0.049
   a_s = 2.1e-9
   n_s = 0.965
   neff = 3.044
   t_cmb = 2.7255

   k = np.geomspace(1e-3, 5, 200)
   z = np.linspace(0, 2, 21)

   iz = np.argmin(np.abs(z - 0.5))
   a = 1 / (1 + z[iz])

   # CCL cosmology.
   cosmo_ccl = ccl.Cosmology(
       Omega_c=omega_c,
       Omega_b=omega_b,
       h=h,
       A_s=a_s,
       n_s=n_s,
       Neff=neff,
       m_nu=0.0,
       T_CMB=t_cmb,
       transfer_function="boltzmann_camb",
       matter_power_spectrum="halofit",
   )

   # CAMB cosmology.
   pars = camb.CAMBparams()

   pars.set_cosmology(
       H0=100 * h,
       ombh2=omega_b * h**2,
       omch2=omega_c * h**2,
       mnu=0.0,
       num_massive_neutrinos=0,
       nnu=neff,
       TCMB=t_cmb,
   )

   pars.InitPower.set_params(
       As=a_s, ns=n_s,
   )

   pars.set_matter_power(
       redshifts=np.linspace(0, 3, 31)[::-1],
       kmax=110.0,
       nonlinear=True,
   )

   pars.NonLinearModel.set_params(
       halofit_version="takahashi",
   )

   cosmo_camb = camb.get_results(pars)

   # CLASS cosmology.
   cosmo_class = Class()

   cosmo_class.set({
       "h": h,
       "omega_b": omega_b * h**2,
       "omega_cdm": omega_c * h**2,
       "A_s": a_s,
       "n_s": n_s,
       "N_ur": neff,
       "N_ncdm": 0,
       "T_cmb": t_cmb,
       "output": "mPk",
       "P_k_max_1/Mpc": 110.0,
       "z_max_pk": 3.0,
       "non linear": "halofit",
   })

   cosmo_class.compute()

   cosmologies = {
       "ccl": cosmo_ccl,
       "camb": cosmo_camb,
       "class": cosmo_class,
   }

   models = {
       "la": {"a_ia": 1.0},
       "nla": {"a_ia": 1.0},
       "tatt": {
           "a1": 1.0,
           "a2": 0.5,
           "b_ta": 1.0,
       },
   }

   keys = [
       "matter_intrinsic",
       "intrinsic_intrinsic",
   ]

   labels = [
       r"$|P_{\delta I}|\ [\mathrm{Mpc}^3]$",
       r"$P_{II}^{EE}\ [\mathrm{Mpc}^3]$",
   ]

   colors = {
       "camb": style.PURPLE,
       "class": style.TEAL,
       "ccl": style.BLUE,
   }

   for model, params in models.items():
       results = {}

       for backend, cosmo in cosmologies.items():
           spectra = ia_pk(
               cosmo,
               model,
               k=k,
               z=z,
               backend=backend,
               **params,
           )

           if backend == "ccl":
               results[backend] = {
                   key: spectra[key](k, a)
                   for key in keys
               }
           else:
               results[backend] = {
                   key: spectra[key][iz]
                   for key in keys
               }

       fig, axes = plt.subplots(
           1, 2, figsize=(11, 3.5), sharex=True,
       )

       linestyles = {
           "camb": "--",
           "class": ":",
           "ccl": "-",
       }

       for ax, key, ylabel in zip(axes, keys, labels):
           for backend, values in results.items():
               power = values[key]

               if key == "matter_intrinsic":
                   power = np.abs(power)

               ax.plot(
                   k, power,
                   color=colors[backend],
                   linestyle=linestyles[backend],
                   label=backend.upper(),
               )

           if any(np.any(line.get_ydata() < 0) for line in ax.lines):
               style.symlog(ax, linthresh=1e-5)
               ax.set_xscale("log")
           else:
               style.loglog(ax)

           ax.set(
               xlabel=r"$k\ [\mathrm{Mpc}^{-1}]$",
               ylabel=ylabel,
           )

       axes[0].legend(
           title=fr"{model.upper()} at $z={z[iz]:g}$",
           loc="lower left",
       )

       fig.align_ylabels()
       fig.tight_layout()
       plt.show()

   cosmo_class.struct_cleanup()
   cosmo_class.empty()

The panels compare the matter--intrinsic and
intrinsic--intrinsic power spectra across the three backends.
The matter--intrinsic spectrum is shown in absolute value.
Colors and line styles identify the cosmological backend.


Interpreting backend differences
--------------------------------

The LA comparison primarily reflects differences in the
linear matter power spectrum and growth calculations.

NLA additionally depends on the nonlinear matter power
spectrum. Differences between Halofit implementations and
numerical settings can therefore become more important on
small scales.

TATT introduces perturbative terms that depend on the
underlying matter power spectrum. Differences in cosmological
inputs can propagate through these additional contributions.

The CCL calculation also uses CAMB to obtain its linear
transfer function in this example. It is therefore not a
comparison of three independent Boltzmann solvers.

Agreement between backends demonstrates consistency of the
numerical predictions for the selected cosmology and settings,
rather than independent validation of the underlying intrinsic
alignment physics.

The choice of cosmological backend does not introduce a
new intrinsic alignment prescription or additional alignment
parameters.
