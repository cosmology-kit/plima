.. _related_software:

Related software
================

PLIMA is designed to work within a broader ecosystem of scientific
software for cosmology, galaxy population modeling, observational
systematics and statistical inference.

The following packages provide either direct dependencies of PLIMA
or complementary functionality for cosmological analyses.

.. table::
   :class: plima-table grouped
   :widths: 15 45 20 20

   +-----------------+------------------------------------------------------+--------------------------+------------------------------------------------------------------------------+
   | Package         | Description                                          | Relationship             | Links                                                                        |
   +=================+======================================================+==========================+==============================================================================+
   | **Galaxy populations and survey modeling**                                                                                                                                       |
   +-----------------+------------------------------------------------------+--------------------------+------------------------------------------------------------------------------+
   | **LFKit**       | Galaxy luminosity functions, conditional luminosity  | Required dependency      | `GitHub <https://github.com/cosmology-kit/lfkit>`__                          |
   |                 | functions, photometric corrections, population       |                          |                                                                              |
   |                 | statistics and magnitude-dependent survey selection. |                          | `Documentation <https://cosmology-kit.github.io/lfkit/>`__                   |
   +-----------------+------------------------------------------------------+--------------------------+------------------------------------------------------------------------------+
   | **Binny**       | Galaxy redshift distributions, photometric redshift  | Optional dependency      | `GitHub <https://github.com/binny-org/binny>`__                              |
   |                 | uncertainties, survey populations, tomographic       |                          |                                                                              |
   |                 | binning and bin combinations.                        |                          | `Documentation <https://binny-org.github.io/binny/>`__                       |
   +-----------------+------------------------------------------------------+--------------------------+------------------------------------------------------------------------------+
   | **Cosmology and large-scale structure**                                                                                                                                          |
   +-----------------+------------------------------------------------------+--------------------------+------------------------------------------------------------------------------+
   | **CCL**         | Core Cosmology Library. Cosmological distances,      | Cosmological backend     | `GitHub <https://github.com/LSSTDESC/CCL>`__                                 |
   |                 | growth, matter power spectra, halo modeling,         |                          |                                                                              |
   |                 | baryonic effects and angular two-point statistics.   |                          | `Documentation <https://ccl.readthedocs.io/en/latest/>`__                    |
   +-----------------+------------------------------------------------------+--------------------------+------------------------------------------------------------------------------+
   | **CAMB**        | Code for Anisotropies in the Microwave Background.   | Cosmological backend     | `GitHub <https://github.com/cmbant/CAMB>`__                                  |
   |                 | Cosmological background evolution, transfer          |                          |                                                                              |
   |                 | functions, matter power spectra and CMB observables. |                          | `Documentation <https://camb.readthedocs.io/en/latest/>`__                   |
   +-----------------+------------------------------------------------------+--------------------------+------------------------------------------------------------------------------+
   | **CLASS**       | Cosmic Linear Anisotropy Solving System.             | Cosmological backend     | `GitHub <https://github.com/lesgourg/class_public>`__                        |
   |                 | Cosmological background and perturbation evolution,  |                          |                                                                              |
   |                 | transfer functions and cosmological power spectra.   |                          | `Documentation <https://class-code.net/>`__                                  |
   +-----------------+------------------------------------------------------+--------------------------+------------------------------------------------------------------------------+
   | **FAST-PT**     | Efficient evaluation of convolution integrals        | Required dependency      | `GitHub <https://github.com/jablazek/FAST-PT>`__                             |
   |                 | arising in cosmological perturbation theory,         |                          |                                                                              |
   |                 | including the contributions required by TATT.        |                          | `Documentation <https://fast-pt.readthedocs.io/en/latest/>`__                |
   +-----------------+------------------------------------------------------+--------------------------+------------------------------------------------------------------------------+
   | **Observable modeling and statistical inference**                                                                                                                                |
   +-----------------+------------------------------------------------------+--------------------------+------------------------------------------------------------------------------+
   | **DSF**         | Modeling of galaxy-galaxy lensing observables,       | Complementary package    | `GitHub <https://github.com/LSSTDESC/dsf>`__                                 |
   |                 | including excess surface density, halo physics,      |                          |                                                                              |
   |                 | intrinsic alignment, lens magnification, covariance  |                          | `Documentation <https://lsstdesc.org/dsf/>`__                                |
   |                 | calculations and cosmological forecasting.           |                          |                                                                              |
   +-----------------+------------------------------------------------------+--------------------------+------------------------------------------------------------------------------+
   | **DerivKit**    | Numerical differentiation, gradients, Jacobians,     | Complementary package    | `GitHub <https://github.com/derivkit/derivkit>`__                            |
   |                 | Hessians, Fisher forecasts, systematic parameter     |                          |                                                                              |
   |                 | biases and higher-order DALI likelihood              |                          | `Documentation <https://docs.derivkit.org/>`__                               |
   |                 | approximations.                                      |                          |                                                                              |
   +-----------------+------------------------------------------------------+--------------------------+------------------------------------------------------------------------------+

Using the software together
---------------------------

These packages address different components of a cosmological
analysis. LFKit describes galaxy populations and their selection,
while Binny constructs redshift distributions and tomographic samples.

PLIMA models the intrinsic alignment contributions associated with
these populations using cosmological predictions from CCL, CAMB
or CLASS.

The resulting predictions can be incorporated into observable-level
modeling and forecasting pipelines, with DerivKit providing tools
for quantifying parameter sensitivities, degeneracies, systematic
biases and statistical constraints.

Complementary packages are not required to install or use PLIMA.
For installation requirements, see :doc:`installation`.
