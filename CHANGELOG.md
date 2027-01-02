# Changelog

## Unreleased

## 0.2.1 (2027-01-02)

- Add the public PLIMA plotting style and pastel color palette.
- Add continuous and discrete colormaps and color sampling utilities.
- Make Matplotlib and CMasher mandatory dependencies.
- Remove the redundant plotting extra.
- Introduce the PLIMA radial alignment logo and visual identity.
- Synchronize documentation colors with the plotting style.
- Standardize plotting defaults at 300 DPI.
- Add plotting style regression tests.

- Support scalar and redshift-dependent TA, TT and TATT amplitudes.
- Add conventional TATT density weighting through b_ta.
- Enable composition with existing alignment amplitude models.

- Add redshift power-law LA and NLA models.
- Add luminosity and broken luminosity power-law alignment models.
- Add redshift evolving halo mass alignment models.
- Add composable galaxy population alignment models.
- Require LFKit 1.3.0 or newer.
- Make Binny an optional tomography dependency.
- Delegate luminosity function averages and population fractions to LFKit.
- Remove the redundant red fraction wrapper.
- Add LFKit interoperability regression tests.
- Simplify public model, amplitude and power spectrum function names.
- Rename halo model modules and registry identifiers to halo.
- Standardize luminosity function and red fraction terminology.
- Use redshift as the primary cosmological coordinate.
- Accept exactly one of redshift or scale factor where applicable.
- Centralize coordinate resolution and validation.
- Preserve coordinate-dependent parameter ordering across backends.
- Remove unnecessary halo coordinate conversions.
- Validate redshift and scale factor equivalence across all backends.
- Remove previous API names without compatibility aliases.

- Add analytical accuracy and runtime benchmarks for LA and NLA.
- Benchmark FAST-PT sampling convergence for TA, TT and TATT.
- Benchmark halo mass integration convergence for both prescriptions.
- Validate pairwise consistency across CCL, CAMB and CLASS.
- Verify backend-independent alignment normalization.

- Separate physical model parameterizations from numerical backend calculations.
- Extend automatic model registration across all model families.
- Consolidate cosmological backend dispatch and matter power extraction.
- Unify CCL power spectrum construction and grid validation.
- Eliminate repeated halo model parameter evaluations.
- Remove redundant spectrum helpers and unused typing aliases.
- Consolidate numerical validation and coordinate conversions.
- Expand the top-level scientific API and simplify package initializers.
- Add regression tests for custom models and public API consistency.

- Unify halo model calculations across CCL, CAMB and CLASS.
- Preserve external matter power spectra and their normalization.
- Support standard thermal massive neutrinos in halo model adapters.
- Separate matter power extraction from combined cosmological inputs.

- Add CAMB and CLASS support for LA and NLA models.
- Add backend-independent TATT spectra for CCL, CAMB and CLASS.
- Add standalone TA and TT models using the shared TATT backend.
- Support linear, nonlinear and one-loop TATT matter power.
- Add configurable TATT cutoffs and FAST-PT numerical settings.
- Improve TATT interpolation and numerical convergence.
- Remove the redundant CCL-specific TATT implementation.
- Unify intrinsic alignment models and power spectrum interfaces.
- Simplify backend architecture and remove the spectrum registry.
- Standardize wavenumber and redshift grids across backends.
- Fix halo model dispatch and redshift evolution.
- Add configurable halo model ingredients and HOD parameters.
- Separate full and windowed halo model prescriptions.
- Unify intrinsic alignment normalization and sign conventions.
- Declare FAST-PT as a dependency.
- Drop Python 3.10 and add Python 3.14 support.
- Expand scientific and cross-backend regression tests.
- Update installation instructions and documentation workflows.

- Expand scientific theory and modelling examples.
- Add custom model registration examples.
- Add conditional luminosity function modelling examples.
- Add interactive halo model alignment and angular power spectra.
- Add intrinsic alignment animations and related software documentation.

## 0.2.0 (2026-12-25) [YANKED]

- Accidental release, subsequently yanked from PyPI.

## 0.1.4 (2026-07-05)

- Expose the public CCL intrinsic alignment builder.
- Remove tracked Python bytecode.

## 0.1.3 (2026-07-05)

- Fix CCL amplitude sign conventions for LA and NLA.
- Add pivot redshift and sign convention regression tests.

## 0.1.2 (2026-06-27)

- Fix the CCL NLA sign convention.
- Update regression tests and CI configuration.

## 0.1.1 (2026-06-20)

- Remove tracked package build metadata.

## 0.1.0 (2026-06-20)

- Initial release of PLIMA, formerly GALIA.
- Add CI, documentation and PyPI publishing workflows.
