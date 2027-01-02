<p align="center">
  <img src="logo/plima_logo.svg" alt="PLIMA" width="240">
</p>

[![CI](https://img.shields.io/github/actions/workflow/status/cosmology-kit/plima/ci.yml?branch=main&label=CI&color=756aad&style=flat-square)](https://github.com/cosmology-kit/plima/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-main-756aad?style=flat-square)](https://cosmology-kit.github.io/plima/main/)
[![License](https://img.shields.io/badge/license-MIT-756aad?style=flat-square)](LICENSE)
[![PyPI](https://img.shields.io/pypi/v/plima?color=756aad&style=flat-square)](https://pypi.org/project/plima/)

**PLIMA** is the **Python Library for Intrinsic alignment Models and Amplitudes**.

PLIMA provides tools for modelling intrinsic alignments in cosmology,
with support for CCL, CAMB and CLASS.

## Models

All built-in models support CCL, CAMB and CLASS.

### Linear alignment (LA) and nonlinear linear alignment (NLA)

| Prescription | LA | NLA |
|---|---|---|
| Constant amplitude | `la` | `nla` |
| Scale factor evolution | `la_z` | `nla_z` |
| Redshift power law | `la_z_powlaw` | `nla_z_powlaw` |
| Halo mass dependence | `la_m` | `nla_m` |
| Redshift evolving halo mass dependence | `la_m_z` | `nla_m_z` |
| Luminosity power law | `la_lum` | `nla_lum` |
| Broken luminosity power law | `la_lum_broken` | `nla_lum_broken` |
| Luminosity function weighted | `la_lumfunc` | `nla_lumfunc` |
| Galaxy population mixing | `la_pop` | `nla_pop` |

### Higher-order and halo models

| Model | Registry name |
|---|---|
| Tidal alignment | `ta` |
| Tidal torquing | `tt` |
| Tidal alignment and tidal torquing | `tatt` |
| Halo model | `halo` |

The TATT family supports configurable matter power prescriptions,
FAST-PT settings and scale cutoffs. The halo model supports full
and windowed prescriptions.

Halo model calculations use shared CCL halo integration machinery
with cosmological inputs from the selected backend. CAMB and CLASS
must provide matter power over the internal halo integration grid.
Standard thermal massive neutrinos with a common temperature are
supported, subject to the cosmology translation constraints.
CAMB neutrino mass reconstruction is approximate.

## Installation

You can easily install ``plima`` via ``pip``:

```bash
pip install plima
```


For optional tomography support with Binny:

```bash
pip install "plima[tomography]"
```

For development, clone the repository and install it in editable mode:

```bash
git clone https://github.com/cosmology-kit/plima.git
cd plima
pip install -e ".[dev]"
```


The development documentation is available at:

https://cosmology-kit.github.io/plima/main/

## Citation

If you use PLIMA in your research, please cite it.

```bibtex
@software{sarcevic2026plima,
  title   = {PLIMA: Python Library for Intrinsic alignment Models and Amplitudes},
  author  = {Šarčević, Nikolina},
  year    = {2026},
  version = {0.2.0},
  url     = {https://github.com/cosmology-kit/plima}
}
```

## License

MIT License © 2026 Nikolina Šarčević and contributors.
