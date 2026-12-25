# plima

[![CI](https://img.shields.io/github/actions/workflow/status/cosmology-kit/plima/ci.yml?branch=main&label=CI&color=3b9ab2&style=flat-square)](https://github.com/cosmology-kit/plima/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-main-3b9ab2?style=flat-square)](https://cosmology-kit.github.io/plima/main/)
[![License](https://img.shields.io/badge/license-MIT-3b9ab2?style=flat-square)](LICENSE)
[![PyPI](https://img.shields.io/pypi/v/plima?color=3b9ab2&style=flat-square)](https://pypi.org/project/plima/)

**PLIMA** is the **Python Library for Intrinsic alignment Models and Amplitudes**.

PLIMA provides tools for modelling intrinsic alignments in cosmology,
with support for CCL, CAMB and CLASS.

## Models

| Model | CCL | CAMB | CLASS |
|---|---|---|---|
| LA and variants | Yes | Yes | Yes |
| NLA and variants | Yes | Yes | Yes |
| TA | Yes | Yes | Yes |
| TT | Yes | Yes | Yes |
| TATT | Yes | Yes | Yes |
| Halo model IA | Yes | Yes | Yes |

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


For development, clone the repository and install it in editable mode:

```bash
git clone https://github.com/cosmology-kit/plima.git
cd plima
pip install -e ".[dev]"
```


The development documentation is available at:

https://cosmology-kit.github.io/plima/main/

## Usage

Evaluate intrinsic alignment power spectra using a registered model:

```python
import numpy as np
import pyccl as ccl

from plima import ia_pk

cosmo = ccl.CosmologyVanillaLCDM(
    transfer_function="bbks",
    matter_power_spectrum="halofit",
)

k = np.geomspace(1e-3, 10.0, 128)
z = np.linspace(0.0, 3.0, 32)

spectra = ia_pk(cosmo, "nla", k=k, z=z, a_ia=1.5)
```

Redshift is the primary coordinate. Supply exactly one of `z` or `a`.
For power spectrum calculations, redshifts must increase and scale
factors must decrease. Coordinate-dependent parameters follow the
supplied grid ordering.

Wavenumbers are in inverse Mpc and power spectra are in cubic Mpc.
CCL returns native `Pk2D` objects, while CAMB and CLASS return arrays
with shape `(n_z, n_k)`.

## Citation

If you use PLIMA in your research, please cite it.

```bibtex
@software{sarcevic2026plima,
  title   = {PLIMA: Python Library for Intrinsic alignment Models and Amplitudes},
  author  = {Šarčević, Nikolina},
  year    = {2026},
  version = {0.1.4},
  url     = {https://github.com/cosmology-kit/plima}
}
```

## License

MIT License © 2026 Nikolina Šarčević and contributors.
