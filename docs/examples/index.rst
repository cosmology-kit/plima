Examples
========

Practical examples of intrinsic alignment modelling with PLIMA,
covering alignment amplitudes, galaxy populations and
three-dimensional power spectra.

All examples use the public PLIMA interface and can be run
independently.

Available models
----------------

PLIMA provides a model registry for discovering the available
intrinsic alignment prescriptions.

.. code-block:: python

   from plima import list_models

   print(list_models())

The registry includes LA, NLA, TA, TT, TATT and halo models,
together with their available amplitude prescriptions.

The spectrum family associated with each model can be inspected
using :func:`plima.get_model_family`.

.. code-block:: python

   from plima import get_model_family, list_models

   for model in list_models():
       print(model, get_model_family(model))


The registered model function can be retrieved using
:func:`plima.get_model`. Its signature and documentation
describe the available physical parameters and their defaults.

.. code-block:: python

   import inspect

   from plima import get_model

   model = get_model("nla_z_powlaw")

   print(inspect.signature(model))
   print(inspect.getdoc(model))


Alignment amplitudes can be evaluated directly using
:func:`plima.ia_amp` by specifying a registered alignment model
and its physical parameters.

.. code-block:: python

   import numpy as np

   from plima import ia_amp

   z = np.linspace(0, 3, 100)

   amplitude = ia_amp(
       "nla_z_powlaw",
       z=z,
       a_ia=1.0,
       eta=1.0,
       pivot_redshift=0.62,
   )

Alternatively, the individual amplitude functions can be called
directly.

.. code-block:: python

   from plima import ia_z_powlaw_amp

   amplitude = ia_z_powlaw_amp(
       z=z,
       a_ia=1.0,
       eta=1.0,
       pivot_redshift=0.62,
   )

Both interfaces evaluate the same amplitude prescription.
The following examples use the individual amplitude functions
to illustrate their physical parameter dependence.


.. toctree::
   :titlesonly:
   :maxdepth: 2

   amplitudes
   populations/index
   power_spectra/index
   custom_models
