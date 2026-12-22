# Scalers, blinding, checkpoints and helpers

## sbikit.scaling

```{eval-rst}
.. automodule:: sbikit.scaling
   :no-members:

.. autoclass:: sbikit.scaling.ZScore
.. autoclass:: sbikit.scaling.RobustAsinh
.. autoclass:: sbikit.scaling.Identity
.. autofunction:: sbikit.scaling.register_scaler
.. autofunction:: sbikit.scaling.make_scaler
.. autofunction:: sbikit.scaling.scaler_from_state
```

## sbikit.blinding

```{eval-rst}
.. automodule:: sbikit.blinding
   :no-members:

.. autofunction:: sbikit.blinding.make_key
.. autoclass:: sbikit.blinding.Blinder
```

## sbikit.io

```{eval-rst}
.. automodule:: sbikit.io
   :no-members:

.. autofunction:: sbikit.io.save
.. autofunction:: sbikit.io.load
.. autofunction:: sbikit.io.read_meta
.. autofunction:: sbikit.io.run_record
.. autofunction:: sbikit.io.register_loader
.. autofunction:: sbikit.io.versions
.. autofunction:: sbikit.io.file_md5
```

## Devices, logging and errors

```{eval-rst}
.. autofunction:: sbikit.resolve_device
.. autofunction:: sbikit.set_verbosity
.. autoexception:: sbikit.NotFittedError
```
