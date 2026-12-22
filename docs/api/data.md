# Data containers and lazy arrays

## sbikit.data

```{eval-rst}
.. automodule:: sbikit.data
   :no-members:

.. autoclass:: sbikit.data.Dataset
   :exclude-members: theta, x, param_names, groups, blocks, meta, allow_nonfinite, lazy
.. autoclass:: sbikit.data.FiducialSet
   :exclude-members: x, param_names, theta_fid, x_minus, x_plus, delta, dmu
.. autoclass:: sbikit.data.Splits
.. autofunction:: sbikit.data.resolve_splits
.. autofunction:: sbikit.data.random_splits
```

## sbikit.lazy

```{eval-rst}
.. automodule:: sbikit.lazy
   :no-members:

.. autoclass:: sbikit.lazy.LazyRows
.. autoclass:: sbikit.lazy.LazyColumns
.. autofunction:: sbikit.lazy.is_lazy
.. autofunction:: sbikit.lazy.take_rows
```
