# Sampling and transforms

## sbikit.sampling

```{eval-rst}
.. automodule:: sbikit.sampling
   :no-members:

.. autofunction:: sbikit.sampling.sample_posteriors
.. autoclass:: sbikit.sampling.MCMCConfig
   :no-members:
.. automethod:: sbikit.sampling.MCMCConfig.to_dict
.. autoclass:: sbikit.sampling.Posteriors
   :exclude-members: samples, diagnostics, derived, names, chain, log_prob
.. autofunction:: sbikit.sampling.find_map
.. autofunction:: sbikit.sampling.register_move
```

### Diagnostics and the logit map

```{eval-rst}
.. autofunction:: sbikit.sampling.diagnose
.. autofunction:: sbikit.sampling.grouped_rhat
.. autoclass:: sbikit.sampling.LogitBox
```

## sbikit.transforms

```{eval-rst}
.. automodule:: sbikit.transforms
   :no-members:

.. autoclass:: sbikit.transforms.Transform
   :special-members: __call__
   :exclude-members: names_in, names_out
.. autoclass:: sbikit.transforms.Identity
   :show-inheritance:
.. autoclass:: sbikit.transforms.Columns
   :show-inheritance:
```
