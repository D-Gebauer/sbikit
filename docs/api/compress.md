# Compression

```{eval-rst}
.. automodule:: sbikit.compress
   :no-members:
```

## Interface and registries

```{eval-rst}
.. autoclass:: sbikit.compress.Compressor
   :special-members: __call__
.. autofunction:: sbikit.compress.register
.. autofunction:: sbikit.compress.register_network
.. autofunction:: sbikit.compress.compressor_from_state
```

## MOPED

```{eval-rst}
.. automodule:: sbikit.compress.moped
   :no-members:

.. autoclass:: sbikit.compress.MOPED
   :show-inheritance:
   :special-members: __call__
.. autofunction:: sbikit.compress.moped_vectors
.. autofunction:: sbikit.compress.moped_vectors_pivoted
.. autofunction:: sbikit.compress.hartlap_factor
```

## Network compressors

```{eval-rst}
.. automodule:: sbikit.compress.nets
   :no-members:

.. autoclass:: sbikit.compress.NetConfig
   :no-members:
.. autoclass:: sbikit.compress.nets.NetCompressor
   :show-inheritance:
   :special-members: __call__
.. autoclass:: sbikit.compress.MSECompressor
   :show-inheritance:
.. autoclass:: sbikit.compress.VMIMCompressor
   :show-inheritance:
.. autoclass:: sbikit.compress.Net
.. autoclass:: sbikit.compress.MDN
.. autoclass:: sbikit.compress.MAFHead
```

## Moment networks

```{eval-rst}
.. automodule:: sbikit.compress.moment
   :no-members:

.. autoclass:: sbikit.compress.MomentNetwork
   :show-inheritance:
   :special-members: __call__
```

## Hierarchical VMIM

```{eval-rst}
.. automodule:: sbikit.compress.hierarchical
   :no-members:

.. autoclass:: sbikit.compress.HierarchicalVMIM
   :show-inheritance:
   :special-members: __call__
```

## IMNN

```{eval-rst}
.. automodule:: sbikit.compress.imnn
   :no-members:

.. autoclass:: sbikit.compress.IMNN
   :show-inheritance:
   :special-members: __call__
.. autoclass:: sbikit.compress.IMNNConfig
   :no-members:
.. automethod:: sbikit.compress.IMNNConfig.make
.. autoclass:: sbikit.compress.imnn.IMNNNet
.. autofunction:: sbikit.compress.imnn.imnn_loss
.. autofunction:: sbikit.compress.imnn.fisher_statistics
.. autofunction:: sbikit.compress.imnn.regularisation
.. autofunction:: sbikit.compress.imnn.get_alpha
```
