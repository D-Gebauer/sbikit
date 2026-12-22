# Extending sbikit

Your own components are registered under a name and then selected like the
built-in ones, including in `sk.save` / `sk.load`.

| to add | register with | select by |
|---|---|---|
| a flow | {func}`sk.register_flow(name, builder) <sbikit.nle.register_flow>` | `FlowConfig(model=name, kwargs={...})` |
| a compression network | {func}`sbikit.compress.register_network(name, factory) <sbikit.compress.register_network>` | `NetConfig(network=name, network_kwargs={...})` |
| a scaler | {func}`sk.register_scaler(cls) <sbikit.scaling.register_scaler>` | `NetConfig(input_scaling=name)`, `NLE(s_scaler=name)` |
| a prior term / constraint | {func}`sk.register_term(cls) <sbikit.priors.register_term>` / {func}`sk.register_constraint(cls) <sbikit.priors.register_constraint>` | `Prior(terms=[...], constraints=[...])` |
| an MCMC move | {func}`sk.register_move(name, cls) <sbikit.sampling.register_move>` | `MCMCConfig(moves=[[name, weight, {...}]])` |
| a compressor | {func}`sbikit.compress.register(cls) <sbikit.compress.register>` | the class |
| another saveable object | {func}`sbikit.io.register_loader(kind, fn) <sbikit.io.register_loader>` | `sk.save` / `sk.load` |

A checkpoint that uses a registered component loads only after the
registration has run again: import the module that registers it before
`sk.load`.

## Flows and networks

```python
import torch.nn as nn
import sbikit as sk
from sbi.neural_nets.net_builders import build_zuko_maf
from sbikit.compress import VMIMCompressor, register_network

@sk.register_flow("wide_maf")
def wide_maf(batch_x, batch_theta, config):        # the tensors only carry the dimensions
    return build_zuko_maf(batch_x, batch_theta, z_score_x="none", z_score_y="none",
                          hidden_features=[256] * 3, num_transforms=config.num_transforms, **config.kwargs)

nle_wide = sk.NLE(flow={"model": "wide_maf", "num_transforms": 4})

@register_network("tanh_mlp")
def tanh_mlp(n_in, n_out, config):                 # config is the NetConfig
    width = config.network_kwargs.get("width", 64)
    return nn.Sequential(nn.Linear(n_in, width), nn.Tanh(), nn.Linear(width, n_out))

vmim_tanh = VMIMCompressor(3, {"network": "tanh_mlp", "network_kwargs": {"width": 128}})
```

A flow builder returns a `torch.nn.Module` with `loss(x, condition=...)` and
`log_prob(x, condition=...)` in `sbi`'s layout, as `sbi`'s `ZukoFlow` has; a
`sample(sample_shape, condition=...)` method enables `NLE.sample`. The data the
estimator sees are scaled by the `NLE` already, so a builder must not add its
own z-scoring. A network factory returns a module that maps `(N, n_in)` to
`(N, n_out)`.

## Without registering

Objects can be passed directly: `sk.NLE(flow=my_builder)`,
`VMIMCompressor(3, net=lambda n_in, n_out: my_module)`, a function as a prior
constraint or transform, a torchemcee `Move` in `MCMCConfig(moves=...)`. Only
saving them needs the registered form.

## Scalers

A scaler is a class with a unique `kind`, the methods `fit(x)`, `__call__(x)`,
`inverse(z)` and `state()`, which returns
`{"kind": kind, **constructor_arguments}`. A `log_det(x)` method, the log of
the absolute Jacobian determinant of the scaling, is optional; without it the
Jacobian is taken to be constant and left out.

A registered scaler is selected by name wherever a scaler name is accepted
(`NetConfig(input_scaling=name)`, `NLE(s_scaler=name)`) and is restored when a
checkpoint is loaded. Calling a scaler returns the type it was given: arrays
in, arrays out; tensors in, tensors on the same device out. The built-in ones
in {mod}`sbikit.scaling` ({class}`~sbikit.scaling.ZScore`,
{class}`~sbikit.scaling.RobustAsinh`, {class}`~sbikit.scaling.Identity`) show
the pattern.

## Prior terms and constraints

A constraint that can be saved is an object with `kind`, `dims`, `to(device)`
and `spec()`, registered with `register_constraint`. It is called with
`theta (..., P)` and must index the last axis only.

```python
@sk.register_constraint
class Ordered:
    kind = "ordered"

    def __init__(self, dims):
        self.dims = list(dims)

    def __call__(self, theta):
        return theta[..., self.dims[0]] <= theta[..., self.dims[1]]

    def to(self, device):
        return self

    def spec(self):
        return {"kind": self.kind, "dims": self.dims}

prior_uv = sk.Prior([0, 0], [1, 1], constraints=[Ordered(["u", "v"])], names=["u", "v"])
sk.save(prior_uv, "prior_uv.pt")
```

A density term has `kind`, `dims`, `log_prob(x)`, `sample(n, generator)`,
`to(device)` and `spec()`; the docstring of {mod}`sbikit.priors` lists what
each has to return.

## Moves

```python
import torchemcee

@sk.register_move("small_de")
class SmallDE(torchemcee.DEMove):
    def __init__(self):
        super().__init__(gamma0=0.3)

config = sk.MCMCConfig(moves=[["de", 0.7], ["small_de", 0.3]])
```

## Compressors and losses

Another loss for the network compressors is a subclass of
{class}`~sbikit.compress.nets.NetCompressor` that overrides its hooks (`loss`,
`val_loss`, `build_heads`, `drop_heads`, `build_net`). A compressor of another
kind subclasses {class}`~sbikit.compress.Compressor`, sets a unique `kind`,
implements `fit`, `__call__`, `state` and `from_state`, and is decorated with
{func}`sbikit.compress.register`. `state()` must return plain Python values and
tensors only, so that the checkpoint loads with `weights_only=True`.
