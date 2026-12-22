# General behaviour

The same rules hold across the package.

## Shapes and types

Data arguments are numpy arrays, lists or torch tensors with one row per
simulation. The guide uses these letters for the shapes:

| letter | meaning |
|---|---|
| `N` | simulations |
| `P` | parameters the flow is conditioned on |
| `D` | length of the data vector |
| `n` | number of summaries after compression |
| `B` | targets of the sampler: observations or test simulations |

Results are numpy arrays. The exceptions are
{meth}`NLE.log_prob <sbikit.nle.NLE.log_prob>`,
{meth}`NLE.log_likelihood <sbikit.nle.NLE.log_likelihood>` and
{meth}`Prior.sample <sbikit.priors.Prior.sample>`, which return tensors
({meth}`Prior.log_prob <sbikit.priors.Prior.log_prob>` returns a tensor for a
tensor and an array otherwise).

Inputs are checked: wrong shapes, mismatched lengths and NaN or inf in
simulations raise a `ValueError` instead of being broadcast or trained on.

## Settings

Settings (`config`, `flow`, `train`, `mcmc`) are a dict or the config object:
{class}`~sbikit.nle.FlowConfig`, {class}`~sbikit.nle.TrainConfig`,
{class}`~sbikit.compress.NetConfig`, {class}`~sbikit.compress.IMNNConfig`,
{class}`~sbikit.sampling.MCMCConfig`. These two calls are the same:

```python
import sbikit as sk

sk.NLE(flow={"model": "maf", "num_transforms": 4})
sk.NLE(flow=sk.FlowConfig(model="maf", num_transforms=4))
```

Unknown keys raise a `TypeError` that names the closest field, and invalid
values raise a `ValueError`.

## Fitting and validation

`fit(x, theta)` holds out `val_fraction` (default 0.1) of the simulations for
validation; `fit(x, theta, x_val, theta_val)` uses your validation set. Training
stops early on the validation loss and the weights of the best epoch are kept.

Using a model before `fit` raises {class}`~sbikit.NotFittedError`. A fit
without a finite validation loss warns and leaves the model unfitted.

## Seeds

`seed=` makes training and sampling reproducible and leaves the global random
state unchanged: models trained in a loop with different seeds differ, and a
seeded call does not alter the random stream of the calling code. With
`seed=None` the draws come from torch's global random state.

## Devices

`device` is `"cpu"` (the default), `"cuda"`, `"mps"` or `"auto"`, which picks a
GPU if there is one ({func}`sbikit.resolve_device`).

## Logging and warnings

Progress is reported through the `sbikit` logger.
{func}`sk.set_verbosity("warning") <sbikit.set_verbosity>` silences it; the
levels are `"debug"`, `"info"` (the default), `"warning"`, `"error"` and
`"silent"`. Applications can attach their own handlers to
`logging.getLogger("sbikit")`.

Unconverged chains and failed fits raise Python warnings.

## Callbacks

Training loops and the sampler take `callback=`, a function that is called
with a dict of the current state after every epoch or convergence check.
Returning `True` stops the run; the best weights so far (or the chain as it is)
are kept.

```python
def ten_epochs(state):                   # state: "epoch", "train_loss", "val_loss", "best", "lr", "model"
    return state["epoch"] >= 9           # epochs are counted from 0

short = sk.NLE(seed=0)
short.fit(s, theta, callback=ten_epochs)
```

## Docstrings

Every public class and function has a docstring with its arguments and shapes;
they are collected in the [API reference](api/index.md).
