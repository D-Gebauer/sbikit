# Compression

Compressors map `(N, D)` data vectors to `(N, n_out)` summaries. All of them
share one interface: `fit(...)` returns the validation loss, and calling the
object compresses.

| class | method | trained on |
|---|---|---|
| {class}`MOPED(fiducial, params=, hartlap=True, pivot_scale=, cov=) <sbikit.compress.MOPED>` | linear compression, one summary per parameter | `FiducialSet` |
| {class}`IMNN(fiducial, config, validation=) <sbikit.compress.IMNN>` | network maximising the Fisher information at the fiducial point | `FiducialSet` with derivative simulations |
| {class}`MSECompressor(n_out, config) <sbikit.compress.MSECompressor>` | network regressing the parameters | `(x, theta)` |
| {class}`MomentNetwork(n_out, config) <sbikit.compress.MomentNetwork>` | networks for the posterior mean and the posterior variance; summaries `[mu, log v]` | `(x, theta)` |
| {class}`VMIMCompressor(n_out, config) <sbikit.compress.VMIMCompressor>` | network maximising the mutual information with the parameters | `(x, theta)` |
| {class}`HierarchicalVMIM(blocks, anchor, orders, n_out) <sbikit.compress.HierarchicalVMIM>` | VMIM stages over blocks of the data vector, each conditioned on the earlier ones | `(x, theta)` |

Summaries are float32 arrays; a single data vector `(D,)` gives `(n_out,)`.
The validation loss is comparable between trials of the same method, which is
what a [hyperparameter search](hpt.md) minimises. Fitted compressors are saved
and loaded with `sk.save` and `sk.load`.

The examples continue from [Getting started](quickstart.md).

## MOPED

MOPED (Heavens, Jimenez & Lahav 2000) is a linear compression to one number
per parameter, built from the covariance and the mean derivatives of a
{class}`~sbikit.data.FiducialSet`. It is lossless for a Gaussian likelihood
with a parameter-independent covariance and a mean that is linear in the
parameters.

```python
from sbikit.compress import MOPED

moped = MOPED(fid)
moped.fit()                      # returns nan: MOPED has no validation loss
s = moped(x)                     # (8000, 3)
moped.kept_params                # ['A', 'n', 'N']
```

- The covariance is the sample covariance of the fiducial simulations, which
  needs `n_fid > D + 2`, or the matrix passed as `cov=` (an analytic or a
  shrinkage estimate, say).
- With `hartlap=True` (the default) the inverse of the sample covariance
  carries the Hartlap factor `(n_fid − D − 2) / (n_fid − 1)`. It rescales all
  coefficients by a constant and matters only for χ²-type tests. It is not
  applied to a covariance passed as `cov=`.
- The vectors are Gram-Schmidt orthogonalised in the order of `params`, so the
  summaries are uncorrelated at the fiducial point. `pivot_scale={name: prior
  width}` orders them instead by how well each remaining parameter is measured
  in units of that scale. The span of the vectors does not depend on the
  order.
- `params=` selects the parameters to compress for (default: all of the
  fiducial set). A parameter whose derivative lies in the span of the earlier
  ones is dropped with a warning; `kept_params` lists the ones that remain.
- `MOPED.from_vectors(vectors, params)` wraps an existing compression matrix,
  so that two analyses of the same data share their summaries.

## Network compressors

{class}`~sbikit.compress.MSECompressor`,
{class}`~sbikit.compress.MomentNetwork` and
{class}`~sbikit.compress.VMIMCompressor` are trained on `(x, theta)` pairs.

```python
from sbikit.compress import VMIMCompressor

vmim = VMIMCompressor(n_out=3, config={"widths": (256, 128, 64), "epochs": 300}, device="auto", seed=0)
val_loss = vmim.fit(x[tr], theta[tr], x[va], theta[va])      # or vmim.fit(x, theta)
s_vmim = vmim(x)                                             # (8000, 3)
```

By default the network is an MLP with LeakyReLU activations and a linear skip
connection from the input to the output, trained with AdamW on a one-cycle
schedule, with gradient clipping and early stopping on the validation loss.
The inputs are scaled inside the compressor (median and MAD, then an asinh that
compresses the tails) and the targets are z-scored, so you pass raw arrays.

{class}`~sbikit.compress.NetConfig` sets the network and the training:

| fields | meaning |
|---|---|
| `widths`, `dropout` | hidden layer widths and dropout of the network |
| `lr`, `weight_decay`, `batch_size`, `epochs`, `grad_clip` | the optimisation |
| `optimizer` | `"adamw"` or `"adam"` |
| `schedule` | `"onecycle"`, `"constant"`, or `"plateau"` with `plateau_factor` and `plateau_patience` |
| `patience`, `min_delta`, `val_fraction` | early stopping and the automatic validation split |
| `input_scaling` | `"robust_asinh"` (default), `"zscore"`, `"identity"` or a registered scaler |
| `network`, `network_kwargs` | a registered architecture instead of the MLP, see [Extending sbikit](extending.md) |

After a fit, `history` and `train_history` hold the validation and training
loss per epoch and `best_val_loss` the validation loss of the kept weights.

### MSE regression

{class}`~sbikit.compress.MSECompressor` regresses the z-scored parameters with
a mean-squared-error loss, so its summaries estimate the posterior mean.
`n_out` must be the number of parameters. `predict(x)` returns the estimates
in parameter units.

```python
from sbikit.compress import MSECompressor

mse = MSECompressor(n_out=3, config={"epochs": 100}, seed=0)
mse.fit(x[tr], theta[tr], x[va], theta[va])
theta_hat = mse.predict(x[te])                               # (800, 3)
```

### Moment networks

{class}`~sbikit.compress.MomentNetwork` (Jeffrey & Wandelt 2020) trains a mean
network on the parameters, then a separate variance network on the squared
residuals of the frozen mean network. Both use the same `NetConfig`. The
summaries are `[mu, log v]` in z-scored units, so `n_out` is twice the number
of parameters.

```python
from sbikit.compress import MomentNetwork

mn = MomentNetwork(n_out=6, config={"epochs": 100}, seed=0)
mn.fit(x[tr], theta[tr], x[va], theta[va])       # returns log MSE_mean + log MSE_var
mn(x[te]).shape                                  # (800, 6)
mean, sd = mn.predict(x[te]), mn.predict_std(x[te])     # (800, 3) each, in parameter units
```

`fit` returns `log MSE_mean + log MSE_var` on the validation set, which is
what a search minimises. `mean_net`, `var_net` and `scaled_inputs(x)` give the
networks and their inputs, for example for attributions.

### VMIM

{class}`~sbikit.compress.VMIMCompressor` (variational mutual information
maximisation, Jeffrey, Alsing & Lanusse 2021) trains the network together with
a density head q(θ | s) on −log q. `n_out` is free; the number of parameters is
a common choice.

- The head is a mixture density network with `mdn_layers` hidden layers of
  width `mdn_hidden` (`mdn_layers=0`: linear in the summaries) and `components`
  Gaussians, diagonal or, with `mdn_covariance="full"`, with full covariance
  matrices. `vmim_head="maf"` replaces the mixture by a masked autoregressive
  flow (`flow_transforms` transforms, each with `flow_layers` hidden layers of
  width `flow_hidden`).
- With `keep_mdn=True` the head is kept after training and saved with the
  compressor, as a neural posterior estimate: `vmim.mdn_sample(x, n_samples,
  prior=)` draws from q(θ | x), optionally restricted to the support of a
  prior, and `vmim.mdn_log_prob(x, theta)` is its density. Both work for either
  head. The head is trained on the parameter distribution of the simulations,
  so this is the posterior under that distribution as a prior.
- `vicreg > 0` adds VICReg's variance and covariance terms (Bardes, Ponce &
  LeCun 2022; no invariance term) to the training loss. The validation loss
  stays −log q, so trials with different weights remain comparable.

```python
vmim = VMIMCompressor(3, {"epochs": 100, "keep_mdn": True}, seed=0)
vmim.fit(x[tr], theta[tr], x[va], theta[va])
draws = vmim.mdn_sample(x[te[:5]], n_samples=1000, prior=prior, seed=0)    # (5, 1000, 3)
```

### Point masses in the training labels

If many training simulations share exactly one value of a parameter,
`fit(..., atoms=[(column, value, half_width)])` spreads those labels uniformly
over `value ± half_width`, redrawn every batch. Without that, the density head
of a VMIM can put a near-delta component on the value, and the loss then
measures that spike and not information. Keep such rows out of the validation
set as well; that is a choice of splits.

## Hierarchical VMIM

{class}`~sbikit.compress.HierarchicalVMIM` (Williamson et al. 2026) compresses
a data vector that is partitioned into blocks (fields, tomographic bins,
statistics) in stages:

1. the **anchor** stage is a VMIM on the anchor blocks, giving `n_anchor`
   summaries;
2. for each further **block**, in the order of the repeat, a VMIM on the
   block's data together with the anchor summaries and those of the earlier
   blocks, giving `n_block` summaries each;
3. each further **repeat** runs the anchor and block chain again with another
   order and seed;
4. the **final** stage is a VMIM on all stage summaries, giving `n_out`.

```python
from sbikit.compress import HierarchicalVMIM

blocks = {"low": range(0, 10), "mid": range(10, 20), "high": range(20, 30)}       # columns of x
h = HierarchicalVMIM(blocks, anchor=["low"], orders=[["mid", "high"], ["high", "mid"]], n_out=3,
                     configs={"default": {"epochs": 50}})
h.fit(x[tr], theta[tr], x[va], theta[va])
s_h = h(x)                       # (8000, 3)
h.val_losses                     # per stage ("r0/anchor", "r0/mid", ...) and "final"
```

- `n_anchor` and `n_block` default to `2 n_out` and `n_out`.
- `configs={"default": {...}, "anchor": {...}, "final": {...}, "<block>": {...}}`
  sets a `NetConfig` per stage. A stage's own entry replaces the default as a
  whole (it is not merged with it), so repeat the shared options in it.
- The stages train on one set of simulations. The final VMIM can train on its
  own set, `fit(..., final_data=(x, theta, x_val, theta_val))`, which keeps it
  from fitting to stage summaries that are overfitted on the stage training
  set.

## IMNN

{class}`~sbikit.compress.IMNN` (Charnock, Lavaux & Wandelt 2018; Makinen et al.
2021) trains a network to maximise the Fisher information of its outputs at
the fiducial point. It is trained on a `FiducialSet` with seed-matched
derivative simulations and, like MOPED, is optimal only near the fiducial
point.

```python
from sbikit.compress import IMNN

trn, val = fid.split(run_fid, run_deriv, val_groups=[0, 1])
imnn = IMNN(trn, {"patience": 50, "min_iterations": 200, "input_scaling": "zscore"}, validation=val, seed=0)
imnn.fit()                       # −log det F of the best weights on the validation set
s_imnn = imnn(x)                 # (8000, 3): quasi maximum-likelihood estimates of the parameters
imnn.fisher                      # (3, 3) Fisher matrix of the summaries
```

- The implementation follows the authors' reference code, `imnn` 0.3.2
  (`NumericalGradientIMNN`): its loss, its network and its defaults
  ({class}`~sbikit.compress.IMNNConfig`).
- Pass a separate validation `FiducialSet` for early stopping;
  `FiducialSet.split` makes one by group.
- The reference feeds the data vectors to the network as they are, which is
  the default here too (`input_scaling="identity"`); set
  `input_scaling="zscore"` for data vectors far from order one, as in the
  example.
- `output="mle"` (the default) returns the quasi maximum-likelihood estimate,
  one summary per parameter; `output="raw"` returns the network outputs.

## Data that do not fit in memory

`NetConfig(data_location="host")` leaves the data vectors where they are (an
array, an `np.memmap`, an h5py dataset or a view from {mod}`sbikit.lazy`) and
reads, scales and moves one minibatch at a time; `host_workers` threads read
ahead. The input scaler is fitted on at most `host_scaler_rows` randomly chosen
training rows. Calling a compressor on a lazy array reads `eval_batch_size`
rows at a time.

```python
x_disk = np.load("x.npy", mmap_mode="r")
mse = MSECompressor(3, {"epochs": 20, "data_location": "host"}, seed=0)
mse.fit(LazyRows(x_disk, tr), theta[tr], LazyRows(x_disk, va), theta[va])
s_disk = mse(x_disk)             # (8000, 3)
```
