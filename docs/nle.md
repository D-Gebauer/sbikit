# Neural likelihood estimation

{class}`~sbikit.nle.NLE` learns the likelihood p(s | θ) of summaries given
parameters from simulations, with a conditional normalising flow. The
posterior then follows from the likelihood, the observed summaries and any
prior, by [sampling](sampling.md).

The examples continue from [Getting started](quickstart.md).

```python
nle = sk.NLE(flow={"model": "nsf", "hidden_features": 64, "num_transforms": 5}, device="auto", seed=0)
val_loss, epochs = nle.fit(s[tr], theta[tr], s[va], theta[va], train={"lr": 1e-3, "batch_size": 128})

logp = nle.log_likelihood(s[te], theta[te])           # (800,) tensor
s_new = nle.sample(theta[te], n=10)                   # (10, 800, 3) summaries drawn from the flow
```

`fit` returns the best validation loss (minus the mean log density of the raw
summaries) and the number of epochs run. The dimensions come from the data, so
`sk.NLE().fit(s, theta)` is a complete call.

## The flow

{class}`~sbikit.nle.FlowConfig` chooses the flow. The built-in ones are zuko
flows built by `sbi`:

| `model` | flow |
|---|---|
| `"nsf"` (default) | neural spline flow (autoregressive, rational-quadratic splines) |
| `"maf"` | masked autoregressive flow (affine) |
| `"naf"`, `"unaf"` | neural autoregressive flows (monotonic networks; slow to sample) |
| `"nice"` | affine coupling layers |
| `"gf"` | Gaussianisation flow (can return −inf far outside the training data) |
| `"bpf"` | Bernstein-polynomial flow |
| `"sospf"` | sum-of-squares polynomial flow |
| `"ncsf"` | circular spline flow, for periodic summaries only |

The other fields are `hidden_features` (the width of the hidden layers of each
transform's network), `num_blocks` (the number of hidden layers),
`num_transforms`, `num_bins` (spline bins, for `"nsf"` and `"ncsf"`) and
`kwargs`, further keyword arguments that are passed on to the builder, for
example `{"residual": True}` or `{"hidden_features": [128, 64]}` for per-layer
widths.

For `"ncsf"` the scaled values are wrapped to [−π, π), so use it with
`NLE(s_scaler="identity")` and angles in radians.

Your own flow is added with {func}`~sbikit.nle.register_flow`, or passed
directly as a builder function or a ready estimator; see
[Extending sbikit](extending.md).

## Training

{class}`~sbikit.nle.TrainConfig` sets the training: `lr`, `batch_size`,
`max_epochs`, the `optimizer` (`"adam"`, `"adamw"`), the `scheduler`
(`"plateau"`, which multiplies the learning rate by `sched_factor` after
`sched_patience` epochs without improvement, or `"none"`), early stopping
(`stop_after_epochs`, `min_delta`), gradient clipping (`grad_clip`),
`weight_decay` and `val_fraction`.

- Every `fit` starts from new weights and refits the scalers, so repeated calls
  do not build on each other and the same seed and data give the same model.
  `warm_start=True` continues from the current weights.
- `fit(..., optimizer=lambda params: ..., scheduler=lambda opt: ...)` replace
  the optimizer and the scheduler.
- After a fit, `nle.history` and `nle.train_history` hold the validation and
  training loss per epoch, `nle.best_val_loss` and `nle.epochs` the result.

```python
import torch

nle_sgd = sk.NLE(seed=0)
nle_sgd.fit(s[tr], theta[tr], s[va], theta[va], train={"max_epochs": 50},
            optimizer=lambda params: torch.optim.SGD(params, lr=1e-2, momentum=0.9))
len(nle_sgd.history)             # epochs run
```

## Scaling

Summaries and parameters are z-scored inside the `NLE`, and the scalers are
saved with the weights, so a saved model takes raw values. `log_prob` is the
density of the unscaled summaries: the density of the flow plus the
log-Jacobian of the summary scaler.

`s_scaler=` and `t_scaler=` take a name (`"zscore"`, `"robust_asinh"`,
`"identity"` or a registered scaler), `None` for no scaling, or a scaler
instance.

## Evaluating the likelihood

| method | returns |
|---|---|
| `nle.log_likelihood(s, theta)` | log p(sᵢ \| θᵢ) for matching rows, an `(M,)` tensor, without gradients |
| `nle.log_prob(input, condition)` | the same in `sbi`'s layout, `input` `(1, M, n)` and `condition` `(M, P)`, with gradients; this is what the sampler calls |
| `nle.val_loss(s, theta)` | mean −log p(sᵢ \| θᵢ), the loss that `fit` reports |
| `nle.sample(theta, n, seed=)` | summaries drawn from the flow, `n` draws for each of the `M` rows of `theta`, e.g. for posterior predictive checks |

A single summary vector is evaluated at every row of `theta`:

```python
nle.log_likelihood(s[te[0]], theta[te]).shape         # torch.Size([800])
```

## Ensembles

{class}`sk.Ensemble([nle_1, nle_2, ...], weights=None) <sbikit.nle.Ensemble>`
is the weighted mean of the likelihoods of several flows,
p(s | θ) = Σₖ wₖ pₖ(s | θ), and is used wherever an `NLE` is: sampling,
evaluation, saving. Because every member returns the density of the raw
summaries, the members may have been trained on different simulations with
different scalers.

```python
members = [sk.NLE(seed=k) for k in range(3)]
for member in members:
    member.fit(s[tr], theta[tr], s[va], theta[va])
ens = sk.Ensemble(members)
ens.log_likelihood(s[te], theta[te])                  # (800,) tensor
```
