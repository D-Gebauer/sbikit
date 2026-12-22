# Parameter transforms

The flow is conditioned on θ, the labels of the training simulations. To
sample other parameters ψ with θ = f(ψ), pass `transform=` to
{func}`~sbikit.sampling.sample_posteriors`. The sampler then moves in ψ: the
prior, `init_centre`, `init_sd` and `init_walkers` are in ψ, the likelihood is
evaluated at θ = f(ψ), `post.samples` holds ψ and `post.derived` holds f of
the samples.

Two typical uses:

- a flow trained on several free amplitudes, inferred with a model of fewer
  parameters that predicts those amplitudes;
- reparametrisations, without retraining.

The example continues from [Getting started](quickstart.md). The flow there is
conditioned on (A, n, N); here the sampled parameters are (A, n, r) with
N = A · r, for the observation `x_obs`.

```python
from sbikit import Columns

to_N = Columns(["A", "n", "r"], keep=["A", "n"], derived=["N"],
               fn=lambda psi: psi[..., 0:1] * psi[..., 2:3])

prior_r = sk.Prior([0.5, -1.5, 0.0], [1.5, -0.5, 0.33], names=["A", "n", "r"])
post_r = sk.sample_posteriors(nle, moped(x_obs), prior_r, transform=to_N, init_centre=[1.0, -1.0, 0.25])

post_r.samples.shape        # (1, 2000, 3): A, n, r
post_r.derived.shape        # (1, 2000, 3): A, n, N
```

{class}`~sbikit.transforms.Columns` keeps some ψ columns and appends the ones
`fn` returns; `order=` sets another column order. If a transform has
`names_in` and the prior has names, they must agree.

Any callable on `(..., P)` tensors works as a transform. It is called without
gradients, so it does not have to be differentiable, and it must return finite
values inside the prior support; points with non-finite outputs are rejected
by the sampler.

The parameters to pass on to [goodness-of-fit tests](gof.md), which need the
parameters the likelihood is conditioned on, are `post.derived`.
