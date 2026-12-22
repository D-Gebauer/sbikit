# Priors

A {class}`~sbikit.priors.Prior` is a box, optionally with density terms on
some parameters and constraints on the support. Parameters without a term are
uniform over the box.

```python
import torch
from sbikit import Prior, Gaussian, KDE, Polygon2D, CurveBound2D

prior_abc = Prior(
    low=[0.0, 0.0, -1.0], high=[1.0, 2.0, 1.0], names=["a", "b", "c"],
    terms=[Gaussian(dims=["c"], mean=[0.0], cov=[0.2 ** 2])],
    constraints=[
        Polygon2D(dims=["a", "b"], vertices=[[0, 0], [1, 0], [1, 1], [0, 2]]),     # convex region in (a, b)
        CurveBound2D.from_function(dims=["a", "c"], fn=lambda a: a ** 2 - 1, x_min=0.0, x_max=1.0),  # c >= a^2 - 1
    ],
)

points = torch.tensor([[0.5, 0.5, 0.0], [0.5, 1.8, 0.0]])
prior_abc.log_prob(points)          # the second point is outside the polygon: -inf
prior_abc.inside(points)            # tensor([ True, False])
prior_abc.sample(1000, seed=0)      # (1000, 3) tensor
```

`dims` are parameter names or column indices. `log_prob` is normalised up to
the truncation by the box and the constraints, which only adds a constant per
prior.

## The box

`Prior(low, high)` is a uniform box.
{meth}`Prior.box_from_data(theta, pad=0.0) <sbikit.priors.Prior.box_from_data>`
takes the box from the range of the simulations; `pad` widens it by that
fraction of each parameter's range on both sides.

```python
prior = sk.Prior.box_from_data(theta, names=names)
prior.low, prior.high               # (3,) float32 tensors
```

A parameter that is covered by a density term may have infinite bounds. The
sampler then cannot work in the logit of the box and needs
`MCMCConfig(logit_box=False)`; for a Gaussian parameter, bounds such as
mean ± 5 σ are usually the better choice.

## Density terms

- {class}`Gaussian(dims, mean, cov) <sbikit.priors.Gaussian>` is a
  multivariate normal on `dims`; `cov` is a covariance matrix or a vector of
  variances.
- {class}`KDE(dims, centres) <sbikit.priors.KDE>` is a Gaussian kernel density
  estimate, for example of a simulation design that is not uniform. The kernel
  covariance is `bandwidth**2` times the covariance of the centres. Without a
  `bandwidth`, the value with the best leave-one-out likelihood is used.

Terms act on disjoint sets of parameters.

## Constraints

- {class}`Polygon2D(dims, vertices) <sbikit.priors.Polygon2D>` keeps two
  parameters inside a convex polygon, whose vertices are given in order around
  it.
- {class}`CurveBound2D(dims, x_nodes, y_nodes, side=) <sbikit.priors.CurveBound2D>`
  keeps one parameter above or below a curve in another, given as nodes or
  with `from_function`. The curve is piecewise linear through the nodes and
  constant beyond the first and last node, so the nodes should span the prior
  box of the x parameter.
- Any function `theta (..., P) -> bool (...)` that is True inside the support
  also works as a constraint. It receives `(n, P)` input in `Prior.sample` and
  `(targets, walkers, P)` input in the sampler, so it must index the last axis
  only:

```python
ordered = Prior([0, 0], [1, 1], names=["u", "v"],
                constraints=[lambda theta: theta[..., 0] <= theta[..., 1]])
ordered.sample(4, seed=0)           # every row has u <= v
```

A prior with a plain function as a constraint can be sampled, but not saved;
see [Extending sbikit](extending.md) for constraints and terms that can.

## Using a prior

`prior.sample(n, seed=)` draws by rejection: uniformly in the box, the density
terms from their own samplers, and draws outside the box or the constraints
are redrawn. `prior.inside(theta)` is the support, `prior.to(device)` a copy
on another device, and `sk.save(prior, "prior.pt")` stores it.

{func}`~sbikit.sampling.sample_posteriors` takes one prior for all targets or
a list with one prior per target.
