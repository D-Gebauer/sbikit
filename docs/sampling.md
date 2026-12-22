# Sampling

{func}`~sbikit.sampling.sample_posteriors` samples the posterior
p(θ | s_b) for every row `b` of the observed summaries. All targets,
observations or test simulations, are sampled in one
[torchemcee](https://github.com/D-Gebauer/torchemcee) ensemble with a separate
set of walkers each, so that many posteriors cost one batched evaluation of the
flow per step.

The examples continue from [Getting started](quickstart.md); `s_obs` are the
summaries of twenty test simulations.

```python
s_obs, centres = s[te[:20]], theta[te[:20]]

config = sk.MCMCConfig(nwalkers=256, moves="de_snooker", rhat=1.01, min_ess=2000, n_samples=2000)
post_obs = sk.sample_posteriors(nle, s_obs, prior, config, init_centre=centres, init_sd=theta[tr].std(0))

post_obs.samples        # (20, 2000, 3)
post_obs.converged      # (20,) bool
post_obs.diagnostics    # rhat, ess, tau and acceptance per target, steps, seconds
post_obs.mean(), post_obs.std(), post_obs.quantile([0.16, 0.84]), post_obs.summary()
post_obs.save("posteriors_obs.npz"); post_obs = sk.Posteriors.load("posteriors_obs.npz")
```

## Targets and priors

Every row of `x_obs` is a target with its own walkers; a single vector `(n,)`
is one target. `prior` is one {class}`~sbikit.priors.Prior` for all targets or
a list with one per target. `targets_per_batch` splits very large sets into
several ensembles, to limit memory.

Any object with `log_prob(input, condition)` in `sbi`'s layout can be the
likelihood: an {class}`~sbikit.nle.NLE`, an {class}`~sbikit.nle.Ensemble`, or
your own.

## Where the walkers start

- With `init_centre`, walkers start in a Gaussian ball of width
  `init_scale × init_sd` around it. `init_centre` is `(B, P)` or one point for
  all targets: the truths for test simulations, the fiducial point or a best
  fit for data. `init_sd` defaults to each target's prior box width / √12.
- Without it, each target starts from its best prior draws: the `nwalkers`
  draws with the highest posterior density out of 20 × `nwalkers`.
- `init_walkers=` sets the positions directly, as `(B, W, P)` or `(W, P)` for
  all targets.

## When the chain stops

One step is one move of every walker. `burn_in` steps are taken and discarded.
The chain then grows in blocks of `block` steps, of which every `thin`-th is
kept, until every target has, on the second half of its chain,

- a grouped split R-hat below `rhat` (the walkers are pooled into
  `rhat_groups` groups that serve as chains),
- at least `min_ess` effective samples, and
- a length of at least `min_tau` integrated autocorrelation times

in every parameter, or until `max_steps` steps after burn-in. The samples are
drawn from that second half: `n_samples` per target, without replacement.

Targets that did not converge are returned as well, flagged in
`Posteriors.converged`, with a `RuntimeWarning`. `adaptive=False` runs exactly
`max_steps` steps and checks once at the end.

`Posteriors.diagnostics` holds, per target, `converged`, `rhat_max`, `ess_min`,
`tau_max` and `acceptance`; per target and parameter, `rhat`, `ess` and `tau`;
and per ensemble, `steps`, `burn_in`, `seconds` and `config`.

## Moves

`moves` is

- a preset: `"de_snooker"` (the default: differential-evolution moves with
  weight 0.8 and snooker moves with weight 0.2, ter Braak & Vrugt 2008),
  `"de"`, `"stretch"`, `"walk"` or `"kde"`;
- a torchemcee `Move`;
- or a weighted list such as `[["de", 0.8], ["gaussian", 0.2, {"cov": 0.01}]]`,
  with the names `stretch`, `walk`, `de`, `snooker`, `kde`, `gaussian` or one
  added with {func}`~sbikit.sampling.register_move`.

By default walkers move in the logit of each target's prior box, so they never
leave it, and posteriors that pile up at a bound mix better. This needs finite
box bounds; `logit_box=False` turns it off.

## Keeping the chain

`keep_chain=True` also returns `Posteriors.chain`, the `(n, B, W, P)` second
half of the thinned chain, and `Posteriors.log_prob`, its `(n, B, W)` log
posterior density. The last kept step as `init_walkers` continues a run:

```python
first = sk.sample_posteriors(nle, s_obs, prior, config, init_centre=centres, keep_chain=True)
first.chain.shape[1:]       # (20, 256, 3): targets, walkers, parameters
more = sk.sample_posteriors(nle, s_obs, prior, config, init_walkers=first.chain[-1])
```

{func}`~sbikit.sampling.grouped_rhat` and {func}`~sbikit.sampling.diagnose`
compute the diagnostics of a kept chain yourself.

## Posterior maxima

{func}`sk.find_map(nle, s_obs, prior, samples) <sbikit.sampling.find_map>`
returns the maximum of every posterior and its log density. It runs an Adam
ascent on log likelihood + log prior from the best of the given start points,
for all targets in one batch; the points stay inside the prior box, so a
maximum on its edge is found.

```python
theta_map, log_prob = sk.find_map(nle, s_obs, prior, post_obs.samples)    # (20, 3), (20,)
```

## Following a long run

`callback=` is called after every convergence check with a dict of `steps`,
`converged`, `rhat_max`, `ess_min`, `tau_max`, `seconds` and `batch`; returning
`True` stops that ensemble and returns it as it is.
`MCMCConfig(progress=True)` logs a line per check.
