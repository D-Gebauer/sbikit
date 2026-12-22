# Metrics

{mod}`sbikit.metrics` measures the calibration and the constraining power of
posteriors of simulations with known truths. The shapes are `samples`
`(n_sims, n_samples, P)` and `truth` `(n_sims, P)`.

The examples continue from [Getting started](quickstart.md), where `post`
holds the posteriors of the test simulations `test`.

## The standard record

```python
from sbikit.metrics import evaluate

record, arrays = evaluate(post.samples, theta[test], names,
                          fom_sets={"A_n": ["A", "n"]}, tarp_sets={"A_n": ["A", "n"]})
```

`record` is a JSON-serialisable dict; `arrays` holds the TARP curves and
per-simulation values.

| entry | content |
|---|---|
| `tarp[set]` | `bias` (offset of the coverage curve from the diagonal), `confidence` (negative: overconfident), bootstrap errors, `max_dev`; for all parameters (`"all"`) and each named set |
| `marginal[param]` | coverage of the central 68 % and 95 % intervals (`cov68`, `cov95`), KS distance of the ranks and its p-value |
| `fom[set]` | `log_fom_mean`, the mean of `log FoM = −½ log det Cov` over the simulations, and `fom_geomean` |
| `z_mean`, `z_rms`, `std_median` | z-scores of the posterior mean and median posterior width, per parameter |

```python
record["tarp"]["all"]["bias"], record["tarp"]["all"]["bias_sd"]
record["marginal"]["A"]["cov68"], record["marginal"]["A"]["cov68_sd"]
record["z_mean"], record["z_rms"]            # one value per parameter
arrays["tarp_alpha"], arrays["tarp_ecp_all"]     # the coverage curve of all parameters
```

Options: `weights` (importance weights, see below), `levels` (the credibility
levels of the marginal coverage), `bounds`, `drop_nonfinite` (drop simulations
with NaN or inf samples, with a warning) and
`extra={"name": fn(samples, truth)}` for your own statistics.

## Reading TARP

TARP is the test of Lemos et al. (2023), as in the `tarp` package with
`norm=True`: the parameters are scaled to [0, 1], a reference point is drawn
uniformly for each simulation, and f is the fraction of posterior samples
closer to the reference than the truth. For calibrated posteriors f is uniform,
and the coverage curve lies on the diagonal. {func}`~sbikit.metrics.tarp_f`
averages several reference draws, because one draw is noisy.

{func}`~sbikit.metrics.tarp_scalars` reduces the curve to scalars, computed
from f directly, without binning:

- `bias`: negative if the coverage curve lies below the diagonal, positive if
  above. Despite its name it does not measure a shift of the posterior means;
  read `z_mean` for that.
- `confidence`: negative for an overconfident S-shape (posteriors too narrow,
  or off-centre), positive for underconfident (too wide) posteriors.
- `max_dev`: the largest distance of the curve from the diagonal. For
  calibrated posteriors it is of order 1 / √n_sims.
- `bias_sd` and `confidence_sd` come from bootstrapping the simulations.

Things to keep in mind:

- TARP scales the parameters by the range of the test truths. For a small test
  set that range is much narrower than the prior, the references then fall too
  close to the posteriors, and calibrated posteriors show a positive `bias`.
  Pass the prior box as `bounds=(low, high)` for fewer than about 30
  simulations; `tarp_f` warns below 10. A parameter whose truth is the same in
  every simulation has no range and needs `bounds` as well.
- Uniform references are mostly far from the posteriors, especially in many
  dimensions, which makes the test insensitive to miscalibration in weakly
  constrained directions. `evaluate` therefore reports TARP on all parameters
  and on named subsets, plus the 1D coverage per parameter.

```python
record_b, arrays_b = evaluate(post.samples, theta[test], names, bounds=(low, high))
```

## The pieces

The functions behind `evaluate` are available separately:

| function | returns |
|---|---|
| {func}`~sbikit.metrics.tarp_f` | the TARP statistic f, `(n_references, n_sims)` |
| {func}`~sbikit.metrics.ecp_curve` | the expected coverage curve of f, as the `tarp` package computes it |
| {func}`~sbikit.metrics.tarp_scalars` | `bias`, `confidence`, `max_dev` and their errors |
| {func}`~sbikit.metrics.marginal_coverage` | per parameter, the coverage of central intervals and the KS distance of the truth ranks from uniform |
| {func}`~sbikit.metrics.posterior_summary` | mean, median, std and percentiles per simulation and parameter, and z-scores if truths are given |
| {func}`~sbikit.metrics.log_fom` | `−½ log det Cov` of a parameter set, per simulation |
| {func}`~sbikit.metrics.importance_weights`, {func}`~sbikit.metrics.effective_sample_size` | weights between two priors and their Kish effective sample size |

```python
from sbikit.metrics import tarp_f, tarp_scalars, log_fom

f = tarp_f(post.samples, theta[test])                    # (50, 100)
tarp_scalars(f, n_samples=post.samples.shape[1])["confidence"]
log_fom(post.samples, ["A", "n"], names=names)           # (100,)
```

## Another prior without resampling

{func}`importance_weights(samples, from_prior, to_prior) <sbikit.metrics.importance_weights>`
turns posteriors under the sampling prior into posteriors under another one.
Samples outside the support of `to_prior` get weight 0. If the priors differ a
lot, few samples carry most of the weight: check the effective sample size
before trusting weighted summaries or figures of merit.

```python
from sbikit.metrics import importance_weights, effective_sample_size

narrow = sk.Prior(low, high, names=names, terms=[sk.Gaussian(["N"], [0.25], [0.1 ** 2])])
w = importance_weights(post.samples, prior, narrow)      # (100, 2000)
effective_sample_size(w)                                 # (100,)
record_w, _ = evaluate(post.samples, theta[test], names, weights=w, fom_sets={"A_n": ["A", "n"]})
```

In `evaluate`, the weights enter the posterior summaries and the figures of
merit. The calibration tests always use the unweighted samples, because the
truths follow the sampling prior.
