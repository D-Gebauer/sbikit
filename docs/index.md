# sbikit

**Simulation-based inference for cosmology with neural likelihood estimation.**

sbikit holds the steps of a neural-likelihood analysis: compress the data
vector, learn the likelihood of the summaries with a normalising flow, sample
posteriors with a batched ensemble MCMC, and test their calibration. You give
it simulations as arrays, one row per simulation, and each step can be used on
its own.

```python
import sbikit as sk

nle = sk.NLE()                                   # theta (N, P) parameters, s (N, n) summaries
nle.fit(s, theta)                                # holds out 10 % for validation
prior = sk.Prior.box_from_data(theta)
post = sk.sample_posteriors(nle, s_obs, prior)   # (B, 2000, P) samples for the B rows of s_obs
```

Every setting above is at its default. All rows of `s_obs`, whether
observations or hundreds of test simulations, are sampled in one
[torchemcee](https://github.com/D-Gebauer/torchemcee) ensemble on the CPU or a
GPU, and the chains are extended until each of them passes the convergence
checks or a maximum number of steps is reached.

::::{grid} 2
:gutter: 3

:::{grid-item-card} Getting started
:link: quickstart
:link-type: doc
A complete analysis of a toy problem, from simulations to calibrated posteriors.
:::

:::{grid-item-card} Compression
:link: compression
:link-type: doc
MOPED, MSE regression, moment networks, VMIM, hierarchical VMIM, IMNN.
:::

:::{grid-item-card} Neural likelihood estimation
:link: nle
:link-type: doc
Flows for p(s | θ), training, ensembles of flows.
:::

:::{grid-item-card} Sampling
:link: sampling
:link-type: doc
Batched ensemble MCMC with convergence checks, posterior maxima.
:::

:::{grid-item-card} Metrics
:link: metrics
:link-type: doc
TARP, marginal coverage, figures of merit, importance reweighting.
:::

:::{grid-item-card} Hyperparameter searches
:link: hpt
:link-type: doc
Optuna searches for flows and compressors.
:::
::::

## What is in the package

| module | contents |
|---|---|
| {mod}`sbikit.data` | {class}`~sbikit.data.Dataset`, {class}`~sbikit.data.FiducialSet` and {class}`~sbikit.data.Splits`: simulations, fiducial and derivative sets, train/validation/test splits |
| {mod}`sbikit.compress` | {class}`~sbikit.compress.MOPED`, {class}`~sbikit.compress.MSECompressor`, {class}`~sbikit.compress.MomentNetwork`, {class}`~sbikit.compress.VMIMCompressor`, {class}`~sbikit.compress.HierarchicalVMIM`, {class}`~sbikit.compress.IMNN` |
| {mod}`sbikit.nle` | {class}`~sbikit.nle.NLE`, a zuko flow built with `sbi` (MAF, NSF, ...), and {class}`~sbikit.nle.Ensemble` |
| {mod}`sbikit.priors` | {class}`~sbikit.priors.Prior`: a box with density terms and support constraints |
| {mod}`sbikit.sampling` | {func}`~sbikit.sampling.sample_posteriors` and {func}`~sbikit.sampling.find_map` |
| {mod}`sbikit.transforms` | parameter maps between the sampled and the learned parameters |
| {mod}`sbikit.metrics` | {func}`~sbikit.metrics.evaluate`: TARP, marginal coverage, figures of merit |
| {mod}`sbikit.gof` | χ² of the learned likelihood, posterior predictive tests calibrated on simulations |
| {mod}`sbikit.hpt` | {func}`~sbikit.hpt.tune_nle` and {func}`~sbikit.hpt.tune_compressor` |
| {mod}`sbikit.blinding` | hidden offsets on posterior samples |
| {mod}`sbikit.io` | checkpoints and run records |

The most used names are importable from `sbikit` itself (`import sbikit as sk`):
`sk.Dataset`, `sk.NLE`, `sk.Prior`, `sk.sample_posteriors`, `sk.save` and so on.

```{toctree}
:hidden:
:caption: User guide

install
quickstart
conventions
data
compression
nle
priors
sampling
transforms
metrics
gof
hpt
blinding
io
extending
```

```{toctree}
:hidden:
:caption: Reference

api/index
changelog
references
```
