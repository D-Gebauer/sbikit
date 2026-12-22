# Getting started

This page runs a complete analysis on a toy problem: simulate, compress, learn
the likelihood, sample the posteriors of test simulations and of an
observation, and check the calibration. It takes a few minutes on a laptop
CPU. The notebook
[`examples/quickstart.ipynb`](https://github.com/D-Gebauer/sbikit/blob/main/examples/quickstart.ipynb)
does the same with plots.

## 1. Simulations

The toy model is a "power spectrum" with an amplitude $A$, a tilt $n$ and a
constant noise floor $N$, measured in 30 bins of $k$ with Gaussian noise:

$$x_i = A\,(k_i / k_0)^{n} + N + 0.1\,\epsilon_i, \qquad \epsilon_i \sim \mathcal{N}(0, 1).$$

Nothing below depends on the simulator; replace `simulate` with your own
forward model.

```python
import numpy as np
import sbikit as sk

rng = np.random.default_rng(0)
names = ["A", "n", "N"]
low, high = np.array([0.5, -1.5, 0.0]), np.array([1.5, -0.5, 0.5])
k = np.geomspace(0.1, 1.0, 30)

def simulate(theta, noise):
    # theta (M, 3), noise (M, 30) standard normal draws -> data vectors (M, 30)
    A, n, N = theta[:, 0:1], theta[:, 1:2], theta[:, 2:3]
    return A * (k / 0.3) ** n + N + 0.1 * noise

theta = rng.uniform(low, high, size=(8000, 3))          # (N, P) parameters
x = simulate(theta, rng.normal(size=(8000, 30)))        # (N, D) data vectors
```

{class}`~sbikit.data.Dataset` holds the parameters the flow will be
conditioned on, the data vectors and the parameter names.
{func}`~sbikit.data.resolve_splits` checks the splits you pass, or draws
random ones:

```python
ds = sk.Dataset(theta, x, names)
splits = sk.resolve_splits(ds)                           # random 80/10/10
tr, va, te = splits["train"], splits["val"], splits["test"]
```

## 2. Compression

MOPED needs simulations at one fiducial point for the covariance, and the
derivative of the mean data vector with respect to each parameter.
{class}`~sbikit.data.FiducialSet` takes the derivatives either directly
(`dmu=`) or as simulations at `theta_fid ± step`. Each ± pair must share its
random seed, so that the noise cancels in the difference; here that is the same
`noise` array for both.

```python
from sbikit.compress import MOPED

theta_fid = np.array([1.0, -1.0, 0.25])
step = np.array([0.05, 0.05, 0.05])

x_fid = simulate(np.tile(theta_fid, (2000, 1)), rng.normal(size=(2000, 30)))
noise = rng.normal(size=(200, 30))
x_minus = np.stack([simulate(np.tile(theta_fid - step * e, (200, 1)), noise) for e in np.eye(3)])
x_plus = np.stack([simulate(np.tile(theta_fid + step * e, (200, 1)), noise) for e in np.eye(3)])

fid = sk.FiducialSet(x_fid, names, theta_fid, x_minus, x_plus, delta=2 * step)
moped = MOPED(fid)
moped.fit()
s = moped(ds.x)                                          # (8000, 3) summaries
```

MOPED is linear and gives one summary per parameter. The network compressors
(MSE, moment networks, VMIM, hierarchical VMIM, IMNN) are used in the same way:
`fit`, then call the object. See [Compression](compression.md).

## 3. The likelihood

{class}`~sbikit.nle.NLE` is a conditional normalising flow for
$p(s \mid \theta)$. It z-scores summaries and parameters internally and stores
the scalers with the weights. `fit` stops early on the validation loss and
keeps the weights of the best epoch.

```python
nle = sk.NLE(flow={"model": "nsf", "hidden_features": 64}, seed=0)
val_loss, epochs = nle.fit(s[tr], ds.theta[tr], s[va], ds.theta[va])
```

## 4. Posteriors of the test simulations

{func}`~sbikit.sampling.sample_posteriors` runs one ensemble sampler over all
targets, each with its own walkers. The chain is extended in blocks until every
target passes the convergence checks (R-hat, effective sample size,
autocorrelation time) or `max_steps` is reached. Walkers start in a small ball
around `init_centre`: the truths for test simulations, a fiducial point or a
best fit for data.

```python
prior = sk.Prior(low, high, names=names)
test = te[:100]

post = sk.sample_posteriors(nle, s[test], prior, sk.MCMCConfig(nwalkers=256),
                            init_centre=ds.theta[test], init_sd=ds.theta[tr].std(0))

post.samples.shape          # (100, 2000, 3)
post.converged.all()        # True if every target passed the checks
```

On a GPU, pass `device="cuda"` (or `"auto"`) to the `NLE`; the sampler runs
where the flow is.

## 5. Calibration and constraining power

{func}`~sbikit.metrics.evaluate` returns one record for posteriors of
simulations with known truths: TARP on all parameters and on named subsets,
the coverage of the marginal 68 % and 95 % intervals, figures of merit and
z-scores of the posterior means.

```python
from sbikit.metrics import evaluate

record, arrays = evaluate(post.samples, ds.theta[test], names,
                          fom_sets={"A_n": ["A", "n"]}, tarp_sets={"A_n": ["A", "n"]})

record["tarp"]["all"]["bias"], record["tarp"]["all"]["confidence"]    # both near 0 if calibrated
record["marginal"]["A"]["cov68"]                                      # near 0.68
record["fom"]["A_n"]["log_fom_mean"]
```

[Metrics](metrics.md) explains how to read these numbers.

## 6. An observation

A single data vector is sampled in the same way. `init_centre` can be one
point for all targets, here the fiducial point.

```python
x_obs = simulate(theta_fid[None], rng.normal(size=(1, 30)))
obs = sk.sample_posteriors(nle, moped(x_obs), prior, init_centre=theta_fid)

obs.mean(), obs.std()       # (1, 3) each
```

## 7. Save the model and record the run

```python
sk.save(nle, "nle.pt")
sk.save(moped, "moped.pt")
sk.run_record("run.json", config={"flow": nle.flow_config}, splits=splits,
              extra={"metrics": record})

nle = sk.load("nle.pt")
```

Checkpoints hold plain tensors and settings, together with the package
versions they were written with. The run record adds what is needed to trace a
result: configuration, versions, git hashes and the hash of the splits. See
[Saving, loading and run records](io.md).

## Where to go next

- [General behaviour](conventions.md): what every function accepts and returns,
  seeds, devices, logging.
- [Compression](compression.md) for the neural compressors, and
  [Hyperparameter searches](hpt.md) to tune them and the flow.
- [Priors](priors.md) for density terms and constraints on the support.
- [Parameter transforms](transforms.md) to sample other parameters than the
  flow was trained on.
- [Goodness of fit](gof.md) to test whether an observation is a plausible draw
  from the learned likelihood.
- [Blinding](blinding.md) to shift the posterior of the data by a hidden offset
  until the analysis is frozen.
