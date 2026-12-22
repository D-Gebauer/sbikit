# Hyperparameter searches

{mod}`sbikit.hpt` runs [Optuna](https://optuna.org) searches for flows and for
compressors.

The examples continue from [Getting started](quickstart.md).

## Flows

{func}`~sbikit.hpt.tune_nle` searches the fields of
{class}`~sbikit.nle.FlowConfig` and {class}`~sbikit.nle.TrainConfig`. By
default it minimises the validation loss of the flow:

```python
from sbikit.hpt import tune_nle, EvalSet, best_trials, load_trial, SPACES

study = tune_nle(s[tr], theta[tr], s[va], theta[va], n_trials=50, storage="hpt/study.log", name="nle",
                 outdir="hpt", device="auto")
best = load_trial(study, outdir="hpt")           # the NLE of the best trial
```

With `objective="fom_tarp"` it samples the posteriors of an evaluation set,
simulations with known truths, and maximises the mean log figure of merit of
`fom_params`, subject to TARP constraints (bias and confidence not below −tol, on
all parameters and on `fom_params`) and to every chain having
converged:

```python
ev = EvalSet(s[te[:50]], theta[te[:50]], prior, names)
study = tune_nle(s[tr], theta[tr], s[va], theta[va], n_trials=50, storage="hpt/study.log", name="nle_fom",
                 outdir="hpt", objective="fom_tarp", evaluation=ev, fom_params=["A", "n"], device="auto")
ensemble = sk.Ensemble([load_trial(study, t.number, "hpt") for t in best_trials(study, k=3)])
```

Once `prune_min_trials` trials have finished, a flow whose validation loss is
above the `prune_quantile` of the validation losses of all finished trials
skips the MCMC and is pruned.

`objective` can also be your own function `(nle, trial) -> value` or
`-> (value, constraints)`, which is minimised; a trial is feasible if every
constraint is ≤ 0.

## Compressors

{func}`~sbikit.hpt.tune_compressor` minimises a compressor's validation loss.
It takes a factory that builds the compressor from a configuration, and returns
the configuration and the compressor of the best trial, and the study:

```python
from sbikit.hpt import tune_compressor
from sbikit.compress import VMIMCompressor

cfg, vmim, study = tune_compressor(lambda c: VMIMCompressor(3, c, "auto"), SPACES["vmim"],
                                   x[tr], theta[tr], x[va], theta[va], n_trials=40,
                                   storage="hpt/comp.log", name="vmim", outdir="hpt")
```

`tune_compressor(..., fixed={...})` trains one given configuration as a new
trial instead of searching, for example to retrain a tuned stage with another
seed. For compressors that are trained on a fiducial set, leave the data
arguments out.

## Search spaces

A search space is a dict `name -> spec`, where a spec is

- a fixed value;
- `{"choices": [...]}`, a categorical over numbers, strings, booleans or None;
- `{"low": a, "high": b}` with the optional entries `"log"` (sample in the
  log), `"int"` (integers) and `"step"` (a grid of that spacing).

`SPACES` has defaults for `"nle"`, `"mse"`, `"vmim"` and `"imnn"`. Network
widths are given as strings such as `"256,128,64"`, because Optuna
categoricals must be scalars.

```python
space = {**SPACES["nle"], "model": "nsf", "num_transforms": {"low": 3, "high": 6, "int": True}}
study = tune_nle(s[tr], theta[tr], s[va], theta[va], n_trials=20, space=space,
                 train={"max_epochs": 200})
```

The search space is checked before the first trial: a key that is not a field
of the configs raises, as does a value the model rejects.

## Studies, storage and parallel workers

- `storage` is `None` (in memory), a file (`*.db`: sqlite; otherwise an Optuna
  journal file, which several processes can share), a URL or an Optuna storage.
- Calling a search again on an existing study resumes it: `n_trials` is the
  number of finished trials to reach.
- Give parallel workers different `seed` values; workers that start together
  with the same seed propose the same configurations.
- A search is reproducible for a given `seed`: trial `n` trains with the torch
  seed `1000 * seed + n`.
- With `outdir`, every trial's model and a JSON record are written to
  `outdir/name/trials/`. Without it nothing is written and the best models of
  the current process stay in memory. {func}`~sbikit.hpt.load_trial` returns
  the model of a trial from either place, and
  {func}`~sbikit.hpt.best_trials` lists the best (feasible) trials.
