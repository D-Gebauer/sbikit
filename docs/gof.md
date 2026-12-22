# Goodness of fit

{mod}`sbikit.gof` tests whether a summary vector is a plausible draw from the
learned likelihood. All statistics grow with the misfit.

The examples continue from [Getting started](quickstart.md): `post` holds the
posteriors of the test simulations `test`, and `obs` the posterior of the
observation `x_obs`.

```python
from sbikit.gof import likelihood_chi2, predictive_statistic, calibrated_pvalue

s_data = moped(x_obs)                                    # (1, 3) summaries of the observation

# the learned likelihood on test simulations at their true parameters
chi2 = likelihood_chi2(nle, s[test], theta[test])        # (100,); chi2 with n degrees of freedom if the likelihood is Gaussian

# an observation at its posterior maximum
theta_map, log_prob = sk.find_map(nle, s_data, prior, obs.samples)
chi2_obs = likelihood_chi2(nle, s_data, theta_map)

# posterior predictive test of the observation against the test simulations
t_obs = predictive_statistic(nle, s_data, obs.samples)   # -2 <log p(s | theta)> over the posterior samples
t_ref = predictive_statistic(nle, s[test], post.samples)
p = calibrated_pvalue(t_obs, t_ref)                      # fraction of the simulations that fit worse
```

## The three functions

{func}`~sbikit.gof.likelihood_chi2` is the squared distance of the summaries
from the mean of the likelihood at `theta`, in units of its covariance; both
are estimated from `n_draws` draws of the flow. Over test simulations at their
true parameters it shows whether the learned likelihoods are too wide or too
narrow and where they fail. For an observation at its posterior maximum it is
a goodness of fit, to be read against test simulations at their own maxima.

{func}`~sbikit.gof.predictive_statistic` is `−2 ⟨log p(s | θ)⟩`, averaged over
the posterior samples of each target, as in the posterior predictive tests of
Doux et al. (2021) with the likelihood of the measurement as the statistic.
With the posterior of the same summaries it tests the goodness of fit. With
the posterior samples of another analysis (part of the data vector removed,
another statistic) it tests whether the two are consistent.

{func}`~sbikit.gof.calibrated_pvalue` is the fraction of reference simulations
with a statistic at least as large, `p = (R + 1) / (n + 1)`: uniform if the
statistic comes from the same distribution as the reference, and small for a
misfit. For quantities that fall with the misfit, such as a log posterior
density, pass their negatives.

## Reading the numbers

- No statistic of a flow has a known distribution; only the χ² of a Gaussian
  likelihood does. Compare the value of an observation with the same statistic
  of simulations that went through the same steps.
- Which simulations matters. Realisations at one parameter point give a
  sharper reference than simulations from the whole prior, whose distribution
  includes the regions where the likelihood is learned poorly.
- A test only sees what the summaries keep. In directions the likelihood has
  not learned (summaries of parameters it is not conditioned on, or that the
  data hardly constrain), a statistic measures the distance from the centre of
  the training set. `columns=[...]` restricts a statistic to some summaries.
- If a [transform](transforms.md) was used, pass `Posteriors.derived`, the
  samples in the parameters the likelihood is conditioned on.
