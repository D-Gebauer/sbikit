# References

The methods in sbikit come from the following papers and packages.

## Compression

- **MOPED**: Heavens, Jimenez & Lahav 2000, *Massive lossless data compression
  and multiple parameter estimation from galaxy spectra*, MNRAS 317, 965
  ([astro-ph/9911102](https://arxiv.org/abs/astro-ph/9911102)).
- **IMNN**: Charnock, Lavaux & Wandelt 2018, *Automatic physical inference with
  information maximising neural networks*, Phys. Rev. D 97, 083004
  ([arXiv:1802.03537](https://arxiv.org/abs/1802.03537)); Makinen, Charnock,
  Alsing & Wandelt 2021, *Lossless, scalable implicit likelihood inference for
  cosmological fields*
  ([arXiv:2107.07405](https://arxiv.org/abs/2107.07405)).
- **Moment networks**: Jeffrey & Wandelt 2020, *Solving high-dimensional
  parameter inference: marginal posterior densities & Moment Networks*
  ([arXiv:2011.05991](https://arxiv.org/abs/2011.05991)).
- **VMIM**: Jeffrey, Alsing & Lanusse 2021, *Likelihood-free inference with
  neural compression of DES SV weak lensing map statistics*
  ([arXiv:2009.08459](https://arxiv.org/abs/2009.08459)).
- **Hierarchical VMIM**: Williamson et al. 2026, *Dark Energy Survey Year 3
  results: optimized wCDM simulation-based inference with weak lensing
  map-level hybrid statistics*
  ([arXiv:2606.11309](https://arxiv.org/abs/2606.11309)).
- **VICReg**: Bardes, Ponce & LeCun 2022, *VICReg:
  Variance-invariance-covariance regularization for self-supervised learning*
  ([arXiv:2105.04906](https://arxiv.org/abs/2105.04906)).
- **Hartlap factor**: Hartlap, Simon & Schneider 2007, *Why your model
  parameter confidences might be too optimistic*
  ([astro-ph/0608064](https://arxiv.org/abs/astro-ph/0608064)).

## Neural likelihood estimation

- Papamakarios, Sterratt & Murray 2019, *Sequential neural likelihood*
  ([arXiv:1805.07226](https://arxiv.org/abs/1805.07226)); Alsing, Charnock,
  Feeney & Wandelt 2019, *Fast likelihood-free cosmology with neural density
  estimators and active learning*
  ([arXiv:1903.00007](https://arxiv.org/abs/1903.00007)).
- **Flows**: Papamakarios, Pavlakou & Murray 2017, *Masked autoregressive flow
  for density estimation*
  ([arXiv:1705.07057](https://arxiv.org/abs/1705.07057)); Durkan, Bekasov,
  Murray & Papamakarios 2019, *Neural spline flows*
  ([arXiv:1906.04032](https://arxiv.org/abs/1906.04032)).

## Sampling

- Foreman-Mackey, Hogg, Lang & Goodman 2013, *emcee: The MCMC hammer*
  ([arXiv:1202.3665](https://arxiv.org/abs/1202.3665)).
- ter Braak & Vrugt 2008, *Differential Evolution Markov Chain with snooker
  updater and fewer chains*, Statistics and Computing 18, 435
  ([doi:10.1007/s11222-008-9104-9](https://doi.org/10.1007/s11222-008-9104-9)).

## Calibration and goodness of fit

- **TARP**: Lemos, Coogan, Hezaveh & Perreault-Levasseur 2023, *Sampling-based
  accuracy testing of posterior estimators for general inference*
  ([arXiv:2302.03026](https://arxiv.org/abs/2302.03026)).
- **Posterior predictive tests**: Doux et al. 2021, *Dark Energy Survey
  internal consistency tests of the joint cosmological probes analysis with
  posterior predictive distributions*
  ([arXiv:2011.03410](https://arxiv.org/abs/2011.03410)).

## Software

- **Optuna**: Akiba, Sano, Yanase, Ohta & Koyama 2019, *Optuna: A
  next-generation hyperparameter optimization framework*
  ([arXiv:1907.10902](https://arxiv.org/abs/1907.10902)).
- **sbi**: Tejero-Cantero et al. 2020, *sbi: A toolkit for simulation-based
  inference*, JOSS 5, 2505
  ([doi:10.21105/joss.02505](https://doi.org/10.21105/joss.02505)).
- **zuko**: Rozet et al., *zuko: Normalizing flows in PyTorch*
  ([github.com/probabilists/zuko](https://github.com/probabilists/zuko)).
- **torchemcee**:
  [github.com/D-Gebauer/torchemcee](https://github.com/D-Gebauer/torchemcee).
