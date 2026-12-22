# Blinding

{mod}`sbikit.blinding` shifts posterior samples by hidden offsets, so that an
analysis can be finished before anyone sees where the data posterior lies.

A key file holds a random seed and a scale for each blinded parameter; the
hidden offset of a parameter is drawn from `scale × U(−1, 1)` with that seed.
The pipeline shifts the posterior samples of the data by the offsets before
anything is written or plotted, and records only the key's fingerprint.
Validation on simulations is unaffected: blind only the data posteriors.

The example continues from [Getting started](quickstart.md), where `obs` is the
posterior of the observation.

```python
from sbikit.blinding import make_key, Blinder

make_key("blind.key", {"A": 0.05, "N": 0.1})           # once; keep it out of version control
blinder = Blinder("blind.key")
blinded = blinder.blind(obs.samples, ["A", "n", "N"])  # shifts A and N by hidden offsets
blinder.fingerprint                                    # identifies the key
blinder.params                                         # ['A', 'N']
```

`blinder.unblind(blinded, names)` is the inverse, for when the agreed criteria
are met.

## Rules

- Keep the key file outside version control and outside shared result folders,
  and never edit it: the offsets depend on the seed and on the set of names in
  the file, and the fingerprint is a hash of the file's bytes. `make_key`
  never overwrites an existing file.
- Names are matched exactly (`"s8"` is not `"S8"`). `blind` raises if a
  parameter of the key is missing from the names, so that a spelling mismatch
  cannot leave samples unblinded; `missing="ignore"` allows it, for arrays that
  hold only some of the blinded parameters.
- Arrays carry no mark of being blinded: blinding twice shifts twice.
- Derived parameters have to be recomputed from the blinded samples (apply the
  transform to the output of `blind`), not blinded separately.
