# Saving, loading and run records

The examples continue from [Getting started](quickstart.md).

## Checkpoints

```python
sk.save(nle, "nle.pt", meta={"note": "run 3"})    # NLE, Ensemble, any compressor, Prior, scaler
nle = sk.load("nle.pt", device="auto")
sk.read_meta("nle.pt")                            # kind, package versions, your meta
```

A checkpoint is a `torch.save` file of a plain state: dicts of tensors,
numbers, strings and lists. It therefore loads with
`torch.load(..., weights_only=True)` and never executes pickled code. Each
checkpoint stores the package versions it was written with, and
{func}`~sbikit.io.read_meta` shows them without building the object.

{func}`~sbikit.io.load` finds the class of a checkpoint by its `kind`, puts
networks on `device` and sets them to evaluation mode.
`sk.load(path, return_meta=True)` also returns the description that
`read_meta` gives.

What cannot be saved is a model built from an object that sbikit cannot
rebuild by name: a flow given as a builder function or an instance, a network
given as `net=`, a prior with a plain function as a constraint. Register such
components instead, see [Extending sbikit](extending.md).

## Posteriors and splits

{class}`~sbikit.sampling.Posteriors` and {class}`~sbikit.data.Splits` have
their own `save` and `load`, which write `.npz` files:

```python
post.save("posteriors.npz")
post = sk.Posteriors.load("posteriors.npz")

splits.save("splits.npz")
splits = sk.Splits.load("splits.npz")
```

## Run records

```python
np.savez("data.npz", theta=theta, x=x)
written = sk.run_record("run.json", config={"flow": nle.flow_config, "mcmc": sk.MCMCConfig()},
                        data_files=["data.npz"], splits=splits, repo=".")
```

{func}`~sbikit.io.run_record` writes a JSON record of a run, to make results
traceable and comparable: the configuration, package versions, git hashes of
the analysis repository and of sbikit (with `+dirty` for uncommitted changes),
md5 checksums of the data files, the hash of the splits, time, host and GPU.
`extra={...}` adds further top-level entries, for example the metrics record of
[`evaluate`](metrics.md). The file is strict JSON: arrays become lists, config
objects dicts, and NaN or infinite numbers `null`.
