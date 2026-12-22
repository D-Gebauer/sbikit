# Data containers and splits

Every function takes plain arrays, so the containers on this page are
optional. They keep parameters, data vectors and names together, split
simulations without separating correlated ones, and hold the fiducial and
derivative simulations that MOPED and the IMNN are trained on.

| object | holds |
|---|---|
| {class}`Dataset(theta, x, param_names, groups=, blocks=, meta=) <sbikit.data.Dataset>` | parameters `(N, P)` and data vectors `(N, D)`; optional group ids, named column blocks of `x`, extra per-simulation arrays |
| {class}`FiducialSet(x, param_names, theta_fid, x_minus, x_plus, delta, dmu=) <sbikit.data.FiducialSet>` | simulations at a fiducial point `(n_fid, D)` and seed-matched simulations at `theta_fid ± step` `(K, n_d, D)`, or the mean derivatives `dmu` `(K, D)` |
| {class}`Splits({"train": idx, ...}) <sbikit.data.Splits>` | named index arrays or boolean masks, with `check`, `hash`, `save`, `load` |

The examples continue from [Getting started](quickstart.md).

## Dataset

```python
ds = sk.Dataset(theta, x, names)

len(ds)                     # 8000
ds.index(["A", "N"])        # [0, 2]: columns of theta
train = ds.subset(tr)       # a new Dataset with the rows tr
```

`theta` is stored as float64 and `x` as float32, the precision the networks
work in. Data vectors that need more than seven significant digits (a mean many
orders of magnitude above the scatter) should be centred or rescaled first. NaN
or inf in `theta` or `x` raise, because one such value turns a training loss
into NaN; `allow_nonfinite=True` accepts them.

Two optional arguments carry information along with the simulations:

- `blocks={"name": columns}` names sets of columns of `x`, for example one
  block per field, tomographic bin or statistic. They are indices or a boolean
  mask over the columns.
- `meta={"name": array}` holds per-simulation arrays `(N, ...)` that are not
  labels, such as the draws of nuisance parameters that are marginalised
  implicitly. They are carried through `subset`.

## Splits

{func}`~sbikit.data.resolve_splits` checks the splits you pass (indices in
range, no repeats, no overlap). Without `splits` it draws random ones:

```python
splits = sk.resolve_splits(ds)                                    # 80/10/10
other = sk.resolve_splits(ds, fractions={"train": 0.7, "val": 0.1, "test": 0.2}, seed=1)
mine = sk.resolve_splits(ds, {"train": np.arange(0, 7000), "test": np.arange(7000, 8000)})
```

A {class}`~sbikit.data.Splits` object is a dict of sorted index arrays. Each
split can be given as integer indices or as a boolean mask over the
simulations; the order of given indices is not kept, so index the arrays with
the split (`x[splits["train"]]`) and not with your original list. Any names
are allowed, and items assigned later are converted in the same way:

```python
mine["calib"] = np.arange(7000, 7500)
mine.check(len(ds), disjoint=False)          # here "calib" overlaps "test" on purpose
mine.hash()                                  # 16 hex digits, stored in run records
mine.save("my_splits.npz")
mine = sk.Splits.load("my_splits.npz")
```

## Groups: simulations that are correlated

Simulations that are correlated, for example realisations that share initial
conditions, should stay on one side of a split. Give them a common id in
`Dataset(groups=...)`: random splits then keep each group together, and splits
you pass raise if they separate a group (`group_strict=False` turns that off).

```python
run = np.repeat(np.arange(800), 10)          # ten simulations from each of 800 runs
grouped = sk.Dataset(theta, x, names, groups=run)
by_run = sk.resolve_splits(grouped)          # every run is in exactly one split
```

Random splits are drawn by fraction of the groups, so the splits of `by_run`
hold 640, 80 and 80 runs.

## Fiducial and derivative simulations

{class}`~sbikit.data.FiducialSet` holds what MOPED and the IMNN need:
independent simulations at the fiducial parameters, from which the covariance
is estimated, and the derivative of the mean data vector with respect to each
of `K` parameters. The derivatives come either from simulations at
`theta_fid − step` and `theta_fid + step`, where row `d` of `x_minus[k]` and
`x_plus[k]` must share the random seed (initial conditions, noise), or
directly as `dmu`, if they are known, for example from noiseless means.

```python
fid = sk.FiducialSet(x_fid, names, theta_fid, x_minus, x_plus, delta=2 * step)

fid.mean_derivative().shape      # (3, 30): d mu / d theta, the mean finite difference
fid.has_derivative_sims          # True; the IMNN needs them
```

`delta` is `theta_plus − theta_minus` for each parameter. With `dmu=` given,
MOPED uses it instead of the finite differences.

`FiducialSet.split(groups_fid, groups_deriv, val_groups)` returns a training
and a validation set by group, so that simulations sharing a group never sit on
both sides:

```python
run_fid = np.arange(2000) % 10               # the run each fiducial simulation came from
run_deriv = np.arange(200) % 10              # the same for the derivative pairs
trn, val = fid.split(run_fid, run_deriv, val_groups=[0, 1])
```

## Data vectors on disk

Data vectors that are too large for one in-memory array can stay on disk.
`Dataset(..., lazy=True)` keeps `x` as given (an `np.memmap`, an h5py dataset,
or a view from {mod}`sbikit.lazy`) and `subset` returns views. `x` is then
neither converted nor checked for NaN or inf.

```python
from sbikit.lazy import LazyRows, LazyColumns

np.save("x.npy", x.astype(np.float32))
x_disk = np.load("x.npy", mmap_mode="r")             # nothing is read yet

lazy = sk.Dataset(theta, x_disk, names, lazy=True)
lazy.subset(tr).x                                    # LazyRows(6400 of 8000 rows, 30 columns)

rows = LazyRows(x_disk, tr)                          # a subset of rows, in any order
rows[:64].shape                                      # (64, 30); reads 64 rows
both = LazyColumns([x_disk, x_disk])                 # row-aligned arrays side by side: (8000, 60)
```

{class}`~sbikit.lazy.LazyRows` is a subset of rows and
{class}`~sbikit.lazy.LazyColumns` puts row-aligned arrays, for example
statistics stored in separate files, side by side; both read only the rows that
are indexed, and `np.asarray(view)` reads everything. The network compressors
train on such data with `NetConfig(data_location="host")`, see
[Compression](compression.md#data-that-do-not-fit-in-memory).
