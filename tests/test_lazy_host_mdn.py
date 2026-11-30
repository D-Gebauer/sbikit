"""Lazy data vectors, host-side minibatches, the plateau schedule and the kept mixture density network."""
import warnings

import numpy as np
import pytest
import torch

import sbikit as sk
from sbikit.compress import MDN, VMIMCompressor
from sbikit.lazy import LazyColumns, LazyRows, is_lazy, take_rows

from conftest import simulate


def _data(model, n=600, seed=0):
    rng = np.random.default_rng(seed)
    theta = rng.uniform(-1, 1, size=(n, model["P"]))
    return simulate(model, theta, rng).astype(np.float32), theta


# ------------------------------------------------------------------ lazy arrays
def test_lazy_views_index_like_numpy(tmp_path):
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(50, 3)).astype(np.float32), rng.normal(size=(50, 2)).astype(np.float32)
    np.save(tmp_path / "a.npy", a)
    mm = np.load(tmp_path / "a.npy", mmap_mode="r")
    assert is_lazy(mm) and not is_lazy(a) and not is_lazy(torch.zeros(2, 2))
    rows = np.array([7, 3, 41, 0])
    assert np.array_equal(take_rows(mm, rows), a[rows])

    cols = LazyColumns([mm, b, np.arange(50.0)])
    full = np.concatenate([a, b, np.arange(50.0)[:, None]], 1)
    assert cols.shape == (50, 6) and len(cols) == 50
    for key in (rows, slice(5, 20, 3), -1, full[:, 0] > 0):
        assert np.array_equal(cols[key], full[key])
    assert np.array_equal(np.asarray(cols), full)

    sub = LazyRows(cols, rows)
    assert sub.shape == (4, 6) and np.array_equal(sub[[2, 0]], full[rows[[2, 0]]])
    nested = LazyRows(sub, [3, 1])
    assert nested.base is cols and np.array_equal(np.asarray(nested), full[rows[[3, 1]]])
    with pytest.raises(IndexError):
        cols[:, 0]
    with pytest.raises(ValueError):
        LazyColumns([a, b[:10]])


def test_lazy_dataset_is_not_copied(tmp_path, linear_model):
    x, theta = _data(linear_model)
    np.save(tmp_path / "x.npy", x)
    mm = np.load(tmp_path / "x.npy", mmap_mode="r")
    ds = sk.Dataset(theta, mm, ["a", "b"], lazy=True)
    assert ds.x is mm and len(ds) == len(x)
    sub = ds.subset(np.arange(0, 600, 3))
    assert isinstance(sub.x, LazyRows) and sub.lazy and np.array_equal(sub.x[:5], x[0:15:3])
    assert sk.Dataset(theta, mm, ["a", "b"]).x.base is None or not is_lazy(sk.Dataset(theta, mm, ["a", "b"]).x)
    with pytest.raises(TypeError):
        sk.Dataset(theta, x.tolist(), ["a", "b"], lazy=True)


# ------------------------------------------------------------------ host-side minibatches
def test_host_training_matches_device_training(tmp_path, linear_model, device):
    x, theta = _data(linear_model)
    np.save(tmp_path / "x.npy", x)
    mm = np.load(tmp_path / "x.npy", mmap_mode="r")
    tr, va = np.arange(480), np.arange(480, 600)
    base = {"epochs": 3, "batch_size": 480, "input_scaling": "identity", "widths": (16,), "schedule": "constant"}

    def fit(xa, **cfg):
        comp = VMIMCompressor(2, {**base, **cfg}, device, seed=3)
        comp.fit(LazyRows(xa, tr) if cfg else xa[tr], theta[tr], LazyRows(xa, va) if cfg else xa[va], theta[va])
        return comp

    dev = fit(x)
    host0 = fit(mm, data_location="host", host_workers=0)
    host2 = fit(mm, data_location="host", host_workers=2, eval_batch_size=50)
    # a full batch holds the same rows in another order: equal up to rounding
    np.testing.assert_allclose(host0.history, dev.history, rtol=2e-4)
    np.testing.assert_allclose(host0(x), dev(x), rtol=2e-3, atol=2e-4)
    assert host2.history == pytest.approx(host0.history, rel=1e-6)
    np.testing.assert_allclose(host2(mm), host0(x), rtol=1e-5, atol=1e-6)            # lazy input, small chunks
    assert host2(mm[5]).shape == (2,)


def test_host_training_small_batches_and_scaler(linear_model, device):
    x, theta = _data(linear_model, n=400)
    cfg = {"epochs": 4, "batch_size": 32, "widths": (16,), "data_location": "host", "input_scaling": "zscore",
           "host_scaler_rows": 100}
    runs = []
    for workers in (0, 3):
        comp = VMIMCompressor(2, {**cfg, "host_workers": workers}, device, seed=1)
        comp.fit(x, theta)                                   # automatic hold-out on the host
        runs.append(comp)
    assert runs[0].history == pytest.approx(runs[1].history, rel=1e-6) and len(runs[0].history) == 4
    assert np.isfinite(runs[0](x)).all()
    full = VMIMCompressor(2, {**cfg, "host_scaler_rows": None}, device, seed=1)
    full.fit(x, theta)
    assert not torch.allclose(full.in_scaler.mean, runs[0].in_scaler.mean)       # 100 rows vs all
    with pytest.raises(ValueError, match="rows"):
        VMIMCompressor(2, cfg, device).fit(x, theta[:-1])


# ------------------------------------------------------------------ plateau schedule
def test_plateau_schedule_reduces_lr(linear_model, device):
    x, theta = _data(linear_model, n=300)
    lrs = []
    comp = VMIMCompressor(2, {"epochs": 12, "patience": 12, "schedule": "plateau", "plateau_patience": 0,
                              "plateau_factor": 0.5, "lr": 0.3, "widths": (8,)}, device, seed=0)
    comp.fit(x, theta, callback=lambda info: lrs.append(info["lr"]))
    assert lrs[0] <= 0.3 and min(lrs) < 0.3 and all(b <= a for a, b in zip(lrs, lrs[1:]))
    ratios = {round(b / a, 6) for a, b in zip(lrs, lrs[1:])}
    assert ratios <= {1.0, 0.5}
    with pytest.raises(ValueError):
        sk.compress.NetConfig.make({"plateau_factor": 1.5})


# ------------------------------------------------------------------ mixture density network
def test_mdn_layers_and_sampling():
    torch.manual_seed(0)
    linear, deep = MDN(4, 3, hidden=8, components=5, layers=0), MDN(4, 3, hidden=8, components=5, layers=3)
    assert len(linear.body) == 0 and linear.means.in_features == 4 and len(deep.body) == 6
    s, t = torch.randn(6, 4), torch.randn(6, 3)
    assert linear.log_prob(s, t).shape == (6,) and torch.isclose(linear.nll(s, t), -linear.log_prob(s, t).mean())
    draws = deep.sample(s, 4000, generator=torch.Generator().manual_seed(1))
    log_w, means, _ = deep.mixture(s)
    expected = (log_w.exp()[..., None] * means).sum(1)
    assert draws.shape == (6, 4000, 3) and torch.allclose(draws.mean(1), expected, atol=0.15)


def test_kept_mdn_is_the_best_epoch_and_saves(tmp_path, linear_model, device):
    x, theta = _data(linear_model, n=500)
    tr, va = slice(0, 400), slice(400, 500)
    comp = VMIMCompressor(2, {"epochs": 40, "patience": 40, "keep_mdn": True, "mdn_layers": 0, "components": 3,
                              "lr": 0.02, "schedule": "constant"}, device, seed=2)
    comp.fit(x[tr], theta[tr], x[va], theta[va])
    assert int(np.argmin(comp.history)) < len(comp.history) - 1          # the last epoch is not the best one
    lp = comp.mdn_log_prob(x[va], theta[va])
    scaled_nll = -(lp - np.asarray(comp.t_scaler.log_det(theta[va]))).mean()
    assert scaled_nll == pytest.approx(comp.best_val_loss, rel=1e-4, abs=1e-4)
    assert comp.mdn_log_prob(x[400], theta[va][:3]).shape == (3,)

    sk.save(comp, tmp_path / "vmim.pt")
    loaded = sk.load(tmp_path / "vmim.pt", device)
    np.testing.assert_allclose(loaded.mdn_log_prob(x[va], theta[va]), lp, rtol=1e-5, atol=1e-5)
    dropped = VMIMCompressor(2, {"epochs": 2}, device, seed=2)
    dropped.fit(x[tr], theta[tr], x[va], theta[va])
    with pytest.raises(RuntimeError, match="keep_mdn"):
        dropped.mdn_sample(x[va])


def test_mdn_sample_recovers_the_posterior(linear_model, device):
    x, theta = _data(linear_model, n=3000, seed=4)
    comp = VMIMCompressor(2, {"epochs": 60, "keep_mdn": True, "components": 2}, device, seed=0)
    comp.fit(x[:2700], theta[:2700], x[2700:], theta[2700:])
    truth = theta[2700:2760]
    samples = comp.mdn_sample(x[2700:2760], 500, seed=1)
    assert samples.shape == (60, 500, 2) and comp.mdn_sample(x[2700], 10, seed=1).shape == (10, 2)
    assert np.array_equal(samples, comp.mdn_sample(x[2700:2760], 500, seed=1))
    assert np.abs(samples.mean(1) - truth).max() < 0.15           # sigma = 0.05: a tight posterior at the truth

    prior = sk.Prior([-1.0, -1.0], [1.0, 1.0])
    inside, frac = comp.mdn_sample(x[2700:2760], 200, prior, seed=1, return_acceptance=True)
    assert np.isfinite(inside).all() and (np.abs(inside) <= 1).all() and (frac > 0.2).all()
    far = sk.Prior([5.0, 5.0], [6.0, 6.0])
    with pytest.warns(RuntimeWarning, match="outside the prior"):
        out, frac = comp.mdn_sample(x[2700:2703], 50, far, seed=1, max_draws=200, return_acceptance=True)
    assert np.isnan(out).all() and (frac == 0).all()
    with pytest.raises(ValueError):
        comp.mdn_sample(x[2700:2703], 5, sk.Prior([0.0], [1.0]))
