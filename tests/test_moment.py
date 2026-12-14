"""MomentNetwork: posterior mean and variance networks (Jeffrey & Wandelt 2020)."""
import numpy as np
import pytest

from sbikit.compress import MomentNetwork
from sbikit.hpt import tune_compressor
from sbikit.io import load, save
from sbikit.lazy import LazyRows


def _heteroscedastic(n, seed=0):
    """theta ~ N(0, 1) (P = 2), x = theta + s * eps with a per-simulation noise level s that is part of
    the data vector. Exact posterior: N(x / (1 + s^2), s^2 / (1 + s^2)) per parameter."""
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=(n, 2))
    s = np.exp(rng.uniform(np.log(0.2), np.log(2.0), size=(n, 1)))
    x = theta + s * rng.normal(size=(n, 2))
    data = np.concatenate([x, np.log(s)], axis=1)
    mean = x / (1 + s ** 2)
    std = np.sqrt(np.broadcast_to(s ** 2 / (1 + s ** 2), mean.shape))
    return data, theta, mean, std


CFG = {"widths": (64, 64), "epochs": 200, "patience": 20, "lr": 2e-3, "batch_size": 128, "input_scaling": "zscore"}


def test_moment_network_learns_mean_and_variance(tmp_path, device):
    x, theta, _, _ = _heteroscedastic(8000, seed=0)
    xv, tv, _, _ = _heteroscedastic(1000, seed=1)
    xt, _, mean_t, std_t = _heteroscedastic(1000, seed=2)
    mn = MomentNetwork(4, CFG, device=device, seed=0)
    loss = mn.fit(x, theta, xv, tv)
    assert np.isfinite(loss)
    assert loss == pytest.approx(np.log(mn.val_losses["mean"]) + np.log(mn.val_losses["var"]))
    s = mn(xt)
    assert s.shape == (1000, 4) and s.dtype == np.float32
    # the posterior mean and standard deviation of the exact posterior, in parameter units
    assert np.sqrt(np.mean((mn.predict(xt) - mean_t) ** 2)) < 0.1
    rel = mn.predict_std(xt) / std_t - 1
    assert np.median(np.abs(rel)) < 0.1
    # the summaries are [mu, log v] in z-scored units
    zstd = np.asarray(mn.mean.t_scaler.std)
    np.testing.assert_allclose(np.exp(0.5 * s[:, 2:]) * zstd, mn.predict_std(xt), rtol=1e-5)
    # checkpoint round trip
    save(mn, tmp_path / "mn.pt")
    back = load(tmp_path / "mn.pt", device=device)
    assert isinstance(back, MomentNetwork)
    np.testing.assert_allclose(back(xt), s, rtol=1e-6, atol=1e-6)
    assert back.val_losses == mn.val_losses
    # single data vector
    assert mn(xt[0]).shape == (4,)
    # inputs as the networks see them
    z = mn.scaled_inputs(xt[:5])
    assert tuple(mn.mean_net(z).shape) == (5, 2) and bool((mn.var_net(z) > 0).all())


def test_moment_network_holdout_and_host(device):
    x, theta, _, _ = _heteroscedastic(3000, seed=3)
    cfg = {**CFG, "epochs": 5}
    a = MomentNetwork(4, cfg, device=device, seed=1)
    assert np.isfinite(a.fit(x, theta))                   # no validation set: one held out for both stages
    b = MomentNetwork(4, {**cfg, "data_location": "host", "host_workers": 0}, device=device, seed=1)
    assert np.isfinite(b.fit(LazyRows(x, np.arange(2500)), theta[:2500], x[2500:], theta[2500:]))
    assert b(LazyRows(x, np.arange(10))).shape == (10, 4)


def test_moment_network_checks():
    with pytest.raises(ValueError, match="twice the number of parameters"):
        MomentNetwork(3)
    x, theta, _, _ = _heteroscedastic(200)
    with pytest.raises(ValueError, match="n_out = 2"):
        MomentNetwork(6, {**CFG, "epochs": 1}).fit(x, theta)
    with pytest.raises(TypeError):
        MomentNetwork(4, {"widht": 3})
    with pytest.raises(Exception, match="fit"):
        MomentNetwork(4)(x)


def test_moment_network_tuning(tmp_path, device):
    x, theta, _, _ = _heteroscedastic(1500, seed=4)
    xv, tv, _, _ = _heteroscedastic(300, seed=5)
    space = {"widths": {"choices": ["32,32", "64"]}, "lr": {"low": 1e-3, "high": 3e-3, "log": True}, "epochs": 5,
             "input_scaling": "zscore"}
    cfg, best, study = tune_compressor(lambda c: MomentNetwork(4, c, device), space, x, theta, xv, tv, n_trials=3,
                                       storage=str(tmp_path / "study.log"), name="mn", outdir=tmp_path, n_startup=2)
    assert isinstance(best, MomentNetwork) and len(study.trials) == 3
    assert best.best_val_loss == pytest.approx(study.best_value)
