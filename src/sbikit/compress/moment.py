"""Moment networks (Jeffrey & Wandelt 2020, arXiv:2011.05991): two networks that estimate the
posterior mean and the posterior variance of every parameter.

The mean network is trained with a mean-squared-error loss on the z-scored parameters, so its
output tends to E[t | x] (t: the z-scored theta). The variance network is trained afterwards, on
the same simulations, with a mean-squared-error loss on the squared residuals of the frozen mean
network, so its output tends to E[(t - mu(x))^2 | x], the marginal posterior variance in z-scored
units. The two are separate networks (not two heads of one trunk), as in the paper.

The summaries are ``[mu(x), log v(x)]``: ``2 P`` numbers for ``P`` parameters, in z-scored units
(mean and standard deviation of the training parameters).
"""
from __future__ import annotations

import math
from typing import Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .._utils import as_2d, check_pair, holdout_split, logger, plain, resolve_device
from ..lazy import LazyRows
from ..scaling import Identity
from .base import Compressor, register
from .nets import NetCompressor, NetConfig

__all__ = ["MomentNetwork", "VAR_FLOOR"]

VAR_FLOOR = 1e-6          # lower bound of the predicted variance (z-scored units)


class _Positive(nn.Module):
    """softplus(y) + floor: keeps the predicted variances positive."""

    def __init__(self, floor: float = VAR_FLOOR):
        super().__init__()
        self.floor = float(floor)

    def forward(self, y):
        return F.softplus(y) + self.floor


class _MeanStage(NetCompressor):
    """The mean network: regression onto the z-scored parameters with an MSE loss."""
    kind = "moment_mean"

    def loss(self, s, t):
        return F.mse_loss(s, t)


class _VarStage(NetCompressor):
    """The variance network: positive outputs, MSE loss on the squared residuals of the mean
    network. Its targets are not rescaled, so the output stays a variance in z-scored units."""
    kind = "moment_var"

    def make_target_scaler(self):
        return Identity()

    def build_net(self, n_in: int) -> nn.Module:
        return nn.Sequential(super().build_net(n_in), _Positive())

    def loss(self, s, t):
        return F.mse_loss(s, t)


@register
class MomentNetwork(Compressor):
    """Moment-network compression: a mean and a variance network per parameter set.

    Args:
        n_out: number of summaries, twice the number of parameters (``[mu, log v]``).
        config: :class:`~sbikit.compress.NetConfig` or dict, used for both networks (they share
            the architecture and the training settings).
        device: torch device (``"auto"``: a GPU if there is one).
        seed: seed of the mean network (the variance network uses ``seed + 1``) and of the
            automatic validation split. None: the caller's global random state.
        net: expert shortcut, a factory ``(n_in, n_out) -> torch.nn.Module`` for both networks
            (not saveable, see :class:`~sbikit.compress.NetCompressor`).

    Attributes:
        mean: the mean stage (a :class:`~sbikit.compress.NetCompressor` subclass); its ``net`` is
            the trained network, ``in_scaler`` its input scaling (fitted on the same training data
            vectors, hence the same for both stages), ``history`` the validation losses.
        var: the variance stage, with the same attributes.
        val_losses: the best validation MSE of each stage, ``{"mean": ..., "var": ...}``.
        best_val_loss: ``log(val_losses["mean"]) + log(val_losses["var"])``, what :meth:`fit`
            returns.

    Example:
        >>> mn = MomentNetwork(n_out=10, config={"widths": (256, 256)}, device="auto", seed=0)
        >>> mn.fit(x_train, theta_train, x_val, theta_val)
        >>> s = mn(x)                          # (N, 10): mu (N, 5), log v (N, 5)
        >>> theta_hat, sigma = mn.predict(x), mn.predict_std(x)
    """
    kind = "moment"

    def __init__(self, n_out: int, config=None, device="cpu", seed: Optional[int] = None,
                 net: Optional[Callable] = None):
        if int(n_out) != n_out or n_out < 2 or int(n_out) % 2:
            raise ValueError(f"n_out must be twice the number of parameters (an even number >= 2), got {n_out!r}")
        self.n_out = int(n_out)
        self.n_params = self.n_out // 2
        self.config = NetConfig.make(config)
        self.device, self.seed = resolve_device(device), seed
        self._net_factory = net
        self.mean = _MeanStage(self.n_params, self.config, self.device, seed, net=net)
        self.var = _VarStage(self.n_params, self.config, self.device, None if seed is None else seed + 1, net=net)
        self.val_losses: dict = {}
        self.best_val_loss: Optional[float] = None

    @property
    def n_in(self) -> Optional[int]:
        return self.mean.n_in

    @property
    def mean_net(self) -> Optional[nn.Module]:
        """The trained mean network (maps scaled inputs to the z-scored posterior mean)."""
        return self.mean.net

    @property
    def var_net(self) -> Optional[nn.Module]:
        """The trained variance network (maps scaled inputs to the posterior variance in z-scored
        units)."""
        return self.var.net

    def fit(self, x, theta, x_val=None, theta_val=None, atoms: Optional[Sequence] = None, *,
            callback: Optional[Callable] = None, verbose: bool = False) -> float:
        """Train the mean network, then the variance network on its squared residuals; both with
        early stopping on the same validation set.

        Args:
            x, theta: (N, D) data vectors and (N, P) parameters of the training set, with
                ``2 P == n_out``. With ``config.data_location="host"``, ``x`` may be a lazy array.
            x_val, theta_val: the validation set. Without one, a random ``config.val_fraction`` of
                the given simulations is held out once (drawn with ``seed``) and used by both stages.
            atoms: point masses of the training labels, for the mean network (see
                :meth:`NetCompressor.fit`); the variance network trains on residuals and ignores them.
            callback: passed to both stages' training loops (the dict's ``"model"`` is the stage).
            verbose: log one line per epoch.

        Returns:
            ``log(MSE_mean) + log(MSE_var)`` of the best epochs on the validation set (the
            objective of Jeffrey & Wandelt's two-stage scheme with equal weight on relative
            improvements of both stages); ``inf`` if either stage has no finite validation loss
            (a ``RuntimeWarning`` is emitted by that stage and the compressor is unfitted).
        """
        c = self.config
        host = c.data_location == "host"
        check = NetCompressor._check_host if host else check_pair
        n_theta = as_2d(theta, "theta", what="simulations").shape[1]
        if 2 * n_theta != self.n_out:
            raise ValueError(f"a moment network has n_out = 2 * (number of parameters) = {2 * n_theta}, "
                             f"got n_out = {self.n_out}")
        x, theta = check(x, theta)
        if (x_val is None) != (theta_val is None):
            raise ValueError("x_val and theta_val must be given together (or both left out)")
        if x_val is None:
            trn, val = holdout_split(len(theta), c.val_fraction, self.seed)
            logger.info(f"MomentNetwork: no validation set given, holding out {len(val)} of {len(theta)} "
                        f"simulations (val_fraction = {c.val_fraction})")
            x, x_val = (LazyRows(x, trn), LazyRows(x, val)) if host else (x[trn], x[val])
            theta, theta_val = theta[trn], theta[val]
        else:
            x_val, theta_val = check(x_val, theta_val, "x_val", "theta_val", n_x=x.shape[1], n_theta=n_theta)
        self.mean.seed = self.seed
        self.var.seed = None if self.seed is None else self.seed + 1
        self.val_losses, self.best_val_loss = {}, float("inf")
        mse_mean = self.mean.fit(x, theta, x_val, theta_val, atoms, callback=callback, verbose=verbose)
        if not math.isfinite(mse_mean) or self.mean.net is None:
            self.var.net = None
            return float("inf")
        r2 = (np.asarray(self.mean.t_scaler(theta)) - self.mean(x).astype(np.float64)) ** 2
        r2_val = (np.asarray(self.mean.t_scaler(theta_val)) - self.mean(x_val).astype(np.float64)) ** 2
        mse_var = self.var.fit(x, r2, x_val, r2_val, callback=callback, verbose=verbose)
        self.val_losses = {"mean": float(mse_mean), "var": float(mse_var)}
        if not (math.isfinite(mse_var) and mse_mean > 0 and mse_var > 0) or self.var.net is None:
            self.mean.net = None
            return float("inf")
        self.best_val_loss = math.log(mse_mean) + math.log(mse_var)
        return self.best_val_loss

    def _check_fitted(self):
        if self.mean.net is None or self.var.net is None:
            raise self._not_fitted()

    def __call__(self, x):
        """Summaries ``[mu, log v]`` (N, 2P), float32, in z-scored units; a single data vector (D,)
        gives (2P,)."""
        self._check_fitted()
        mu, v = self.mean(x), self.var(x)
        return np.concatenate([mu, np.log(v)], axis=-1).astype(np.float32)

    def predict(self, x) -> np.ndarray:
        """Posterior-mean estimates (N, P) in parameter units (float64)."""
        self._check_fitted()
        return np.asarray(self.mean.t_scaler.inverse(self.mean(x).astype(np.float64)))

    def predict_std(self, x) -> np.ndarray:
        """Posterior standard deviations (N, P) in parameter units (float64)."""
        self._check_fitted()
        return np.sqrt(self.var(x).astype(np.float64)) * np.asarray(self.mean.t_scaler.std, dtype=np.float64)

    def scaled_inputs(self, x, stage: str = "mean") -> torch.Tensor:
        """The data vectors as the network of ``stage`` (``"mean"`` or ``"var"``) sees them: scaled
        with its input scaler, a float32 tensor on the compressor's device. Use it with
        :attr:`mean_net` / :attr:`var_net`, e.g. for attributions."""
        self._check_fitted()
        if stage not in ("mean", "var"):
            raise ValueError(f"stage must be 'mean' or 'var', got {stage!r}")
        comp = self.mean if stage == "mean" else self.var
        x, _ = self._batch(x, comp.n_in)
        return comp._scale_in(x).to(self.device)

    def to(self, device):
        """Move both networks to ``device``; returns itself."""
        self.device = resolve_device(device)
        self.mean.to(self.device)
        self.var.to(self.device)
        return self

    def state(self):
        """Plain serialisable state of both stages."""
        self._check_fitted()
        return {"kind": self.kind, "n_out": self.n_out, "seed": plain(self.seed), "mean": self.mean.state(),
                "var": self.var.state(), "val_losses": dict(self.val_losses), "best_val_loss": self.best_val_loss}

    @classmethod
    def from_state(cls, state, device="cpu"):
        """Rebuild a fitted moment network from :meth:`state`."""
        if state.get("kind", cls.kind) != cls.kind:
            raise ValueError(f"MomentNetwork.from_state: the state is of kind {state['kind']!r}, not {cls.kind!r}")
        comp = cls(state["n_out"], state["mean"]["config"], device, state.get("seed"))
        comp.mean = _MeanStage.from_state(state["mean"], device)
        comp.var = _VarStage.from_state(state["var"], device)
        comp.config = comp.mean.config
        comp.val_losses = dict(state.get("val_losses", {}))
        comp.best_val_loss = state.get("best_val_loss")
        return comp

    def __repr__(self):
        if self.mean.net is None or self.var.net is None:
            fitted = "unfitted"
        else:
            best = "" if self.best_val_loss is None else f", best_val_loss={self.best_val_loss:.4g}"
            fitted = f"n_in={self.n_in}{best}"
        return f"MomentNetwork(n_out={self.n_out}, network={self.config.network!r}, device={self.device!r}, {fitted})"
