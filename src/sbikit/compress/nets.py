"""Neural compressors trained on (x, theta) pairs: MSE regression and VMIM.

By default both use a LeakyReLU MLP trunk plus a linear skip connection (:class:`Net`), AdamW with a
one-cycle schedule, gradient clipping and early stopping on the validation loss. Inputs are scaled
inside the compressor (median/MAD + asinh by default), targets are z-scored.

Data vectors that do not fit on the training device, or in memory, are trained on with
``NetConfig(data_location="host")``: ``x`` stays where it is (an array, an ``np.memmap``, an h5py
dataset or a view from :mod:`sbikit.lazy`) and each minibatch is read, scaled and moved by itself.

A VMIM's density head (``NetConfig.vmim_head``: a mixture density network or a masked autoregressive
flow) is a posterior estimate in its own right. With ``NetConfig(keep_mdn=True)`` it is kept after
training (and saved), and :meth:`VMIMCompressor.mdn_sample` / :meth:`VMIMCompressor.mdn_log_prob`
evaluate it.

Customisation, from light to heavy: the fields of :class:`NetConfig`; another architecture, registered
with :func:`sbikit.compress.register_network` and selected with ``NetConfig.network`` (it is then
saved and loaded like the built-in one) or passed directly as ``net=`` (not saveable); another loss,
by subclassing :class:`NetCompressor` and overriding its hooks.

Atoms in the design (``fit(..., atoms=[(column, value, half_width), ...])``): training labels that
sit exactly on a point mass of the parameter distribution (e.g. LCDM simulations at w0 = -1 among
wCDM ones) are spread uniformly over value +- half_width, redrawn every batch. Without that, the MDN
of a VMIM can put a near-delta component on the atom, which is worth several nats per atom row and
grows with training length, so the loss measures that spike rather than information. Keep atom
rows out of the validation set as well (that is a choice of splits, made by the caller).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .._utils import (ConfigBase, as_2d, as_numpy, check_finite, check_pair, did_you_mean, holdout_split, logger,
                      parse_widths, plain, resolve_device, seeded, to_tensor)
from ..lazy import LazyRows, _shape2d, is_lazy, take_rows
from ..scaling import SCALERS, Identity, ZScore, make_scaler, scaler_from_state
from .base import NETWORKS, Compressor, register

__all__ = ["Net", "MDN", "MAFHead", "NetConfig", "NetCompressor", "MSECompressor", "VMIMCompressor"]


class Net(nn.Module):
    """LeakyReLU trunk plus a linear skip connection from the input to the output.

    Args:
        n_in, n_out: input and output sizes.
        widths: hidden layer widths.
        dropout: dropout probability after each hidden layer (0: none).
    """

    def __init__(self, n_in, n_out, widths=(256, 128, 64), dropout=0.0):
        super().__init__()
        layers, d = [], n_in
        for w in widths:
            layers += [nn.Linear(d, w), nn.LeakyReLU(0.1)]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = w
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(d, n_out)
        self.skip = nn.Linear(n_in, n_out)
        nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.skip.bias)

    def forward(self, x):
        """(N, n_in) -> (N, n_out)."""
        return self.head(self.trunk(x)) + self.skip(x)


def _mlp(n_in, n_out, config):
    """The built-in network ``"mlp"``: :class:`Net` with the config's ``widths`` and ``dropout``."""
    return Net(n_in, n_out, config.widths, config.dropout)


NETWORKS.register("mlp", _mlp, overwrite=True)


class MDN(nn.Module):
    """Mixture density network: a mixture of Gaussians q(theta | s), with diagonal or full
    covariance matrices.

    Args:
        n_in: size of the summaries s.
        n_out: number of parameters theta.
        hidden: width of the hidden layers.
        components: number of mixture components.
        layers: number of hidden layers (LeakyReLU) between the summaries and the mixture
            parameters; 0 makes the mixture weights, means and covariance parameters linear in s.
        covariance: ``"diag"`` (each component has independent widths, log sigma) or ``"full"``
            (each component has a lower-triangular Cholesky factor L of its covariance L L^T: log
            of its diagonal, as log sigma, and its entries below the diagonal, unconstrained; the
            layer giving them starts at zero, so training starts from diagonal components).
    """

    def __init__(self, n_in, n_out, hidden=64, components=6, layers=2, covariance: str = "diag"):
        super().__init__()
        if covariance not in ("diag", "full"):
            raise ValueError(f"covariance must be 'diag' or 'full', got {covariance!r}")
        self.n_out, self.k, self.covariance = n_out, components, covariance
        body, d = [], n_in
        for _ in range(layers):
            body += [nn.Linear(d, hidden), nn.LeakyReLU(0.1)]
            d = hidden
        self.body = nn.Sequential(*body)
        self.logits = nn.Linear(d, components)
        self.means = nn.Linear(d, components * n_out)
        self.logsig = nn.Linear(d, components * n_out)
        if covariance == "full":
            self.offdiag = nn.Linear(d, components * (n_out * (n_out - 1) // 2))
            nn.init.zeros_(self.offdiag.weight)
            nn.init.zeros_(self.offdiag.bias)
            self.register_buffer("tril_index", torch.tril_indices(n_out, n_out, offset=-1), persistent=False)

    def _params(self, s):
        """log weights (B, K), means (B, K, n_out), log sigma (B, K, n_out) clamped to [-7, 7], and
        for full covariance the Cholesky factors (B, K, n_out, n_out) (None for diagonal)."""
        h = self.body(s)
        log_w = torch.log_softmax(self.logits(h), dim=1)
        means = self.means(h).view(-1, self.k, self.n_out)
        logsig = self.logsig(h).view(-1, self.k, self.n_out).clamp(-7.0, 7.0)
        if self.covariance == "diag":
            return log_w, means, logsig, None
        below = torch.zeros_like(logsig).unsqueeze(-1).expand(-1, -1, -1, self.n_out).clone()
        below[:, :, self.tril_index[0], self.tril_index[1]] = self.offdiag(h).view(-1, self.k, self.tril_index.shape[1])
        return log_w, means, logsig, torch.diag_embed(logsig.exp()) + below

    def mixture(self, s):
        """The mixture for summaries ``s`` (B, n_in): log weights (B, K), means (B, K, n_out) and
        log standard deviations (B, K, n_out), clamped to [-7, 7] (for full covariance: the log of
        the diagonal of the Cholesky factors, see :meth:`scale_tril`)."""
        return self._params(s)[:3]

    def scale_tril(self, s):
        """Cholesky factors L (B, K, n_out, n_out) of the component covariances L L^T (diagonal
        matrices of sigma for ``covariance="diag"``)."""
        _, _, logsig, L = self._params(s)
        return torch.diag_embed(logsig.exp()) if L is None else L

    def log_prob(self, s, theta):
        """log q(theta | s) per row, (B,)."""
        log_w, means, logsig, L = self._params(s)
        diff = theta[:, None] - means
        if L is None:
            log_comp = -0.5 * ((diff / logsig.exp()) ** 2 + 2 * logsig + np.log(2 * np.pi)).sum(-1)
        else:
            y = torch.linalg.solve_triangular(L, diff.unsqueeze(-1), upper=False).squeeze(-1)
            log_comp = -0.5 * (y ** 2 + np.log(2 * np.pi)).sum(-1) - logsig.sum(-1)
        return torch.logsumexp(log_w + log_comp, dim=1)

    def nll(self, s, theta):
        """Mean -log q(theta | s) over the batch (log sigma is clamped to [-7, 7])."""
        return -self.log_prob(s, theta).mean()

    def sample(self, s, n: int, generator=None):
        """``n`` draws of theta from q(theta | s) for every row of ``s``: (B, n, n_out)."""
        log_w, means, logsig, L = self._params(s)
        comp = torch.multinomial(log_w.exp(), n, replacement=True, generator=generator)        # (B, n)
        idx = comp[..., None].expand(-1, -1, self.n_out)
        mu = means.gather(1, idx)
        if L is None:
            sd = logsig.gather(1, idx).exp()
            return mu + sd * torch.randn(mu.shape, generator=generator, device=mu.device, dtype=mu.dtype)
        z = torch.randn(mu.shape, generator=generator, device=mu.device, dtype=mu.dtype)
        Lc = L.gather(1, comp[..., None, None].expand(-1, -1, self.n_out, self.n_out))      # (B, n, P, P)
        return mu + (Lc @ z.unsqueeze(-1)).squeeze(-1)


class MAFHead(nn.Module):
    """Conditional masked autoregressive flow q(theta | s) (zuko's MAF), with the interface of
    :class:`MDN` (``log_prob``, ``nll``, ``sample``).

    Args:
        n_in: size of the summaries s (the context of the flow).
        n_out: number of parameters theta.
        hidden: width of the hidden layers of each autoregressive network.
        transforms: number of autoregressive transforms.
        layers: hidden layers per autoregressive network.
    """

    def __init__(self, n_in, n_out, hidden=64, transforms=4, layers=2):
        super().__init__()
        import zuko
        self.n_out = n_out
        self.flow = zuko.flows.MAF(features=n_out, context=n_in, transforms=transforms,
                                   hidden_features=[hidden] * layers)

    def log_prob(self, s, theta):
        """log q(theta | s) per row, (B,)."""
        return self.flow(s).log_prob(theta)

    def nll(self, s, theta):
        """Mean -log q(theta | s) over the batch."""
        return -self.log_prob(s, theta).mean()

    def sample(self, s, n: int, generator=None):
        """``n`` draws of theta from q(theta | s) for every row of ``s``: (B, n, n_out). The base
        draws (a standard normal) come from ``generator``."""
        dist = self.flow(s)
        z = torch.randn((n, len(s), self.n_out), generator=generator, device=s.device, dtype=s.dtype)
        return dist.transform.inv(z).transpose(0, 1)


VMIM_HEADS = ("mdn", "maf")


@dataclass
class NetConfig(ConfigBase):
    """Network and training settings of the MSE and VMIM compressors.

    ``NetConfig.make`` (and every ``config=`` argument) takes None, an instance or a dict; a
    misspelled key raises ``TypeError``, an invalid value ``ValueError``.

    Attributes:
        widths: hidden layer widths of the compression network; a sequence, an int or a string
            such as ``"256,128,64"``.
        dropout: dropout probability, in [0, 1).
        lr: learning rate (the maximum of the one-cycle schedule, the start of the plateau one).
        weight_decay: weight decay of the optimizer.
        batch_size: minibatch size. A last minibatch of a single row is left out of its epoch.
        epochs: maximum number of epochs (the length of the one-cycle schedule).
        patience: early stopping after this many epochs without improvement.
        grad_clip: maximum gradient norm; None or 0: no clipping.
        pct_start: fraction of the one-cycle schedule spent increasing the learning rate.
        input_scaling: name of the input scaler: ``"robust_asinh"``, ``"zscore"``, ``"identity"``
            or one added with :func:`sbikit.scaling.register_scaler`.
        input_scaling_kwargs: constructor arguments of the input scaler (for a registered one
            that needs them); ``asinh_k`` is passed to ``"robust_asinh"`` in any case.
        asinh_k: the ``k`` of ``"robust_asinh"``.
        vmim_head: the VMIM's density estimator q(theta | s): ``"mdn"`` (a mixture of Gaussians,
            :class:`MDN`) or ``"maf"`` (a masked autoregressive flow, :class:`MAFHead`).
        mdn_hidden: hidden width of the VMIM's mixture density network.
        mdn_layers: its number of hidden layers; 0 gives a mixture whose weights, means and log
            widths are linear in the summaries.
        components: mixture components of the VMIM's mixture density network.
        mdn_covariance: covariance of its components, ``"diag"`` or ``"full"`` (a Cholesky factor
            per component, see :class:`MDN`).
        flow_hidden, flow_layers, flow_transforms: width and number of hidden layers of each
            autoregressive network, and number of transforms, of the ``"maf"`` head.
        keep_mdn: keep the VMIM's density head (``vmim_head``, an MDN or a MAF) after training
            (with the weights of the best epoch) and save it with the compressor, for
            :meth:`VMIMCompressor.mdn_sample` and :meth:`VMIMCompressor.mdn_log_prob`.
        vicreg: weight of the VICReg variance and covariance terms in the VMIM training loss
            (0: off).
        vicreg_var, vicreg_cov: relative weights of the two terms.
        val_fraction: fraction of the simulations held out for validation when ``fit`` gets no
            validation set.
        min_delta: smallest decrease of the validation loss that counts as an improvement.
        optimizer: ``"adamw"`` or ``"adam"``.
        schedule: ``"onecycle"`` (warm-up, then cosine decay over ``epochs``), ``"constant"`` or
            ``"plateau"`` (``lr`` is multiplied by ``plateau_factor`` whenever the validation
            loss has not improved for ``plateau_patience`` epochs; choose it smaller than
            ``patience``, or training stops before the rate is ever reduced).
            A one-cycle schedule of fewer than 3 steps runs at constant ``lr``.
        plateau_factor, plateau_patience: see ``schedule``.
        data_location: where the training data vectors are kept. ``"device"``: scaled copies of
            the training and validation sets on the training device (fastest, the default).
            ``"host"``: ``x`` stays as it is given (an array, ``np.memmap``, h5py dataset or
            :mod:`sbikit.lazy` view; it is not copied or checked for NaN) and every minibatch is
            read, scaled and moved by itself, so the data need not fit on the device or in
            memory.
        host_workers: threads that read minibatches ahead with ``data_location="host"`` (0: read
            in the training loop).
        host_scaler_rows: with ``data_location="host"``, the input scaler is fitted on at most
            this many randomly chosen training rows (None: on all of them, read at once).
        eval_batch_size: rows per forward pass when compressing, and for the validation set with
            ``data_location="host"``.
        network: name of the architecture: ``"mlp"`` (:class:`Net`) or one added with
            :func:`sbikit.compress.register_network`.
        network_kwargs: options of a registered architecture (its factory reads them from the
            config); unused by ``"mlp"``.
    """

    widths: tuple = (256, 128, 64)
    dropout: float = 0.0
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    epochs: int = 300              # one-cycle schedule length (upper limit with early stopping)
    patience: int = 30
    grad_clip: Optional[float] = 1.0      # None or 0: off
    pct_start: float = 0.1
    input_scaling: str = "robust_asinh"   # a name in sbikit.scaling.SCALERS
    input_scaling_kwargs: dict = field(default_factory=dict)
    asinh_k: float = 5.0
    # VMIM only
    vmim_head: str = "mdn"         # mdn | maf
    mdn_hidden: int = 64
    mdn_layers: int = 2            # hidden layers of the MDN; 0: linear in the summaries
    components: int = 6
    mdn_covariance: str = "diag"   # diag | full
    flow_hidden: int = 64          # the "maf" head
    flow_layers: int = 2
    flow_transforms: int = 4
    keep_mdn: bool = False         # keep (and save) the density head after training
    vicreg: float = 0.0            # weight of the VICReg terms (0: off)
    vicreg_var: float = 25.0
    vicreg_cov: float = 1.0
    # training
    val_fraction: float = 0.1
    min_delta: float = 1e-7
    optimizer: str = "adamw"       # adamw | adam
    schedule: str = "onecycle"     # onecycle | constant | plateau
    plateau_factor: float = 0.5
    plateau_patience: int = 10
    data_location: str = "device"  # device | host
    host_workers: int = 2
    host_scaler_rows: Optional[int] = 20000
    eval_batch_size: int = 4096
    network: str = "mlp"           # a name in sbikit.compress.NETWORKS
    network_kwargs: dict = field(default_factory=dict)

    _choices = {"optimizer": ("adamw", "adam"), "schedule": ("onecycle", "constant", "plateau"),
                "data_location": ("device", "host"), "vmim_head": VMIM_HEADS,
                "mdn_covariance": ("diag", "full")}
    _ints = ("batch_size", "epochs", "patience", "mdn_hidden", "components", "eval_batch_size", "flow_hidden",
             "flow_layers", "flow_transforms")
    _ints0 = ("mdn_layers", "plateau_patience", "host_workers")           # integers that may be 0
    _floats = ("dropout", "lr", "weight_decay", "pct_start", "asinh_k", "vicreg", "vicreg_var", "vicreg_cov",
               "val_fraction", "min_delta", "plateau_factor")

    def _normalise(self) -> None:
        name = type(self).__name__
        try:
            widths = self.widths
            if not isinstance(widths, str):
                widths = [widths] if np.isscalar(widths) else list(widths)
                if any(not isinstance(w, str) and int(w) != w for w in widths):
                    raise ValueError
            self.widths = parse_widths(widths)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{name}.widths must be positive integers, e.g. (256, 128) or '256,128', got "
                             f"{self.widths!r}") from None
        optional = ("host_scaler_rows",) if self.host_scaler_rows is not None else ()
        for key in self._ints + self._ints0 + optional:
            value = getattr(self, key)
            try:
                if isinstance(value, bool) or int(value) != value:
                    raise ValueError
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"{name}.{key} must be an integer, got {value!r}") from None
            setattr(self, key, int(value))
        if not isinstance(self.keep_mdn, (bool, np.bool_)):
            raise ValueError(f"{name}.keep_mdn must be True or False, got {self.keep_mdn!r}")
        self.keep_mdn = bool(self.keep_mdn)
        for key in self._floats + (("grad_clip",) if self.grad_clip is not None else ()):
            value = getattr(self, key)
            try:
                setattr(self, key, float(value))
            except (TypeError, ValueError):
                raise ValueError(f"{name}.{key} must be a number, got {value!r}") from None
        for key in ("network_kwargs", "input_scaling_kwargs"):
            if not isinstance(getattr(self, key), Mapping):
                raise ValueError(f"{name}.{key} must be a dict, got {type(getattr(self, key)).__name__}")
            setattr(self, key, dict(getattr(self, key)))

    def validate(self) -> None:
        r = self._require
        r(0.0 <= self.dropout < 1.0, f"dropout must be in [0, 1), got {self.dropout}")
        r(np.isfinite(self.lr) and self.lr > 0, f"lr must be positive, got {self.lr}")
        r(np.isfinite(self.weight_decay) and self.weight_decay >= 0, f"weight_decay must be >= 0, got "
          f"{self.weight_decay}")
        for key in self._ints:
            r(getattr(self, key) >= 1, f"{key} must be at least 1, got {getattr(self, key)}")
        for key in self._ints0:
            r(getattr(self, key) >= 0, f"{key} must be >= 0, got {getattr(self, key)}")
        r(self.host_scaler_rows is None or self.host_scaler_rows >= 2, f"host_scaler_rows must be at least 2 or "
          f"None, got {self.host_scaler_rows}")
        r(0.0 < self.plateau_factor < 1.0, f"plateau_factor must be in (0, 1), got {self.plateau_factor}")
        r(self.grad_clip is None or self.grad_clip >= 0, f"grad_clip must be positive, or None / 0 for no "
          f"clipping; got {self.grad_clip}")
        r(0.0 < self.pct_start < 1.0, f"pct_start must be in (0, 1), got {self.pct_start}")
        r(np.isfinite(self.asinh_k) and self.asinh_k > 0, f"asinh_k must be positive, got {self.asinh_k}")
        for key in ("vicreg", "vicreg_var", "vicreg_cov", "min_delta"):
            r(np.isfinite(getattr(self, key)) and getattr(self, key) >= 0, f"{key} must be >= 0, got "
              f"{getattr(self, key)}")
        r(0.0 < self.val_fraction < 1.0, f"val_fraction must be in (0, 1), got {self.val_fraction}")
        for key, registry, how in (("input_scaling", SCALERS, "sbikit.scaling.register_scaler"),
                                   ("network", NETWORKS, "sbikit.compress.register_network")):
            value = getattr(self, key)
            if not isinstance(value, str) or value not in registry:
                hint = did_you_mean(value, list(registry)) if isinstance(value, str) else ""
                r(False, f"{key} = {value!r}{hint}; registered: {sorted(registry)} (add one with {how})")


def _check_atoms(atoms, n_theta: int) -> list:
    """``atoms`` as a list of [column, value, half_width], validated against ``n_theta`` columns."""
    out = []
    for atom in ([] if atoms is None else atoms):
        try:
            col, value, half = atom
            ok = int(col) == col and np.isfinite(float(value)) and np.isfinite(float(half))
        except (TypeError, ValueError):
            ok = False
        if not ok:
            raise ValueError(f"atoms must be a list of (column, value, half_width) triples, e.g. [(1, -1.0, 0.1)]; "
                             f"got the entry {atom!r}")
        if not 0 <= int(col) < n_theta:
            raise ValueError(f"atoms: column {int(col)} is out of range for theta with {n_theta} columns")
        if not float(half) > 0:
            raise ValueError(f"atoms: half_width must be positive, got {half!r} for column {int(col)}")
        out.append([int(col), float(value), float(half)])
    return out


class NetCompressor(Compressor):
    """Base class of the network compressors trained on (x, theta) pairs.

    Subclasses define the loss (and optional extra heads that are only needed in training) by
    overriding the hooks :meth:`loss`, :meth:`val_loss`, :meth:`build_heads`, :meth:`drop_heads` and
    :meth:`build_net`. A subclass with settings of its own sets ``config_class`` to a dataclass
    derived from :class:`NetConfig`.

    Args:
        n_out: number of summaries.
        config: :class:`NetConfig` or dict.
        device: torch device for training and evaluation (``"auto"``: a GPU if there is one).
        seed: seed of the initialisation, the minibatches and the automatic validation split.
            The global random state is restored after :meth:`fit`. None: use the caller's global
            state.
        net: expert shortcut, a factory ``(n_in, n_out) -> torch.nn.Module`` used instead of
            ``config.network``. Such a compressor trains and compresses, but cannot be saved; for
            that, add the architecture with :func:`sbikit.compress.register_network` and select
            it with ``config.network``.

    Attributes:
        net: the compression network after :meth:`fit` (None before, and after a failed fit).
        n_in: length of the data vectors it was fitted on.
        history: validation loss per epoch.
        train_history: mean training loss per epoch.
        best_val_loss: the validation loss of the kept weights (None before :meth:`fit`).
        atoms: the atoms of the last :meth:`fit`, as [column, value, half_width] lists.
    """
    kind = "net"
    config_class = NetConfig

    def __init__(self, n_out: int, config=None, device="cpu", seed: Optional[int] = None,
                 net: Optional[Callable] = None):
        if int(n_out) != n_out or n_out < 1:
            raise ValueError(f"n_out must be a positive integer, got {n_out!r}")
        if net is not None and (isinstance(net, nn.Module) or not callable(net)):
            raise TypeError("net must be a factory (n_in, n_out) -> torch.nn.Module, e.g. "
                            "net=lambda n_in, n_out: MyNet(n_in, n_out), not a module instance")
        self.n_out, self.config = int(n_out), self.config_class.make(config)
        self.device, self.seed = resolve_device(device), seed
        self._net_factory = net
        self.net: Optional[nn.Module] = None
        self.n_in: Optional[int] = None
        self.history: list = []
        self.train_history: list = []
        self.best_val_loss: Optional[float] = None
        self.atoms: list = []

    # -- subclass hooks
    def build_net(self, n_in: int) -> nn.Module:
        """The compression network for data vectors of length ``n_in``: the ``net`` factory if one
        was given, else the registered architecture ``config.network``."""
        if self._net_factory is not None:
            net = self._net_factory(n_in, self.n_out)
        else:
            net = NETWORKS[self.config.network](n_in, self.n_out, self.config)
        if not isinstance(net, nn.Module):
            raise TypeError(f"the network factory must return a torch.nn.Module, got {type(net).__name__}")
        return net

    def build_heads(self, n_theta):
        """Create extra modules trained with the network (e.g. the VMIM's density head) and
        return them as a list."""
        return []

    def drop_heads(self):
        """Discard the extra modules after training."""
        pass

    def make_target_scaler(self):
        """The (unfitted) scaler of the training targets; the network is trained on the scaled
        targets. Default :class:`~sbikit.scaling.ZScore`; a subclass whose targets must keep their
        units (e.g. positive variances) returns :class:`~sbikit.scaling.Identity`."""
        return ZScore()

    def loss(self, s, t):
        """Training loss (a scalar tensor) of one minibatch.

        Args:
            s: (B, n_out) tensor, the network output for the batch.
            t: (B, P) tensor of z-scored parameters.
        """
        raise NotImplementedError

    def val_loss(self, s, t):
        """Validation loss as a float, for the tensors ``s`` (network output) and ``t`` (z-scored
        parameters) of the whole validation set (default: the training loss). A training hook;
        it does not take raw arrays."""
        return self.loss(s, t).item()

    # --
    def _scale_in(self, x):
        if isinstance(self.in_scaler, Identity):         # no float64 round trip for unscaled inputs
            return to_tensor(np.ascontiguousarray(x, dtype=np.float32))
        return to_tensor(np.asarray(self.in_scaler(np.asarray(x, dtype=np.float64))), dtype=torch.float32)

    @staticmethod
    def _check_host(x, theta, x_name="x", theta_name="theta", n_x=None, n_theta=None):
        """``x`` as it is (an (N, D) array or lazy array, not copied or scanned) and ``theta`` as a
        validated float64 array, for ``data_location="host"``."""
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        elif not hasattr(x, "shape"):
            x = np.asarray(x)
        n, d = _shape2d(x, x_name)
        theta = as_2d(theta, theta_name, n_theta, what="simulations")
        if n != len(theta):
            raise ValueError(f"{x_name} has {n} rows but {theta_name} has {len(theta)}; they must be the same "
                             "simulations in the same order")
        if n == 0 or d == 0:
            raise ValueError(f"{x_name} is empty (shape {(n, d)})")
        if n_x is not None and d != n_x:
            raise ValueError(f"{x_name} has {d} columns, expected {n_x}")
        check_finite(theta, theta_name)
        return x, theta

    def _schedule(self, opt, total_steps: int):
        """The learning-rate scheduler (stepped once per minibatch), or None for a constant rate."""
        c = self.config
        if c.schedule != "onecycle" or total_steps < 3:
            return None
        pct = max(c.pct_start, 2.0 / total_steps)            # a warm-up of at least one step
        return torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=c.lr, total_steps=total_steps, pct_start=pct,
                                                   anneal_strategy="cos")

    def _finish(self, best_state, heads: bool = True, extra=None, best_heads=None) -> bool:
        """Give the training heads the weights of the best epoch and drop them (if they were
        built), then load the best weights; without any, mark the compressor as unfitted."""
        if best_state is not None and extra and best_heads:
            for module, weights in zip(extra, best_heads):
                module.load_state_dict(weights)
                module.eval()
        if heads:
            self.drop_heads()
        if best_state is None:
            self.net = None
            return False
        self.net.load_state_dict(best_state)
        self.net.eval()
        return True

    def fit(self, x, theta, x_val=None, theta_val=None, atoms: Optional[Sequence] = None, *,
            callback: Optional[Callable] = None, verbose: bool = False) -> float:
        """Train with early stopping on the validation set; the best weights are kept.

        Args:
            x, theta: (N, D) data vectors and (N, P) parameters of the training set (array-likes
                or tensors). With ``config.data_location="host"``, ``x`` (and ``x_val``) may be
                any array or lazy array (:mod:`sbikit.lazy`); it is read one minibatch at a time
                and is not checked for NaN or inf beforehand.
            x_val, theta_val: the same for the validation set. Without one, a random
                ``config.val_fraction`` of the given simulations is held out (drawn with ``seed``).
            atoms: (column, value, half_width) per point mass of the training labels, in raw
                units (see the module docstring). Rows are matched to single precision; an atom
                that matches no training row gives a ``UserWarning``. The automatic hold-out does
                not treat atom rows specially.
            callback: called after every epoch with a dict ``{"epoch" (counted from 0),
                "train_loss", "val_loss", "best" (best validation loss so far), "model" (this
                compressor), "lr" (the learning rate after the epoch)}``; if it returns True,
                training stops and the best weights are kept.
            verbose: log one line per epoch.

        Returns:
            The best validation loss. ``inf`` if no epoch gave a finite one: a ``RuntimeWarning``
            is emitted and the compressor is left unfitted.

        Raises:
            ValueError: for inputs of the wrong shape, different numbers of rows, NaN or inf, or
                invalid ``atoms``.
        """
        c, name = self.config, type(self).__name__
        host = c.data_location == "host"
        check = self._check_host if host else check_pair
        x, theta = check(x, theta)
        if (x_val is None) != (theta_val is None):
            raise ValueError("x_val and theta_val must be given together (or both left out)")
        if x_val is not None:
            x_val, theta_val = check(x_val, theta_val, "x_val", "theta_val", n_x=x.shape[1], n_theta=theta.shape[1])
        else:
            trn, val = holdout_split(len(theta), c.val_fraction, self.seed)
            logger.info(f"{name}: no validation set given, holding out {len(val)} of {len(theta)} simulations "
                        f"(val_fraction = {c.val_fraction})")
            x, x_val = (LazyRows(x, trn), LazyRows(x, val)) if host else (x[trn], x[val])
            theta, theta_val = theta[trn], theta[val]
        atoms = _check_atoms(atoms, theta.shape[1])
        span = np.ptp(theta, axis=0)
        constant = np.flatnonzero(span <= 1e-12 * np.maximum(1.0, np.abs(theta.mean(0))))
        if len(constant):
            warnings.warn(f"{name}: theta column(s) {constant.tolist()} are constant in the training set. They "
                          "carry no information, and a density head can fit them arbitrarily well, which makes "
                          "the loss meaningless; drop them from the labels.", UserWarning, stacklevel=2)
        with seeded(self.seed):
            return self._fit(x, theta, x_val, theta_val, atoms, callback, verbose)

    def _fit(self, x, theta, x_val, theta_val, atoms, callback, verbose) -> float:
        """The training loop of :meth:`fit`, on validated arrays (``x`` float64 in memory, or as
        given with ``data_location="host"``)."""
        c, name, dev = self.config, type(self).__name__, self.device
        host = c.data_location == "host"
        kw = {"k": c.asinh_k} if c.input_scaling == "robust_asinh" else {}
        self.in_scaler = make_scaler(c.input_scaling, **{**kw, **c.input_scaling_kwargs})
        if not host:
            self.in_scaler.fit(x)
        elif not isinstance(self.in_scaler, Identity):
            rows = np.arange(len(x))
            if c.host_scaler_rows is not None and c.host_scaler_rows < len(x):
                rows = np.sort(np.random.default_rng(self.seed).choice(len(x), c.host_scaler_rows, replace=False))
            # a scaler with lazy_fit = True reads the rows itself (e.g. in chunks); the others get them as an array
            lazy_fit = getattr(self.in_scaler, "lazy_fit", False)
            self.in_scaler.fit(LazyRows(x, rows) if lazy_fit else take_rows(x, rows))
        self.t_scaler = self.make_target_scaler().fit(theta)
        xt, xv = (None, None) if host else (self._scale_in(x).to(dev), self._scale_in(x_val).to(dev))
        tt = to_tensor(np.asarray(self.t_scaler(theta)), dtype=torch.float32, device=dev)
        tv = to_tensor(np.asarray(self.t_scaler(theta_val)), dtype=torch.float32, device=dev)
        jitter = []                      # (mask over training rows, column, half width in z-units)
        for col, value, half in atoms:
            mask = theta[:, col].astype(np.float32) == np.float32(value)      # equal to single precision
            if mask.any():
                jitter.append((to_tensor(mask, device=dev), col, float(half / self.t_scaler.std[col])))
            else:
                nearest = float(theta[np.argmin(np.abs(theta[:, col] - value)), col])
                warnings.warn(f"{name}: atoms: no training row has theta[:, {col}] == {value!r} (the closest label "
                              f"is {nearest!r}); this atom is ignored.", UserWarning, stacklevel=3)
        self.atoms = atoms
        self.history, self.train_history, self.best_val_loss = [], [], float("inf")
        self.n_in = int(x.shape[1])
        self.net = None
        net = self.build_net(self.n_in).to(dev).eval()
        probe = self._scale_in(take_rows(x, np.arange(min(2, len(x))))).to(dev) if host else xt[:2]
        with torch.no_grad():
            shape = tuple(net(probe).shape)
        if shape != (len(probe), self.n_out):
            raise ValueError(f"{name}: the network maps {tuple(probe.shape)} to {shape}, expected "
                             f"({len(probe)}, {self.n_out}) = (rows, n_out)")
        n = len(tt)
        bs = min(c.batch_size, n)
        steps = -(-n // bs)
        if steps > 1 and n % bs == 1:    # a last minibatch of one row has no batch statistics: leave it out
            steps -= 1
        pool = ThreadPoolExecutor(c.host_workers) if host and c.host_workers > 0 else None

        def read(rows):
            return self._scale_in(take_rows(x, rows))

        def batches(perm):
            """(row indices on the device, scaled data vectors on the device) for each minibatch of an epoch.
            On the host the rows of a minibatch are read in increasing order, up to host_workers batches ahead."""
            if not host:
                for i in range(steps):
                    idx = perm[i * bs:(i + 1) * bs]
                    yield idx, xt[idx]
                return
            order = perm.cpu().numpy()
            chunks = iter([np.sort(order[i * bs:(i + 1) * bs]) for i in range(steps)])
            if pool is None:
                for rows in chunks:
                    yield to_tensor(rows, device=dev), read(rows).to(dev)
                return
            pending = [(rows, pool.submit(read, rows)) for _, rows in zip(range(c.host_workers + 1), chunks)]
            while pending:
                rows, future = pending.pop(0)
                following = next(chunks, None)
                if following is not None:
                    pending.append((following, pool.submit(read, following)))
                yield to_tensor(rows, device=dev), future.result().to(dev)

        def summaries_val():
            if not host:
                return self.net(xv)
            eb = c.eval_batch_size
            return torch.cat([self.net(self._scale_in(x_val[a:a + eb]).to(dev)) for a in range(0, len(tv), eb)])

        self.net, extra, best, best_state, best_heads, wait = net, None, np.inf, None, None, 0
        try:
            extra = self.build_heads(tt.shape[1])
            modules = [self.net, *extra]
            params = [p for m in modules for p in m.parameters()]
            opt = (torch.optim.Adam if c.optimizer == "adam" else torch.optim.AdamW)(
                params, lr=c.lr, weight_decay=c.weight_decay)
            sched = self._schedule(opt, c.epochs * steps)
            plateau = None
            if c.schedule == "plateau":
                plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=c.plateau_factor,
                                                                     patience=c.plateau_patience)
            for epoch in range(c.epochs):
                for m in modules:
                    m.train()
                perm = torch.randperm(n, device=dev)
                total = torch.zeros((), device=dev)
                for idx, xb in batches(perm):
                    tb = tt[idx]
                    if jitter:
                        tb = tb.clone()
                        for m, col, half in jitter:
                            mb = m[idx]
                            if mb.any():
                                tb[mb, col] += (2 * torch.rand(int(mb.sum()), device=dev) - 1) * half
                    loss = self.loss(self.net(xb), tb)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    if c.grad_clip:
                        nn.utils.clip_grad_norm_(params, c.grad_clip)
                    opt.step()
                    if sched is not None:
                        sched.step()
                    total += loss.detach()
                train = float(total) / steps
                for m in modules:
                    m.eval()
                with torch.no_grad():
                    val = float(self.val_loss(summaries_val(), tv))
                self.history.append(val)
                self.train_history.append(train)
                if plateau is not None and np.isfinite(val):
                    plateau.step(val)
                if np.isfinite(val) and val < best - c.min_delta:
                    best, wait = val, 0
                    best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
                    best_heads = [{k: v.detach().clone() for k, v in m.state_dict().items()} for m in extra]
                else:
                    wait += 1
                if verbose:
                    logger.info(f"{name} epoch {epoch + 1}/{c.epochs}: train {train:.5f}, val {val:.5f}, "
                                f"best {best:.5f}")
                stop = callback is not None and bool(callback({"epoch": epoch, "train_loss": train, "val_loss": val,
                                                               "best": float(best), "model": self,
                                                               "lr": opt.param_groups[0]["lr"]}))
                if not np.isfinite(train):
                    if best_state is not None:
                        warnings.warn(f"{name}: the training loss became non-finite in epoch {epoch + 1}; stopped "
                                      f"and kept the best weights (validation loss {best:.5g}).", RuntimeWarning,
                                      stacklevel=3)
                    break
                if stop or wait >= c.patience:
                    break
        except BaseException:            # also KeyboardInterrupt: keep the best weights so far
            self._finish(best_state, heads=extra is not None, extra=extra, best_heads=best_heads)
            self.best_val_loss = float(best)
            raise
        finally:
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
        self.best_val_loss = float(best)
        if not self._finish(best_state, extra=extra, best_heads=best_heads):
            warnings.warn(f"{name}: no epoch gave a finite validation loss, the compressor is left unfitted. "
                          "Lower lr, set grad_clip, or check the scale of the inputs.", RuntimeWarning, stacklevel=3)
        return float(best)

    def __call__(self, x):
        """Summaries (N, n_out), float32, of the data vectors ``x`` (N, D); a single data vector
        (D,) gives (n_out,). ``x`` may be a lazy array (:mod:`sbikit.lazy`); ``config.eval_batch_size``
        rows are read and compressed at a time.

        Raises:
            NotFittedError: before :meth:`fit`.
            ValueError: if ``x`` does not have the fitted number of columns.
        """
        if self.net is None:
            raise self._not_fitted()
        if (is_lazy(x) or isinstance(x, np.ndarray)) and len(x.shape) == 2:      # read in chunks, no full copy
            single = False
            if _shape2d(x)[1] != self.n_in:
                raise ValueError(f"x has {x.shape[1]} columns, the compressor was fitted on {self.n_in}")
        else:
            x, single = self._batch(x, self.n_in)
        self.net.eval()
        out, eb = [], self.config.eval_batch_size
        with torch.no_grad():
            for i in range(0, max(len(x), 1), eb):
                out.append(self.net(self._scale_in(x[i:i + eb]).to(self.device)).float().cpu())
        s = torch.cat(out).numpy()
        return s[0] if single else s

    def to(self, device):
        """Move the network to ``device``; returns itself."""
        self.device = resolve_device(device)
        if self.net is not None:
            self.net.to(self.device)
        return self

    def state(self):
        """Plain serialisable state (config, weights, scalers, training record).

        Raises:
            NotFittedError: before :meth:`fit`.
            TypeError: if the network came from a ``net=`` factory, which cannot be rebuilt.
        """
        if self.net is None:
            raise self._not_fitted()
        if self._net_factory is not None:
            raise TypeError(f"{type(self).__name__}: a network given as net= cannot be saved. Register the "
                            "architecture with sbikit.compress.register_network(name, factory) and select it "
                            "with config={'network': name} to make the compressor saveable.")
        return {"kind": self.kind, "n_out": self.n_out, "n_in": self.n_in, "config": plain(self.config.to_dict()),
                "net": {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()},
                "in_scaler": plain(self.in_scaler.state()), "t_scaler": plain(self.t_scaler.state()),
                "atoms": [list(a) for a in self.atoms], "seed": plain(self.seed), "history": list(self.history),
                "train_history": list(self.train_history), "best_val_loss": self.best_val_loss}

    @classmethod
    def from_state(cls, state, device="cpu"):
        """Rebuild a fitted compressor from :meth:`state`.

        Raises:
            ValueError: if the state belongs to another kind of compressor, or its network is not
                registered (import the module that registers it first).
        """
        if state.get("kind", cls.kind) != cls.kind:
            raise ValueError(f"{cls.__name__}.from_state: the state is of kind {state['kind']!r}, not {cls.kind!r}; "
                             "sbikit.compress.compressor_from_state picks the class from the state")
        network = state["config"].get("network", "mlp")
        if not isinstance(network, str) or network not in NETWORKS:
            raise ValueError(f"{cls.__name__}.from_state: the network {network!r} of this state is not registered "
                             f"(registered: {sorted(NETWORKS)}). Import the module that adds it with "
                             "sbikit.compress.register_network before loading.")
        try:
            config = cls.config_class.make(state["config"])
        except ValueError as err:        # stored values that fail the checks: the weights are valid all the same
            warnings.warn(f"{cls.__name__}.from_state: the stored config is not valid ({err}); loading it unchecked",
                          UserWarning, stacklevel=2)
            config = cls.config_class.make(None)
            vars(config).update({**state["config"], "widths": tuple(state["config"]["widths"])})
        comp = cls(state["n_out"], config, device, state.get("seed"))
        comp.n_in = int(state["n_in"])
        comp.net = comp.build_net(comp.n_in)
        comp.net.load_state_dict(state["net"])
        comp.net.to(comp.device).eval()
        comp.in_scaler = scaler_from_state(state["in_scaler"])
        comp.t_scaler = scaler_from_state(state["t_scaler"])
        comp.atoms = [list(a) for a in state.get("atoms", [])]
        comp.history = list(state.get("history", []))
        comp.train_history = list(state.get("train_history", []))
        comp.best_val_loss = state.get("best_val_loss")
        return comp

    def __repr__(self):
        network = "custom" if self._net_factory is not None else repr(self.config.network)
        if self.net is None:
            fitted = "unfitted"
        else:
            best = "" if self.best_val_loss is None else f", best_val_loss={self.best_val_loss:.4g}"
            fitted = f"n_in={self.n_in}{best}"
        return f"{type(self).__name__}(n_out={self.n_out}, network={network}, device={self.device!r}, {fitted})"


@register
class MSECompressor(NetCompressor):
    """Regression onto the z-scored parameters with a mean-squared-error loss, so the summaries
    estimate the posterior mean in z-scored units (mean and std of the training parameters);
    :meth:`predict` gives the estimate in parameter units. ``n_out`` must be the number of
    parameters. Arguments as :class:`NetCompressor`."""
    kind = "mse"

    def fit(self, x, theta, x_val=None, theta_val=None, atoms=None, *, callback=None, verbose=False):
        """See :meth:`NetCompressor.fit`."""
        n_theta = as_2d(theta, "theta", what="simulations").shape[1]
        if n_theta != self.n_out:
            raise ValueError(f"MSE compression needs n_out = {n_theta} (the number of parameters), got "
                             f"n_out = {self.n_out}")
        return super().fit(x, theta, x_val, theta_val, atoms, callback=callback, verbose=verbose)

    def loss(self, s, t):
        """Mean squared error."""
        return F.mse_loss(s, t)

    def predict(self, x):
        """The regression output in parameter units: the summaries with the z-scoring of the
        targets undone.

        Args:
            x: (N, D) data vectors, or a single one (D,).

        Returns:
            (N, P) float64 parameter estimates, or (P,) for a single data vector.

        Raises:
            NotFittedError: before :meth:`fit`.
        """
        s = self(x)
        return np.asarray(self.t_scaler.inverse(s.astype(np.float64)))


@register
class VMIMCompressor(NetCompressor):
    """Variational mutual information maximisation (Jeffrey et al. 2021): the net and a density head
    q(theta | s) (``config.vmim_head``) are trained jointly on -log q. With ``config.vicreg > 0`` VICReg's variance and
    covariance terms on the batch summaries are added during training (no invariance term); the
    validation loss stays -log q so trials with different weights remain comparable. Arguments as
    :class:`NetCompressor`; ``n_out`` is free (the number of parameters is a common choice).

    The density head (``config.vmim_head``: an MDN, or a MAF) is a neural posterior estimate.
    It is dropped after training unless ``config.keep_mdn``; :meth:`mdn_sample` and
    :meth:`mdn_log_prob` then evaluate it (for either head; the attribute is ``mdn`` for both).

    Example:
        >>> vmim = VMIMCompressor(n_out=3, config={"widths": (128, 64), "epochs": 100}, device="cuda")
        >>> vmim.fit(x_train, theta_train, x_val, theta_val)
        >>> s = vmim(x)                                   # (N, 3)
    """
    kind = "vmim"

    @staticmethod
    def _make_head(c, n_out, n_theta):
        """The density head q(theta | s) of config ``c``."""
        if c.vmim_head == "maf":
            return MAFHead(n_out, n_theta, c.flow_hidden, c.flow_transforms, c.flow_layers)
        return MDN(n_out, n_theta, c.mdn_hidden, c.components, c.mdn_layers, c.mdn_covariance)

    def build_heads(self, n_theta):
        """The density head q(theta | s) (``config.vmim_head``)."""
        self.n_theta = int(n_theta)
        self.mdn = self._make_head(self.config, self.n_out, n_theta).to(self.device)
        return [self.mdn]

    def drop_heads(self):
        """Discard the density head (only the compression network is kept), unless
        ``config.keep_mdn``."""
        if not self.config.keep_mdn:
            self.__dict__.pop("mdn", None)

    def _finish(self, best_state, heads: bool = True, extra=None, best_heads=None) -> bool:
        fitted = super()._finish(best_state, heads, extra, best_heads)
        if not fitted:
            self.__dict__.pop("mdn", None)
        return fitted

    def to(self, device):
        """Move the network (and a kept density head) to ``device``; returns itself."""
        super().to(device)
        if getattr(self, "mdn", None) is not None:
            self.mdn.to(self.device)
        return self

    def state(self):
        """As :meth:`NetCompressor.state`, plus the density head if it was kept."""
        state = super().state()
        if getattr(self, "mdn", None) is not None:
            state["mdn"] = {k: v.detach().cpu().clone() for k, v in self.mdn.state_dict().items()}
            state["n_theta"] = self.n_theta
        return state

    @classmethod
    def from_state(cls, state, device="cpu"):
        """As :meth:`NetCompressor.from_state`; a saved density head is restored."""
        comp = super().from_state(state, device)
        if state.get("mdn") is not None:
            c = comp.config
            comp.n_theta = int(state["n_theta"])
            comp.mdn = cls._make_head(c, comp.n_out, comp.n_theta)
            comp.mdn.load_state_dict(state["mdn"])
            comp.mdn.to(comp.device).eval()
        return comp

    # -- the density head as a posterior estimate
    def _kept_mdn(self) -> nn.Module:
        if self.net is None:
            raise self._not_fitted()
        if getattr(self, "mdn", None) is None:
            raise RuntimeError("the density head was dropped after training; fit with "
                               "config={'keep_mdn': True} to keep it")
        return self.mdn

    def mdn_log_prob(self, x, theta) -> np.ndarray:
        """log q(theta | x), the density of the density head (MDN or MAF) in parameter units.

        Args:
            x: (N, D) data vectors, or one (D,) vector for all rows of ``theta``.
            theta: (N, P) parameters, or (P,).

        Returns:
            (N,) float64 array.

        Raises:
            RuntimeError: if the density head was not kept (``config.keep_mdn``).
            ValueError: for shapes that do not fit together.
        """
        mdn = self._kept_mdn()
        s = np.atleast_2d(self(x))
        theta = np.atleast_2d(as_numpy(theta))
        if theta.shape[1] != self.n_theta:
            raise ValueError(f"theta has {theta.shape[1]} columns, the compressor was trained on {self.n_theta}")
        if len(s) == 1 and len(theta) > 1:
            s = np.repeat(s, len(theta), axis=0)
        if len(s) != len(theta):
            raise ValueError(f"x has {len(s)} rows but theta has {len(theta)}")
        t = to_tensor(np.asarray(self.t_scaler(theta)), dtype=torch.float32, device=self.device)
        out, eb = [], self.config.eval_batch_size
        with torch.no_grad():
            for i in range(0, len(s), eb):
                out.append(mdn.log_prob(to_tensor(s[i:i + eb], device=self.device), t[i:i + eb]).double().cpu())
        return torch.cat(out).numpy() + np.asarray(self.t_scaler.log_det(theta))

    def mdn_sample(self, x, n_samples: int = 2000, prior=None, seed: Optional[int] = None, *,
                   max_draws: Optional[int] = None, return_acceptance: bool = False):
        """Draws from q(theta | x), the posterior estimate of the density head (MDN or MAF).

        The network is trained on the parameter distribution of the simulations, so this is the
        posterior under that distribution as a prior. With ``prior``, draws outside its support
        (box and constraints) are rejected; its density terms are not applied.

        Args:
            x: (N, D) data vectors, or a single one (D,).
            n_samples: draws per data vector.
            prior: optional :class:`~sbikit.priors.Prior` over the P parameters.
            seed: seed of the draws (None: from torch's global random state).
            max_draws: with ``prior``, give up on a data vector after this many draws (default
                ``100 * n_samples``); its samples are then NaN and a ``RuntimeWarning`` reports it.
            return_acceptance: also return the fraction of draws inside the support, (N,).

        Returns:
            (N, n_samples, P) float64 samples in parameter units ((n_samples, P) for a single
            data vector), and with ``return_acceptance`` the (N,) acceptance fractions.

        Raises:
            RuntimeError: if the density head was not kept (``config.keep_mdn``).
            ValueError: if ``prior`` has another number of parameters.
        """
        mdn = self._kept_mdn()
        s = self(x)
        single = s.ndim == 1
        s = to_tensor(np.atleast_2d(s), device=self.device)
        n, P, dev = int(n_samples), self.n_theta, self.device
        if n < 1:
            raise ValueError(f"n_samples must be at least 1, got {n_samples!r}")
        if prior is not None:
            if prior.ndim != P:
                raise ValueError(f"prior has {prior.ndim} parameters, the compressor was trained on {P}")
            prior = prior.to(dev)
        max_draws = 100 * n if max_draws is None else int(max_draws)
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(torch.randint(2 ** 31 - 1, (1,))) if seed is None else int(seed))
        mean = to_tensor(self.t_scaler.mean, dtype=torch.float64, device=dev)
        std = to_tensor(self.t_scaler.std, dtype=torch.float64, device=dev)

        def draw(rows, m):
            return mdn.sample(s[rows], m, generator=gen).double() * std + mean              # (len(rows), m, P)

        out = torch.full((len(s), n, P), float("nan"), dtype=torch.float64)
        accepted, drawn = np.zeros(len(s)), np.zeros(len(s))
        with torch.no_grad():
            for a in range(0, len(s), 256):
                rows = torch.arange(a, min(a + 256, len(s)), device=dev)
                if prior is None:
                    out[a:a + 256] = draw(rows, n).cpu()
                    continue
                kept = [[] for _ in rows]
                have = np.zeros(len(rows), dtype=np.int64)
                active = np.arange(len(rows))
                while len(active) and drawn[a + active].max() < max_draws:
                    theta = draw(rows[active], n)
                    inside = prior.inside(theta.float())
                    for j, i in enumerate(active):
                        good = theta[j][inside[j]]
                        kept[i].append(good.cpu())
                        have[i] += len(good)
                    drawn[a + active] += n
                    accepted[a + active] = have[active]
                    active = active[have[active] < n]
                for i in range(len(rows)):
                    if have[i] >= n:
                        out[a + i] = torch.cat(kept[i])[:n]
        if prior is None:
            fraction = np.ones(len(s))
        else:
            fraction = accepted / np.maximum(drawn, 1)
            short = int(torch.isnan(out[:, 0, 0]).sum())
            if short:
                warnings.warn(f"mdn_sample: {short} of {len(s)} data vectors have fewer than {n} of {max_draws} draws "
                              f"inside the prior support; their samples are NaN (the MDN posterior lies mostly "
                              f"outside the prior there)", RuntimeWarning, stacklevel=2)
        samples = out.numpy()
        samples = samples[0] if single else samples
        return (samples, fraction) if return_acceptance else samples

    def val_loss(self, s, t):
        """-log q(t | s), without the VICReg terms."""
        return self.mdn.nll(s, t).item()

    def loss(self, s, t):
        """-log q(t | s), plus the VICReg terms in training if ``config.vicreg > 0`` (they need at
        least two rows)."""
        loss = self.mdn.nll(s, t)
        c = self.config
        if c.vicreg > 0 and self.net.training and len(s) > 1:
            std = torch.sqrt(s.var(0) + 1e-4)
            var = F.relu(1.0 - std).mean()
            z = s - s.mean(0)
            cov = (z.T @ z) / (len(s) - 1)
            off = cov - torch.diag(torch.diagonal(cov))
            loss = loss + c.vicreg * (c.vicreg_var * var + c.vicreg_cov * (off ** 2).sum() / s.shape[1])
        return loss
