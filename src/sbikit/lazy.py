"""Data vectors that stay on disk (or wherever they are) until rows are read.

A *lazy array* is any object with a 2D ``shape`` (N, D) and numpy-style row indexing that returns
arrays: ``np.memmap`` (``np.load(path, mmap_mode="r")``), an h5py or zarr dataset, or the two views
of this module. They are accepted where the data need not be in memory at once:
``Dataset(..., lazy=True)``, the network compressors with ``NetConfig(data_location="host")`` and
every compressor call (which reads ``eval_batch_size`` rows at a time).

  * :class:`LazyRows`     a subset of the rows of an array, in any order
  * :class:`LazyColumns`  several row-aligned arrays side by side (e.g. statistics in separate files)

``np.asarray(view)`` reads everything, so functions that need the whole array still work.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

__all__ = ["LazyRows", "LazyColumns", "is_lazy", "take_rows"]


def is_lazy(x) -> bool:
    """True for an object that is read on access: it has a ``shape`` and is neither an in-memory
    numpy array nor a tensor (a ``np.memmap`` counts as lazy)."""
    if isinstance(x, torch.Tensor) or not hasattr(x, "shape"):
        return False
    return isinstance(x, np.memmap) or not isinstance(x, np.ndarray)


def _shape2d(x, name: str = "x") -> tuple:
    shape = tuple(int(n) for n in x.shape)
    if len(shape) != 2:
        raise ValueError(f"{name} must be 2D (N rows x D columns), got shape {shape}")
    return shape


def take_rows(x, rows) -> np.ndarray:
    """Rows ``rows`` (an integer array, in any order, without repeats) of ``x`` as an array.

    The rows are read in increasing order, which is what h5py requires and what disks like, and
    returned in the order asked for.
    """
    rows = np.asarray(rows, dtype=np.int64)
    if isinstance(x, np.ndarray) and not isinstance(x, np.memmap):
        return x[rows]
    if len(rows) > 1 and np.any(rows[1:] < rows[:-1]):
        order = np.argsort(rows, kind="stable")
        out = np.asarray(x[rows[order]])
        back = np.empty_like(order)
        back[order] = np.arange(len(order))
        return out[back]
    return np.asarray(x[rows])


def _row_key(key, n: int) -> np.ndarray:
    """A row index (slice, integer array, boolean mask or int) as an int64 array of row numbers."""
    if isinstance(key, tuple):
        raise IndexError("lazy arrays are indexed by rows only: use view[rows] and index the columns of the result")
    if isinstance(key, slice):
        return np.arange(n, dtype=np.int64)[key]
    if isinstance(key, torch.Tensor):
        key = key.detach().cpu().numpy()
    key = np.asarray(key)
    if key.dtype == bool:
        if key.shape != (n,):
            raise IndexError(f"boolean row mask of shape {key.shape} for {n} rows")
        return np.flatnonzero(key)
    if key.dtype.kind not in "iu":
        raise IndexError(f"rows must be integers, a slice or a boolean mask, got dtype {key.dtype}")
    key = key.astype(np.int64)
    if key.size and (key.min() < -n or key.max() >= n):
        raise IndexError(f"row index out of range for {n} rows")
    return np.where(key < 0, key + n, key)


class _Lazy:
    shape: tuple

    def __len__(self) -> int:
        return self.shape[0]

    @property
    def ndim(self) -> int:
        return 2

    def __array__(self, dtype=None, copy=None):
        out = self[np.arange(len(self))]
        return out if dtype is None else out.astype(dtype, copy=False)

    def __getitem__(self, key):
        rows = _row_key(key, len(self))
        out = self._read(rows.reshape(-1))
        return out[0] if rows.ndim == 0 else out


class LazyRows(_Lazy):
    """The rows ``rows`` of ``x``, read when they are indexed.

    Args:
        x: an (N, D) array or lazy array.
        rows: integer indices or a boolean mask over the rows of ``x``.

    Example:
        >>> x = np.load("data_vectors.npy", mmap_mode="r")
        >>> train = LazyRows(x, train_index)          # nothing is read
        >>> train[:64].shape                          # reads 64 rows
        (64, D)
    """

    def __init__(self, x, rows):
        n, d = _shape2d(x)
        rows = _row_key(rows, n).reshape(-1)
        if isinstance(x, LazyRows):                    # a view of a view reads from the base
            x, rows = x.base, x.rows[rows]
        self.base, self.rows = x, rows
        self.shape = (len(rows), d)
        self.dtype = getattr(x, "dtype", np.dtype(np.float32))

    def _read(self, rows):
        return take_rows(self.base, self.rows[rows])

    def __repr__(self):
        return f"LazyRows({self.shape[0]} of {_shape2d(self.base)[0]} rows, {self.shape[1]} columns)"


class LazyColumns(_Lazy):
    """Row-aligned arrays side by side, as one (N, sum of D_i) array that is read on access.

    Args:
        parts: arrays or lazy arrays with the same number of rows; 1D arrays count as one column.

    Example:
        >>> x = LazyColumns([np.load("stat_a.npy", mmap_mode="r"), np.load("stat_b.npy", mmap_mode="r")])
        >>> x[[3, 1]]                                  # rows 3 and 1 of both files, concatenated
    """

    def __init__(self, parts: Sequence):
        parts = [p[:, None] if len(p.shape) == 1 else p for p in parts]
        if not parts:
            raise ValueError("LazyColumns needs at least one array")
        shapes = [_shape2d(p, f"parts[{i}]") for i, p in enumerate(parts)]
        if len({s[0] for s in shapes}) != 1:
            raise ValueError(f"all parts must have the same number of rows, got {[s[0] for s in shapes]}")
        self.parts = parts
        self.widths = [s[1] for s in shapes]
        self.shape = (shapes[0][0], sum(self.widths))
        self.dtype = np.result_type(*[getattr(p, "dtype", np.float32) for p in parts])

    def _read(self, rows):
        return np.concatenate([np.asarray(take_rows(p, rows), dtype=self.dtype) for p in self.parts], axis=1)

    def __repr__(self):
        return f"LazyColumns({self.shape[0]} rows, columns {' + '.join(map(str, self.widths))})"
