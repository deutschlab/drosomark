"""The clip reader contract: a file in, `(data, fs)` out.

`data` is finite float64 `(samples, channels)` with each channel's mean removed, and `fs` a
positive whole rate in Hz. With `expected_channels`, any other channel count is refused; without
it, more channels than samples is refused as a likely transposed array. Only WAV integers are
rescaled, to full scale 1.0; other formats keep their stored units.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

Clip = tuple[np.ndarray, int]


def whole_rate(value: object, source: str) -> int:
    """`value` as a positive whole sample rate, or a ValueError naming `source`.

    A fractional rate is refused rather than truncated: marks are stored as sample indices and
    written as index / fs.
    """
    try:
        arr = np.asarray(value)
        if arr.size != 1 or arr.dtype == np.bool_:
            raise ValueError
        rate = float(arr.reshape(()))
    except (TypeError, ValueError):
        raise ValueError(f"{source}: the sample rate must be one number, got {value!r}") from None
    if not np.isfinite(rate) or rate <= 0 or rate != round(rate):
        raise ValueError(f"{source}: the sample rate must be a positive whole number of Hz, "
                         f"got {value!r}")
    return int(round(rate))


def finish_clip(data: object, fs: object, source: str | Path,
                expected_channels: int | None = None) -> Clip:
    """Check a decoded clip and return `(float64 [samples, channels] demeaned, fs)`.

    A one-dimensional array is one channel. Nothing else is done to the samples.
    """
    x = np.asarray(data)
    if not np.issubdtype(x.dtype, np.number):
        raise ValueError(f"{source}: the samples are not numbers (dtype {x.dtype})")
    if np.iscomplexobj(x):
        raise ValueError(f"{source}: the samples are complex, not a recorded waveform")
    x = x.astype(np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2:
        raise ValueError(f"{source}: expected (samples, channels) data, got shape {x.shape}")
    if x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError(f"{source}: the clip holds no samples (shape {x.shape})")
    if expected_channels is not None:
        n = expected_channels
        if not isinstance(n, int | np.integer) or isinstance(n, bool) or n < 1:
            raise ValueError("expected_channels must be a positive whole number or None, "
                             f"got {n!r}")
        n = int(n)
        if x.shape[1] != n:
            hint = ""
            if x.shape[0] == n:
                hint = (" Its first axis has that length, so it may be stored as (channels, "
                        "samples); store it as (samples, channels).")
            raise ValueError(f"{source}: expected (samples, {n}) data, got {x.shape}: "
                             f"{x.shape[1]} channel(s) where this project records {n}.{hint}")
    elif x.shape[1] > x.shape[0]:
        raise ValueError(f"{source}: shape {x.shape} has more channels ({x.shape[1]}) than "
                         f"samples ({x.shape[0]}), so it is most likely stored as (channels, "
                         "samples). Transpose it to (samples, channels), or set channels.count "
                         "if the recording really is that short.")
    if not np.isfinite(x).all():
        raise ValueError(f"{source}: the clip holds non-finite samples")
    rate = whole_rate(fs, str(source))
    return x - x.mean(axis=0), rate


class ClipReader(ABC):
    """One file format. Subclasses implement `read_raw`; `read` applies the shared checks."""

    #: Lower-case file suffixes, with the dot, that this reader handles by default.
    extensions: tuple[str, ...] = ()

    @abstractmethod
    def read_raw(self, path: Path) -> tuple[np.ndarray, object]:
        """The samples as stored, `(samples, channels)` or one-dimensional, and the sample rate."""

    def read(self, path: str | Path, expected_channels: int | None = None) -> Clip:
        """`(data, fs)` from `path`, checked by `finish_clip`."""
        path = Path(path)
        data, fs = self.read_raw(path)
        return finish_clip(data, fs, path, expected_channels)


class FunctionReader(ClipReader):
    """Wraps a plain function `path -> (data, fs)` so it gets the shared checks."""

    def __init__(self, fn, extensions: tuple[str, ...] = ()) -> None:
        if not callable(fn):
            raise TypeError(f"a reader must be a ClipReader or a function, got {fn!r}")
        self._fn = fn
        self.extensions = tuple(extensions)

    def read_raw(self, path: Path) -> tuple[np.ndarray, object]:
        out = self._fn(path)
        if not (isinstance(out, tuple) and len(out) == 2):
            raise TypeError(f"{path}: a reader function must return (data, fs), got {type(out)}")
        return out
