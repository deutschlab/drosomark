"""The clip reader contract: a file in, `(data, fs)` out.

`data` is float64 with shape `(samples, channels)`, every sample finite, each channel's mean
over the whole clip removed. `fs` is the sample rate in Hz, a positive whole number. The channel
count is read from the data. A caller that knows how many channels its rig records passes
`expected_channels`, and a clip with any other count is refused rather than drawn with channels
missing or misnamed. Without it, an array with more channels than samples is refused: it is far
more likely a `(channels, samples)` array stored the other way round than a real recording.

The values are kept in the units the format stores. Only the WAV reader rescales: WAV integer
samples are mapped to full scale 1.0, so an int16 and a float WAV of one recording read alike.
`.npz`, `.npy` and HDF5 samples come back as stored (volts, counts, or whatever the rig wrote).

A reader only has to say how its format stores the samples and the rate (`read_raw`). The checks and
the mean removal are shared, so every format is held to the same rules.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

Clip = tuple[np.ndarray, int]


def whole_rate(value: object, source: str) -> int:
    """`value` as a positive whole sample rate, or a ValueError naming `source`.

    A rate such as 10000.5 is refused rather than truncated: every mark is stored as a sample
    index and written as index / fs, so a rate off by a fraction moves every mark.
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
    """Check a decoded clip and return it as `(float64 [samples, channels] demeaned, fs)`.

    A one-dimensional array is one channel. The clip is one contiguous segment, so removing each
    channel's mean over the whole clip is exact; nothing else is done to the samples.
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
