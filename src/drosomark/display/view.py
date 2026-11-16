"""The marking view's geometry in samples: where a view sits, how it steps, what it draws and
how much of the clip has been seen.

A view is the half-open sample range [lo, hi). Views keep their width at the clip's edges by
sliding back inside, so a pixel is the same length of time everywhere in the clip.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["click_columns", "context_bounds", "coverage", "step_centre", "trace_frame",
           "window_bounds"]


def window_bounds(centre_s: float, span_s: float, n: int, fs: int) -> tuple[int, int]:
    """[lo, hi) of a view `span_s` wide centred on `centre_s`, slid back inside a clip of `n`
    samples. The width is `round(span_s * fs)`, at least one sample and at most the clip."""
    width = max(1, min(round(span_s * fs), n))
    lo = round(centre_s * fs) - width // 2
    lo = min(max(lo, 0), n - width)
    return lo, lo + width


def step_centre(lo: int, hi: int, n: int, fs: int, direction: int) -> float:
    """The centre, in seconds, of the view one drawn width along (`direction` +1 or -1).

    The step is the drawn width in samples, not the nominal span, so stepping through the clip
    shows every sample.
    """
    if direction not in (-1, 1):
        raise ValueError(f"step_centre: direction must be -1 or +1, got {direction!r}")
    width = hi - lo
    new_lo = min(max(lo + direction * width, 0), n - width)
    return (new_lo + width // 2) / fs


def context_bounds(lo: int, hi: int, n: int, min_len: int) -> tuple[int, int]:
    """[a, b) of at least `min_len` samples centred on the view [lo, hi), slid back inside the
    clip like `window_bounds`, so the context at a clip edge keeps its length."""
    length = min(max(hi - lo, min_len), n)
    a = (lo + hi) // 2 - length // 2
    a = min(max(a, 0), n - length)
    return a, a + length


def click_columns(lo: int, hi: int, fs: int) -> pd.DataFrame:
    """One clickable column per sample of the view, centred on the sample: [n - 0.5, n + 0.5) / fs.

    The trace draws sample n at n / fs, so a click on a drawn peak lands on that sample.
    """
    n = np.arange(lo, hi)
    return pd.DataFrame({"n": n, "t": (n - 0.5) / fs, "t2": (n + 0.5) / fs})


def trace_frame(x: np.ndarray, fs: int, lo: int, hi: int,
                max_raw: int) -> tuple[pd.DataFrame, bool]:
    """The samples [lo, hi) of every channel as rows `t, lo, hi, ch`, and whether they are raw.

    Up to `max_raw` samples, each sample is one row with lo == hi. Beyond that the view is split
    into `max_raw // 2` buckets at `numpy.linspace(0, hi - lo, max_raw // 2 + 1)` truncated to
    whole samples, and each row is one bucket's min and max, timed at the bucket's centre. A
    min/max envelope cannot alias: a spike or a tone too fast for the pixel grid still fills its
    bucket to its full height. Buckets cover only the view.
    """
    if np.ndim(x) != 2:
        raise ValueError(f"trace_frame takes (samples, channels); got shape {np.shape(x)}. "
                         "Pass one channel as x[:, None].")
    n_samples, n_ch = x.shape
    if not 0 <= lo < hi <= n_samples:
        raise ValueError(f"trace_frame: [{lo}, {hi}) is not a non-empty view inside {n_samples} "
                         "samples")
    if max_raw < 2:
        raise ValueError(f"trace_frame: max_raw must be at least 2, got {max_raw}")
    if hi - lo <= max_raw:
        idx = np.arange(lo, hi)
        t, lo_v, hi_v = idx / fs, x[lo:hi], x[lo:hi]
    else:
        edges = np.linspace(0, hi - lo, max_raw // 2 + 1).astype(int)
        seg = x[lo:hi]
        t = (lo + (edges[:-1] + edges[1:] - 1) / 2) / fs
        lo_v = np.minimum.reduceat(seg, edges[:-1], axis=0)
        hi_v = np.maximum.reduceat(seg, edges[:-1], axis=0)
    rows = len(t)
    frame = pd.DataFrame({"t": np.tile(t, n_ch), "lo": lo_v.T.ravel(), "hi": hi_v.T.ravel(),
                          "ch": np.repeat(np.arange(n_ch), rows)})
    return frame, hi - lo <= max_raw


def coverage(mask: np.ndarray, lo: int, hi: int) -> float:
    """Mark samples [lo, hi) as seen in `mask`, in place, and return the share of the clip seen."""
    mask[lo:hi] = True
    return float(mask.mean())
