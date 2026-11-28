"""Spectrogram panels: one transform per channel over the whole clip, a fixed colour scale and the
cells of one view.

The transform runs over the whole channel and is sliced per view, so the edge columns of a
short-time transform sit at the clip's two ends and do not follow the scroll.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import fft as sp_fft
from scipy.signal import get_window

from drosomark.display.settings import SpectrogramSettings, check_rate

__all__ = ["DB_FLOOR_POWER", "clip_spectrogram", "colour_limits", "frequency_edges",
           "pool_columns", "row_floor", "spectrogram_cells"]

# Added to the power before taking dB, so an exactly silent cell is finite.
DB_FLOOR_POWER = 1e-30
# Window samples transformed at once. Bounds the working memory to a few times this many values,
# whatever the clip length and rate.
CHUNK_SAMPLES = 1 << 20


def clip_spectrogram(xc: np.ndarray, fs: int,
                     panel: SpectrogramSettings) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(times s, freqs Hz, power dB) of one whole channel, rows cut to the panel's bins.

    The values are those of `scipy.signal.spectrogram` with a Hann window, no detrending and
    one-sided power spectral density scaling. Columns are transformed a chunk at a time and only
    the panel's rows are kept, so memory does not grow with the rate. Times are window centres, as
    scipy gives them. The periodic Hann window over samples s to s + nperseg - 1 peaks at sample
    s + nperseg / 2, which is its centre. The panel starts and ends half a window inside the clip.
    """
    fs = check_rate(fs, panel.fs, "clip_spectrogram")
    xc = np.asarray(xc, dtype=np.float64)
    if xc.ndim != 1:
        raise ValueError(f"clip_spectrogram takes one channel, got shape {xc.shape}")
    nperseg, step = panel.nperseg, panel.nperseg - panel.noverlap
    if xc.shape[0] < nperseg:
        raise ValueError(f"clip_spectrogram: the clip is {xc.shape[0]} samples, shorter than the "
                         f"{nperseg}-sample window")
    win = get_window("hann", nperseg)
    scale = 1.0 / (fs * (win * win).sum())
    k_lo, k_hi = panel.rows
    k = np.arange(k_lo, k_hi + 1)
    # One-sided density: every bin but DC and an even window's Nyquist bin counts twice.
    doubled = (k != 0) & ~((nperseg % 2 == 0) & (k == nperseg // 2))
    frames = np.lib.stride_tricks.sliding_window_view(xc, nperseg)[::step]
    n_cols = frames.shape[0]
    db = np.empty((k.size, n_cols))
    chunk = max(1, CHUNK_SAMPLES // nperseg)
    for c0 in range(0, n_cols, chunk):
        spec = sp_fft.rfft(win * frames[c0:c0 + chunk], n=nperseg)[:, k_lo:k_hi + 1]
        power = np.conjugate(spec) * spec
        power *= scale
        power[:, doubled] *= 2
        db[:, c0:c0 + chunk] = 10.0 * np.log10(power.real.T + DB_FLOOR_POWER)
    t = (np.arange(n_cols) * step + nperseg / 2) / float(fs)
    f = sp_fft.rfftfreq(nperseg, 1 / fs)[k_lo:k_hi + 1]
    return t, f, db


def colour_limits(db: np.ndarray, span_db: float, below_median_db: float) -> tuple[float, float]:
    """(bottom, top) of a colour scale `span_db` wide whose bottom sits `below_median_db` under the
    median of `db`. The scale follows each clip's own median, so a shade means the same dB above
    that clip's floor on every clip."""
    floor = float(np.median(db)) - float(below_median_db)
    return floor, floor + float(span_db)


def row_floor(db: np.ndarray, percentile: float) -> np.ndarray:
    """`db` with each row's `percentile` taken away, so each frequency is read against its own
    floor: a steady line sits at zero and a bout on it rises."""
    return db - np.percentile(db, float(percentile), axis=1, keepdims=True)


def pool_columns(t: np.ndarray, db: np.ndarray, n_max: int) -> tuple[np.ndarray, np.ndarray,
                                                                       np.ndarray]:
    """(centre times, half-widths in s, dB) with the columns max-pooled into at most `n_max`
    blocks of whole columns, so a short loud event keeps its level however long the view. A
    block is timed at the middle of its first and last column; `t` must be evenly spaced."""
    n = t.size
    hop = float(t[1] - t[0]) if n > 1 else 0.0
    if n <= n_max:
        return t, np.full(n, hop / 2), db
    edges = np.linspace(0, n, int(n_max) + 1).astype(int)
    first, last = edges[:-1], edges[1:] - 1
    return ((t[first] + t[last]) / 2, (t[last] - t[first] + hop) / 2,
            np.maximum.reduceat(db, first, axis=1))


def frequency_edges(f: np.ndarray, panel: SpectrogramSettings) -> tuple[float, float]:
    """The panel's frequency extent: half a bin below the first row to half a bin above the last."""
    half = panel.bin_hz / 2
    return float(f[0] - half), float(f[-1] + half)


def spectrogram_cells(t: np.ndarray, f: np.ndarray, db: np.ndarray, panel: SpectrogramSettings,
                      lo_s: float, hi_s: float, limits: tuple[float, float],
                      max_cells: int | None = None) -> pd.DataFrame:
    """The cells overlapping [lo_s, hi_s) as rectangles `t0, t1, f0, f1, hz, db`.

    Each column spans one hop centred on its time, cut to the view; each row spans one bin. `db`
    is the level above the bottom of `limits`, clipped to the scale. With `max_cells`, a view
    holding more cells has its columns max-pooled by `pool_columns` until it fits.
    """
    hop, half = panel.hop_s, panel.bin_hz / 2
    keep = (t + hop / 2 > lo_s) & (t - hop / 2 < hi_s)
    tk, hw, dk = t[keep], np.full(int(keep.sum()), hop / 2), db[:, keep]
    if max_cells is not None and tk.size * f.size > max_cells:
        tk, hw, dk = pool_columns(tk, dk, max(1, int(max_cells) // max(1, f.size)))
    bottom, top = limits
    tt, ff = np.meshgrid(tk, f)
    hh = np.broadcast_to(hw, tt.shape)
    return pd.DataFrame({"t0": np.clip((tt - hh).ravel(), lo_s, hi_s),
                         "t1": np.clip((tt + hh).ravel(), lo_s, hi_s),
                         "f0": (ff - half).ravel(), "f1": (ff + half).ravel(), "hz": ff.ravel(),
                         "db": np.clip(dk.ravel() - bottom, 0.0, top - bottom)})
