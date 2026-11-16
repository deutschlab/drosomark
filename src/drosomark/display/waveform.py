"""What the waveform views draw: the point band-pass, per-channel noise and height, the survey
envelope, per-channel clarity, band-energy envelopes and the crest factor of an envelope.

Arrays are `(samples, channels)`. Nothing here decides where a mark goes; every value is a gain
or a summary a person reads.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, hilbert, sosfiltfilt

from drosomark.display.settings import Display, check_rate
from drosomark.readers.base import whole_rate

__all__ = ["MAD_TO_SIGMA", "band_envelope", "band_pass", "clarity", "crest_factor",
           "prominence", "robust_sigma", "survey", "survey_envelope", "y_reference"]

# Scales a median absolute deviation to the standard deviation of Gaussian noise.
MAD_TO_SIGMA = 1.4826


def _two_d(x: np.ndarray, where: str) -> np.ndarray:
    if np.ndim(x) != 2:
        raise ValueError(f"{where} takes (samples, channels); got shape {np.shape(x)}. "
                         "Pass one channel as x[:, None].")
    return x


def band_pass(x: np.ndarray, fs: int, d: Display) -> np.ndarray:
    """The whole clip through the zero-phase Butterworth band-pass of `d`, every channel at once.

    Zero phase, so a peak keeps its sample. The whole clip is filtered, never one view, so a view
    edge is never a filter edge; the clip's ends are padded by even reflection, by at most n - 1
    samples on a clip shorter than the padding. A clip shorter than twice the settling time warns:
    its ends still show the filter's start-up.
    """
    fs = check_rate(fs, d.fs, "band_pass")
    if d.point_band_hz is None:
        raise ValueError("band_pass: these display settings have no band-pass; it is resolved "
                         "only for projects with a point class or survey.band_passed")
    x = np.asarray(x, dtype=np.float64)
    if x.shape[0] < 2 * d.settling_s * fs:
        warnings.warn(f"band_pass: the clip is {x.shape[0] / fs * 1000:.1f} ms long, under twice "
                      f"the band-pass settling time of {d.settling_s * 1000:.1f} ms, so its ends "
                      "show the filter's start-up", UserWarning, stacklevel=2)
    sos = butter(d.butter_n, list(d.point_band_hz), btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=0, padtype="even", padlen=min(d.padlen, x.shape[0] - 1))


def y_reference(x: np.ndarray, percentile: float) -> np.ndarray:
    """Per-channel |x| at `percentile` over the whole clip: a fixed view half-height, so a view of
    noise alone is not stretched to look like an event."""
    return np.percentile(np.abs(x), float(percentile), axis=0)


def robust_sigma(x: np.ndarray, floor: float | None = None) -> np.ndarray:
    """Per-channel robust noise, `MAD_TO_SIGMA` times the median absolute deviation, raised to
    `floor` when given. A constant channel gives 0.

    Integer-coded audio whose noise is under one step has a MAD of 0 and reads as dead. Pass the
    quantisation noise, step / sqrt(12), as `floor` to read it as live.
    """
    med = np.median(x, axis=0)
    sigma = MAD_TO_SIGMA * np.median(np.abs(x - med), axis=0)
    return sigma if floor is None else np.maximum(sigma, float(floor))


def survey_envelope(x: np.ndarray, n_cols: int, clip_sigma: float) -> dict[str, np.ndarray]:
    """Min and max of every channel in each of `n_cols` buckets of whole samples, in units of that
    channel's robust noise and clipped at +-`clip_sigma`.

    Bucket edges are `numpy.linspace(0, n, n_cols + 1)` truncated to whole samples, so every
    sample is in exactly one bucket. Min and max rather than one sample per bucket, so a
    one-sample spike shows. A channel with zero noise is drawn flat and listed in `dead`.
    `clipped` marks the cells beyond the limit; a value exactly at the limit is not clipped.
    """
    _two_d(x, "survey_envelope")
    n = x.shape[0]
    n_cols = int(min(n_cols, n))
    if n_cols < 1:
        raise ValueError(f"survey_envelope needs at least one column, got {n_cols}")
    edges = np.linspace(0, n, n_cols + 1).astype(int)
    sig = robust_sigma(x)
    dead = sig <= 0
    xs = x / np.where(dead, 1.0, sig)
    lo = np.minimum.reduceat(xs, edges[:-1], axis=0)
    hi = np.maximum.reduceat(xs, edges[:-1], axis=0)
    lo[:, dead] = 0.0
    hi[:, dead] = 0.0
    return {"t_start": edges[:-1], "t_stop": edges[1:],
            "lo": np.clip(lo, -clip_sigma, clip_sigma), "hi": np.clip(hi, -clip_sigma, clip_sigma),
            "clipped": (lo < -clip_sigma) | (hi > clip_sigma), "dead": dead}


def survey(x: np.ndarray, fs: int, d: Display) -> dict[str, np.ndarray]:
    """`survey_envelope` of the clip with the settings of `d`, band-passed first when
    `d.survey_band_passed`."""
    check_rate(fs, d.fs, "survey")
    _two_d(x, "survey")
    shown = band_pass(x, fs, d) if d.survey_band_passed else np.asarray(x, dtype=np.float64)
    return survey_envelope(shown, d.survey_columns, d.survey_clip_sigma)


def clarity(x: np.ndarray, lo: int, hi: int, noise: np.ndarray | None = None) -> np.ndarray:
    """Per channel, the largest |x| in samples [lo, hi) over that channel's robust noise.

    `noise` defaults to `robust_sigma(x)` over the whole clip and otherwise holds one value per
    channel. Dividing by each channel's own noise makes channels with different gains comparable.
    A channel with zero noise gives NaN.
    """
    _two_d(x, "clarity")
    if not 0 <= lo < hi <= x.shape[0]:
        raise ValueError(f"clarity: [{lo}, {hi}) is not a non-empty range inside {x.shape[0]} "
                         "samples")
    noise = robust_sigma(x) if noise is None else np.asarray(noise, dtype=np.float64)
    if noise.shape != (x.shape[1],):
        raise ValueError(f"clarity: noise must hold one value per channel, shape ({x.shape[1]},), "
                         f"got {noise.shape}")
    peak = np.abs(x[lo:hi]).max(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(noise > 0, peak / noise, np.nan)


def band_envelope(x: np.ndarray, fs: int, band_hz: tuple[float, float], order: int,
                  smooth_len: int) -> np.ndarray:
    """The energy envelope of `x` in one band, per channel: the signal goes through a zero-phase
    Butterworth band-pass of order `order`, and its Hilbert magnitude is smoothed by a moving
    average `smooth_len` samples wide.

    A pulse train gives an envelope that spikes and falls back between pulses; a sustained tone
    gives one that lifts and stays up.
    """
    fs = whole_rate(fs, "band_envelope")
    x = np.asarray(x, dtype=np.float64)
    lo, hi = band_hz
    if not 0 < lo < hi < fs / 2:
        raise ValueError(f"band_envelope: the band {lo:g}-{hi:g} Hz must lie inside (0, "
                         f"{fs / 2:g}) Hz at {fs} Hz")
    if smooth_len < 1:
        raise ValueError(f"band_envelope: smooth_len must be at least 1, got {smooth_len}")
    sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    env = np.abs(hilbert(sosfiltfilt(sos, x, axis=0), axis=0))
    return uniform_filter1d(env, int(smooth_len), axis=0)


def prominence(envelope: np.ndarray, samples: np.ndarray, half_len: int,
               floor_percentile: float) -> np.ndarray:
    """How far one channel's envelope stands above its own floor at each of `samples`: the
    largest value within `half_len` samples on either side (both ends included), over the
    `floor_percentile` percentile of the whole envelope. NaN for every sample when the envelope
    is empty.

    A low percentile, not the median: in a clip full of song the median is lifted by the song, so
    the marks would read least prominent where the song is densest. A reading aid only: a loud
    transient that is not song reads as high.
    """
    env = np.asarray(envelope, dtype=np.float64)
    if env.ndim != 1:
        raise ValueError(f"prominence takes one channel's envelope, got shape {env.shape}")
    half_len = max(1, int(half_len))
    samples = np.asarray(samples, dtype=np.int64)
    if env.size == 0:
        return np.full(samples.shape, np.nan)
    floor = float(np.percentile(env, float(floor_percentile))) + 1e-12
    out = []
    for n in samples:
        seg = env[max(0, n - half_len):n + half_len + 1]
        out.append(float(seg.max() / floor) if seg.size else float("nan"))
    return np.asarray(out, dtype=np.float64)


def crest_factor(envelope: np.ndarray, fs: int, anchor_s: float,
                 context_s: float) -> tuple[float, float, float]:
    """(max / mean of `envelope`, start s, stop s) over `context_s` centred on `anchor_s`.

    The window is slid back inside the clip at either end and keeps its width when the clip allows,
    so the value does not depend on the zoom. Both end samples are in the window. A transient
    train reads high, a sustained tone near 1. NaN when the window holds no energy or its mean is
    not positive.
    """
    env = np.asarray(envelope, dtype=np.float64)
    fs = whole_rate(fs, "crest_factor")
    if not context_s > 0:
        raise ValueError(f"crest_factor: context_s must be positive, got {context_s!r}")
    dur = env.shape[0] / fs
    c_lo = min(max(0.0, anchor_s - context_s / 2), max(0.0, dur - context_s))
    c_hi = min(dur, c_lo + context_s)
    t = np.arange(env.shape[0]) / fs
    w = env[(t >= c_lo) & (t <= c_hi)]
    if not w.any() or w.mean() <= 0:
        return float("nan"), c_lo, c_hi
    return float(w.max() / w.mean()), c_lo, c_hi
