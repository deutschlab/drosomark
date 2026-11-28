"""What the waveform views draw: the point band-pass, per-channel noise and height, the survey
envelope, per-channel clarity and its noise-only reference, band-energy envelopes and the crest
factor of an envelope.

Arrays are `(samples, channels)`. Nothing here decides where a mark goes; every value is a gain
or a summary a person reads.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.special import ndtr, ndtri

from drosomark.display.settings import Display, check_rate, filter_settling_s
from drosomark.readers.base import whole_rate

__all__ = ["MAD_TO_SIGMA", "CrestReading", "band_envelope", "band_filter", "band_pass",
           "clarity", "clarity_null", "clarity_tail", "constant_runs", "crest_factor",
           "crest_null", "crest_reading", "crest_window",
           "level_over_floor", "own_clarity_null", "prominence", "robust_sigma", "survey",
           "survey_envelope", "y_reference"]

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
    edge is never a filter edge. The clip's ends are padded by even reflection (at most n - 1
    samples when the clip is shorter than the padding). The padding shortens the filter's start-up
    at each end but does not remove it, so the first and last settling time are shaded in the
    view.
    A clip shorter than twice the settling time warns: start-up reaches across most of it.
    """
    fs = check_rate(fs, d.fs, "band_pass")
    if d.point_band_hz is None:
        raise ValueError("band_pass: these display settings have no band-pass; it is resolved "
                         "only for projects with a point class or survey.band_passed")
    x = np.asarray(x, dtype=np.float64)
    if x.shape[0] < 2 * d.settling_s * fs:
        warnings.warn(f"band_pass: the clip is {x.shape[0] / fs * 1000:.1f} ms long, under twice "
                      f"the band-pass settling time of {d.settling_s * 1000:.1f} ms, so the "
                      "filter's start-up reaches across most of it",
                      UserWarning, stacklevel=2)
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


def band_filter(x: np.ndarray, fs: int, band_hz: tuple[float, float], order: int) -> np.ndarray:
    """`x` through a zero-phase Butterworth band-pass of `band_hz` and order `order`, per channel.

    The ends are padded by even reflection for the filter's settling time (`filter_settling_s`),
    at most n - 1 samples, as `band_pass` pads.
    """
    fs = whole_rate(fs, "band_filter")
    x = np.asarray(x, dtype=np.float64)
    lo, hi = band_hz
    if not 0 < lo < hi < fs / 2:
        raise ValueError(f"band_filter: the band {lo:g}-{hi:g} Hz must lie inside (0, "
                         f"{fs / 2:g}) Hz at {fs} Hz")
    pad = min(math.ceil(filter_settling_s((lo, hi), order, fs) * fs), x.shape[0] - 1)
    sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=0, padtype="even", padlen=pad)


def band_envelope(x: np.ndarray, fs: int, band_hz: tuple[float, float], order: int,
                  smooth_len: int) -> np.ndarray:
    """The energy envelope of `x` in one band, per channel: `band_filter`, then the Hilbert
    magnitude smoothed by a centred moving average `smooth_len` samples wide, one wider when
    `smooth_len` is even so the average stays centred on its sample.

    A pulse train gives an envelope that spikes and falls back between pulses; a sustained tone
    gives one that lifts and stays up.
    """
    fs = whole_rate(fs, "band_envelope")
    lo, hi = band_hz
    if not 0 < lo < hi < fs / 2:
        raise ValueError(f"band_envelope: the band {lo:g}-{hi:g} Hz must lie inside (0, "
                         f"{fs / 2:g}) Hz at {fs} Hz")
    if smooth_len < 1:
        raise ValueError(f"band_envelope: smooth_len must be at least 1, got {smooth_len}")
    env = np.abs(hilbert(band_filter(x, fs, band_hz, order), axis=0))
    return uniform_filter1d(env, int(smooth_len) | 1, axis=0)


def _band_moments(band_hz: tuple[float, float]) -> tuple[float, float]:
    """(rms frequency, spread about the centre) of noise flat over `band_hz`, in Hz."""
    lo, hi = float(band_hz[0]), float(band_hz[1])
    return math.sqrt((hi ** 3 - lo ** 3) / (3 * (hi - lo))), (hi - lo) / math.sqrt(12)


def _solve(log_p, target: float) -> float:
    """The u in [0, 40] where the increasing `log_p(u)` reaches `target`, by bisection."""
    lo, hi = 0.0, 40.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if log_p(mid) < target else (lo, mid)
    return (lo + hi) / 2


def clarity_null(n_samples: int, fs: int, band_hz: tuple[float, float] | None,
                 quantile: float = 0.5) -> float:
    """The clarity that Gaussian noise alone stays under at `quantile` in a view of `n_samples`.

    On a raw trace every sample is independent, so (2 Phi(u) - 1)^n = quantile. A band-passed
    trace is continuous, and its largest |x| is set by how often it rises over u. Two counts bound
    it: crossings of +-u at twice the band's rms frequency (Rice), and rises of its envelope,
    which |x| never exceeds, at sqrt(2 pi) u times the band's spread about its centre. The smaller
    u is used: Rice fits a wide band, the envelope a narrow one. Clarity grows with the view
    width, so a reading is compared with this value, not with a fixed number.
    """
    fs = whole_rate(fs, "clarity_null")
    q = math.log(float(quantile))
    n = max(1, int(n_samples))
    if band_hz is None:
        return float(ndtri((1.0 + float(quantile) ** (1.0 / n)) / 2.0))
    rms, spread = _band_moments(band_hz)
    t = n / fs

    def rice(u: float) -> float:
        return math.log(max(2 * ndtr(u) - 1, 1e-300)) - 2 * rms * t * math.exp(-u * u / 2)

    def envelope(u: float) -> float:
        e = math.exp(-u * u / 2)
        return (math.log(max(1 - e, 1e-300))
                - math.sqrt(2 * math.pi) * spread * t * u * e)

    return min(_solve(rice, q), _solve(envelope, q))


def _independent(n_samples: int, fs: int, band_hz: tuple[float, float] | None,
                 quantile: float) -> float:
    """How many independent samples give the same maximum as a view of `n_samples`: n with
    (2 Phi(u) - 1)^n = quantile at the `clarity_null` u."""
    u = clarity_null(n_samples, fs, band_hz, quantile)
    return max(1.0, math.log(float(quantile)) / math.log(2 * ndtr(u) - 1))


def clarity_tail(x: np.ndarray, noise: np.ndarray, frac: float) -> list[np.ndarray]:
    """Per channel, the largest `frac` of |x| / noise over the clip, sorted. Enough to read the
    channel's own noise-alone clarity with `own_clarity_null`; an empty array for a channel with
    no noise."""
    _two_d(x, "clarity_tail")
    k = max(1, math.ceil(float(frac) * x.shape[0]))
    out = []
    for ch in range(x.shape[1]):
        if not noise[ch] > 0:
            out.append(np.empty(0))
            continue
        r = np.abs(x[:, ch]) / noise[ch]
        out.append(np.sort(np.partition(r, len(r) - k)[len(r) - k:]))
    return out


def own_clarity_null(tail: np.ndarray, n_total: int, n_samples: int, fs: int,
                     band_hz: tuple[float, float] | None, quantile: float = 0.5,
                     min_count: int = 20) -> float:
    """The clarity that a view of `n_samples` of this channel's own noise stays under at `quantile`.

    It is the quantile^(1/n) point of the channel's |x| / sigma over the whole clip, with n the
    view's independent samples. The Gaussian `clarity_null` sits at the same point of Gaussian
    noise. A steady line in the band squeezes the channel's distribution, so its noise alone reads
    under the Gaussian figure. Song lifts its top, so the value is never above the Gaussian
    figure. The Gaussian figure is also returned when fewer than `min_count` samples of the clip
    lie above the point (as in a view of most of the clip, where the clip cannot tell its noise
    from the view's own peak), or when `tail` is too short to reach it.
    """
    gauss = clarity_null(n_samples, fs, band_hz, quantile)
    n = _independent(n_samples, fs, band_hz, quantile)
    k = math.ceil((1.0 - float(quantile) ** (1.0 / n)) * int(n_total))
    if not max(1, int(min_count)) <= k <= len(tail):
        return gauss
    return float(min(gauss, tail[len(tail) - k]))


def level_over_floor(envelope: np.ndarray, fs: int, a_s: float, b_s: float,
                     floor_percentile: float) -> float:
    """The mean of `envelope` over [a_s, b_s] (both end samples in) over its
    `floor_percentile` percentile across the whole clip. NaN when the floor is not positive."""
    env = np.asarray(envelope, dtype=np.float64)
    fs = whole_rate(fs, "level_over_floor")
    floor = float(np.percentile(env, float(floor_percentile))) if env.size else 0.0
    t = np.arange(env.shape[0]) / fs
    w = env[(t >= a_s) & (t <= b_s)]
    if not floor > 0 or not w.size:
        return float("nan")
    return float(w.mean() / floor)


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


def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(starts, stops) of the True runs of a 1-D mask; stop is exclusive."""
    d = np.diff(np.r_[0, np.asarray(mask, dtype=np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def constant_runs(x: np.ndarray, min_len: int, reach: int = 0) -> np.ndarray:
    """Where 1-D `x` holds one value for `min_len` or more samples in a row, widened by `reach`
    samples each side.

    A dropout is such a run: zeros as recorded, a constant once the reader takes the channel's
    mean away. Two or three equal samples in a row are common in quiet integer audio, so only a
    run of at least `min_len` counts.
    """
    x = np.asarray(x)
    if x.ndim != 1:
        raise ValueError(f"constant_runs takes one channel, got shape {x.shape}")
    if min_len < 2:
        raise ValueError(f"constant_runs: min_len must be at least 2 samples, got {min_len}")
    out = np.zeros(len(x), dtype=bool)
    if len(x) < 2:
        return out
    reach = max(0, int(reach))
    for i, j in zip(*_runs(x[1:] == x[:-1]), strict=True):
        # Equal neighbours i..j-1 in the diff mean samples i..j hold one value.
        if j - i + 1 >= min_len:
            out[max(0, i - reach):j + 1 + reach] = True
    return out


def crest_window(n: int, fs: int, view_s: tuple[float, float], context_s: float,
                 span_s: tuple[float, float] | None = None, min_s: float = 0.0,
                 edge_trim_s: float = 0.0) -> tuple[float, float]:
    """(start s, stop s) the crest factor is read over: an interval mark's own span less
    `edge_trim_s` at each end, widened to `min_s` when shorter, or else `context_s` centred on the
    view. The window is slid back inside the clip and keeps its width when the clip allows.

    The trim keeps out a tone's onset and offset, which ring in the point band as a transient.
    """
    if not context_s > 0:
        raise ValueError(f"crest_window: context_s must be positive, got {context_s!r}")
    dur = n / whole_rate(fs, "crest_window")
    if span_s is None:
        centre, width = (view_s[0] + view_s[1]) / 2, float(context_s)
    else:
        inner = span_s[1] - span_s[0] - 2 * float(edge_trim_s)
        centre, width = (span_s[0] + span_s[1]) / 2, max(inner, float(min_s))
    lo = min(max(0.0, centre - width / 2), max(0.0, dur - width))
    return lo, min(dur, lo + width)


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
    c_lo, c_hi = crest_window(env.shape[0], fs, (anchor_s, anchor_s), context_s)
    t = np.arange(env.shape[0]) / fs
    w = env[(t >= c_lo) & (t <= c_hi)]
    if not w.any() or w.mean() <= 0:
        return float("nan"), c_lo, c_hi
    return float(w.max() / w.mean()), c_lo, c_hi


# The noise the crest null is drawn from is seeded, so a clip reads the same in every session.
NULL_SEED = 0


@lru_cache(maxsize=8)
def _null_envelope(fs: int, band_hz: tuple[float, float], order: int, smooth_len: int,
                   n: int) -> np.ndarray:
    x = np.random.default_rng(NULL_SEED).standard_normal((n, 1))
    out = band_envelope(x, fs, band_hz, order, smooth_len)[:, 0]
    out.setflags(write=False)
    return out


def crest_null(fs: int, band_hz: tuple[float, float], order: int, smooth_len: int,
               window_s: float, floor_percentile: float, quantile: float,
               sim_s: float) -> tuple[float, float]:
    """(crest, peak over floor) that white Gaussian noise alone stays under at `quantile`, in
    windows of `window_s` of its band envelope.

    Read off `sim_s` of seeded noise through the same envelope, every eighth of a window. Noise
    alone crests higher in a longer window, so a reading is compared with the null of its own
    window. A steady line in the band crests lower than noise, so the null is the cautious one.
    """
    fs = whole_rate(fs, "crest_null")
    n = max(2, round(float(sim_s) * fs))
    env = _null_envelope(fs, (float(band_hz[0]), float(band_hz[1])), int(order),
                         int(smooth_len), n)
    win = min(n, round(float(window_s) * fs) + 1)
    trim = math.ceil(filter_settling_s(band_hz, order, fs) * fs) + smooth_len
    env = env[trim:n - trim] if n > 2 * trim + win else env
    floor = float(np.percentile(env, float(floor_percentile)))
    peak = maximum_filter1d(env, win, mode="nearest")
    mean = uniform_filter1d(env, win, mode="nearest")
    half = win // 2
    idx = np.arange(half, max(half + 1, len(env) - (win - 1 - half)), max(1, win // 8))
    q = 100.0 * float(quantile)
    return (float(np.percentile(peak[idx] / mean[idx], q)),
            float(np.percentile(peak[idx] / floor, q)))


@dataclass(frozen=True)
class CrestReading:
    """One crest-factor reading of the point envelope over [a_s, b_s].

    `label` is `not read`, `transients`, `no transients` or `unclear`. `crest` is max over mean
    in the window, `peak_over_floor` the window's peak over the clip's floor, and `crest_cut` and
    `gate_cut` the cuts they were held against.
    """

    label: str
    crest: float
    peak_over_floor: float
    crest_cut: float
    gate_cut: float
    a_s: float
    b_s: float


def crest_reading(envelope: np.ndarray, fs: int, a_s: float, b_s: float, r,
                  live: np.ndarray | None = None) -> CrestReading:
    """Read the crest factor of a point envelope over [a_s, b_s] (both end samples in), with the
    review settings `r`.

    The floor is the clip's `prominence_floor_percentile` of the envelope, over the `live`
    samples only when given, so a dropout does not pull it down; dead samples are left out of the
    window too. The reading is `not read` unless the window's peak stands over the floor by
    `gate_cut`: noise alone crests as high as a sparse train. `transients` needs a crest over
    `crest_cut` and `no transients` one under `crest_interval_max`. Each cut is the larger of its
    setting and the noise-alone value of a window this long at `crest_null_quantile`.
    """
    env = np.asarray(envelope, dtype=np.float64)
    fs = whole_rate(fs, "crest_reading")
    live = np.ones(env.shape[0], dtype=bool) if live is None else np.asarray(live, dtype=bool)
    if live.shape != env.shape:
        raise ValueError(f"crest_reading: live has shape {live.shape}, the envelope "
                         f"{env.shape}")
    null_crest, null_peak = crest_null(fs, r.envelope_point_band_hz, r.envelope_butter_n,
                                       r.envelope_smooth_len, b_s - a_s,
                                       r.prominence_floor_percentile, r.crest_null_quantile,
                                       r.crest_null_s)
    crest_cut = max(r.crest_point_min, null_crest)
    gate_cut = max(r.crest_floor_mult, null_peak)
    t = np.arange(env.shape[0]) / fs
    w = env[(t >= a_s) & (t <= b_s) & live]
    floor = float(np.percentile(env[live], r.prominence_floor_percentile)) if live.any() else 0.0
    if not w.size or not floor > 0 or not w.mean() > 0:
        return CrestReading("not read", float("nan"), float("nan"), crest_cut, gate_cut, a_s, b_s)
    crest, level = float(w.max() / w.mean()), float(w.max() / floor)
    if not level >= gate_cut:
        label = "not read"
    elif crest > crest_cut:
        label = "transients"
    elif crest < r.crest_interval_max:
        label = "no transients"
    else:
        label = "unclear"
    return CrestReading(label, crest, level, crest_cut, gate_cut, a_s, b_s)
