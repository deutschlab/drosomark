"""Display settings resolved for one clip's sample rate.

The configuration states display settings in seconds and Hz, which mean the same thing at any rate.
`resolve_display(cfg, fs)` turns them into the sample counts the filters and spectrograms take for a
clip sampled at `fs`, and refuses settings that cannot work at that rate:

- the point band-pass must stop below the Nyquist frequency, `fs / 2`;
- each spectrogram panel must lie below `fs / 2` and hold at least `MIN_BINS` frequency bins between
  its `fmin_hz` and `fmax_hz`, or it draws a few smeared rows;
- the filter padding must cover the band-pass filter's settling time, or the ends of the clip show
  the filter's start-up transient instead of the signal.

Axis ticks are the configured list, or with `axis_ticks_hz: null` the multiples of
`mains_fundamental_hz`, in each case kept to the panel's own range.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt

from drosomark.config import Config
from drosomark.readers.base import whole_rate

__all__ = ["MIN_BINS", "Display", "SpectrogramSettings", "filter_settling_s", "resolve_display"]

# Fewest frequency bins a spectrogram panel may show between its lower and upper edge.
MIN_BINS = 8
# The band-pass has settled once its impulse response stays below this fraction of its peak.
SETTLE_FRACTION = 1e-3
# How long an impulse response is searched for its settling time, in periods of the low band edge.
SETTLE_SEARCH_PERIODS = 50


@dataclass(frozen=True)
class SpectrogramSettings:
    """One spectrogram panel at one sample rate: window and overlap in samples, the frequency range
    shown, its axis ticks, and how many frequency bins fall inside that range."""

    nperseg: int
    noverlap: int
    fmin_hz: float
    fmax_hz: float
    ticks_hz: tuple[float, ...]
    n_bins: int


@dataclass(frozen=True)
class Display:
    """The display settings for clips sampled at `fs`."""

    fs: int
    point_band_hz: tuple[float, float]
    butter_n: int
    padlen: int
    settling_s: float
    point: SpectrogramSettings
    interval: SpectrogramSettings


def filter_settling_s(band_hz: tuple[float, float], order: int, fs: int) -> float:
    """Seconds until the Butterworth band-pass's impulse response stays below `SETTLE_FRACTION`
    of its peak. If it has not settled within `SETTLE_SEARCH_PERIODS` periods of the low edge, the
    whole searched span is returned, which is then a lower bound."""
    lo, hi = band_hz
    sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    n = max(2, math.ceil(fs * SETTLE_SEARCH_PERIODS / lo))
    impulse = np.zeros(n)
    impulse[0] = 1.0
    h = np.abs(sosfilt(sos, impulse))
    above = np.flatnonzero(h > SETTLE_FRACTION * h.max())
    return float((above[-1] + 1) / fs)


def _ticks(cfg: Config, fmin: float, fmax: float) -> tuple[float, ...]:
    given = cfg["display"]["axis_ticks_hz"]
    if given is not None:
        return tuple(float(t) for t in given if fmin <= t <= fmax)
    mains = float(cfg["mains_fundamental_hz"])
    first = max(1, math.ceil(fmin / mains))
    return tuple(k * mains for k in range(first, math.floor(fmax / mains) + 1))


def _panel(cfg: Config, name: str, fs: int) -> SpectrogramSettings:
    sp = cfg["display"]["spectrogram"][name]
    where = f"display.spectrogram.{name}"
    fmin, fmax = float(sp["fmin_hz"]), float(sp["fmax_hz"])
    if fmax > fs / 2:
        raise ValueError(f"{where}.fmax_hz is {fmax:g} Hz, above the Nyquist frequency "
                         f"{fs / 2:g} Hz of a clip sampled at {fs} Hz. Lower it for this rig.")
    nperseg = round(float(sp["window_s"]) * fs)
    if nperseg < 2:
        raise ValueError(f"{where}.window_s {sp['window_s']} s is under two samples at {fs} Hz")
    noverlap = round(float(sp["overlap_frac"]) * nperseg)
    if noverlap >= nperseg:
        raise ValueError(f"{where}.overlap_frac {sp['overlap_frac']} rounds to the whole "
                         f"{nperseg}-sample window at {fs} Hz; lower it or lengthen window_s")
    # Bins sit at k * fs / nperseg; count those inside [fmin, fmax].
    step = fs / nperseg
    n_bins = math.floor(fmax / step + 1e-9) - math.ceil(fmin / step - 1e-9) + 1
    if n_bins < MIN_BINS:
        raise ValueError(f"{where}: a {nperseg}-sample window at {fs} Hz spaces bins "
                         f"{step:.1f} Hz apart, so {fmin:g}-{fmax:g} Hz holds {n_bins} bin(s), "
                         f"fewer than {MIN_BINS}. Lengthen window_s or widen the range.")
    return SpectrogramSettings(nperseg=nperseg, noverlap=noverlap, fmin_hz=fmin, fmax_hz=fmax,
                               ticks_hz=_ticks(cfg, fmin, fmax), n_bins=n_bins)


def resolve_display(cfg: Config, fs: object) -> Display:
    """The display settings of `cfg` in samples for a clip sampled at `fs` Hz, or ValueError
    naming the setting that cannot work at that rate."""
    fs = whole_rate(fs, "resolve_display")
    d = cfg["display"]
    lo, hi = (float(v) for v in d["point_band_hz"])
    if hi >= fs / 2:
        raise ValueError(f"display.point_band_hz tops out at {hi:g} Hz, at or above the Nyquist "
                         f"frequency {fs / 2:g} Hz of a clip sampled at {fs} Hz.")
    order = int(d["butter_n"])
    padlen = round(float(d["pad_s"]) * fs)
    settling = filter_settling_s((lo, hi), order, fs)
    if padlen < settling * fs:
        raise ValueError(f"display.pad_s is {d['pad_s']} s, shorter than the {settling:.3f} s the "
                         f"{lo:g}-{hi:g} Hz band-pass (order {order}) takes to settle, so each "
                         "clip's ends would show the filter's start-up. Raise pad_s.")
    return Display(fs=fs, point_band_hz=(lo, hi), butter_n=order, padlen=padlen,
                   settling_s=settling, point=_panel(cfg, "point", fs),
                   interval=_panel(cfg, "interval", fs))
