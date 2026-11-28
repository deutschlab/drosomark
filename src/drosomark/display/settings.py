"""Display settings resolved for one clip's sample rate.

The configuration gives display settings in seconds and Hz. `resolve_display(cfg, fs)` turns them
into sample counts for a clip at `fs`. It refuses:

- a band-pass or panel above the Nyquist frequency,
- a panel with fewer than `MIN_BINS` bins,
- filter padding shorter than the band-pass settling time,
- a length under one sample at that rate.

`resolve_review(cfg, fs)` does the same for the review settings. A setting used by only one kind
of class (the point band-pass and panel, the interval panel) is resolved only when the project
has a class of that kind.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.signal import butter, sosfilt

from drosomark.config import Config
from drosomark.readers.base import whole_rate

__all__ = ["MIN_BINS", "Display", "ReviewSettings", "SpectrogramSettings", "bin_range",
           "check_rate", "filter_settling_s", "resolve_display", "resolve_review"]

# Fewest frequency bins a spectrogram panel may show between its lower and upper edge.
MIN_BINS = 8
# The band-pass has settled once its impulse response stays below this fraction of its peak.
SETTLE_FRACTION = 1e-3
# How long an impulse response is searched for its settling time, in periods of the low band edge.
SETTLE_SEARCH_PERIODS = 50
# Tolerance on k * step == f, so a panel edge that sits on a bin keeps that bin.
_BIN_EDGE_TOL = 1e-9


def bin_range(fmin_hz: float, fmax_hz: float, step_hz: float) -> tuple[int, int]:
    """(k_lo, k_hi): the first and last bin index k with k * `step_hz` inside [fmin, fmax]."""
    return (math.ceil(fmin_hz / step_hz - _BIN_EDGE_TOL),
            math.floor(fmax_hz / step_hz + _BIN_EDGE_TOL))


@dataclass(frozen=True)
class SpectrogramSettings:
    """One spectrogram panel at rate `fs`: window and overlap in samples, the frequency range and
    its ticks. Ticks are `axis_ticks_hz`, or multiples of `mains_fundamental_hz` when that is null.
    """

    fs: int
    nperseg: int
    noverlap: int
    fmin_hz: float
    fmax_hz: float
    ticks_hz: tuple[float, ...]

    @property
    def hop_s(self) -> float:
        """Seconds between spectrogram columns."""
        return (self.nperseg - self.noverlap) / self.fs

    @property
    def bin_hz(self) -> float:
        """Hz between spectrogram rows."""
        return self.fs / self.nperseg

    @property
    def rows(self) -> tuple[int, int]:
        """The first and last bin index drawn, from `bin_range`."""
        return bin_range(self.fmin_hz, self.fmax_hz, self.bin_hz)

    @property
    def n_bins(self) -> int:
        """How many rows the panel draws."""
        k_lo, k_hi = self.rows
        return k_hi - k_lo + 1


@dataclass(frozen=True)
class Display:
    """The display settings for clips sampled at `fs`.

    Lengths ending in `len` or `samples` are in samples at `fs`, except `audio_fade_len`, which is
    at the playback rate `audio_rate`. `point_band_hz`, `padlen` and `settling_s` are None when
    neither a point class nor a band-passed survey uses the band-pass. `point` and `interval` are
    None when no class of that kind exists. `colour_reference` is `clip_median` or `row_floor`
    (see `display.spectrogram` in the settings), and `row_floor_percentile` is the row floor's
    percentile. `view_max_raw` is `view_max_raw_samples` raised to the widest point class's
    marking span, so a point mark is always placed on raw samples. `audio_rate` is `fs`, or
    `audio_max_rate_hz` when `fs` is above it.
    """

    fs: int
    point_band_hz: tuple[float, float] | None
    butter_n: int
    padlen: int | None
    settling_s: float | None
    point: SpectrogramSettings | None
    interval: SpectrogramSettings | None
    colour_span_db: float
    floor_below_median_db: float
    colour_reference: str
    row_floor_percentile: float
    view_y_percentile: float
    view_max_raw: int
    spans_samples: tuple[int, ...]
    context_strip_len: int
    interval_context_strip_len: int
    survey_columns: int
    survey_clip_sigma: float
    survey_band_passed: bool
    audio_clip_budget_s: float
    audio_headroom: float
    audio_context_len: int
    audio_rate: int
    audio_fade_len: int

    @property
    def audio_resample(self) -> tuple[int, int]:
        """(up, down): playback is the clip resampled by up / down."""
        r = Fraction(self.audio_rate, self.fs)
        return r.numerator, r.denominator


@dataclass(frozen=True)
class ReviewSettings:
    """The review display settings for clips sampled at `fs`.

    `envelope_point_band_hz` and `envelope_interval_band_hz` are the bands of the two band-energy
    envelopes, each None when no class of that kind exists. The crest factor is read over an
    interval mark's span less `crest_edge_trim_s` at each end (at least `crest_min_s`), or over
    `crest_context_s` centred on the view. `crest_reading` says how the cuts and
    `crest_null_quantile` are used. A value held for `dropout_min_len` samples is a dropout.
    `envelope_smooth_len` is odd, so the moving average stays centred. `envelope_settling_len` is
    the settling time of the slower envelope band-pass in samples, or 0 when there is neither band.
    """

    fs: int
    min_decision_gap_s: float
    spectrogram_ceiling_hz: float
    interval_panel_hz: tuple[float, float] | None
    interval_panel_span_db: float
    crest_context_s: float
    crest_point_min: float
    crest_interval_max: float
    crest_floor_mult: float
    crest_min_s: float
    crest_edge_trim_s: float
    crest_null_quantile: float
    crest_null_s: float
    dropout_min_len: int
    prominence_floor_percentile: float
    envelope_point_band_hz: tuple[float, float] | None
    envelope_interval_band_hz: tuple[float, float] | None
    envelope_butter_n: int
    envelope_smooth_len: int
    envelope_settling_len: int


def filter_settling_s(band_hz: tuple[float, float], order: int, fs: int) -> float:
    """Seconds until the band-pass impulse response stays below `SETTLE_FRACTION` of its peak.
    If it has not settled within `SETTLE_SEARCH_PERIODS` periods of the low edge, the searched span
    is returned as a lower bound.
    """
    lo, hi = band_hz
    sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    n = max(2, math.ceil(fs * SETTLE_SEARCH_PERIODS / lo))
    impulse = np.zeros(n)
    impulse[0] = 1.0
    h = np.abs(sosfilt(sos, impulse))
    above = np.flatnonzero(h > SETTLE_FRACTION * h.max())
    return float((above[-1] + 1) / fs)


def check_rate(fs: object, rate: int, where: str) -> int:
    """`fs` as a whole rate, refused unless it is `rate`, the rate the settings are for."""
    fs = whole_rate(fs, where)
    if fs != rate:
        raise ValueError(f"{where}: the clip is sampled at {fs} Hz but the display settings were "
                         f"resolved for {rate} Hz; call resolve_display(cfg, {fs})")
    return fs


def _ticks(cfg: Config, fmin: float, fmax: float) -> tuple[float, ...]:
    given = cfg["display"]["axis_ticks_hz"]
    if given is not None:
        return tuple(float(t) for t in given if fmin <= t <= fmax)
    mains = float(cfg["mains_fundamental_hz"])
    first = max(1, math.ceil(fmin / mains))
    return tuple(k * mains for k in range(first, math.floor(fmax / mains) + 1))


def _below_nyquist(hi: float, fs: int, where: str) -> None:
    if hi > fs / 2:
        raise ValueError(f"{where} is {hi:g} Hz, above the Nyquist frequency {fs / 2:g} Hz of a "
                         f"clip sampled at {fs} Hz. Lower it for this rig.")


def _samples(seconds: object, fs: int, where: str) -> int:
    n = round(float(seconds) * fs)
    if n < 1:
        raise ValueError(f"{where} {seconds} s is under one sample at {fs} Hz")
    return n


def _panel(cfg: Config, name: str, fs: int) -> SpectrogramSettings:
    sp = cfg["display"]["spectrogram"][name]
    where = f"display.spectrogram.{name}"
    fmin, fmax = float(sp["fmin_hz"]), float(sp["fmax_hz"])
    _below_nyquist(fmax, fs, f"{where}.fmax_hz")
    nperseg = round(float(sp["window_s"]) * fs)
    if nperseg < 2:
        raise ValueError(f"{where}.window_s {sp['window_s']} s is under two samples at {fs} Hz")
    noverlap = round(float(sp["overlap_frac"]) * nperseg)
    if noverlap >= nperseg:
        raise ValueError(f"{where}.overlap_frac {sp['overlap_frac']} rounds to the whole "
                         f"{nperseg}-sample window at {fs} Hz; lower it or lengthen window_s")
    panel = SpectrogramSettings(fs=fs, nperseg=nperseg, noverlap=noverlap, fmin_hz=fmin,
                                fmax_hz=fmax, ticks_hz=_ticks(cfg, fmin, fmax))
    if panel.n_bins < MIN_BINS:
        raise ValueError(f"{where}: a {nperseg}-sample window at {fs} Hz spaces bins "
                         f"{panel.bin_hz:.1f} Hz apart, so {fmin:g}-{fmax:g} Hz holds "
                         f"{panel.n_bins} bin(s), fewer than {MIN_BINS}. Lengthen window_s or "
                         "widen the range.")
    return panel


def _band_pass(cfg: Config, fs: int) -> tuple[tuple[float, float], int, float]:
    d = cfg["display"]
    lo, hi = (float(v) for v in d["point_band_hz"])
    if hi >= fs / 2:
        raise ValueError(f"display.point_band_hz tops out at {hi:g} Hz, at or above the Nyquist "
                         f"frequency {fs / 2:g} Hz of a clip sampled at {fs} Hz. It is used by "
                         "the point classes and by survey.band_passed.")
    order = int(d["butter_n"])
    padlen = round(float(d["pad_s"]) * fs)
    settling = filter_settling_s((lo, hi), order, fs)
    if padlen < settling * fs:
        raise ValueError(f"display.pad_s is {d['pad_s']} s, shorter than the {settling:.3f} s the "
                         f"{lo:g}-{hi:g} Hz band-pass (order {order}) takes to settle, so each "
                         "clip's ends would show more of the filter's start-up. Raise pad_s.")
    return (lo, hi), padlen, settling


def resolve_display(cfg: Config, fs: object) -> Display:
    """The display settings of `cfg` in samples for a clip at `fs` Hz, or ValueError naming the
    setting that cannot work at that rate.
    """
    fs = whole_rate(fs, "resolve_display")
    d, m, sv = cfg["display"], cfg["marking"], cfg["survey"]
    points, intervals = cfg.schema.points, cfg.schema.intervals
    band, padlen, settling = None, None, None
    if points or sv["band_passed"]:
        band, padlen, settling = _band_pass(cfg, fs)
    audio_rate = min(fs, int(m["audio_max_rate_hz"]))
    spans = tuple(_samples(s, fs, "marking.spans_s entry") for s in m["spans_s"])
    return Display(
        fs=fs, point_band_hz=band, butter_n=int(d["butter_n"]), padlen=padlen,
        settling_s=settling,
        point=_panel(cfg, "point", fs) if points else None,
        interval=_panel(cfg, "interval", fs) if intervals else None,
        colour_span_db=float(d["spectrogram"]["colour_span_db"]),
        floor_below_median_db=float(d["spectrogram"]["floor_below_median_db"]),
        colour_reference=str(d["spectrogram"]["colour_reference"]),
        row_floor_percentile=float(d["spectrogram"]["row_floor_percentile"]),
        view_y_percentile=float(m["view_y_percentile"]),
        view_max_raw=max([int(m["view_max_raw_samples"]),
                          *(round(c.span_s * fs) for c in points)]),
        spans_samples=spans,
        context_strip_len=_samples(m["context_strip_s"], fs, "marking.context_strip_s"),
        interval_context_strip_len=_samples(m["interval_context_strip_s"], fs,
                                            "marking.interval_context_strip_s"),
        survey_columns=int(sv["columns"]), survey_clip_sigma=float(sv["clip_sigma"]),
        survey_band_passed=bool(sv["band_passed"]),
        audio_clip_budget_s=float(m["audio_clip_budget_s"]),
        audio_headroom=float(m["audio_headroom"]),
        audio_context_len=_samples(m["audio_context_s"], fs, "marking.audio_context_s"),
        audio_rate=audio_rate, audio_fade_len=round(float(m["audio_fade_s"]) * audio_rate))


def resolve_review(cfg: Config, fs: object) -> ReviewSettings:
    """The review settings of `cfg` for a clip at `fs` Hz, or ValueError naming the setting that
    cannot work at that rate.
    """
    fs = whole_rate(fs, "resolve_review")
    r = cfg["review"]
    env = r["envelope"]
    ceiling = float(r["spectrogram_ceiling_hz"])
    _below_nyquist(ceiling, fs, "review.spectrogram_ceiling_hz")
    has_points, has_intervals = bool(cfg.schema.points), bool(cfg.schema.intervals)

    def band(value: list, where: str, wanted: bool) -> tuple[float, float] | None:
        if not wanted:
            return None
        lo, hi = float(value[0]), float(value[1])
        if hi >= fs / 2:
            raise ValueError(f"{where} tops out at {hi:g} Hz, at or above the Nyquist frequency "
                             f"{fs / 2:g} Hz of a clip sampled at {fs} Hz.")
        return lo, hi

    panel = tuple(float(v) for v in r["interval_panel_hz"]) if has_intervals else None
    p_band = band(env["point_band_hz"], "review.envelope.point_band_hz", has_points)
    i_band = band(env["interval_band_hz"], "review.envelope.interval_band_hz", has_intervals)
    settle = max([0.0, *(filter_settling_s(b, int(env["butter_n"]), fs)
                         for b in (p_band, i_band) if b is not None)])
    return ReviewSettings(
        fs=fs, min_decision_gap_s=float(r["min_decision_gap_s"]), spectrogram_ceiling_hz=ceiling,
        interval_panel_hz=panel, interval_panel_span_db=float(r["interval_panel_span_db"]),
        crest_context_s=float(r["crest_context_s"]), crest_point_min=float(r["crest_point_min"]),
        crest_interval_max=float(r["crest_interval_max"]),
        crest_floor_mult=float(r["crest_floor_mult"]), crest_min_s=float(r["crest_min_s"]),
        crest_edge_trim_s=float(r["crest_edge_trim_s"]),
        crest_null_quantile=float(r["crest_null_quantile"]), crest_null_s=float(r["crest_null_s"]),
        dropout_min_len=max(2, _samples(r["dropout_min_s"], fs, "review.dropout_min_s")),
        prominence_floor_percentile=float(r["prominence_floor_percentile"]),
        envelope_point_band_hz=p_band, envelope_interval_band_hz=i_band,
        envelope_butter_n=int(env["butter_n"]),
        envelope_smooth_len=_samples(env["smooth_s"], fs, "review.envelope.smooth_s") | 1,
        envelope_settling_len=math.ceil(settle * fs))
