"""Interval-band energy that no mark covers: a pointer for the reviewer, never a label.

In an accepted clip every unmarked stretch trains as background, so an interval event left
unmarked teaches that the class is noise. This finds stretches worth a second look; it never
decides what they are, and nothing it returns is written.

It responds to change, not level: the interval-band envelope is divided by the clip's own low
percentile, which a steady tone (such as a mains harmonic inside the band) sets, so a steady tone
raises nothing and an event that starts and stops does. A stretch is dropped where the point band
is the stronger one, which is how a point train is told apart. Settings are under
`review.unmarked_pointer`; the bands are `review.envelope`.

Limits: a dense point train whose energy sits inside the interval band is shaded until its points
are marked, and an event only a few dB over the floor is shaded in parts, not edge to edge.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from drosomark.config import Config
from drosomark.display import band_envelope


def pointer_settings(cfg: Config) -> dict:
    """`review.unmarked_pointer` with the two bands and the filter order added."""
    r = cfg["review"]
    env = r["envelope"]
    return {**r["unmarked_pointer"], "interval_band_hz": tuple(env["interval_band_hz"]),
            "point_band_hz": tuple(env["point_band_hz"]), "butter_n": int(env["butter_n"])}


def _n(seconds: float, fs: int) -> int:
    return int(round(float(seconds) * fs))


def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(starts, stops) of the True runs; stop is exclusive."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _env(x: np.ndarray, fs: int, band: Sequence[float], order: int, smooth: int) -> np.ndarray:
    return band_envelope(x[:, None], fs, (float(band[0]), float(band[1])), order,
                         max(1, smooth))[:, 0]


def floor_trace(x: np.ndarray, fs: int, s: Mapping) -> tuple[np.ndarray, np.ndarray]:
    """(times s, interval-band envelope over the clip's own floor), with `edge_trim_s` cut from
    each end. Both empty when the clip is too short or holds a non-finite sample."""
    trim = _n(s["edge_trim_s"], fs)
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= 2 * trim + _n(s["min_run_s"], fs) or not np.isfinite(x).all():
        return np.empty(0), np.empty(0)
    env = _env(x - x.mean(), fs, s["interval_band_hz"], s["butter_n"],
               _n(s["smooth_s"], fs))[trim:len(x) - trim]
    floor = np.percentile(env, s["floor_percentile"])
    t = (np.arange(len(env)) + trim) / fs
    return t, (env / floor if floor > 0 else np.zeros_like(env))


def unmarked_stretches(x: np.ndarray, fs: int, intervals: Sequence[tuple[float, float]],
                       points: Sequence[float], s: Mapping) -> list[tuple[float, float]]:
    """[(start s, stop s)] of raised interval-band stretches that no mark explains, on one channel.

    Kept: the floor-normalised envelope stays above `floor_mult` for `min_run_s`, outside every
    marked interval and more than `point_pad_s` from every marked point, and the point band is at
    least `max_point_over_interval_db` weaker than the interval band over the stretch.
    """
    t, ratio = floor_trace(x, fs, s)
    if not len(ratio):
        return []
    trim = _n(s["edge_trim_s"], fs)
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    p_raw = _env(x, fs, s["point_band_hz"], s["butter_n"], 1)[trim:len(x) - trim]
    i_raw = _env(x, fs, s["interval_band_hz"], s["butter_n"], 1)[trim:len(x) - trim]
    out_of_reach = np.zeros(len(ratio), dtype=bool)
    for a, b in intervals:
        out_of_reach |= (t >= a) & (t <= b)
    pad = float(s["point_pad_s"])
    for q in points:
        out_of_reach |= np.abs(t - q) <= pad
    out = []
    for i, j in zip(*_runs((ratio > s["floor_mult"]) & ~out_of_reach), strict=True):
        if (j - i) < float(s["min_run_s"]) * fs:
            continue
        db = 20 * np.log10(np.sqrt(np.mean(p_raw[i:j] ** 2))
                           / max(np.sqrt(np.mean(i_raw[i:j] ** 2)), 1e-30))
        if db < s["max_point_over_interval_db"]:
            out.append((float(t[i]), float(t[j - 1])))
    return out
