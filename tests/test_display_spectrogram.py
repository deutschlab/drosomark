"""Spectrogram panels: the transform, the colour scale and one view's cells."""
from __future__ import annotations

import tracemalloc

import numpy as np
import pytest
from scipy.signal import spectrogram

from drosomark.config import load_config
from drosomark.display import (
    clip_spectrogram,
    colour_limits,
    frequency_edges,
    resolve_display,
    spectrogram_cells,
)
from drosomark.display.settings import SpectrogramSettings

FS = 10_000


def _tone(f_hz: float, fs: int, seconds: float = 4.0) -> np.ndarray:
    return np.sin(2 * np.pi * f_hz * np.arange(round(seconds * fs)) / fs)


def test_the_spectrogram_is_cut_to_its_band_and_separates_50_100_150_hz():
    panel = resolve_display(load_config(), FS).interval
    x = sum(_tone(f0, FS, 20.0) for f0 in (50.0, 100.0, 150.0))
    times, f, db = clip_spectrogram(x, FS, panel)
    assert f.min() >= 30.0 and f.max() <= 270.0 and db.shape == (f.size, times.size)
    level = db.mean(axis=1)
    top3 = sorted(f[np.argsort(level)[-3:]])
    assert top3 == [50.0, 100.0, 150.0]
    between = np.isin(f, [75.0, 125.0])
    assert level[between].max() < np.sort(level)[-3] - 20
    assert np.diff(f)[0] == pytest.approx(12.5) == panel.bin_hz
    assert f.size == panel.n_bins


def test_panel_edges_that_sit_on_a_bin_are_kept():
    edge = SpectrogramSettings(fs=FS, nperseg=800, noverlap=700, fmin_hz=50.0, fmax_hz=250.0,
                               ticks_hz=())
    assert edge.n_bins == 17
    _, f, _ = clip_spectrogram(_tone(150.0, FS), FS, edge)
    assert f[0] == 50.0 and f[-1] == 250.0 and f.size == 17


@pytest.mark.parametrize("fs", [8_000, 10_000, 22_050, 44_100, 96_000])
@pytest.mark.parametrize("which, f_hz", [("point", 330.0), ("interval", 140.0)])
def test_an_injected_tone_peaks_in_its_own_bin_at_any_rate(fs, which, f_hz):
    """The brightest row is the bin nearest the tone, and the times are the window centres."""
    panel = getattr(resolve_display(load_config(), fs), which)
    t, f, db = clip_spectrogram(_tone(f_hz, fs) + 0.01 * np.random.default_rng(fs).standard_normal(
        4 * fs), fs, panel)
    assert abs(f[np.argmax(db.mean(axis=1))] - f_hz) <= panel.bin_hz / 2
    assert t[0] == pytest.approx(panel.nperseg / 2 / fs)
    assert np.diff(t) == pytest.approx(panel.hop_s)


def test_the_hann_window_keeps_a_strong_tone_out_of_distant_rows():
    """An off-bin tone leaks less than -55 dB into rows 8 or more bins away under a Hann window.
    scipy's default Tukey window leaks about -35 dB there."""
    wide = SpectrogramSettings(fs=FS, nperseg=256, noverlap=224, fmin_hz=0.0, fmax_hz=FS / 2,
                               ticks_hz=())
    _, f, db = clip_spectrogram(_tone(1_030.0, FS), FS, wide)
    level = db.mean(axis=1)
    k = int(np.argmax(level))
    far = np.abs(np.arange(f.size) - k) >= 8
    assert (level[far] - level[k]).max() < -55.0
    ff, _, sx = spectrogram(_tone(1_030.0, FS), fs=FS, nperseg=256, noverlap=224, detrend=False)
    tukey = 10 * np.log10(sx.mean(axis=1) + 1e-30)
    kt = int(np.argmax(tukey))
    far_t = np.abs(np.arange(ff.size) - kt) >= 8
    assert (tukey[far_t] - tukey[kt]).max() > -40.0, "premise: the default window leaks"


def test_silence_is_finite_and_a_clip_shorter_than_the_window_or_another_rate_is_refused():
    panel = resolve_display(load_config(), FS).point
    assert np.isfinite(clip_spectrogram(np.zeros(FS), FS, panel)[2]).all()
    with pytest.raises(ValueError, match="shorter than the 256-sample window"):
        clip_spectrogram(np.zeros(255), FS, panel)
    with pytest.raises(ValueError, match="resolve_display"):
        clip_spectrogram(np.zeros(FS), 8_000, panel)
    with pytest.raises(ValueError, match="one channel"):
        clip_spectrogram(np.zeros((FS, 2)), FS, panel)


def test_the_colour_scale_sits_below_the_median_by_the_setting_and_spans_its_width():
    d = resolve_display(load_config(), FS)
    db = np.array([[-80.0, -60.0, -40.0], [-20.0, 0.0, 100.0]])
    assert colour_limits(db, d.colour_span_db, d.floor_below_median_db) == (-40.0, -5.0)
    assert colour_limits(db, 30.0, 0.0) == (-30.0, 0.0)


def test_the_colour_scale_moves_with_the_clip_level_so_a_shade_means_the_same_db():
    """The same clip 20 dB louder gets a scale 20 dB higher, and the same cell values."""
    d = resolve_display(load_config(), FS)
    panel = d.point
    x = _tone(300.0, FS) + 0.1 * np.random.default_rng(1).standard_normal(4 * FS)
    cells = []
    for gain in (1.0, 10.0):
        t, f, db = clip_spectrogram(gain * x, FS, panel)
        lim = colour_limits(db, d.colour_span_db, d.floor_below_median_db)
        cells.append((lim, spectrogram_cells(t, f, db, panel, 1.0, 1.5, lim)))
    assert cells[1][0][0] - cells[0][0][0] == pytest.approx(20.0)
    np.testing.assert_allclose(cells[0][1]["db"], cells[1][1]["db"], atol=1e-9)


def test_view_cells_tile_the_view_and_the_rows_tile_the_panel():
    d = resolve_display(load_config(), FS)
    panel = d.point
    t, f, db = clip_spectrogram(_tone(300.0, FS), FS, panel)
    lim = colour_limits(db, d.colour_span_db, d.floor_below_median_db)
    cells = spectrogram_cells(t, f, db, panel, 1.0, 1.03125, lim)
    assert cells["t0"].min() == 1.0 and cells["t1"].max() == 1.03125
    assert set(cells["hz"]) == set(f)
    assert (cells["t1"] > cells["t0"]).all()
    assert (cells["db"] >= 0).all() and (cells["db"] <= d.colour_span_db).all()
    lo, hi = frequency_edges(f, panel)
    assert cells["f0"].min() == pytest.approx(lo) and cells["f1"].max() == pytest.approx(hi)
    assert hi - lo == pytest.approx(f.size * panel.bin_hz)


def test_a_view_at_the_clip_start_before_the_first_column_still_gets_its_cell():
    """The interval panel's first column is centred 40 ms in; its cell spans back to 35 ms."""
    d = resolve_display(load_config(), FS)
    panel = d.interval
    t, f, db = clip_spectrogram(_tone(150.0, FS), FS, panel)
    cells = spectrogram_cells(t, f, db, panel, 0.035, 0.036, (-100.0, -65.0))
    assert len(cells) == f.size
    assert spectrogram_cells(t, f, db, panel, 0.0, 0.03, (-100.0, -65.0)).empty
    assert spectrogram_cells(t, f, db, panel, 0.0, 0.035, (-100.0, -65.0)).empty


@pytest.mark.parametrize("fs, nperseg, noverlap, fmin, fmax", [
    (10_000, 256, 224, 50.0, 600.0), (10_000, 800, 700, 30.0, 270.0),
    (44_100, 1_129, 988, 50.0, 600.0), (44_100, 3_528, 3_087, 30.0, 270.0),
    (10_000, 256, 224, 0.0, 5_000.0), (10_000, 255, 200, 0.0, 5_000.0),
])
def test_the_values_are_scipys_hann_density_spectrogram_on_the_panel_rows(fs, nperseg, noverlap,
                                                                          fmin, fmax):
    """Even and odd windows, and panels reaching DC and the Nyquist bin, whose power is not
    doubled. 3 s of a tone in noise, long enough to span several transform chunks at 10 kHz."""
    panel = SpectrogramSettings(fs=fs, nperseg=nperseg, noverlap=noverlap, fmin_hz=fmin,
                                fmax_hz=fmax, ticks_hz=())
    x = _tone(170.0, fs, 3.0) + np.random.default_rng(fs).standard_normal(3 * fs)
    t, f, db = clip_spectrogram(x, fs, panel)
    ff, tt, sx = spectrogram(x, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap,
                             detrend=False, scaling="density", mode="psd")
    keep = (ff >= fmin - 1e-9) & (ff <= fmax + 1e-9)
    np.testing.assert_array_equal(t, tt)
    np.testing.assert_array_equal(f, ff[keep])
    np.testing.assert_allclose(db, 10 * np.log10(sx[keep] + 1e-30), rtol=0, atol=1e-10)


def test_a_long_clip_is_transformed_in_chunks_with_the_same_values():
    """30 s at 10 kHz is about 9 400 columns of 256 samples, over two chunks."""
    panel = resolve_display(load_config(), FS).point
    x = np.random.default_rng(3).standard_normal(30 * FS)
    t, _, db = clip_spectrogram(x, FS, panel)
    assert t.size * panel.nperseg > (1 << 20), "premise: more than one chunk"
    _, _, sx = spectrogram(x, fs=FS, window="hann", nperseg=256, noverlap=224, detrend=False)
    k_lo, k_hi = panel.rows
    np.testing.assert_allclose(db, 10 * np.log10(sx[k_lo:k_hi + 1] + 1e-30), rtol=0, atol=1e-10)


@pytest.mark.parametrize("which", ["point", "interval"])
def test_a_20_s_clip_at_250_khz_needs_under_100_mb(which):
    fs = 250_000
    panel = getattr(resolve_display(load_config(), fs), which)
    x = np.random.default_rng(0).standard_normal(20 * fs)
    tracemalloc.start()
    try:
        clip_spectrogram(x, fs, panel)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 100e6


@pytest.mark.parametrize("fs, nperseg", [(10_000, 800), (44_100, 3_528)])
def test_a_tone_on_a_bin_reads_its_hand_calculated_density(fs, nperseg):
    """A unit sine on bin k under a periodic Hann window of N samples: |X[k]| = N / 4, sum(w^2) =
    3N / 8, so the one-sided density is 2 (N / 4)^2 / (fs 3N / 8) = N / (3 fs). 150 Hz is bin 12
    at 12.5 Hz per bin."""
    panel = SpectrogramSettings(fs=fs, nperseg=nperseg, noverlap=nperseg // 2, fmin_hz=100.0,
                                fmax_hz=200.0, ticks_hz=())
    _, f, db = clip_spectrogram(_tone(150.0, fs, 2.0), fs, panel)
    row = int(np.flatnonzero(f == 150.0)[0])
    np.testing.assert_allclose(db[row], 10 * np.log10(nperseg / (3 * fs)), atol=1e-9)


def test_view_cells_of_neighbouring_columns_share_their_edge():
    """Inside the view each column ends where the next begins: t0[k + 1] == t1[k]."""
    panel = resolve_display(load_config(), FS).point
    t, f, db = clip_spectrogram(_tone(300.0, FS), FS, panel)
    cells = spectrogram_cells(t, f, db, panel, 1.0, 1.25, (-100.0, -65.0))
    row = cells[cells["hz"] == f[0]].sort_values("t0")
    t0, t1 = row["t0"].to_numpy(), row["t1"].to_numpy()
    assert t0.size > 50
    np.testing.assert_allclose(t0[1:], t1[:-1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(t1 - t0, np.r_[t1[0] - t0[0], np.full(t0.size - 2, panel.hop_s),
                                              t1[-1] - t0[-1]], atol=1e-12)


@pytest.mark.parametrize("fs", [22_050, 44_100, 250_000])
def test_cells_and_colour_limits_at_other_rates(fs):
    """The view is cut to [1.0, 1.05) s and tiled by hops of the rate's own window; the colour
    scale is 35 dB from 10 dB under the clip's median at every rate."""
    d = resolve_display(load_config(), fs)
    panel = d.point
    t, f, db = clip_spectrogram(_tone(300.0, fs, 2.0) + 0.1 * np.random.default_rng(fs)
                                .standard_normal(2 * fs), fs, panel)
    lim = colour_limits(db, d.colour_span_db, d.floor_below_median_db)
    assert lim == (pytest.approx(np.median(db) - 10.0), pytest.approx(np.median(db) + 25.0))
    cells = spectrogram_cells(t, f, db, panel, 1.0, 1.05, lim)
    assert cells["t0"].min() == 1.0 and cells["t1"].max() == 1.05
    row = cells[cells["hz"] == f[0]].sort_values("t0")
    np.testing.assert_allclose(row["t0"].to_numpy()[1:], row["t1"].to_numpy()[:-1], atol=1e-12)
    assert len(row) == len(cells) // f.size
    k = np.argmax(np.abs(f - 300.0) < panel.bin_hz / 2)
    loud = cells[cells["hz"] == f[k]]["db"]
    assert (loud == d.colour_span_db).mean() > 0.9
