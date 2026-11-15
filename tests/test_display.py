"""Display settings in seconds and Hz, resolved to samples for each clip's own rate."""
import pytest

from drosomark.config import load_config
from drosomark.display import MIN_BINS, filter_settling_s, resolve_display


def cfg_with(tmp_path, text):
    p = tmp_path / "p.yaml"
    p.write_text(text, encoding="utf-8")
    return load_config(p)


def test_at_10_khz_the_defaults_are_the_original_sample_counts():
    d = resolve_display(load_config(), 10_000)
    assert (d.point.nperseg, d.point.noverlap) == (256, 224)
    assert (d.interval.nperseg, d.interval.noverlap) == (800, 700)
    assert d.padlen == 2000
    assert d.point_band_hz == (100.0, 600.0) and d.butter_n == 2
    assert d.point.ticks_hz == tuple(float(f) for f in range(50, 601, 50))
    assert d.interval.ticks_hz == (50.0, 100.0, 150.0, 200.0, 250.0)


@pytest.mark.parametrize("fs", [8_000, 22_050, 44_100, 96_000, 250_000])
def test_other_rates_keep_the_same_window_in_seconds(fs):
    d = resolve_display(load_config(), fs)
    assert d.point.nperseg == round(0.0256 * fs) and d.interval.nperseg == round(0.08 * fs)
    assert d.point.noverlap == round(0.875 * d.point.nperseg)
    assert d.padlen == round(0.2 * fs)
    assert d.padlen >= d.settling_s * fs
    assert d.point.n_bins >= MIN_BINS and d.interval.n_bins >= MIN_BINS


def test_44_1_and_250_khz_resolve_to_these_sample_counts():
    d = resolve_display(load_config(), 44_100)
    assert (d.point.nperseg, d.point.noverlap, d.padlen) == (1129, 988, 8820)
    d = resolve_display(load_config(), 250_000)
    assert (d.interval.nperseg, d.interval.noverlap, d.padlen) == (20_000, 17_500, 50_000)


def test_a_band_at_or_above_nyquist_is_refused():
    with pytest.raises(ValueError, match="point_band_hz tops out at 600 Hz.*Nyquist"):
        resolve_display(load_config(), 1_200)


def test_a_panel_above_nyquist_is_refused(tmp_path):
    cfg = cfg_with(tmp_path, "display: {point_band_hz: [100, 400]}\n")
    with pytest.raises(ValueError, match="spectrogram.point.fmax_hz is 600 Hz, above the Nyquist"):
        resolve_display(cfg, 1_000)


def test_too_few_frequency_bins_is_refused(tmp_path):
    cfg = cfg_with(tmp_path, "display: {spectrogram: {point: {window_s: 0.005}}}\n")
    with pytest.raises(ValueError, match="holds 3 bin\\(s\\), fewer than 8"):
        resolve_display(cfg, 10_000)


def test_padding_shorter_than_the_filters_settling_is_refused(tmp_path):
    settle = filter_settling_s((100.0, 600.0), 2, 10_000)
    assert 0.01 < settle < 0.03
    cfg = cfg_with(tmp_path, "display: {pad_s: 0.005}\n")
    with pytest.raises(ValueError, match="pad_s is 0.005 s, shorter than"):
        resolve_display(cfg, 10_000)


def test_a_narrow_low_band_settles_more_slowly():
    assert filter_settling_s((20.0, 40.0), 4, 10_000) > 5 * filter_settling_s((100.0, 600.0), 2,
                                                                              10_000)


def test_ticks_follow_the_mains_or_an_explicit_list(tmp_path):
    d = resolve_display(cfg_with(tmp_path, "mains_fundamental_hz: 60.0\n"), 10_000)
    assert d.point.ticks_hz == tuple(60.0 * k for k in range(1, 11))
    assert d.interval.ticks_hz == (60.0, 120.0, 180.0, 240.0)
    d = resolve_display(cfg_with(tmp_path, "display: {axis_ticks_hz: [25, 100, 900]}\n"), 10_000)
    assert d.point.ticks_hz == (100.0,) and d.interval.ticks_hz == (100.0,)


@pytest.mark.parametrize("fs", [0, 10_000.5, True, "x"])
def test_a_rate_that_is_not_a_positive_whole_number_is_refused(fs):
    with pytest.raises(ValueError, match="sample rate"):
        resolve_display(load_config(), fs)
