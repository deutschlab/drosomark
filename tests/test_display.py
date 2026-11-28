"""Display settings in seconds and Hz, resolved to samples for each clip's own rate."""
import numpy as np
import pytest
from scipy.signal import butter, lfilter, sosfilt

from drosomark.config import load_config
from drosomark.display import (
    MIN_BINS,
    band_pass,
    clip_spectrogram,
    filter_settling_s,
    resolve_display,
    resolve_review,
)
from drosomark.display.settings import SpectrogramSettings, _ticks, bin_range


def cfg_with(tmp_path, text):
    p = tmp_path / "p.yaml"
    p.write_text(text, encoding="utf-8")
    return load_config(p)


def test_at_10_khz_the_defaults_are_the_reference_sample_counts():
    d = resolve_display(load_config(), 10_000)
    assert (d.point.nperseg, d.point.noverlap) == (256, 224)
    assert (d.interval.nperseg, d.interval.noverlap) == (800, 700)
    assert d.padlen == 2000
    assert d.point_band_hz == (100.0, 600.0) and d.butter_n == 2
    assert d.point.ticks_hz == tuple(float(f) for f in range(50, 601, 50))
    assert d.interval.ticks_hz == (50.0, 100.0, 150.0, 200.0, 250.0)


@pytest.mark.parametrize("fs, point, interval, padlen", [
    (8_000, (205, 179), (640, 560), 1_600),
    (22_050, (564, 494), (1_764, 1_544), 4_410),
    (44_100, (1_129, 988), (3_528, 3_087), 8_820),
    (96_000, (2_458, 2_151), (7_680, 6_720), 19_200),
    (250_000, (6_400, 5_600), (20_000, 17_500), 50_000),
])
def test_other_rates_keep_the_same_window_in_seconds(fs, point, interval, padlen):
    d = resolve_display(load_config(), fs)
    assert (d.point.nperseg, d.point.noverlap) == point
    assert (d.interval.nperseg, d.interval.noverlap) == interval
    assert d.padlen == padlen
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


@pytest.mark.parametrize("fs, band, order", [(10_000, (100.0, 600.0), 2),
                                              (44_100, (100.0, 600.0), 2),
                                              (10_000, (20.0, 40.0), 2),
                                              (250_000, (150.0, 3_000.0), 3)])
def test_the_settling_time_is_where_the_measured_impulse_response_last_exceeds_its_threshold(
        fs, band, order):
    """The impulse response measured with the transfer-function form of the filter, run through
    lfilter: its last sample above 1e-3 of the peak is the settling time, to one sample."""
    b, a = butter(order, list(band), btype="band", fs=fs)
    n = 4 * fs
    impulse = np.zeros(n)
    impulse[0] = 1.0
    h = np.abs(lfilter(b, a, impulse))
    last = np.flatnonzero(h > 1e-3 * h.max())[-1]
    assert last < n // 2, "premise: the response settles well inside the measured span"
    assert abs(filter_settling_s(band, order, fs) * fs - (last + 1)) <= 1


def test_a_band_that_does_not_settle_in_the_searched_span_returns_that_span():
    """A 20.0-20.5 Hz band rings for longer than 50 periods of 20 Hz (2.5 s), so the searched
    2.5 s comes back as a lower bound."""
    sos = butter(4, [20.0, 20.5], btype="band", fs=10_000, output="sos")
    impulse = np.zeros(10 * 10_000)
    impulse[0] = 1.0
    h = np.abs(sosfilt(sos, impulse))
    assert np.flatnonzero(h > 1e-3 * h.max())[-1] > 25_000, "premise: it rings past 2.5 s"
    assert filter_settling_s((20.0, 20.5), 4, 10_000) == 2.5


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


def test_at_10_khz_the_view_survey_and_audio_settings_are_the_reference_values():
    d = resolve_display(load_config(), 10_000)
    assert (d.colour_span_db, d.floor_below_median_db) == (35.0, 10.0)
    assert (d.view_y_percentile, d.view_max_raw) == (99.9, 2400)
    assert d.spans_samples == (200_000, 10_000, 5_000, 2_500, 1_250, 312)
    assert (d.context_strip_len, d.interval_context_strip_len) == (10_000, 30_000)
    assert (d.survey_columns, d.survey_clip_sigma, d.survey_band_passed) == (1200, 10.0, True)
    assert (d.audio_clip_budget_s, d.audio_headroom) == (0.01, 0.95)
    assert (d.audio_context_len, d.audio_fade_len) == (10_000, 100)
    assert (d.audio_rate, d.audio_resample) == (10_000, (1, 1))
    assert d.point.fs == d.interval.fs == 10_000
    assert d.point.hop_s == 32 / 10_000 and d.interval.bin_hz == 12.5


@pytest.mark.parametrize("text, match", [
    ("marking: {view_y_percentile: 0}\n", "view_y_percentile must be a percentile"),
    ("marking: {audio_clip_budget_s: -0.01}\n", "audio_clip_budget_s must be a number >= 0"),
    ("marking: {audio_clip_budget_s: .inf}\n", "audio_clip_budget_s must be a number >= 0"),
    ("marking: {audio_max_rate_hz: 0}\n", "audio_max_rate_hz must be a positive whole"),
    ("marking: {audio_max_rate_hz: 96000.5}\n", "audio_max_rate_hz must be a positive whole"),
    ("marking: {spans_s: []}\n", "spans_s must be a list of positive"),
    ("marking: {spans_s: [1.0, 0]}\n", "spans_s must be a list of positive"),
    ("marking: {context_strip_s: 0}\n", "context_strip_s must be a positive"),
    ("marking: {interval_context_strip_s: -1}\n", "interval_context_strip_s must be a positive"),
    ("marking: {view_max_raw_samples: 1}\n", "view_max_raw_samples must be a whole number >= 2"),
    ("marking: {view_max_raw_samples: 2400.5}\n", "view_max_raw_samples"),
    ("marking: {audio_context_s: 0}\n", "audio_context_s must be a positive"),
    ("marking: {audio_headroom: 1.5}\n", "audio_headroom must lie in"),
    ("marking: {audio_headroom: 0}\n", "audio_headroom must lie in"),
    ("marking: {audio_fade_s: -0.01}\n", "audio_fade_s must be a number >= 0"),
    ("survey: {columns: 0}\n", "survey.columns must be a positive whole"),
    ("survey: {clip_sigma: -1}\n", "survey.clip_sigma must be a positive"),
    ("survey: {band_passed: 'yes'}\n", "survey.band_passed must be true or false"),
    ("display: {spectrogram: {colour_span_db: 0}}\n", "colour_span_db must be a positive"),
    ("display: {spectrogram: {floor_below_median_db: x}}\n", "floor_below_median_db must be"),
])
def test_view_survey_and_audio_values_the_display_cannot_use_are_refused(tmp_path, text, match):
    with pytest.raises(ValueError, match=match):
        cfg_with(tmp_path, text)


def test_an_audio_context_under_one_sample_at_this_rate_is_refused(tmp_path):
    cfg = cfg_with(tmp_path, "marking: {audio_context_s: 0.00001}\n")
    assert resolve_display(cfg, 100_000).audio_context_len == 1
    with pytest.raises(ValueError, match="audio_context_s .* under one sample at 10000 Hz"):
        resolve_display(cfg, 10_000)


@pytest.mark.parametrize("fs, expect", [(10_000, 2_400), (44_100, 2_400), (96_000, 3_000),
                                        (250_000, 7_812)])
def test_every_point_classs_marking_span_is_drawn_raw_at_any_rate(fs, expect):
    """The 31.25 ms point span is 3000 samples at 96 kHz and 7812 at 250 kHz. The 0.125 s
    interval span (31 250 samples at 250 kHz) does not raise it: interval marks are times."""
    assert resolve_display(load_config(), fs).view_max_raw == expect


def test_an_interval_only_project_does_not_raise_the_raw_view_or_resolve_point_settings(tmp_path):
    """At 1 kHz the default point band (to 600 Hz) and point panel cannot work; a project without
    a point class and without a band-passed survey is not refused for them."""
    cfg = cfg_with(tmp_path, "classes:\n  - {name: sine, kind: interval, hotkey: S, span_s: 10.0,"
                             " colour: '#2ca02c'}\nsurvey: {band_passed: false}\n")
    d = resolve_display(cfg, 1_000)
    assert d.point is None and d.point_band_hz is None and d.padlen is None
    assert d.settling_s is None
    assert d.interval is not None and d.interval.nperseg == 80
    assert d.view_max_raw == 2400
    with pytest.raises(ValueError, match="no band-pass"):
        band_pass(np.zeros((5_000, 1)), 1_000, d)


def test_a_band_passed_survey_still_needs_the_band_without_a_point_class(tmp_path):
    cfg = cfg_with(tmp_path, "classes:\n  - {name: sine, kind: interval, hotkey: S, span_s: 1.0,"
                             " colour: '#2ca02c'}\n")
    with pytest.raises(ValueError, match="point_band_hz tops out.*survey.band_passed"):
        resolve_display(cfg, 1_000)
    assert resolve_display(cfg, 10_000).point_band_hz == (100.0, 600.0)


def test_a_point_only_project_resolves_no_interval_panel(tmp_path):
    cfg = cfg_with(tmp_path, "classes:\n  - {name: pulse, kind: point, hotkey: P, span_s: 0.05,"
                             " colour: '#d62728'}\n")
    d = resolve_display(cfg, 10_000)
    assert d.interval is None and d.point.nperseg == 256 and d.view_max_raw == 2400


@pytest.mark.parametrize("text, match", [
    ("display: {spectrogram: {point: {window_s: 0.0001}}}\n", "under two samples"),
    ("display: {spectrogram: {point: {window_s: 0.0003, overlap_frac: 0.9}}}\n",
     "rounds to the whole 3-sample window"),
])
def test_a_window_that_rounds_to_too_few_samples_is_refused(tmp_path, text, match):
    with pytest.raises(ValueError, match=match):
        resolve_display(cfg_with(tmp_path, text), 10_000)


def test_a_panel_reaching_exactly_the_nyquist_frequency_is_allowed(tmp_path):
    d = resolve_display(cfg_with(tmp_path, "display: {point_band_hz: [100, 400]}\n"), 1_200)
    assert d.point.fmax_hz == 600.0


@pytest.mark.parametrize("fmax, n_bins", [(312.5, 7), (351.5625, 8)])
def test_seven_bins_are_refused_and_eight_allowed(tmp_path, fmax, n_bins):
    """At 10 kHz the 256-sample window spaces bins 39.0625 Hz apart; 78.125 Hz is bin 2."""
    cfg = cfg_with(tmp_path, "display: {spectrogram: {point: {fmin_hz: 78.125, "
                             f"fmax_hz: {fmax}}}}}}}\n")
    if n_bins < MIN_BINS:
        with pytest.raises(ValueError, match="holds 7 bin\\(s\\), fewer than 8"):
            resolve_display(cfg, 10_000)
    else:
        assert resolve_display(cfg, 10_000).point.n_bins == 8


def test_a_lower_edge_on_a_bin_is_counted_and_drawn():
    """At 10 kHz a 150-sample window spaces bins 66.67 Hz apart, and bin 3 is a hair under 200 Hz
    in floating point. It is both counted and drawn: 8 rows, 200 to 666.7 Hz."""
    assert np.fft.rfftfreq(150, 1 / 10_000)[3] < 200.0, "premise: bin 3 sits just under 200 Hz"
    panel = SpectrogramSettings(fs=10_000, nperseg=150, noverlap=0, fmin_hz=200.0, fmax_hz=667.0,
                                ticks_hz=())
    assert panel.rows == (3, 10) and panel.n_bins == 8
    _, f, db = clip_spectrogram(np.zeros(150), 10_000, panel)
    assert f.size == db.shape[0] == 8
    assert f[0] == pytest.approx(200.0) and f[-1] == pytest.approx(10 * 10_000 / 150)


def test_the_rows_drawn_are_the_rows_counted_over_a_grid_of_rates_windows_and_edges():
    cases = 0
    for fs in (8_000, 10_000, 22_050, 44_100):
        for window_s in (0.005, 0.0128, 0.015, 0.0256, 0.08):
            nperseg = round(window_s * fs)
            step = fs / nperseg
            for fmin in (step * k for k in (1, 2, 3, 7)):
                for fmax in (fmin + step * m for m in (7, 9, 12)):
                    if fmax > fs / 2:
                        continue
                    panel = SpectrogramSettings(fs=fs, nperseg=nperseg, noverlap=0, fmin_hz=fmin,
                                                fmax_hz=fmax, ticks_hz=())
                    _, f, _ = clip_spectrogram(np.zeros(nperseg), fs, panel)
                    assert f.size == panel.n_bins, (fs, window_s, fmin, fmax)
                    assert f[0] >= fmin - 1e-6 and f[-1] <= fmax + 1e-6
                    cases += 1
    assert cases > 200


def test_bin_range_keeps_edges_that_sit_on_a_bin_and_drops_those_between():
    assert bin_range(50.0, 250.0, 12.5) == (4, 20)
    assert bin_range(50.1, 249.9, 12.5) == (5, 19)
    step = 10_000 / 725
    assert 400.0 / step > 29, "premise: 400 Hz divides to a hair over bin 29"
    assert bin_range(400.0, 400.0 + 10 * step, step) == (29, 39)


def test_an_explicit_tick_exactly_at_the_panel_top_is_kept(tmp_path):
    d = resolve_display(cfg_with(tmp_path, "display: {axis_ticks_hz: [30, 270, 600, 601]}\n"),
                        10_000)
    assert d.point.ticks_hz == (270.0, 600.0)
    assert d.interval.ticks_hz == (30.0, 270.0)


def test_mains_ticks_start_at_the_first_harmonic_even_from_zero_hz():
    cfg = load_config()
    assert _ticks(cfg, 0.0, 160.0) == (50.0, 100.0, 150.0)
    assert _ticks(cfg, 50.0, 150.0) == (50.0, 100.0, 150.0)


def test_view_spans_round_to_the_nearest_sample(tmp_path):
    """31.27 ms at 10 kHz is 312.7 samples: 313, not 312."""
    d = resolve_display(cfg_with(tmp_path, "marking: {spans_s: [0.03127, 1.0]}\n"), 10_000)
    assert d.spans_samples == (313, 10_000)


def test_a_view_span_or_context_strip_under_one_sample_is_refused(tmp_path):
    cfg = cfg_with(tmp_path, "marking: {spans_s: [1.0, 0.00001]}\n")
    with pytest.raises(ValueError, match="spans_s entry 1e-05 s is under one sample"):
        resolve_display(cfg, 10_000)
    cfg = cfg_with(tmp_path, "marking: {context_strip_s: 0.00001}\nclasses: [{name: sine, kind: "
                             "interval, hotkey: S, span_s: 0.125, colour: '#009e73'}]\n")
    with pytest.raises(ValueError, match="context_strip_s 1e-05 s is under one sample"):
        resolve_display(cfg, 10_000)


@pytest.mark.parametrize("fs, spans, strips", [
    (44_100, (882_000, 44_100, 22_050, 11_025, 5_512, 1_378), (44_100, 132_300)),
    (250_000, (5_000_000, 250_000, 125_000, 62_500, 31_250, 7_812), (250_000, 750_000)),
])
def test_view_spans_and_context_strips_are_their_seconds_at_each_rate(fs, spans, strips):
    d = resolve_display(load_config(), fs)
    assert d.spans_samples == spans
    assert (d.context_strip_len, d.interval_context_strip_len) == strips


@pytest.mark.parametrize("fs, rate, resample, fade", [(10_000, 10_000, (1, 1), 100),
                                                      (96_000, 96_000, (1, 1), 960),
                                                      (192_000, 96_000, (1, 2), 960),
                                                      (250_000, 96_000, (48, 125), 960)])
def test_playback_is_at_most_the_maximum_rate_and_the_fade_is_at_the_playback_rate(
        fs, rate, resample, fade):
    d = resolve_display(load_config(), fs)
    assert (d.audio_rate, d.audio_resample, d.audio_fade_len) == (rate, resample, fade)


# ---------------------------------------------------------------- review settings

def test_the_review_settings_at_10_and_44_1_khz():
    r = resolve_review(load_config(), 10_000)
    assert (r.spectrogram_ceiling_hz, r.interval_panel_hz) == (1000.0, (90.0, 260.0))
    assert (r.interval_panel_span_db, r.min_decision_gap_s) == (30.0, 1.0)
    assert (r.crest_context_s, r.crest_point_min, r.crest_interval_max) == (0.5, 3.0, 2.0)
    assert (r.crest_floor_mult, r.prominence_floor_percentile) == (3.0, 10.0)
    assert (r.crest_min_s, r.crest_edge_trim_s, r.crest_null_quantile) == (0.15, 0.02, 0.99)
    # 10 ms of one value is a dropout; the 120-190 Hz order-4 band settles in about 103 ms.
    assert (r.dropout_min_len, r.envelope_settling_len) == (100, 1028)
    assert r.envelope_point_band_hz == (200.0, 400.0)
    assert r.envelope_interval_band_hz == (120.0, 190.0)
    # 5 ms is 50 and 220.5 samples; each is made odd so the moving average stays centred.
    assert (r.envelope_butter_n, r.envelope_smooth_len) == (4, 51)
    assert resolve_review(load_config(), 44_100).envelope_smooth_len == 221


def test_a_review_ceiling_above_the_nyquist_frequency_is_refused():
    with pytest.raises(ValueError, match="spectrogram_ceiling_hz is 1000 Hz, above the Nyquist"):
        resolve_review(load_config(), 1_500)
    assert resolve_review(load_config(), 2_000).spectrogram_ceiling_hz == 1000.0


def test_review_envelopes_are_resolved_only_for_the_kinds_the_project_marks(tmp_path):
    cfg = cfg_with(tmp_path, "classes:\n  - {name: sine, kind: interval, hotkey: S, span_s: 1.0,"
                             " colour: '#2ca02c'}\nreview: {spectrogram_ceiling_hz: 300,"
                             " interval_panel_hz: [90, 260]}\n")
    r = resolve_review(cfg, 700)
    assert r.envelope_point_band_hz is None and r.envelope_interval_band_hz == (120.0, 190.0)
    cfg = cfg_with(tmp_path, "review: {spectrogram_ceiling_hz: 300}\n")
    with pytest.raises(ValueError, match="envelope.point_band_hz tops out at 400 Hz"):
        resolve_review(cfg, 800)


@pytest.mark.parametrize("text, match", [
    ("review: {min_decision_gap_s: -1}\n", "min_decision_gap_s must be a number >= 0"),
    ("review: {spectrogram_ceiling_hz: 0}\n", "spectrogram_ceiling_hz must be a positive"),
    ("review: {interval_panel_hz: [260, 90]}\n", "interval_panel_hz must be"),
    ("review: {interval_panel_hz: [90, 1200]}\n", "interval_panel_hz tops out at 1200 Hz, above"),
    ("review: {interval_panel_span_db: 0}\n", "interval_panel_span_db must be a positive"),
    ("review: {crest_context_s: 0}\n", "crest_context_s must be a positive"),
    ("review: {crest_interval_max: 7}\n", "crest_interval_max \\(7\\) must be below"),
    ("review: {crest_point_min: -1}\n", "crest_point_min must be a positive"),
    ("review: {crest_null_quantile: 1}\n", "crest_null_quantile must lie in \\(0, 1\\)"),
    ("review: {crest_min_s: 0}\n", "crest_min_s must be a positive"),
    ("review: {dropout_min_s: 0}\n", "dropout_min_s must be a positive"),
    ("review: {crest_edge_trim_s: -1}\n", "crest_edge_trim_s must be a number >= 0"),
    ("review: {envelope: {point_band_hz: [400, 200]}}\n", "envelope.point_band_hz must be"),
    ("review: {envelope: {interval_band_hz: 150}}\n", "envelope.interval_band_hz must be"),
    ("review: {envelope: {butter_n: 0}}\n", "envelope.butter_n must be a positive whole"),
    ("review: {envelope: {smooth_s: 0}}\n", "envelope.smooth_s must be a positive"),
    ("review: {colour_span_db: 35}\n", "unknown setting `review.colour_span_db`"),
    ("marking: {audio_ref_percentile: 99.95}\n", "unknown setting `marking.audio_ref_percentile`"),
])
def test_review_values_that_cannot_work_are_refused(tmp_path, text, match):
    with pytest.raises((ValueError, KeyError), match=match):
        cfg_with(tmp_path, text)
