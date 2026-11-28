"""The point band-pass, view height, robust noise, survey, clarity, band envelopes and crest."""
from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
import pytest
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, hilbert, sosfiltfilt, sosfreqz

from drosomark.config import load_config
from drosomark.display import (
    MAD_TO_SIGMA,
    band_envelope,
    band_filter,
    band_pass,
    clarity,
    clarity_null,
    clarity_tail,
    constant_runs,
    crest_factor,
    crest_null,
    crest_reading,
    crest_window,
    level_over_floor,
    own_clarity_null,
    resolve_display,
    resolve_review,
    robust_sigma,
    survey,
    survey_envelope,
    y_reference,
)

FS = 10_000
D = resolve_display(load_config(), FS)


def _bp(x: np.ndarray, fs: int = FS) -> np.ndarray:
    return band_pass(x, fs, D if fs == FS else resolve_display(load_config(), fs))


def _gabor(n: int, centre: int, f_hz: float, fs: int = FS, sigma_ms: float = 1.5) -> np.ndarray:
    """A cosine under a Gaussian, both centred on sample `centre`, so its largest |x| is there."""
    t = (np.arange(n) - centre) / fs
    return np.exp(-0.5 * (t / (sigma_ms / 1000)) ** 2) * np.cos(2 * np.pi * f_hz * t)


def _gain(fs: int, f_hz: float) -> float:
    """Amplitude gain of the band-pass for a sine at `f_hz`, measured away from the clip ends."""
    n = 4 * fs
    t = np.arange(n) / fs
    y = _bp(np.sin(2 * np.pi * f_hz * t)[:, None], fs)[fs // 2: n - fs // 2, 0]
    return float(np.sqrt(2) * np.sqrt(np.mean(y ** 2)))


# ---------------------------------------------------------------- band-pass

def test_the_impulse_response_is_symmetric_about_the_impulse_and_peaks_on_it():
    """Zero phase: h[c - k] == h[c + k] and argmax|h| == c. A one-pass filter fails both."""
    n, c = 8001, 4000
    x = np.zeros((n, 1))
    x[c, 0] = 1.0
    h = _bp(x)[:, 0]
    assert int(np.argmax(np.abs(h))) == c
    k = np.arange(1, 2000)
    assert np.allclose(h[c - k], h[c + k], rtol=0, atol=1e-9 * np.abs(h).max())


@pytest.mark.parametrize("f_hz", [250.0, 450.0])
def test_a_symmetric_pulse_keeps_its_peak_sample(f_hz):
    n, c = 6000, 3001
    x = _gabor(n, c, f_hz)[:, None]
    assert int(np.argmax(np.abs(x[:, 0]))) == c
    assert int(np.argmax(np.abs(_bp(x)[:, 0]))) == c


def test_dc_and_50_hz_are_strongly_attenuated_and_the_band_is_not():
    """DC residual < 1e-6, 50 Hz gain < 0.1, 300 Hz gain within 5 % of 1."""
    n = 4 * FS
    mid = slice(FS // 2, n - FS // 2)
    assert np.abs(_bp(np.full((n, 1), 1.87))[mid, 0]).max() < 1e-6
    assert _gain(FS, 50.0) < 0.1
    assert 0.95 <= _gain(FS, 300.0) < 1.05


@pytest.mark.parametrize("fs", [10_000, 44_100])
def test_an_in_band_tone_passes_and_out_of_band_tones_are_cut_at_this_rate(fs):
    """The band is 100-600 Hz at every rate: 300 Hz within 5 % of 1; 20 Hz and 3 kHz under 0.05."""
    assert 0.95 <= _gain(fs, 300.0) < 1.05
    assert _gain(fs, 20.0) < 0.05
    assert _gain(fs, 3_000.0) < 0.05


@pytest.mark.parametrize("fs", [10_000, 44_100])
@pytest.mark.parametrize("f_hz", [60.0, 100.0, 245.0, 600.0, 1_500.0])
def test_a_tones_gain_is_the_squared_magnitude_of_the_order_2_butterworth(fs, f_hz):
    """Run forward and back, the filter's gain is |H(f)|^2 of the analogue-prototype design, read
    from its frequency response, with no phase shift."""
    sos = butter(2, [100.0, 600.0], btype="bandpass", fs=fs, output="sos")
    h = np.abs(sosfreqz(sos, worN=[f_hz], fs=fs)[1][0]) ** 2
    n = 4 * fs
    x = np.cos(2 * np.pi * f_hz * np.arange(n) / fs)
    y = _bp(x[:, None], fs)[:, 0]
    mid = slice(fs, n - fs)
    np.testing.assert_allclose(y[mid], h * x[mid], rtol=0, atol=2e-3 * max(h, 1e-3))


def test_nine_channels_are_filtered_independently():
    """Zeroing eight of nine channels leaves the ninth channel's output unchanged."""
    x = np.random.default_rng(1).standard_normal((20_000, 9))
    one = np.zeros_like(x)
    one[:, 4] = x[:, 4]
    np.testing.assert_allclose(_bp(one)[:, 4], _bp(x)[:, 4], rtol=0, atol=1e-12)
    assert not _bp(one)[:, [0, 1, 2, 3, 5, 6, 7, 8]].any()


def test_a_clip_shorter_than_the_padding_is_still_filtered_with_zero_phase():
    """501 samples, a quarter of the 2000-sample padding: an impulse in the middle comes out
    symmetric and peaked on its sample."""
    n, c = D.padlen // 4 + 1, D.padlen // 8
    x = np.zeros((n, 1))
    x[c, 0] = 1.0
    h = _bp(x)[:, 0]
    assert int(np.argmax(np.abs(h))) == c
    k = np.arange(1, 200)
    np.testing.assert_allclose(h[c - k], h[c + k], rtol=0, atol=1e-9)


def test_a_clip_under_twice_the_settling_time_warns_with_that_time():
    """The default band-pass settles in 16.9 ms at 10 kHz; 30 ms warns and 40 ms does not."""
    with pytest.warns(UserWarning, match="settling time of 16.9 ms"):
        _bp(np.zeros((300, 1)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _bp(np.zeros((400, 1)))


def test_settings_resolved_for_another_rate_are_refused():
    with pytest.raises(ValueError, match="sampled at 44100 Hz but the display settings"):
        band_pass(np.zeros((1000, 1)), 44_100, D)


# ---------------------------------------------------------------- height and noise

def test_y_reference_is_the_percentile_of_the_absolute_value_per_channel():
    """|[-3, 1, -2]| has median 2; a signed or pooled percentile gives other numbers."""
    col = np.array([-3.0, 1.0, -2.0])
    x = np.stack([col, 2 * col, -col], axis=1)
    np.testing.assert_allclose(y_reference(x, 50.0), [2.0, 4.0, 2.0])


def test_at_the_default_percentile_one_artefact_sample_does_not_set_the_height():
    x = np.ones((10_000, 2))
    x[5_000, 0] = 1_000.0
    x[:, 1] *= -5.0
    np.testing.assert_allclose(y_reference(x, D.view_y_percentile), [1.0, 5.0])


def test_robust_sigma_recovers_gaussian_noise_and_ignores_a_few_spikes():
    """Sigmas 0.5, 3 and 20 within 2 % from 200 000 samples, with 0.5 % of samples at 1000 sigma;
    np.std would be off by more than 10x. A constant channel gives exactly 0."""
    rng = np.random.default_rng(4)
    sig = np.array([0.5, 3.0, 20.0])
    x = rng.standard_normal((200_000, 3)) * sig
    x[rng.choice(200_000, 1_000, replace=False)] += 1_000 * sig
    x = np.column_stack([x, np.full(200_000, 1.87)])
    got = robust_sigma(x)
    np.testing.assert_allclose(got[:3], sig, rtol=0.02)
    assert got[3] == 0.0
    assert (x[:, :3].std(axis=0) > 10 * sig).all(), "premise: the spikes ruin the plain std"
    assert MAD_TO_SIGMA == pytest.approx(1 / 0.6744897501960817, rel=1e-4)


# ---------------------------------------------------------------- survey

def test_the_survey_keeps_a_single_sample_spike_and_flattens_a_dead_channel():
    """+50 sigma on one sample of channel 4 shows, clipped, in exactly its bucket; a constant
    channel is flat and listed as dead."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal((200_000, 9))
    x[:, 7] = 0.0
    x[123_457, 4] = 50.0 * robust_sigma(x)[4]
    env = survey_envelope(x, 1200, 30.0)
    col = np.searchsorted(env["t_start"], 123_457, side="right") - 1
    assert env["hi"][col, 4] == 30.0 and env["clipped"][col, 4]
    assert np.all(env["hi"][np.arange(1200) != col, 4] < 30.0)
    assert env["dead"].tolist() == [False] * 7 + [True, False]
    assert not env["hi"][:, 7].any() and not env["lo"][:, 7].any()


def test_a_channel_with_zero_noise_is_drawn_flat_even_off_zero_and_with_spikes():
    """A constant 1.87 with three spikes has zero MAD: it is dead and drawn at 0, not at 1.87 or
    at its spikes."""
    x = np.random.default_rng(8).standard_normal((10_000, 2))
    x[:, 1] = 1.87
    x[[10, 5_000, 9_000], 1] = [-4.0, 9.0, 3.0]
    env = survey_envelope(x, 100, 10.0)
    assert env["dead"].tolist() == [False, True]
    assert not env["lo"][:, 1].any() and not env["hi"][:, 1].any()
    assert not env["clipped"][:, 1].any()


@pytest.mark.parametrize("n, cols", [(10_007, 1200), (999, 7), (1201, 1200), (50, 1200)])
def test_survey_buckets_tile_the_clip_and_hold_each_buckets_own_min_and_max(n, cols):
    """With n not a multiple of the columns, the buckets still cover every sample once, in order,
    and each cell is the min and max of exactly its own samples in noise units."""
    rng = np.random.default_rng(n)
    x = rng.standard_normal((n, 2)) * [1.0, 7.0]
    env = survey_envelope(x, cols, 1e9)
    start, stop = env["t_start"], env["t_stop"]
    assert len(start) == min(cols, n)
    assert start[0] == 0 and stop[-1] == n and (start[1:] == stop[:-1]).all()
    assert (stop > start).all()
    sig = robust_sigma(x)
    for k in range(len(start)):
        seg = x[start[k]:stop[k]] / sig
        np.testing.assert_allclose(env["lo"][k], seg.min(axis=0))
        np.testing.assert_allclose(env["hi"][k], seg.max(axis=0))


def test_the_survey_band_passes_when_its_setting_says_so():
    """Under a 20 Hz hum at 100x the noise, a 300 Hz pulse is buried in the raw survey and stands
    at the clip limit in the band-passed one, which is the default. The first and last 0.25 s are
    left out: the hum rings in the filter there."""
    rng = np.random.default_rng(5)
    n = 5 * FS
    x = rng.standard_normal(n) + 100 * np.sin(2 * np.pi * 20 * np.arange(n) / FS)
    x += 30 * _gabor(n, n // 2, 300.0)
    x = x[:, None]
    assert D.survey_band_passed
    got = survey(x, FS, D)
    np.testing.assert_allclose(got["hi"], survey_envelope(_bp(x), 1200, 10.0)["hi"])
    raw = survey_envelope(x, D.survey_columns, D.survey_clip_sigma)
    col = np.searchsorted(got["t_start"], n // 2, side="right") - 1
    inner = got["clipped"][60:-60, 0]
    assert got["clipped"][col, 0] and inner.sum() <= 2
    assert not raw["clipped"].any()


# ---------------------------------------------------------------- clarity

def test_clarity_picks_the_channel_where_the_event_stands_furthest_above_its_own_noise():
    """Channel 0 has ten times the gain and ten times the noise, so its event is the loudest in
    absolute terms (40 against 15) but only 4 sigma; channel 1's is 15 sigma."""
    rng = np.random.default_rng(6)
    n = 20_000
    x = rng.standard_normal((n, 3)) * [10.0, 1.0, 1.0]
    lo, hi = 9_900, 10_100
    x[10_000, 0] += 40.0
    x[10_000, 1] += 15.0
    got = clarity(x, lo, hi)
    assert np.abs(x[lo:hi, 0]).max() > np.abs(x[lo:hi, 1]).max(), "premise: channel 0 is louder"
    assert int(np.nanargmax(got)) == 1
    assert got[1] == pytest.approx(15.0, rel=0.25) and got[0] < 8.0


def _alternating(n: int, n_ch: int) -> np.ndarray:
    """+-1 alternating: median 0 and median absolute deviation exactly 1 on every channel."""
    return np.tile(np.where(np.arange(n) % 2, 1.0, -1.0)[:, None], (1, n_ch))


def test_clarity_uses_the_whole_clips_noise_and_flags_a_flat_channel():
    """A +-1 channel has robust noise 1.4826; a 10 inside the window reads 10 / 1.4826. A spike
    of 50 outside the window does not count, and a given noise replaces the clip's own."""
    x = _alternating(10_000, 2)
    x[:, 1] = 0.0
    x[60, 0] = 10.0
    x[5_001, 0] = -50.0
    got = clarity(x, 0, 100)
    assert np.isnan(got[1])
    assert got[0] == pytest.approx(10.0 / 1.4826, rel=1e-12)
    assert clarity(x, 0, 100, np.array([2.0, 1.0]))[0] == 5.0
    with pytest.raises(ValueError, match="non-empty range"):
        clarity(x, 50, 50)


def test_the_clarity_window_holds_lo_and_not_hi():
    """Spikes on samples lo - 1 and hi are outside [lo, hi); one on lo is inside."""
    x = _alternating(1_000, 1)
    x[99, 0], x[200, 0] = -30.0, 40.0
    assert clarity(x, 100, 200)[0] == pytest.approx(1 / 1.4826, rel=1e-12)
    x[100, 0] = -20.0
    assert clarity(x, 100, 200)[0] == pytest.approx(20 / 1.4826, rel=1e-12)


def test_clarity_refuses_a_noise_that_is_not_one_value_per_channel_and_one_dimensional_x():
    x = _alternating(1_000, 3)
    for noise in (np.ones(2), np.ones((3, 1)), 1.0):
        with pytest.raises(ValueError, match="one value per channel"):
            clarity(x, 0, 10, noise)
    with pytest.raises(ValueError, match="clarity takes \\(samples, channels\\)"):
        clarity(np.zeros(1_000), 0, 10)


def test_sixteen_channels_each_read_their_own_clarity():
    """Channel c has noise 1.4826 * (c + 1) and a spike of 10 * (c + 1) * (c + 2): clarity
    (c + 2) * 10 / 1.4826, one value per channel in channel order."""
    scale = np.arange(1, 17, dtype=float)
    x = _alternating(2_000, 16) * scale
    x[501] = 10 * scale * (scale + 1)
    np.testing.assert_allclose(clarity(x, 400, 600), 10 * (scale + 1) / 1.4826, rtol=1e-12)


# ---------------------------------------------------------------- crest factor

def test_a_pulse_train_has_a_high_crest_and_a_tone_a_low_one():
    """Envelopes, not waveforms: a 1 ms spike every 35 ms reads max/mean near 35; a steady level
    reads exactly 1."""
    n = 2 * FS
    train = np.zeros(n)
    for i in range(0, n, 350):
        train[i:i + 10] = 1.0
    crest, a, b = crest_factor(train, FS, 1.0, 0.5)
    assert (a, b) == (0.75, 1.25)
    assert 30 < crest < 40
    assert crest_factor(np.full(n, 3.0), FS, 1.0, 0.5)[0] == 1.0


def test_the_crest_window_slides_inside_the_clip_and_reads_nan_on_silence():
    env = np.ones(2 * FS)
    assert crest_factor(env, FS, 0.0, 0.5)[1:] == (0.0, 0.5)
    assert crest_factor(env, FS, 2.0, 0.5)[1:] == (1.5, 2.0)
    assert crest_factor(env, FS, 1.0, 5.0)[1:] == (0.0, 2.0)
    assert np.isnan(crest_factor(np.zeros(FS), FS, 0.5, 0.5)[0])


def test_a_negative_spike_is_clipped_and_flagged_too():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((200_000, 2))
    x[123_457, 1] = -50.0 * robust_sigma(x)[1]
    env = survey_envelope(x, 1200, 30.0)
    col = np.searchsorted(env["t_start"], 123_457, side="right") - 1
    assert env["lo"][col, 1] == -30.0 and env["clipped"][col, 1]
    assert env["clipped"][:, 1].sum() == 1


def test_survey_bucket_edges_are_whole_samples_within_one_of_k_n_over_columns():
    n, cols = 10_007, 1200
    env = survey_envelope(np.random.default_rng(0).standard_normal((n, 1)), cols, 10.0)
    start = env["t_start"]
    assert start.dtype.kind == "i" and (np.diff(start) > 0).all()
    exact = np.arange(cols) * n / cols
    assert ((start <= exact + 1e-9) & (start > exact - 1)).all()


def test_the_survey_draws_the_raw_trace_when_band_passed_is_off():
    x = np.random.default_rng(9).standard_normal((5 * FS, 2))
    got = survey(x, FS, replace(D, survey_band_passed=False))
    np.testing.assert_array_equal(got["hi"], survey_envelope(x, 1200, 10.0)["hi"])


def test_clarity_is_nan_not_infinite_on_a_constant_channel_with_one_spike():
    x = np.random.default_rng(10).standard_normal((1_000, 2))
    x[:, 1] = 1.87
    x[50, 1] = 5.0
    assert np.isnan(clarity(x, 0, 100)[1])


def test_the_crest_window_includes_both_end_samples():
    """0.75-1.25 s at 10 kHz is 5001 samples holding 14 ten-sample spikes: crest 5001 / 140."""
    n = 2 * FS
    train = np.zeros(n)
    for i in range(0, n, 350):
        train[i:i + 10] = 1.0
    assert crest_factor(train, FS, 1.0, 0.5)[0] == pytest.approx(5001 / 140, rel=1e-12)


def test_the_crest_of_a_stationary_train_is_the_same_wherever_the_window_sits():
    """Within 10 %: the window holds 14 or 15 whole spikes depending on where it falls."""
    n = 4 * FS
    train = np.zeros(n)
    for i in range(0, n, 350):
        train[i:i + 10] = 1.0
    got = [crest_factor(train, FS, a, 0.5)[0] for a in np.linspace(0.5, 3.5, 13)]
    assert max(got) / min(got) < 1.10


def test_a_value_exactly_at_the_clip_limit_is_not_flagged_clipped():
    x = _alternating(1_000, 1)
    x[500, 0] = 10.0 * 1.4826
    x[700, 0] = -10.0 * 1.4826 * (1 + 1e-12)
    env = survey_envelope(x, 100, 10.0)
    assert env["hi"][50, 0] == pytest.approx(10.0) and not env["clipped"][50, 0]
    assert env["clipped"][70, 0] and env["clipped"].sum() == 1


def test_sixteen_channels_each_keep_their_own_survey():
    """Channel c has noise 1.4826 * (c + 1) and a 5-sigma spike in bucket c: every channel's
    spike shows at 5 in its own bucket and nowhere else."""
    scale = np.arange(1, 17, dtype=float)
    x = _alternating(1_600, 16) * scale
    for c in range(16):
        x[c * 100 + 51, c] = 5 * 1.4826 * scale[c]
    env = survey_envelope(x, 16, 10.0)
    hi = env["hi"]
    np.testing.assert_allclose(np.diag(hi), 5.0, rtol=1e-12)
    off = hi[~np.eye(16, dtype=bool)]
    np.testing.assert_allclose(off, 1 / 1.4826, rtol=1e-12)
    assert not env["dead"].any()


@pytest.mark.parametrize("fs", [22_050, 44_100])
def test_the_survey_at_other_rates_finds_a_band_pulse_in_its_bucket(fs):
    """A 300 Hz pulse at 30 sigma in the middle of 5 s of noise stands at the clip limit in the
    column holding it; buckets are that rate's samples."""
    d = resolve_display(load_config(), fs)
    n = 5 * fs
    x = np.random.default_rng(fs).standard_normal(n) + 30 * _gabor(n, n // 2, 300.0, fs)
    got = survey(x[:, None], fs, d)
    assert got["t_stop"][-1] == n and len(got["t_start"]) == 1200
    col = np.searchsorted(got["t_start"], n // 2, side="right") - 1
    assert got["clipped"][col, 0] and got["clipped"][:, 0].sum() <= 3


def test_survey_and_survey_envelope_refuse_one_dimensional_input():
    with pytest.raises(ValueError, match="survey_envelope takes \\(samples, channels\\)"):
        survey_envelope(np.zeros(1_000), 10, 10.0)
    with pytest.raises(ValueError, match="survey takes \\(samples, channels\\)"):
        survey(np.zeros(1_000), FS, D)


# ---------------------------------------------------------------- integer noise

def test_integer_noise_under_one_step_reads_dead_unless_a_floor_is_given():
    """Gaussian noise of 0.4 steps, rounded to whole steps: over half the samples are 0, so the
    MAD is 0. With the quantisation floor 1 / sqrt(12) the channel is live."""
    x = np.round(0.4 * np.random.default_rng(0).standard_normal((100_000, 2)))
    assert (x == 0).mean() > 0.5, "premise: most samples round to zero"
    np.testing.assert_array_equal(robust_sigma(x), [0.0, 0.0])
    floor = 1 / np.sqrt(12)
    np.testing.assert_allclose(robust_sigma(x, floor=floor), [floor, floor])
    noisy = np.random.default_rng(1).standard_normal((100_000, 1)) * 3.0
    assert robust_sigma(noisy, floor=floor)[0] == robust_sigma(noisy)[0]


# ---------------------------------------------------------------- crest factor at other rates

@pytest.mark.parametrize("fs, n_window", [(44_100, 22_051), (250_000, 125_001)])
def test_the_crest_window_is_the_rates_own_samples(fs, n_window):
    """0.75-1.25 s holds samples 0.75 fs to 1.25 fs, both ends included. A level of 1 with one
    sample at 2 reads 2 n / (n + 1)."""
    env = np.ones(2 * fs)
    env[fs] = 2.0
    crest, a, b = crest_factor(env, fs, 1.0, 0.5)
    assert (a, b) == (0.75, 1.25)
    assert crest == pytest.approx(2 * n_window / (n_window + 1), rel=1e-12)


@pytest.mark.parametrize("fs", [44_100, 250_000])
def test_the_crest_window_slides_inside_the_clip_end_at_other_rates(fs):
    env = np.ones(2 * fs)
    assert crest_factor(env, fs, 2.0, 0.5)[1:] == (1.5, 2.0)
    assert crest_factor(env, fs, 1.9, 5.0)[1:] == (0.0, 2.0)


def test_a_crest_window_whose_mean_is_not_positive_is_nan():
    env = np.ones(FS)
    env[::2] = -1.0
    assert np.isnan(crest_factor(env, FS, 0.5, 0.5)[0])
    env[::2] = -3.0
    assert np.isnan(crest_factor(env, FS, 0.5, 0.5)[0])


@pytest.mark.parametrize("context_s", [0.0, -0.5])
def test_a_crest_context_that_is_not_positive_is_refused(context_s):
    with pytest.raises(ValueError, match="context_s must be positive"):
        crest_factor(np.ones(FS), FS, 0.5, context_s)


# ---------------------------------------------------------------- band envelope

R = resolve_review(load_config(), FS)


def _env(x: np.ndarray, band: tuple[float, float], fs: int = FS) -> np.ndarray:
    r = R if fs == FS else resolve_review(load_config(), fs)
    return band_envelope(x, fs, band, r.envelope_butter_n, r.envelope_smooth_len)


@pytest.mark.parametrize("fs", [10_000, 44_100])
def test_an_in_band_tone_has_a_flat_envelope_at_its_amplitude_and_others_are_cut(fs):
    """Amplitude 2 at 300 Hz in the 200-400 Hz band reads 2 within 1 % away from the ends; on a
    DC offset of 5. A 1500 Hz tone reads under 1 % of its amplitude."""
    t = np.arange(4 * fs) / fs
    mid = slice(fs, 3 * fs)
    env = _env(5.0 + 2 * np.sin(2 * np.pi * 300 * t), R.envelope_point_band_hz, fs)
    np.testing.assert_allclose(env[mid], 2.0, rtol=0.01)
    assert _env(2 * np.sin(2 * np.pi * 1_500 * t), R.envelope_point_band_hz, fs)[mid].max() < 0.02


@pytest.mark.parametrize("width", [50, 51])
def test_the_envelope_is_the_centred_moving_average_of_the_unsmoothed_one(width):
    """Away from the ends, the envelope is a 51-sample boxcar over the 1-sample one, centred:
    output i averages samples i - 25 to i + 25. An even width of 50 is widened to 51, so it does
    not sit half a sample to one side."""
    x = np.random.default_rng(4).standard_normal(FS)
    band = R.envelope_point_band_hz
    raw = band_envelope(x, FS, band, 4, 1)
    smooth = band_envelope(x, FS, band, 4, width)
    boxcar = np.convolve(raw, np.ones(51) / 51, mode="valid")
    np.testing.assert_allclose(smooth[25:-25], boxcar, rtol=1e-9, atol=1e-12)
    assert not np.allclose(raw, smooth)


def test_the_review_envelope_width_is_odd_at_every_rate():
    for fs in (8_000, 10_000, 44_100):
        assert resolve_review(load_config(), fs).envelope_smooth_len % 2 == 1


def test_a_large_offset_does_not_disturb_the_envelope_at_the_clip_start():
    """A DC offset of 1000 changes the envelope of a 300 Hz tone by under 1e-6 anywhere, the
    first 20 ms included: the band-pass removes it whatever the padding."""
    t = np.arange(2 * FS) / FS
    tone = np.sin(2 * np.pi * 300 * t + 0.7)
    env = _env(1_000.0 + tone, R.envelope_point_band_hz)
    np.testing.assert_allclose(env, _env(tone, R.envelope_point_band_hz), rtol=0, atol=1e-6)


@pytest.mark.parametrize("band", [(200.0, 400.0), (120.0, 190.0)])
def test_a_clip_cut_from_a_long_recording_reads_its_envelope_near_its_ends(band):
    """The ends are padded for the filter's settling time by even reflection. On ten noise
    clips cut from longer records, the worst error in the first and last 20 ms, in units of the
    envelope's spread, is under scipy's default padding's (27 samples, odd) and under 2."""
    def env(x, padtype, padlen):
        sos = butter(4, list(band), btype="band", fs=FS, output="sos")
        return uniform_filter1d(np.abs(hilbert(sosfiltfilt(sos, x, padtype=padtype,
                                                           padlen=padlen))), 51)
    ours, default = [], []
    for seed in range(10):
        x = np.random.default_rng(seed).standard_normal(10 * FS)
        a, b = 4 * FS + 37 * seed, 6 * FS
        ref = env(x, "even", 3 * FS)[a:b]
        k = FS // 50
        for out, got in ((ours, band_envelope(x[a:b, None], FS, band, 4, 51)[:, 0]),
                         (default, env(x[a:b], "odd", 27))):
            e = np.abs(got - ref) / ref.std()
            out.append(max(e[:k].max(), e[-k:].max()))
    assert np.median(ours) < np.median(default)
    assert np.median(ours) < 2.0


def test_a_click_train_crests_high_and_a_tone_low():
    """In the point band, a 300 Hz tone crests under the review's tone cut of 3, and a train of
    250 Hz clicks every 35 ms crests above it and over three times the tone's."""
    n = 2 * FS
    train = np.zeros(n)
    for i in range(0, n - 100, 350):
        train[i:i + 60] += _gabor(60, 30, 250.0, sigma_ms=1.0)
    rng = np.random.default_rng(0)
    pulses = _env(train + 0.01 * rng.standard_normal(n), R.envelope_point_band_hz)
    tone = _env(np.sin(2 * np.pi * 300 * np.arange(n) / FS) + 0.01 * rng.standard_normal(n),
                R.envelope_point_band_hz)
    c_pulses = crest_factor(pulses, FS, 1.0, R.crest_context_s)[0]
    c_tone = crest_factor(tone, FS, 1.0, R.crest_context_s)[0]
    assert c_tone < R.crest_interval_max < c_pulses
    assert c_pulses > 3 * c_tone


def test_band_envelopes_are_per_channel():
    t = np.arange(2 * FS) / FS
    x = np.column_stack([np.sin(2 * np.pi * 150 * t), 3 * np.sin(2 * np.pi * 300 * t)])
    env = band_envelope(x, FS, R.envelope_interval_band_hz, 4, 50)
    assert env.shape == x.shape
    mid = slice(FS // 2, 3 * FS // 2)
    np.testing.assert_allclose(env[mid, 0], 1.0, rtol=0.01)
    assert env[mid, 1].max() < 0.1


@pytest.mark.parametrize("band, smooth, match", [((200.0, 5_000.0), 50, "must lie inside"),
                                                 ((400.0, 200.0), 50, "must lie inside"),
                                                 ((200.0, 400.0), 0, "smooth_len")])
def test_band_envelope_refuses_a_band_or_width_it_cannot_use(band, smooth, match):
    with pytest.raises(ValueError, match=match):
        band_envelope(np.zeros(FS), FS, band, 4, smooth)


# ---------------------------------------------------------------- the crest reading's cuts

def _crest_reading(x: np.ndarray) -> tuple[float, float]:
    """(level over floor, crest) of the point envelope over the 0.5 s window centred at 2 s."""
    env = _env(x[:, None], R.envelope_point_band_hz)[:, 0]
    crest, a, b = crest_factor(env, FS, 2.0, R.crest_context_s)
    return level_over_floor(env, FS, a, b, R.prominence_floor_percentile), crest


@pytest.mark.parametrize("ipi_ms", [30, 35, 45])
@pytest.mark.parametrize("amp", [4.0, 8.0])
def test_a_melanogaster_pulse_train_is_read_as_transients(ipi_ms, amp):
    """300 Hz Gabor pulses (1.5 ms sd) every 30-45 ms in unit noise, over five noise draws: the
    window stands above the floor cut and crests above the transient cut. At 30 ms a train
    crests near 3, under a cut of 3.5, so the cut is 2.5."""
    n = 4 * FS
    for seed in range(5):
        x = np.random.default_rng(seed).standard_normal(n)
        for c in range(2_000, n - 2_000, ipi_ms * FS // 1000):
            x += amp * _gabor(n, c, 300.0)
        level, crest = _crest_reading(x)
        assert level >= R.crest_floor_mult, (seed, level)
        assert crest > R.crest_point_min, (seed, crest)


def test_noise_alone_and_an_out_of_band_tone_stay_under_the_floor_cut():
    """Noise alone crests 2.3-3.0 in the point band, as high as a pulse train, so the crest is
    read only above the floor cut, which 50 noise draws and a 150 Hz tone in noise never reach."""
    n, t = 4 * FS, np.arange(4 * FS) / FS
    crests = []
    for seed in range(50):
        noise = np.random.default_rng(seed).standard_normal(n)
        for x in (noise, noise + 3 * np.sin(2 * np.pi * 150 * t)):
            level, crest = _crest_reading(x)
            assert level < R.crest_floor_mult, (seed, level)
            crests.append(crest)
    assert max(crests) > R.crest_point_min, "premise: noise alone crests like a pulse train"


@pytest.mark.parametrize("amp", [2.0, 8.0])
@pytest.mark.parametrize("f_hz", [220.0, 300.0, 380.0])
def test_a_sustained_in_band_tone_reads_as_no_transients(amp, f_hz):
    """A tone inside the point band from 1 to 3 s stands above the floor cut and crests under
    the no-transients cut."""
    t = np.arange(4 * FS) / FS
    x = np.random.default_rng(1).standard_normal(t.size)
    x += amp * np.sin(2 * np.pi * f_hz * t) * ((t > 1.0) & (t < 3.0))
    level, crest = _crest_reading(x)
    assert level >= R.crest_floor_mult and crest < R.crest_interval_max, (level, crest)


def test_level_over_floor_is_the_window_mean_over_the_clip_percentile():
    env = np.r_[np.ones(900), np.full(100, 5.0)]
    assert level_over_floor(env, 1_000, 0.9, 0.999, 10) == pytest.approx(5.0)
    assert level_over_floor(env, 1_000, 0.0, 0.5, 10) == pytest.approx(1.0)
    assert np.isnan(level_over_floor(np.zeros(100), 1_000, 0.0, 0.05, 10))


# ---------------------------------------------------------------- clarity's noise reference

@pytest.mark.parametrize("span_s", [0.03125, 0.25, 1.0, 20.0])
def test_the_clarity_null_follows_the_noise_median_at_every_view_width(span_s):
    """Band-passed unit noise: the median clarity over many views lies within 5 % of the null,
    and the null grows with the view (2.7 at 31 ms, 4.5 at 20 s)."""
    d = resolve_display(load_config(), FS)
    y = band_pass(np.random.default_rng(1).standard_normal((60 * FS, 1)), FS, d)
    sig = robust_sigma(y)
    w = round(span_s * FS)
    vals = [clarity(y, i, i + w, sig)[0] for i in range(0, len(y) - w, max(w, len(y) // 300))]
    null = clarity_null(w, FS, d.point_band_hz)
    assert abs(np.median(vals) / null - 1) < 0.08, (np.median(vals), null)


def test_the_clarity_null_counts_every_sample_of_a_raw_trace():
    """The median of the largest |x| of n independent Gaussian samples:
    Phi^-1((1 + 0.5^(1/n)) / 2)."""
    from scipy.stats import norm
    assert clarity_null(1_000, FS, None) == pytest.approx(norm.ppf((1 + 0.5 ** (1 / 1000)) / 2))
    assert clarity_null(1_000, FS, None, 0.95) > clarity_null(1_000, FS, None)


@pytest.mark.parametrize("span_s", [0.03125, 0.25, 1.0])
def test_the_95_percent_null_is_what_band_passed_noise_stays_under(span_s):
    d = resolve_display(load_config(), FS)
    y = band_pass(np.random.default_rng(2).standard_normal((60 * FS, 1)), FS, d)
    sig = robust_sigma(y)
    w = round(span_s * FS)
    vals = np.array([clarity(y, i, i + w, sig)[0]
                     for i in range(0, len(y) - w, max(w // 2, len(y) // 1000))])
    assert 0.92 < np.mean(vals < clarity_null(w, FS, d.point_band_hz, 0.95)) < 0.98


@pytest.mark.parametrize("line_db", [0.0, 6.0, 10.0])
def test_a_steady_line_lowers_what_noise_alone_reads_and_the_own_null_follows_it(line_db):
    """A 150 Hz line over band-passed noise squeezes |x| / sigma: in 125 ms views the median
    clarity falls from the Gaussian 2.5 to 1.7 at +6 dB. The channel's own null tracks the
    measured median within 10 %; the Gaussian figure misses it by more than 20 % at +6 dB."""
    band = (120.0, 190.0)
    rng = np.random.default_rng(4)
    t = np.arange(60 * FS) / FS
    w = rng.standard_normal(len(t))
    s_in = band_filter(w[:, None], FS, band, 4).std()
    x = w + s_in * 10 ** (line_db / 20) * np.sqrt(2) * np.sin(2 * np.pi * 150 * t)
    y = band_filter(x[:, None], FS, band, 4)
    sig = robust_sigma(y)
    n = round(0.125 * FS)
    starts = rng.integers(FS, len(y) - n - FS, 300)
    measured = float(np.median([clarity(y, a, a + n, sig)[0] for a in starts]))
    own = own_clarity_null(clarity_tail(y, sig, 0.05)[0], len(y), n, FS, band)
    gauss = clarity_null(n, FS, band)
    assert abs(own / measured - 1) < 0.10, (own, measured)
    if line_db >= 6:
        assert gauss / measured > 1.2, (gauss, measured)


def test_song_never_raises_the_own_null_over_the_gaussian_one():
    y = np.random.default_rng(5).standard_normal((10 * FS, 1))
    y[::50] = 40.0
    sig = robust_sigma(y)
    n = 1_250
    assert own_clarity_null(clarity_tail(y, sig, 0.05)[0], len(y), n, FS, None) == \
        clarity_null(n, FS, None)


# ---------------------------------------------------------------- crest reading against noise

R10 = resolve_review(load_config(), FS)


def _point_env(x: np.ndarray) -> np.ndarray:
    return band_envelope(x[:, None], FS, R10.envelope_point_band_hz, R10.envelope_butter_n,
                         R10.envelope_smooth_len)[:, 0]


def _read(env: np.ndarray, span=None, view=(9.75, 10.25), live=None):
    a, b = crest_window(len(env), FS, view, R10.crest_context_s, span, R10.crest_min_s,
                        R10.crest_edge_trim_s)
    return crest_reading(env, FS, a, b, R10, live)


def _gabor_train(n, t0, count, ipi_s, f_hz, amp, rng):
    x = np.zeros(n)
    for k in range(count):
        x += amp * _gabor(n, int((t0 + k * ipi_s) * FS), f_hz, sigma_ms=1.0)
    return x


def test_noise_alone_reads_as_transients_in_at_most_two_percent_of_windows():
    """300 windows of 0.5 s of white noise. With a fixed cut of 2.5 and a gate on the mean,
    about 38 % of noise windows crest over the cut; the null-derived cut and the peak gate keep
    the noise reading to the null's 1 %."""
    env = _point_env(np.random.default_rng(21).standard_normal(60 * FS))
    centres = np.random.default_rng(22).uniform(1, 59, 300)
    labels = [_read(env, view=(c - 0.25, c + 0.25)).label for c in centres]
    assert np.mean([lab == "transients" for lab in labels]) <= 0.02
    crests = [crest_factor(env, FS, c, 0.5)[0] for c in centres]
    assert np.mean(np.asarray(crests) > 2.5) > 0.2, "premise: noise crests over the old cut"


def test_the_crest_null_grows_with_the_window_and_is_at_least_three_at_half_a_second():
    args = (FS, R10.envelope_point_band_hz, R10.envelope_butter_n, R10.envelope_smooth_len)
    short = crest_null(*args, 0.15, 10.0, 0.99, 100.0)
    half = crest_null(*args, 0.5, 10.0, 0.99, 100.0)
    assert short[0] < half[0] and half[0] >= 3.0
    assert half[1] > 5.0, "noise alone peaks over five times its 10th percentile"


@pytest.mark.parametrize("gain", [1.3, 2.0, 3.0])
def test_a_broadband_burst_on_its_mark_does_not_read_as_transients(gain):
    """A burst 2.3 to 9.5 dB over the noise, 1 s long, read over its own span: noise is noise at
    any level, so the crest cut holds whatever the gate lets through."""
    hits = 0
    for seed in range(20):
        x = np.random.default_rng(seed).standard_normal(20 * FS)
        x[int(9.5 * FS):int(10.5 * FS)] *= gain
        hits += _read(_point_env(x), span=(9.5, 10.5)).label == "transients"
    assert hits <= 1


@pytest.mark.parametrize("ipi_s", [0.025, 0.040, 0.060])
def test_a_sparse_train_on_its_mark_reads_as_transients(ipi_s):
    """Four 300 Hz pulses 16 times the noise in the point band, under one interval mark: the mark
    is shorter than `crest_min_s`, so the window widens to it and holds the whole train."""
    rng = np.random.default_rng(3)
    x = 0.01 * rng.standard_normal(20 * FS)
    x += _gabor_train(len(x), 10.0, 4, ipi_s, 300.0, 0.5, rng)
    got = _read(_point_env(x), span=(9.99, 10.0 + 3 * ipi_s + 0.01))
    assert got.label == "transients", got


def test_a_strong_tone_on_its_mark_does_not_read_as_transients():
    """A 170 Hz tone 32 times the interval-band noise, 0.3 s and 1 s long and ramped over 10 ms,
    read over its own span, 30 draws each. Its onset rings in the point band: read over the
    whole span, without the edge trim, a few draws read as transients."""
    t = np.arange(20 * FS) / FS
    band = band_filter(np.random.default_rng(0).standard_normal((len(t), 1)), FS,
                       R10.envelope_interval_band_hz, R10.envelope_butter_n).std()
    labels = []
    for dur in (0.3, 1.0):
        a, b = 10 - dur / 2, 10 + dur / 2
        ramp = np.clip(np.minimum(t - a, b - t) / 0.01, 0, 1)
        for seed in range(30):
            x = np.random.default_rng(seed).standard_normal(len(t))
            x += 32 * band * np.sqrt(2) * ramp * np.sin(2 * np.pi * 170.0 * t)
            labels.append(_read(_point_env(x), span=(a, b)).label)
    assert "transients" not in labels, labels


def test_the_crest_window_takes_the_mark_less_its_trim_and_widens_short_marks():
    n = 20 * FS
    assert crest_window(n, FS, (0, 1), 0.5, (2.0, 3.0), 0.15, 0.02) == pytest.approx((2.02, 2.98))
    assert crest_window(n, FS, (0, 1), 0.5, (2.0, 2.05), 0.15, 0.02) == pytest.approx(
        (1.95, 2.10))
    assert crest_window(n, FS, (4.0, 4.5), 0.5) == pytest.approx((4.0, 4.5))
    assert crest_window(n, FS, (19.9, 20.0), 0.5) == pytest.approx((19.5, 20.0))


def test_a_dropout_is_left_out_of_the_crest_floor_and_window():
    """A quarter of the clip held at one value, as the reader hands a dropout on. Its envelope is
    near zero, so taken into the floor it lets plain noise through the gate."""
    rng = np.random.default_rng(7)
    x = rng.standard_normal(20 * FS)
    x[2 * FS:7 * FS] = -0.03
    env = _point_env(x)
    live = ~constant_runs(x, R10.dropout_min_len)
    assert live[:2 * FS].all() and not live[2 * FS:7 * FS].any()
    assert _read(env, view=(12.0, 12.5)).label != "not read", "premise: the dropout lowers it"
    assert _read(env, view=(12.0, 12.5), live=live).label == "not read"


def test_constant_runs_need_their_full_length():
    x = np.arange(30, dtype=float)
    x[5:8] = 1.0
    x[12:22] = 2.0
    assert np.flatnonzero(constant_runs(x, 10)).tolist() == list(range(12, 22))
    assert np.flatnonzero(constant_runs(x, 3)).tolist() == [5, 6, 7, *range(12, 22)]
    assert np.flatnonzero(constant_runs(x, 10, reach=1)).tolist() == list(range(11, 23))
    with pytest.raises(ValueError, match="at least 2"):
        constant_runs(x, 1)
