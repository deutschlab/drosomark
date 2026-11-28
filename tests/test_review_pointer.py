"""Known-truth checks for the unmarked-band pointer, and for the prominence reading shown beside
each proposed point.

Each pointer fixture has a known answer before the pointer runs: a steady tone at a mains
harmonic alone, a 147 Hz event that starts and stops, the same event once marked, and a point
train. The pointer responds to change in the interval band against the clip's own floor, so the
steady tone is the null and the event is the positive control. Thresholds come from the packaged
settings, not from the test.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import butter, hilbert, sosfiltfilt

from drosomark.config import load_config
from drosomark.display import prominence
from drosomark.protocol.review.pointer import floor_trace, pointer_settings, unmarked_stretches

FS = 10_000
CFG = pointer_settings(load_config())


def _clip(seconds=3.0, seed=0, mains=0.005, noise=0.01):
    """White noise plus a steady 150 Hz tone that runs through the whole clip."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FS)) / FS
    return t, noise * rng.standard_normal(len(t)) + mains * np.sin(2 * np.pi * 150 * t)


def _with_event(t, x, a, b, amp=0.02, hz=147.0):
    """A tone that starts and stops, ramped over 10 ms so its edges carry no click."""
    env = np.clip(np.minimum(t - a, b - t) / 0.01, 0, 1)
    return x + amp * env * np.sin(2 * np.pi * hz * t)


def test_the_settings_take_their_bands_from_the_review_envelopes():
    env = load_config()["review"]["envelope"]
    assert CFG["interval_band_hz"] == tuple(env["interval_band_hz"])
    assert CFG["point_band_hz"] == tuple(env["point_band_hz"])
    assert load_config()["review"]["unmarked_pointer"]["enabled"] is False, "off by default"


def test_a_steady_tone_alone_is_never_shaded():
    """The null, over 50 noise draws, at a realistic level and four times hotter."""
    hits = [unmarked_stretches(_clip(seed=s, mains=m)[1], FS, [], [], CFG)
            for s in range(50) for m in (0.005, 0.02)]
    assert not any(hits), [h for h in hits if h]


@pytest.mark.parametrize("seed", range(10))
def test_an_unmarked_event_is_found_where_it_is(seed):
    """12 dB over the steady tone. PREDICTED: one stretch, each edge within 30 ms of 1.0-1.6 s."""
    t, x = _clip(seed=seed)
    got = unmarked_stretches(_with_event(t, x, 1.0, 1.6), FS, [], [], CFG)
    assert len(got) == 1, got
    a, b = got[0]
    assert abs(a - 1.0) < 0.03 and abs(b - 1.6) < 0.03, got


def test_a_weak_event_is_pointed_at_even_when_only_in_part():
    """Only ~6 dB over the tone: shaded in part, never outside the event."""
    t, x = _clip()
    got = unmarked_stretches(_with_event(t, x, 1.0, 1.6, amp=0.01), FS, [], [], CFG)
    assert got, "a 6 dB event was not pointed at at all"
    assert all(0.97 <= a and b <= 1.63 for a, b in got), got


def test_marking_the_event_removes_it_and_an_event_beside_the_mark_stays():
    t, x = _clip()
    y = _with_event(t, _with_event(t, x, 0.8, 1.2), 1.3, 1.7)
    got = unmarked_stretches(y, FS, [(0.8, 1.2)], [], CFG)
    assert len(got) == 1 and 1.25 <= got[0][0] and got[0][1] <= 1.75, got
    assert unmarked_stretches(y, FS, [(0.8, 1.2), (1.3, 1.7)], [], CFG) == []


def test_a_point_train_is_not_shaded():
    """300 Hz clicks every 35 ms ring into the interval band, but their point band is stronger,
    so the band comparison drops them marked or not."""
    _, x = _clip()
    rng = np.random.default_rng(1)
    for on in np.arange(1.0, 1.8, 0.035):
        i = int(on * FS)
        k = np.arange(60)
        x[i:i + 60] += (0.3 * np.sin(2 * np.pi * 300 * k / FS) * np.hanning(60)
                        * (1 + 0.1 * rng.standard_normal()))
    assert unmarked_stretches(x, FS, [], [], CFG) == []
    assert unmarked_stretches(x, FS, [], list(np.arange(1.0, 1.8, 0.035) + 0.003), CFG) == []


@pytest.mark.parametrize("n", [100, 1200, 2 * 600 + 999])
def test_a_clip_too_short_to_trim_returns_nothing(n):
    x = np.random.default_rng(0).standard_normal(n)
    assert floor_trace(x, FS, CFG)[0].size == 0
    assert unmarked_stretches(x, FS, [], [], CFG) == []


def test_a_loud_buzz_above_the_interval_band_is_not_shaded():
    """A loud 210 Hz buzz leaks into the band through the filter skirt; only the band comparison
    drops it."""
    t, x = _clip()
    y = _with_event(t, x, 1.0, 1.6, amp=1.0, hz=210.0)
    _, r = floor_trace(y, FS, CFG)
    assert r.max() > CFG["floor_mult"], "the fixture must raise the band, or the cut is untested"
    assert unmarked_stretches(y, FS, [], [], CFG) == []


def test_an_event_shorter_than_the_minimum_run_is_not_shaded():
    t, x = _clip()
    y = _with_event(t, x, 1.0, 1.04, amp=0.1)
    _, r = floor_trace(y, FS, CFG)
    assert r.max() > CFG["floor_mult"], "the fixture must raise the band, or the run is untested"
    assert unmarked_stretches(y, FS, [], [], CFG) == []


def test_marking_low_carrier_points_clears_them():
    """A dense train with a ~160 Hz carrier sits inside the band and is shaded while unmarked;
    once its points are marked, the pad around them clears it."""
    _, x = _clip()
    k = np.arange(120)
    onsets = np.arange(1.0, 1.8, 0.035)
    for on in onsets:
        i = int(on * FS)
        x[i:i + 120] += 0.3 * np.sin(2 * np.pi * 160 * k / FS) * np.hanning(120)
    assert unmarked_stretches(x, FS, [], [], CFG), "the fixture must hit the known limit"
    assert unmarked_stretches(x, FS, [], list(onsets + 0.006), CFG) == []


def test_a_non_finite_sample_gives_no_trace_rather_than_a_silent_flat_one():
    t, x = _clip()
    y = _with_event(t, x, 1.0, 1.6)
    y[100] = np.nan
    assert floor_trace(y, FS, CFG)[0].size == 0
    assert unmarked_stretches(y, FS, [], [], CFG) == []


def test_a_zero_edge_trim_still_works():
    """A slice written `[trim:-trim]` would be empty at trim 0."""
    t, x = _clip()
    cfg = {**CFG, "edge_trim_s": 0}
    tt, r = floor_trace(_with_event(t, x, 1.0, 1.6), FS, cfg)
    assert len(r) == len(x) and tt[0] == 0.0
    assert len(unmarked_stretches(_with_event(t, x, 1.0, 1.6), FS, [], [], cfg)) == 1


# =============================================================== prominence

def _one_click(dur_s, at_s, amp, channel=1, n_ch=3, seed=1):
    rng = np.random.default_rng(seed)
    n = int(dur_s * FS)
    x = rng.normal(0.0, 0.01, (n, n_ch))
    t = np.arange(-0.006, 0.006, 1 / FS)
    click = np.sin(2 * np.pi * 250 * t) * np.exp(-(t / 0.002) ** 2)
    i = int(at_s * FS)
    x[i - len(click) // 2: i - len(click) // 2 + len(click), channel] += amp * click
    return x


def _env(x):
    sos = butter(4, [200, 400], btype="band", fs=FS, output="sos")
    return np.abs(hilbert(sosfiltfilt(sos, x - x.mean())))


def test_prominence_tracks_amplitude_and_separates_a_click_from_empty_time():
    """PREDICTED: a mark on the click reads far above one on empty noise, and doubling the click
    about doubles the reading. A frequency reading would fail the second half."""
    got = {}
    for amp in (0.1, 0.2):
        env = _env(_one_click(3.0, 1.5, amp)[:, 1])
        got[amp] = prominence(env, np.array([15_000, 4_000]), 40, 10)
    on_mark, on_empty = got[0.1]
    assert on_mark > 5 * on_empty
    assert 1.7 < got[0.2][0] / got[0.1][0] < 2.3


def test_prominence_reads_the_channel_it_is_given():
    x = _one_click(3.0, 1.5, 0.2, channel=1)
    on_1 = prominence(_env(x[:, 1]), np.array([15_000]), 40, 10)[0]
    on_0 = prominence(_env(x[:, 0]), np.array([15_000]), 40, 10)[0]
    assert on_1 > 5 * on_0


def test_the_floor_is_the_quiet_tenth_not_the_median():
    """In a real clip the envelope's median sits well above its quiet tenth, so a median floor
    lets the rest of the clip suppress its own marks. The fixture's noise level drifts to make
    that skew, since stationary noise has median close to its tenth percentile and pins nothing."""
    rng = np.random.default_rng(5)
    n = int(4.0 * FS)
    drift = 1.0 + 3.0 * (0.5 + 0.5 * np.sin(2 * np.pi * np.arange(n) / n * 3))
    x = rng.normal(0, 0.01, n) * drift
    t = np.arange(-0.006, 0.006, 1 / FS)
    click = 0.25 * np.sin(2 * np.pi * 250 * t) * np.exp(-(t / 0.002) ** 2)
    i = int(0.6 * FS)
    x[i - len(click) // 2: i - len(click) // 2 + len(click)] += click
    env = _env(x)
    p10, med = float(np.percentile(env, 10)), float(np.median(env))
    assert 2.0 < med / p10 < 6.0, f"premise: the fixture's skew is {med / p10:.2f}"
    got = prominence(env, np.array([i]), 40, 10)[0]
    peak = float(env[i - 40:i + 40].max())
    assert got == pytest.approx(peak / p10, rel=0.02)


def test_a_window_under_one_sample_still_reads_the_mark():
    assert np.isfinite(prominence(np.arange(10.0), np.array([5]), 0, 10)).all()


def test_prominence_takes_one_channel():
    with pytest.raises(ValueError, match="one channel"):
        prominence(np.zeros((10, 2)), np.array([1]), 2, 10)


def test_the_prominence_window_reaches_half_len_samples_on_both_sides():
    """A peak exactly `half_len` samples after the mark is inside the window, as is one exactly
    `half_len` before; one sample further is not."""
    env = np.ones(101)
    env[60] = 9.0
    assert prominence(env, np.array([50]), 10, 10)[0] == pytest.approx(9.0, rel=1e-9)
    assert prominence(env, np.array([70]), 10, 10)[0] == pytest.approx(9.0, rel=1e-9)
    assert prominence(env, np.array([49]), 10, 10)[0] == pytest.approx(1.0, rel=1e-9)
    assert prominence(env, np.array([71]), 10, 10)[0] == pytest.approx(1.0, rel=1e-9)


def test_an_empty_envelope_gives_nan_for_every_mark_rather_than_raising():
    got = prominence(np.array([]), np.array([0, 5]), 4, 10)
    assert got.shape == (2,) and np.isnan(got).all()


def _through_reader(tmp_path, x, dc=0.0):
    """`x` plus `dc`, written as .npy and read back as the app reads it: the reader takes the
    channel's mean away, so a dropout of zeros arrives as a constant run, not as zeros."""
    from drosomark.readers import load_clip
    path = tmp_path / "clip.npy"
    np.save(path, (x + dc)[:, None])
    (tmp_path / "clip.json").write_text(f'{{"samplerate": {FS}}}')
    y, fs = load_clip(path)
    assert fs == FS
    return y[:, 0]


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("dc", [0.0, 1.87])
def test_a_dropout_read_through_the_reader_does_not_pull_the_floor_down(tmp_path, seed, dc):
    """0.6 s of exact zeros in a 4 s clip is 15 % of it, over the floor's 10th percentile. After
    the reader it is a constant, not zero. Taken into the floor it makes the whole live clip read
    as raised; left out, the steady tone alone is never shaded, and an event elsewhere is still
    found where it is."""
    t, x = _clip(seconds=4.0, seed=seed)
    raw = x.copy()
    raw[int(2.0 * FS):int(2.6 * FS)] = -dc
    y = _through_reader(tmp_path, raw, dc)
    assert not (y[int(2.0 * FS):int(2.6 * FS)] == 0).any(), "premise: the dropout is not zeros"
    assert unmarked_stretches(y, FS, [], [], CFG) == []
    _, ratio = floor_trace(y, FS, CFG)
    live = np.r_[ratio[:int(1.8 * FS)], ratio[int(2.8 * FS):]]
    assert np.median(live) < CFG["floor_mult"], "the live clip reads as raised"
    ev = _through_reader(tmp_path, _with_event(t, raw, 0.8, 1.4), dc)
    got = unmarked_stretches(ev, FS, [], [], CFG)
    assert len(got) == 1 and abs(got[0][0] - 0.8) < 0.03 and abs(got[0][1] - 1.4) < 0.03, got


def test_short_runs_of_one_value_are_kept_in_the_floor():
    """Quiet integer audio repeats a value for a few samples; only a run of
    `review.dropout_min_s` (100 samples at 10 kHz) or more is a dropout."""
    from drosomark.protocol.review.pointer import dropout_mask
    x = np.random.default_rng(0).standard_normal(1_000)
    x[100:199] = 0.25
    x[500:600] = -0.5
    got = np.flatnonzero(dropout_mask(x, FS, CFG))
    assert got.tolist() == list(range(500, 600))
    got = np.flatnonzero(dropout_mask(x, FS, CFG, reach=2))
    assert got.tolist() == list(range(498, 602))
