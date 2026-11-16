"""Audio: the gain each channel plays at, and the WAV bytes."""
from __future__ import annotations

import io

import numpy as np
import pytest
from scipy.io import wavfile

from drosomark.config import load_config
from drosomark.display import audio_reference, clip_audio, resolve_display, wav_bytes

FS = 10_000


def _read(b: bytes) -> tuple[int, np.ndarray]:
    fs, w = wavfile.read(io.BytesIO(b))
    return fs, np.asarray(w, dtype=np.float64)


def _pulse_train(dur_s: float, n_pulses: int = 12, ipi_s: float = 0.036, peak: float = 20.0,
                 seed: int = 0, start_s: float | None = None) -> np.ndarray:
    """Clicks at `peak` times the noise sigma: a fixed amount of song, so a longer clip only
    changes the share of it that is song."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, int(dur_s * FS))
    t = np.arange(-0.005, 0.005, 1 / FS)
    click = np.sin(2 * np.pi * 250 * t) * np.exp(-(t / 0.0015) ** 2)
    click = click / np.abs(click).max() * peak
    start = int(0.25 * len(x)) if start_s is None else int(start_s * FS)
    for k in range(n_pulses):
        i = start + int(k * ipi_s * FS)
        x[i: i + len(click)] += click
    return x


def _at_peak(x: np.ndarray, headroom: float = 0.9) -> np.ndarray:
    """The whole channel at the gain that puts its peak at `headroom` (a zero budget)."""
    return _read(wav_bytes(x, FS, float(audio_reference(x[:, None], FS, 0.0)[0]), headroom))[1]


def _heard_peak_to_noise(dur_s: float) -> float:
    """The default clip_audio output of 1.5 s holding the song: peak over the noise before it."""
    d = resolve_display(load_config(), FS)
    x = _pulse_train(dur_s, start_s=1.0)[:, None]
    a, b = int(0.5 * FS), int(2.0 * FS)
    w = _read(clip_audio(x, FS, d, 0, a, b))[1]
    return float(np.abs(w).max() / w[int(0.1 * FS): int(0.45 * FS)].std())


# ---------------------------------------------------------------- gain

def test_with_the_reference_at_the_peak_no_sample_is_railed_at_either_clip_length():
    """A percentile reference rails a fixed share of samples, which in a long clip is the song."""
    for dur in (2.77, 20.0):
        w = _at_peak(_pulse_train(dur))
        peak = np.abs(w).max()
        assert int((np.abs(np.abs(w) - peak) < 1e-6).sum()) <= 2
        assert peak == pytest.approx(0.9, abs=1e-6)


def test_the_heard_peak_to_noise_does_not_depend_on_the_clip_length():
    """Within 10 % of the truth at both lengths, and the two within 5 % of each other."""
    got = {}
    for dur in (2.77, 20.0):
        raw = _pulse_train(dur)
        truth = np.abs(raw).max() / np.std(raw[: int(0.2 * len(raw))])
        w = _at_peak(raw)
        got[dur] = float(np.abs(w).max() / np.std(w[: int(0.2 * len(w))]))
        assert abs(got[dur] - truth) / truth < 0.10
    assert abs(got[2.77] - got[20.0]) / got[2.77] < 0.05


def test_a_lone_artefact_does_not_bury_the_song():
    """With one sample at 5x the song, the song still plays within 20 dB of full scale."""
    raw = _pulse_train(20.0)
    raw[int(15.0 * FS)] += 5 * np.abs(raw).max()
    w = _at_peak(raw)
    song_db = 20 * np.log10(np.abs(w[: int(14.0 * FS)]).max() / np.abs(w).max())
    assert -20.0 < song_db < 0.0


def test_a_window_plays_at_the_clips_gain_not_its_own():
    """A window of noise plays quieter than a window of song. Scaled by its own peak, each would
    play at full scale."""
    raw = _pulse_train(20.0)
    ref = float(audio_reference(raw[:, None], FS, 0.0)[0])
    song, quiet = raw[int(4.9 * FS): int(5.4 * FS)], raw[int(18.0 * FS): int(18.5 * FS)]
    assert np.abs(song).max() > 3 * np.abs(quiet).max(), "premise: the windows differ in level"
    lvl = {k: np.abs(_read(wav_bytes(seg, FS, ref, 0.95))[1]).max()
           for k, seg in (("song", song), ("quiet", quiet))}
    assert lvl["quiet"] < lvl["song"] / 3
    assert lvl["song"] == pytest.approx(0.95 * np.abs(song).max() / ref, rel=1e-6)


def _levels(n: int, n_loud: int, quiet: float, loud: float, seed: int) -> np.ndarray:
    """|x| == `quiet` except `n_loud` samples at `loud`, with random signs and places."""
    rng = np.random.default_rng(seed)
    x = np.full(n, quiet) * rng.choice([-1.0, 1.0], n)
    x[rng.choice(n, n_loud, replace=False)] = loud
    return x


def test_clip_audio_plays_the_channel_asked_for_at_that_channels_gain():
    """2 s at 10 kHz with the 10 ms default budget: 100 samples may lie above the reference.
    Channel 0 is at 0.2 with 50 samples at 3.0, so its reference is 0.2; channel 1 is at 0.5 with
    150 samples at 2.0, so its reference is 2.0. The samples play at 0.95 / ref, clipped."""
    d = resolve_display(load_config(), FS)
    n = 2 * FS
    x = np.column_stack([_levels(n, 50, 0.2, 3.0, 0), _levels(n, 150, 0.5, 2.0, 1)])
    a, b, k = 5_000, 15_000, d.audio_fade_len
    for c, ref in ((0, 0.2), (1, 2.0)):
        got = _read(clip_audio(x, FS, d, c, a, b))[1]
        np.testing.assert_allclose(got[k:-k], np.clip(x[a + k:b - k, c] * (0.95 / ref), -1, 1),
                                   atol=1e-6)


def test_the_reference_is_the_budget_quantile_per_channel_and_the_peak_where_that_is_zero():
    """A ramp of 10 001 samples from 0 to 1 at 10 kHz: a budget of 5000.5 samples is the median,
    0.5. A budget beyond the clip gives the smallest |x|; a zero budget the peak."""
    ramp = np.linspace(0.0, 1.0, 10_001)
    x = np.column_stack([ramp, -2 * ramp, np.zeros(10_001)])
    x[5, 2] = 4.0
    np.testing.assert_allclose(audio_reference(x, FS, 0.50005), [0.5, 1.0, 4.0])
    np.testing.assert_allclose(audio_reference(x, FS, 0.0), [1.0, 2.0, 4.0])
    np.testing.assert_allclose(audio_reference(np.abs(x[:, :2]) + 0.1, FS, 100.0), [0.1, 0.1])
    assert audio_reference(np.zeros((10, 1)), FS, 0.01)[0] == 0.0


def test_for_a_20_s_clip_at_10_khz_the_default_budget_is_the_99_95th_percentile():
    d = resolve_display(load_config(), FS)
    x = np.random.default_rng(2).standard_normal((20 * FS, 4))
    np.testing.assert_array_equal(audio_reference(x, FS, d.audio_clip_budget_s),
                                  np.percentile(np.abs(x), 99.95, axis=0))


@pytest.mark.parametrize("fs", [10_000, 44_100])
def test_the_samples_above_the_reference_last_at_most_the_budget(fs):
    """Over 3 s and 60 s of noise, about 10 ms of each channel lies above its reference."""
    for dur in (3, 60):
        x = np.random.default_rng(dur).standard_normal((dur * fs, 2))
        above = (np.abs(x) > audio_reference(x, fs, 0.01)).sum(axis=0)
        assert (above <= round(0.01 * fs)).all() and (above >= round(0.01 * fs) - 1).all()


def test_the_heard_song_to_noise_does_not_depend_on_the_clip_length():
    """The same 12-pulse song in a 3 s and a 120 s clip, through clip_audio with the defaults.
    The song stands about 22.8 noise sigmas over the noise; it is heard within 20 % of that, and
    the two clips within 1 % of each other. A share-of-clip reference rails ten times more
    samples in the long clip, which is where the song is."""
    short, long = _heard_peak_to_noise(3.0), _heard_peak_to_noise(120.0)
    raw = _pulse_train(3.0, start_s=1.0)
    truth = np.abs(raw[5_000:20_000]).max() / raw[6_000:9_500].std()
    assert 22.0 < truth < 24.0
    assert short > 0.8 * truth and long > 0.8 * truth
    assert abs(short - long) / short < 0.01


def test_a_reference_passed_in_is_used_as_given():
    d = resolve_display(load_config(), FS)
    x = np.random.default_rng(5).standard_normal((3 * FS, 2))
    ref = float(audio_reference(x[:, 1:2], FS, d.audio_clip_budget_s)[0])
    assert clip_audio(x, FS, d, 1, 1_000, 9_000, ref=ref) == clip_audio(x, FS, d, 1, 1_000, 9_000)
    k = d.audio_fade_len
    louder = _read(clip_audio(x, FS, d, 1, 1_000, 9_000, ref=ref / 2))[1][k:-k]
    base = _read(clip_audio(x, FS, d, 1, 1_000, 9_000, ref=ref))[1][k:-k]
    small = np.abs(base) < 0.4
    assert small.mean() > 0.5
    np.testing.assert_allclose(louder[small], 2 * base[small], rtol=1e-6, atol=1e-7)


def test_clip_audio_fades_the_first_and_last_fade_len_samples():
    """A constant channel at its reference plays 0.95 between the fades, and the 100-sample ramps
    run 0 to 0.95 at the start and 0.95 to 0 at the end."""
    d = resolve_display(load_config(), FS)
    x = np.ones((2 * FS, 1))
    w = _read(clip_audio(x, FS, d, 0, 4_000, 6_000))[1]
    ramp = 0.95 * np.linspace(0.0, 1.0, 100)
    np.testing.assert_allclose(w[:100], ramp, atol=1e-7)
    np.testing.assert_allclose(w[-100:], ramp[::-1], atol=1e-7)
    np.testing.assert_allclose(w[100:-100], 0.95, atol=1e-7)


def test_a_250_khz_clip_plays_at_96_khz_and_keeps_its_pitch():
    """0.5 s of a 1234 Hz tone at 250 kHz plays as 48 000 samples at 96 kHz, peaking at 1234 Hz."""
    fs = 250_000
    d = resolve_display(load_config(), fs)
    t = np.arange(fs) / fs
    x = np.column_stack([np.sin(2 * np.pi * 1_234 * t), 0.5 * np.sin(2 * np.pi * 1_234 * t)])
    b = clip_audio(x, fs, d, 1, 0, fs // 2)
    got_fs, w = wavfile.read(io.BytesIO(b))
    assert b[:4] == b"RIFF" and got_fs == 96_000 and w.dtype == np.float32
    assert w.shape == (48_000,)
    spectrum = np.abs(np.fft.rfft(w * np.hanning(w.size)))
    assert np.fft.rfftfreq(w.size, 1 / got_fs)[np.argmax(spectrum)] == pytest.approx(1_234, abs=2)
    mid = w[5_000:-5_000]
    assert np.abs(mid).max() == pytest.approx(0.95, abs=0.01)


def test_a_clip_at_or_below_the_maximum_rate_is_not_resampled():
    d = resolve_display(load_config(), 96_000)
    x = np.random.default_rng(0).standard_normal((96_000, 1))
    got_fs, w = wavfile.read(io.BytesIO(clip_audio(x, 96_000, d, 0, 0, 10_000)))
    assert got_fs == 96_000 and w.shape == (10_000,)


@pytest.mark.parametrize("kw, match", [
    ({"headroom": 0.0}, "headroom must lie in"), ({"headroom": 1.5}, "headroom must lie in"),
    ({"fade_len": -1}, "fade_len must be >= 0"), ({"ref": float("nan")}, "ref must be a finite"),
    ({"ref": float("inf")}, "ref must be a finite"), ({"ref": -1.0}, "ref must be a finite"),
])
def test_wav_bytes_refuses_values_it_cannot_play(kw, match):
    args = {"ref": 1.0, "headroom": 0.95, "fade_len": 0} | kw
    with pytest.raises(ValueError, match=match):
        wav_bytes(np.ones(100), FS, **args)


def test_clip_audio_and_audio_reference_refuse_one_dimensional_input():
    d = resolve_display(load_config(), FS)
    with pytest.raises(ValueError, match="clip_audio takes \\(samples, channels\\)"):
        clip_audio(np.zeros(1_000), FS, d, 0, 0, 10)
    with pytest.raises(ValueError, match="audio_reference takes"):
        audio_reference(np.zeros(1_000), FS, 0.01)
    with pytest.raises(ValueError, match="budget_s must be"):
        audio_reference(np.zeros((1_000, 1)), FS, -1.0)


# ---------------------------------------------------------------- bytes

@pytest.mark.parametrize("fs", [8_000, 10_000, 44_100, 250_000])
def test_the_bytes_are_a_float32_wav_at_the_clips_rate(fs):
    x = np.sin(2 * np.pi * 200 * np.arange(fs) / fs)
    b = wav_bytes(x, fs, 1.0, 0.95)
    assert b[:4] == b"RIFF" and b[8:12] == b"WAVE"
    got_fs, w = wavfile.read(io.BytesIO(b))
    assert got_fs == fs and w.dtype == np.float32 and w.shape == (fs,)
    np.testing.assert_allclose(w, 0.95 * x, atol=1e-6)


def test_louder_samples_clip_at_full_scale_and_a_zero_reference_is_silence():
    w = _read(wav_bytes(np.array([0.5, 1.0, 3.0, -3.0]), FS, 1.0, 0.5))[1]
    np.testing.assert_allclose(w, [0.25, 0.5, 1.0, -1.0])
    assert not _read(wav_bytes(np.ones(100), FS, 0.0, 0.95))[1].any()
    with pytest.raises(ValueError, match="ref must be"):
        wav_bytes(np.ones(100), FS, -1.0, 0.95)
    with pytest.raises(ValueError, match="one channel"):
        wav_bytes(np.ones((100, 2)), FS, 1.0, 0.95)


def test_the_fades_ramp_both_ends_and_never_overlap():
    w = _read(wav_bytes(np.ones(1_000), FS, 1.0, 1.0, fade_len=100))[1]
    np.testing.assert_allclose(w[:100], np.linspace(0, 1, 100), atol=1e-7)
    np.testing.assert_allclose(w[-100:], np.linspace(1, 0, 100), atol=1e-7)
    assert (w[100:-100] == 1.0).all()
    odd = _read(wav_bytes(np.ones(11), FS, 1.0, 1.0, fade_len=100))[1]
    assert odd[5] == 1.0
    short = _read(wav_bytes(np.ones(10), FS, 1.0, 1.0, fade_len=100))[1]
    np.testing.assert_allclose(short, np.r_[np.linspace(0, 1, 5), np.linspace(1, 0, 5)],
                               atol=1e-7)


def test_the_default_fade_and_context_are_their_seconds_at_each_rate():
    for fs in (10_000, 44_100):
        d = resolve_display(load_config(), fs)
        assert d.audio_fade_len == round(0.01 * fs) and d.audio_context_len == fs


def test_clip_audio_refuses_a_channel_or_range_outside_the_clip():
    d = resolve_display(load_config(), FS)
    x = np.zeros((1_000, 2))
    with pytest.raises(ValueError, match="channel 2"):
        clip_audio(x, FS, d, 2, 0, 10)
    for a, b in ((10, 10), (-10, 5), (0, 1_001)):
        with pytest.raises(ValueError, match="non-empty range"):
            clip_audio(x, FS, d, 0, a, b)
    with pytest.raises(ValueError, match="resolve_display"):
        clip_audio(x, 8_000, d, 0, 0, 10)
