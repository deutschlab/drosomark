"""View geometry: bounds, stepping, context, click columns, the drawn trace and coverage."""
from __future__ import annotations

import numpy as np
import pytest

from drosomark.display import (
    click_columns,
    context_bounds,
    coverage,
    step_centre,
    trace_frame,
    window_bounds,
)

FS = 10_000


@pytest.mark.parametrize("centre", [0.0, 0.001, 10.0, 19.999, 25.0, -3.0])
def test_a_view_keeps_its_full_width_and_stays_inside_the_clip(centre):
    lo, hi = window_bounds(centre, 0.03125, 200_000, FS)
    assert hi - lo == 312 and 0 <= lo and hi <= 200_000


@pytest.mark.parametrize("fs, width", [(8_000, 1_000), (44_100, 5_512), (96_000, 12_000)])
def test_a_view_at_either_clip_edge_is_slid_back_inside_at_any_rate(fs, width):
    """At the start the view begins on sample 0, at the end it stops on the last sample, and a view
    wider than the clip is the whole clip. 0.125 s at 44.1 kHz is 5512.5 samples: 5512."""
    n = 3 * fs
    assert window_bounds(0.0, 0.125, n, fs) == (0, width)
    assert window_bounds(3.0, 0.125, n, fs) == (n - width, n)
    assert window_bounds(1.5, 10.0, n, fs) == (0, n)
    lo, hi = window_bounds(1.5, 0.125, n, fs)
    assert hi - lo == width and abs((lo + hi) / 2 - 1.5 * fs) <= 1


@pytest.mark.parametrize("span", [0.03125, 0.125, 0.25, 0.5, 1.0])
@pytest.mark.parametrize("fs", [10_000, 44_100])
def test_stepping_through_the_clip_shows_every_sample(span, fs):
    """Stepping by the nominal span (312.5 samples at 31.25 ms and 10 kHz) would skip samples."""
    n = 20 * fs
    seen = np.zeros(n, dtype=bool)
    lo, hi = window_bounds(0.0, span, n, fs)
    for _ in range(n // (hi - lo) + 2):
        coverage(seen, lo, hi)
        lo, hi = window_bounds(step_centre(lo, hi, n, fs, +1), span, n, fs)
    assert seen.all()


def test_a_step_never_leaves_the_clip_and_a_step_back_returns():
    n = 200_000
    lo, hi = window_bounds(0.0, 0.03125, n, FS)
    assert window_bounds(step_centre(lo, hi, n, FS, -1), 0.03125, n, FS) == (lo, hi)
    nxt = window_bounds(step_centre(lo, hi, n, FS, +1), 0.03125, n, FS)
    assert nxt[0] == hi
    assert window_bounds(step_centre(*nxt, n, FS, -1), 0.03125, n, FS) == (lo, hi)


@pytest.mark.parametrize("lo, hi, expect", [(100_000, 100_312, (95_156, 105_156)),
                                            (0, 312, (0, 10_000)),
                                            (199_688, 200_000, (190_000, 200_000)),
                                            (50_000, 70_000, (50_000, 70_000))])
def test_audio_context_is_at_least_its_length_and_slid_inside_the_clip(lo, hi, expect):
    assert context_bounds(lo, hi, 200_000, 10_000) == expect


def test_a_click_column_is_centred_on_its_sample():
    cols = click_columns(1000, 1312, FS)
    assert len(cols) == 312 and cols["n"].iloc[0] == 1000
    np.testing.assert_allclose((cols["t"] + cols["t2"]) / 2, cols["n"] / FS)
    np.testing.assert_allclose(cols["t2"] - cols["t"], 1 / FS)


def test_coverage_reaches_the_whole_clip_when_every_window_is_seen():
    n = 200_000
    seen = np.zeros(n, dtype=bool)
    width = round(0.03125 * FS)
    share = 0.0
    for start in range(0, n, width):
        lo, hi = window_bounds((start + width / 2) / FS, 0.03125, n, FS)
        share = coverage(seen, lo, hi)
    assert share == 1.0


def test_coverage_accumulates_and_counts_overlap_once():
    seen = np.zeros(1000, dtype=bool)
    assert coverage(seen, 0, 100) == 0.1
    assert coverage(seen, 50, 150) == 0.15
    assert coverage(seen, 50, 150) == 0.15
    assert coverage(seen, 900, 1000) == 0.25
    assert seen[:150].all() and not seen[150:900].any() and seen[900:].all()


# ---------------------------------------------------------------- the drawn trace

def test_a_short_view_is_drawn_raw_sample_by_sample():
    x = np.random.default_rng(0).standard_normal((5_000, 3))
    frame, raw = trace_frame(x, FS, 1_000, 1_100, 2_400)
    assert raw and len(frame) == 300
    ch1 = frame[frame["ch"] == 1]
    np.testing.assert_allclose(ch1["t"], np.arange(1_000, 1_100) / FS)
    np.testing.assert_allclose(ch1["lo"], x[1_000:1_100, 1])
    np.testing.assert_array_equal(ch1["lo"], ch1["hi"])


def test_a_decimated_rule_sits_at_its_buckets_centre():
    frame, raw = trace_frame(np.zeros((10_000, 9)), FS, 0, 10_000, 100)
    first = frame[frame["ch"] == 0]["t"].iloc[0]
    assert not raw and first == pytest.approx((0 + 199) / 2 / FS)


def test_a_decimated_view_keeps_a_single_sample_spike_in_its_bucket():
    x = np.zeros((200_000, 2))
    x[123_457, 1] = 7.0
    frame, raw = trace_frame(x, FS, 100_000, 200_000, 2_400)
    ch = frame[frame["ch"] == 1].reset_index(drop=True)
    assert not raw and len(ch) == 1_200
    k = int(np.argmax(ch["hi"]))
    assert ch["hi"][k] == 7.0 and (ch["hi"].drop(k) == 0).all()
    assert abs(ch["t"][k] - 123_457 / FS) < (100_000 / 1_200) / FS
    assert (frame[frame["ch"] == 0]["hi"] == 0).all()


def test_a_tone_too_fast_for_the_columns_fills_every_bucket_rather_than_aliasing():
    """A 1237 Hz tone in a 10 s view drawn in 1200 columns. One sample per column shows a slow
    false wave well below full height; the min/max view is a full-height band in every column."""
    n = 10 * FS
    x = np.sin(2 * np.pi * 1_237 * np.arange(n) / FS)[:, None]
    frame, raw = trace_frame(x, FS, 0, n, 2_400)
    assert not raw
    assert (frame["hi"] > 0.95).all() and (frame["lo"] < -0.95).all()
    one_per_column = x[np.linspace(0, n, 1_200, endpoint=False).astype(int), 0]
    assert (np.abs(one_per_column) < 0.5).mean() > 0.2, "premise: plain decimation aliases"


def test_decimated_buckets_cover_only_the_view():
    """A spike just past the view's end is not drawn in the view's last bucket."""
    x = np.zeros((20_000, 1))
    x[15_000, 0] = 9.0
    frame, _ = trace_frame(x, FS, 5_000, 15_000, 100)
    assert frame["hi"].max() == 0.0
    frame, _ = trace_frame(x, FS, 5_000, 15_001, 100)
    assert frame["hi"].iloc[-1] == 9.0


@pytest.mark.parametrize("lo, hi, max_raw", [(10, 10, 100), (-1, 10, 100), (0, 1001, 100),
                                             (0, 500, 1)])
def test_a_view_outside_the_clip_or_an_unusable_column_budget_is_refused(lo, hi, max_raw):
    with pytest.raises(ValueError, match="trace_frame"):
        trace_frame(np.zeros((1000, 1)), FS, lo, hi, max_raw)


def test_step_centre_is_clamped_at_both_ends_of_the_clip():
    assert step_centre(0, 312, 200_000, FS, -1) == 156 / FS
    assert step_centre(199_688, 200_000, 200_000, FS, +1) == (199_688 + 156) / FS


def test_edge_cases_of_view_and_context_widths():
    assert window_bounds(0.5, 1e-5, 10_000, FS) == (5_000, 5_001)
    assert context_bounds(0, 10, 100, 1_000) == (0, 100)


def test_a_view_exactly_max_raw_long_is_raw_on_sixteen_channels():
    frame, raw = trace_frame(np.zeros((5_000, 16)), FS, 0, 2_400, 2_400)
    assert raw and len(frame) == 16 * 2_400
    frame, raw = trace_frame(np.zeros((5_000, 16)), FS, 0, 2_401, 2_400)
    assert not raw and len(frame) == 16 * 1_200


def test_an_odd_column_budget_gives_half_as_many_buckets_rounded_down():
    frame, raw = trace_frame(np.zeros((5_000, 1)), FS, 0, 5_000, 101)
    assert not raw and len(frame) == 50


def test_a_width_with_a_seven_tenths_remainder_rounds_up():
    """31.27 ms at 10 kHz is 312.7 samples: the view is 313 wide, not 312."""
    lo, hi = window_bounds(1.0, 0.03127, 200_000, FS)
    assert hi - lo == 313


@pytest.mark.parametrize("direction", [0, 2, -2, 0.5])
def test_a_step_direction_other_than_one_either_way_is_refused(direction):
    with pytest.raises(ValueError, match="direction must be -1 or \\+1"):
        step_centre(0, 312, 200_000, FS, direction)


@pytest.mark.parametrize("fs, t0, t1", [(44_100, 1.0, 44_101 / 44_100),
                                        (250_000, 1.0, 1.000004)])
def test_raw_trace_times_are_sample_over_rate_at_other_rates(fs, t0, t1):
    x = np.zeros((2 * fs, 1))
    frame, raw = trace_frame(x, fs, fs, fs + 10, 2_400)
    assert raw
    assert frame["t"].iloc[0] == t0 and frame["t"].iloc[1] == pytest.approx(t1, rel=1e-15)


@pytest.mark.parametrize("fs", [44_100, 250_000])
def test_bucket_centre_times_are_at_the_buckets_centre_at_other_rates(fs):
    """4410 samples in 50 buckets: the first is samples 0-87, centred on 43.5."""
    frame, raw = trace_frame(np.zeros((10_000, 1)), fs, 0, 4_410, 100)
    assert not raw and len(frame) == 50
    assert frame["t"].iloc[0] == pytest.approx(43.5 / fs, rel=1e-12)
    assert frame["t"].iloc[-1] == pytest.approx((4_321 + 4_409) / 2 / fs, rel=1e-12)


@pytest.mark.parametrize("fs, first", [(44_100, 0.5 / 44_100), (250_000, 2e-6)])
def test_click_columns_at_other_rates(fs, first):
    cols = click_columns(1, 3, fs)
    assert cols["t"].iloc[0] == pytest.approx(first, rel=1e-12)
    assert cols["t2"].iloc[-1] == pytest.approx(2.5 / fs, rel=1e-12)


def test_sixteen_channels_each_keep_their_own_samples_raw_and_decimated():
    """Channel c holds c + 100 * sample index, so every row says which channel and sample it is."""
    n = 6_000
    x = np.arange(16)[None, :] + 100.0 * np.arange(n)[:, None]
    frame, raw = trace_frame(x, FS, 10, 20, 2_400)
    assert raw
    for c in range(16):
        np.testing.assert_array_equal(frame[frame["ch"] == c]["lo"], c + 100.0 * np.arange(10, 20))
    frame, raw = trace_frame(x, FS, 0, n, 100)
    assert not raw
    for c in range(16):
        rows = frame[frame["ch"] == c]
        assert rows["lo"].iloc[0] == c and rows["hi"].iloc[-1] == c + 100.0 * (n - 1)
        assert ((rows["lo"] - c) % 100 == 0).all()


def test_trace_frame_refuses_one_dimensional_input():
    with pytest.raises(ValueError, match="trace_frame takes \\(samples, channels\\)"):
        trace_frame(np.zeros(1_000), FS, 0, 10, 100)
