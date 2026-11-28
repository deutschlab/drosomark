"""The event scorer, on marks whose true matches are known."""
import numpy as np
import pandas as pd
import pytest

from drosomark.config import load_config
from drosomark.protocol import score as sc

SCHEMA = load_config().schema          # pulse (point), sine (interval)


def test_points_within_the_tolerance_match_one_to_one():
    s = sc.match_points([0.100, 0.200, 0.300], [0.101, 0.2049, 0.400], tol_s=0.005)
    assert (s.n_ref, s.n_other, s.matched) == (3, 3, 2)
    assert s.pairs == ((0, 0), (1, 1))
    assert s.recall == pytest.approx(2 / 3) and s.precision == pytest.approx(2 / 3)


def test_a_distance_equal_to_the_tolerance_matches():
    # Exact in binary: 0.25 and 0.5 are dyadic, so the distance equals the tolerance exactly.
    assert sc.match_points([0.25], [0.5], tol_s=0.25).matched == 1
    # 1.1 - 1.0 is one float step over 0.1: the round-off allowance still matches it.
    assert sc.match_points([1.0], [1.1], tol_s=0.1).matched == 1
    assert sc.match_points([0.1], [0.10501], tol_s=0.005).matched == 0


def test_one_mark_never_matches_two():
    s = sc.match_points([0.100], [0.099, 0.101], tol_s=0.005)
    assert s.matched == 1 and s.recall == 1.0 and s.precision == 0.5


def test_the_assignment_finds_the_most_pairs_where_greedy_by_distance_would_not():
    # Greedy by distance pairs 0.106 with 0.104 first (2 ms), and 0.100 is then 10 ms from 0.110.
    s = sc.match_points([0.100, 0.106], [0.104, 0.110], tol_s=0.005)
    assert s.matched == 2 and s.pairs == ((0, 0), (1, 1))


def test_marks_shifted_past_the_tolerance_never_match():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 10, 200))
    t = t[np.r_[True, np.diff(t) > 0.05]]          # events at least 50 ms apart
    assert sc.match_points(t, t, 0.005).matched == len(t)
    shifted = sc.match_points(t, t + 0.0051, 0.005)
    assert shifted.matched == 0 and shifted.recall == 0.0 and shifted.f1 == 0.0


def test_point_scores_are_symmetric():
    rng = np.random.default_rng(1)
    a = rng.uniform(0, 5, 80)
    b = np.concatenate([a[:50] + rng.normal(0, 0.003, 50), rng.uniform(0, 5, 20)])
    ab, ba = sc.match_points(a, b, 0.005), sc.match_points(b, a, 0.005)
    assert ab.matched == ba.matched
    assert ab.recall == ba.precision and ab.precision == ba.recall and ab.f1 == ba.f1


def test_empty_sides_give_counts_and_no_ratio():
    s = sc.match_points([], [], 0.005)
    assert (s.matched, s.recall, s.precision, s.f1) == (0, None, None, None)
    s = sc.match_points([0.1], [], 0.005)
    assert s.recall == 0.0 and s.precision is None and s.f1 is None


def test_intervals_score_frames_and_bouts():
    ref = [(0.0, 1.0), (2.0, 3.0)]
    other = [(0.0, 0.5), (2.1, 3.0), (5.0, 6.0)]
    s = sc.match_intervals(ref, other, min_iou=0.5)
    assert s.ref_s == pytest.approx(2.0) and s.other_s == pytest.approx(2.4)
    assert s.overlap_s == pytest.approx(1.4)
    assert s.frame_recall == pytest.approx(0.7) and s.frame_precision == pytest.approx(1.4 / 2.4)
    # IoU 0.5 for the first pair (counts), 0.9 for the second, none for the third.
    assert (s.n_ref, s.n_other, s.matched) == (2, 3, 2)
    assert sc.match_intervals(ref, other, min_iou=0.51).matched == 1


def test_overlapping_bouts_on_one_side_count_their_seconds_once():
    s = sc.match_intervals([(0.0, 1.0), (0.5, 1.5)], [(0.0, 1.5)], min_iou=0.5)
    assert s.ref_s == pytest.approx(1.5) and s.overlap_s == pytest.approx(1.5)


def test_disjoint_intervals_have_no_overlap_and_no_match():
    s = sc.match_intervals([(0.0, 1.0)], [(1.0, 2.0)], min_iou=0.1)
    assert s.overlap_s == 0.0 and s.matched == 0 and s.frame_f1 == 0.0


def test_interval_scores_are_symmetric():
    a = [(0.0, 1.0), (2.0, 2.4), (3.0, 4.0)]
    b = [(0.1, 0.9), (2.2, 2.6), (6.0, 7.0), (3.5, 4.2)]
    ab, ba = sc.match_intervals(a, b, 0.3), sc.match_intervals(b, a, 0.3)
    assert ab.matched == ba.matched and ab.overlap_s == pytest.approx(ba.overlap_s)
    assert ab.frame_recall == pytest.approx(ba.frame_precision)


@pytest.mark.parametrize("bad", [-0.001, float("nan")])
def test_a_bad_tolerance_is_refused(bad):
    with pytest.raises(ValueError):
        sc.match_points([0.1], [0.1], bad)


@pytest.mark.parametrize("bad", [0, 1.01, -0.5])
def test_a_bad_iou_is_refused(bad):
    with pytest.raises(ValueError):
        sc.match_intervals([(0, 1)], [(0, 1)], bad)


def frame(rows):
    return pd.DataFrame(rows, columns=["name", "start_seconds", "stop_seconds", "channel"])


def test_a_clip_is_scored_only_on_the_classes_given_and_totals_keep_the_counts():
    ref = frame([("pulse", 0.1, 0.1, 0), ("pulse", 0.2, 0.2, 1), ("sine", 0.5, 1.0, 0)])
    other = frame([("pulse", 0.101, 0.101, 3), ("sine", 0.5, 0.9, 0)])
    per = sc.score_pairs({"c1": (ref, other, ["pulse"]), "c2": (ref, ref, ["pulse", "sine"])},
                         SCHEMA, tol_s=0.005, min_iou=0.5)
    assert list(zip(per["clip_key"], per["class"], strict=True)) == \
        [("c1", "pulse"), ("c2", "pulse"), ("c2", "sine")]
    tot = sc.totals(per).set_index("class")
    assert (tot.loc["pulse", "n_ref"], tot.loc["pulse", "n_other"],
            tot.loc["pulse", "matched"]) == (4, 3, 3)
    assert tot.loc["pulse", "clips"] == 2 and tot.loc["sine", "frame_recall"] == 1.0


def test_an_iou_equal_to_the_threshold_matches_despite_round_off():
    assert sc.match_intervals([(0, 0.2)], [(0.1, 0.2)], 0.5).matched == 1
    # Non-dyadic times: 0.3 / 0.6 reads as 0.4999999999999999.
    assert sc.match_intervals([(0.1, 0.7)], [(0.4, 0.7)], 0.5).matched == 1
    assert sc.match_intervals([(0.1, 0.7)], [(0.41, 0.7)], 0.5).matched == 0


def test_a_zero_length_interval_is_refused_naming_the_clip():
    with pytest.raises(ValueError, match="stop > start"):
        sc.match_intervals([(0.2, 0.2)], [(0.1, 0.3)], 0.5)
    ref = pd.DataFrame({"name": ["sine"], "start_seconds": [0.2], "stop_seconds": [0.2]})
    with pytest.raises(ValueError, match="clip k1, class sine"):
        sc.score_clip("k1", ref, ref, SCHEMA, ["sine"], 0.01, 0.5)


def test_the_sparse_assignment_gives_the_dense_one(monkeypatch):
    rng = np.random.default_rng(3)
    for _ in range(200):
        a = np.sort(rng.uniform(0, 1, rng.integers(1, 25)))
        b = np.sort(rng.uniform(0, 1, rng.integers(1, 25)))
        monkeypatch.setattr(sc, "DENSE_LIMIT", 10**12)
        dense = sc.match_points(a, b, 0.05)
        monkeypatch.setattr(sc, "DENSE_LIMIT", 0)
        sparse = sc.match_points(a, b, 0.05)
        assert sparse.matched == dense.matched
        cost = [sum(abs(a[i] - b[j]) for i, j in m.pairs) for m in (dense, sparse)]
        assert cost[1] == pytest.approx(cost[0], abs=1e-12)


def test_a_dense_cluster_of_four_thousand_marks_a_side_is_scored():
    import time
    # A mark every ms with a 10 ms tolerance: one cluster of 4000 x 4000 cells, about 20
    # allowed pairs per mark, which a dense assignment holds as a 16-million-cell matrix.
    a = np.arange(4000) * 0.001
    t0 = time.monotonic()
    s = sc.match_points(a, a + 0.0003, 0.01)
    assert s.matched == 4000 and time.monotonic() - t0 < 20
    assert all(i == j for i, j in s.pairs)       # the least total distance pairs each with its own


def test_point_offsets_are_signed_other_minus_reference():
    ref = pd.DataFrame({"name": ["pulse"] * 3, "start_seconds": [0.1, 0.2, 0.5],
                        "stop_seconds": [0.1, 0.2, 0.5]})
    other = pd.DataFrame({"name": ["pulse"] * 2, "start_seconds": [0.102, 0.197],
                          "stop_seconds": [0.102, 0.197]})
    off = sc.point_offsets({"k": (ref, other, {"pulse"})}, SCHEMA, 0.01)["pulse"]
    assert sorted(np.round(off, 6)) == [-0.003, 0.002]


def _per_clip(n_ref, matched, clusters):
    return pd.DataFrame({"clip_key": [f"k{i}" for i in range(len(n_ref))], "class": "pulse",
                         "kind": "point", "n_ref": n_ref, "n_other": n_ref, "matched": matched,
                         "recording": clusters})


def test_the_cluster_bootstrap_is_a_seeded_ratio_of_sums():
    per = _per_clip([10, 10, 100, 5], [10, 0, 50, 5], ["r1", "r1", "r2", "r3"])
    a = sc.cluster_bootstrap(per, "recording", 500, seed=7, conf=0.9)
    b = sc.cluster_bootstrap(per, "recording", 500, seed=7, conf=0.9)
    pd.testing.assert_frame_equal(a, b)
    r = a.set_index("score").loc["recall"]
    assert r["value"] == pytest.approx(65 / 125)          # summed, not a mean of clip recalls
    assert r["n_clusters"] == 3 and r["lo"] <= r["value"] <= r["hi"] and r["lo"] < r["hi"]
    with pytest.warns(UserWarning, match="only 1 cluster"):
        one = sc.cluster_bootstrap(_per_clip([10, 10], [10, 0], ["r1", "r1"]), "recording", 50,
                                   0, 0.9).set_index("score").loc["recall"]
    assert one["lo"] == one["hi"] == pytest.approx(0.5)


def test_the_cluster_bootstrap_refuses_a_clip_with_no_cluster():
    with pytest.raises(ValueError, match="clip k1 has no recording"):
        sc.cluster_bootstrap(_per_clip([1, 1], [1, 1], ["r1", ""]), "recording", 10, 0, 0.9)
