"""Cluster block bootstrap: whole clusters are resampled, reproducibly, and dropped rows warn."""
import warnings

import numpy as np
import pandas as pd
import pytest

from drosomark.stats.bootstrap import (
    MixedClusterLabels,
    cluster_block_bootstrap_indices,
    cluster_bootstrap_quantile,
)
from drosomark.stats.bounds import clopper_pearson_upper


def flat(rep):
    return np.concatenate([np.asarray(b) for b in rep])


# Replicates computed independently for these inputs and generator seeds. They pin the resampling,
# so any change in which clusters are drawn fails here.
REFERENCE_IDS = np.array(["a", "a", "b", "c", "c", "c"])
REFERENCE_REPS_SEED_42 = [
    [[0, 1], [3, 4, 5], [2]],
    [[2], [2], [3, 4, 5]],
    [[0, 1], [3, 4, 5], [0, 1]],
]
REFERENCE_INT_IDS = np.array([3, 1, 1, 2])
REFERENCE_INT_REPS_SEED_0 = [[[0], [3], [3]], [[1, 2], [1, 2], [1, 2]]]


def as_lists(out):
    return [[b.tolist() for b in rep] for rep in out]


def test_replicates_match_the_reference_draws():
    out = cluster_block_bootstrap_indices(REFERENCE_IDS, 3, np.random.default_rng(42))
    assert as_lists(out) == REFERENCE_REPS_SEED_42
    out = cluster_block_bootstrap_indices(REFERENCE_INT_IDS, 2, np.random.default_rng(0))
    assert as_lists(out) == REFERENCE_INT_REPS_SEED_0


def test_every_block_is_one_whole_cluster():
    """Cluster A owns rows 0-2, B rows 3-4, C row 5; a block is exactly one of those row sets."""
    blocks = {"A": {0, 1, 2}, "B": {3, 4}, "C": {5}}
    ids = np.array(["A", "A", "A", "B", "B", "C"])
    out = cluster_block_bootstrap_indices(ids, n_boot=200, rng=np.random.default_rng(0))
    assert out.shape == (200,) and out.dtype == object
    for rep in out:
        assert len(rep) == 3, "each replicate draws as many clusters as there are"
        for block in rep:
            assert set(block.tolist()) in blocks.values()
        counts = np.bincount(flat(rep), minlength=6)
        assert counts[0] == counts[1] == counts[2]
        assert counts[3] == counts[4]


def test_members_of_interleaved_clusters_stay_together():
    """Rows of a cluster need not be adjacent; a block still holds all of them and nothing else."""
    rng = np.random.default_rng(3)
    ids = rng.integers(0, 7, size=60)
    members = {c: set(np.flatnonzero(ids == c).tolist()) for c in np.unique(ids)}
    for rep in cluster_block_bootstrap_indices(ids, 100, np.random.default_rng(5)):
        for block in rep:
            assert len(set(ids[block])) == 1
            assert set(block.tolist()) == members[ids[block][0]]


def test_a_cluster_drawn_twice_is_two_blocks():
    ids = np.array(["A", "A", "B"])
    out = cluster_block_bootstrap_indices(ids, 200, np.random.default_rng(1))
    doubled = [rep for rep in out if [b.tolist() for b in rep].count([0, 1]) == 2]
    assert doubled, "with 200 replicates of two clusters some replicate draws A twice"
    for rep in doubled:
        assert len(rep) == 2 and flat(rep).tolist() == [0, 1, 0, 1]


def test_clusters_are_drawn_uniformly():
    """Each cluster is drawn once per replicate on average, whatever its size."""
    ids = np.repeat(np.arange(5), [1, 2, 5, 10, 30])
    out = cluster_block_bootstrap_indices(ids, 4000, np.random.default_rng(11))
    draws = np.zeros(5)
    for rep in out:
        for block in rep:
            draws[ids[block[0]]] += 1
    mean = draws / len(out)
    # each count is Binomial(5 * 4000, 1/5) / 4000: sd ~ 0.0141, so 0.06 is over 4 sd
    assert np.all(np.abs(mean - 1.0) < 0.06), mean


def test_the_same_seed_gives_the_same_replicates():
    ids = np.array(["A", "A", "B", "C", "C"])
    a = cluster_block_bootstrap_indices(ids, 30, np.random.default_rng(7))
    b = cluster_block_bootstrap_indices(ids, 30, np.random.default_rng(7))
    assert len(a) == len(b) == 30
    assert all(np.array_equal(flat(x), flat(y)) for x, y in zip(a, b, strict=True))


def test_different_seeds_give_different_replicates():
    ids = np.arange(20)
    a = cluster_block_bootstrap_indices(ids, 10, np.random.default_rng(1))
    b = cluster_block_bootstrap_indices(ids, 10, np.random.default_rng(2))
    assert not all(np.array_equal(flat(x), flat(y)) for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize("missing", [None, np.nan])
def test_unlabelled_rows_are_left_out_with_a_warning(missing):
    ids = np.array(["A", "A", missing, "B"], dtype=object)
    with pytest.warns(UserWarning, match=r"dropped 1 row\(s\).*3 labelled rows kept"):
        out = cluster_block_bootstrap_indices(ids, 25, np.random.default_rng(1))
    for rep in out:
        assert 2 not in set(flat(rep).tolist())


def test_nan_in_float_labels_is_left_out():
    ids = np.array([1.0, 1.0, np.nan, 2.0])
    with pytest.warns(UserWarning, match="dropped 1"):
        out = cluster_block_bootstrap_indices(ids, 25, np.random.default_rng(1))
    for rep in out:
        assert len(rep) == 2 and 2 not in set(flat(rep).tolist())


def test_fully_labelled_input_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cluster_block_bootstrap_indices(np.array(["A", "B"]), 5, np.random.default_rng(0))


def test_a_single_cluster_warns_that_the_interval_has_no_width():
    with pytest.warns(UserWarning, match="only 1 cluster"):
        out = cluster_block_bootstrap_indices(np.array(["A", "A"]), 4, np.random.default_rng(0))
    assert all(flat(rep).tolist() == [0, 1] for rep in out)


def test_no_labelled_rows_raises():
    with pytest.warns(UserWarning, match="dropped 2"):
        with pytest.raises(ValueError, match="no labelled clusters"):
            cluster_block_bootstrap_indices(np.array([None, None]), 5, np.random.default_rng(0))
    with pytest.raises(ValueError, match="no labelled clusters"):
        cluster_block_bootstrap_indices(np.array([]), 5, np.random.default_rng(0))


def test_zero_replicates_is_an_empty_result():
    out = cluster_block_bootstrap_indices(np.array(["A", "B"]), 0, np.random.default_rng(0))
    assert out.shape == (0,)


# ------------------------------------------------------------------ cluster_bootstrap_quantile

CLUSTERS = np.repeat(np.arange(10), 10)
CLUSTERED = np.array([1] * 10 + [0] * 90)       # every flag in one cluster
SPREAD = np.array(([1] + [0] * 9) * 10)         # one flag per cluster


def test_the_cluster_bound_matches_the_reference_values():
    def q(flags, conf):
        return cluster_bootstrap_quantile(flags, CLUSTERS, 2000, seed=0, conf=conf)

    assert q(CLUSTERED, 0.95) == pytest.approx(0.3)
    assert q(SPREAD, 0.95) == pytest.approx(0.1)
    assert q(CLUSTERED, 0.99) == pytest.approx(0.4)


def test_clustered_flags_widen_the_bound_the_exact_bound_cannot_see():
    """The same 10 of 100 flags: concentrated in one cluster the bootstrap bound is wider than the
    exact bound, spread one per cluster it is narrower. The exact bound is one number for both."""
    hi_clustered = cluster_bootstrap_quantile(CLUSTERED, CLUSTERS, 2000, seed=0, conf=0.95)
    hi_spread = cluster_bootstrap_quantile(SPREAD, CLUSTERS, 2000, seed=0, conf=0.95)
    assert hi_clustered > clopper_pearson_upper(10, 100, 0.95) > hi_spread


def test_with_no_flags_the_cluster_bound_is_zero():
    assert cluster_bootstrap_quantile(np.zeros(100), CLUSTERS, 500, seed=0, conf=0.95) == 0.0


def test_the_cluster_bound_is_reproducible_under_a_seed():
    flags = np.random.default_rng(9).random(100) < 0.2
    a = cluster_bootstrap_quantile(flags, CLUSTERS, 500, seed=4, conf=0.95)
    assert a == cluster_bootstrap_quantile(flags, CLUSTERS, 500, seed=4, conf=0.95)


def test_the_cluster_bound_rises_with_confidence():
    flags = np.random.default_rng(9).random(100) < 0.2
    ups = [cluster_bootstrap_quantile(flags, CLUSTERS, 2000, seed=0, conf=c)
           for c in (0.5, 0.9, 0.99)]
    assert ups[0] <= ups[1] <= ups[2] and ups[0] < ups[2]


@pytest.mark.parametrize(
    "flags, clusters, kw, match",
    [
        (np.zeros(5), np.zeros(4), {}, "same length"),
        (np.zeros((2, 2)), np.zeros((2, 2)), {}, "1-D"),
        (np.zeros(4), np.arange(4), {"conf": 1.0}, "conf"),
        (np.zeros(4), np.arange(4), {"n_boot": 0}, "n_boot"),
    ],
)
def test_the_cluster_bound_refuses_bad_input(flags, clusters, kw, match):
    args = {"n_boot": 10, "seed": 0, "conf": 0.95} | kw
    with pytest.raises(ValueError, match=match):
        cluster_bootstrap_quantile(flags, clusters, **args)


def test_fewer_than_ten_clusters_warn_that_the_quantile_undercovers():
    flags = np.array([1, 0] * 20)
    with pytest.warns(UserWarning, match="only 4 clusters.*undercovers"):
        cluster_bootstrap_quantile(flags, np.repeat(np.arange(4), 10), 50, seed=0, conf=0.95)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cluster_bootstrap_quantile(flags, np.repeat(np.arange(10), 4), 50, seed=0, conf=0.95)


@pytest.mark.parametrize("labels", [[3, "3", 4, "4"], np.array([3, "3", 4, "4"], dtype=object),
                                    pd.Series([1.0, "a", 1.0, "a"])])
def test_cluster_labels_of_mixed_types_are_refused(labels):
    with pytest.raises(MixedClusterLabels, match="Cast the column to one type"):
        cluster_block_bootstrap_indices(labels, 5, np.random.default_rng(0))
    with pytest.raises(MixedClusterLabels):
        cluster_bootstrap_quantile(np.zeros(4), labels, 5, seed=0, conf=0.95)


def test_numpy_and_python_numbers_are_one_type_of_label():
    out = cluster_block_bootstrap_indices(np.array([1, np.int64(1), 2.0, 2], dtype=object), 3,
                                          np.random.default_rng(0))
    assert len(out) == 3


def test_each_clip_its_own_cluster_is_an_iid_bootstrap():
    """With one row per cluster the replicates are plain resamples of rows with replacement."""
    rng_a, rng_b = np.random.default_rng(3), np.random.default_rng(3)
    reps = cluster_block_bootstrap_indices(np.arange(20), 4, rng_a)
    for rep in reps:
        assert all(len(b) == 1 for b in rep)
        np.testing.assert_array_equal(np.concatenate(rep),
                                      rng_b.choice(np.arange(20), size=20, replace=True))
