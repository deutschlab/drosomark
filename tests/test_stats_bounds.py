"""The exact one-sided bound and the audit-size ladder."""
import math
from itertools import pairwise

import numpy as np
import pytest
from scipy.stats import beta, binom

from drosomark.stats.bounds import (
    audit_ladder,
    checkpoints,
    clopper_pearson_upper,
    false_clean_probability,
)

# Reference values computed independently for these inputs. They pin the numbers, so any change
# in the bound's behaviour fails here.
REFERENCE_UPPER = [
    # (k, n, conf, upper)
    (0, 1, 0.95, 0.95),
    (0, 10, 0.95, 0.2588655508930522),
    (1, 10, 0.95, 0.39416330243650466),
    (3, 40, 0.95, 0.18258685001590122),
    (0, 59, 0.95, 0.04950760988822693),
    (2, 124, 0.95, 0.04990017122831202),
    (0, 90, 0.99, 0.04988149268185628),
    (5, 50, 0.99, 0.24155264374647567),
    (7, 20, 0.9, 0.5180307573182055),
    (9, 10, 0.95, 0.9948838031081763),
]
REFERENCE_LADDER = [
    # (tol, conf, ladder to max_k = 4)
    (0.05, 0.95, [59, 93, 124, 153, 181]),
    (0.05, 0.99, [90, 130, 165, 198, 229]),
    (0.1, 0.95, [29, 46, 61, 76, 89]),
    (0.02, 0.9, [114, 194, 265, 333, 398]),
    (0.2, 0.8, [8, 14, 21, 27, 33]),
]


# ------------------------------------------------------------------ clopper_pearson_upper


@pytest.mark.parametrize("k, n, conf, expected", REFERENCE_UPPER)
def test_the_bound_matches_the_reference_values(k, n, conf, expected):
    assert clopper_pearson_upper(k, n, conf) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("n", [1, 2, 7, 59, 90, 500])
@pytest.mark.parametrize("conf", [0.8, 0.95, 0.99])
def test_with_no_events_the_bound_has_its_closed_form(n, conf):
    assert clopper_pearson_upper(0, n, conf) == pytest.approx(1 - (1 - conf) ** (1 / n), rel=1e-9)


@pytest.mark.parametrize("n", [2, 5, 40])
@pytest.mark.parametrize("conf", [0.9, 0.95, 0.99])
def test_with_one_non_event_the_bound_has_its_closed_form(n, conf):
    # P(X <= n-1 | p) = 1 - p**n, so the limit solves p**n = conf.
    assert clopper_pearson_upper(n - 1, n, conf) == pytest.approx(conf ** (1 / n), rel=1e-9)


@pytest.mark.parametrize("k, n", [(0, 5), (1, 20), (3, 40), (10, 100), (49, 50)])
@pytest.mark.parametrize("conf", [0.9, 0.95, 0.99])
def test_the_bound_is_the_rate_at_which_k_or_fewer_has_probability_one_minus_conf(k, n, conf):
    """At the bound, k or fewer events has binomial probability 1 - conf."""
    upper = clopper_pearson_upper(k, n, conf)
    assert binom.cdf(k, n, upper) == pytest.approx(1 - conf, rel=1e-6)
    assert upper == pytest.approx(beta.ppf(conf, k + 1, n - k), rel=1e-12)


def test_the_bound_is_one_with_no_trials_or_all_events():
    assert clopper_pearson_upper(0, 0, 0.95) == 1.0
    assert clopper_pearson_upper(5, 5, 0.95) == 1.0
    assert clopper_pearson_upper(1, 1, 0.5) == 1.0


def test_the_bound_lies_above_the_observed_rate():
    for n in (1, 10, 100):
        for k in range(n):
            assert k / n < clopper_pearson_upper(k, n, 0.95) < 1.0


def test_the_bound_falls_with_more_trials_and_rises_with_more_events():
    for k in range(4):
        uppers = [clopper_pearson_upper(k, n, 0.95) for n in range(k + 1, 300)]
        assert all(a > b for a, b in pairwise(uppers))
    for n in (10, 100):
        uppers = [clopper_pearson_upper(k, n, 0.95) for k in range(n + 1)]
        assert all(a < b for a, b in pairwise(uppers))


def test_the_bound_rises_with_confidence():
    uppers = [clopper_pearson_upper(2, 50, c) for c in (0.5, 0.8, 0.9, 0.95, 0.99, 0.999)]
    assert all(a < b for a, b in pairwise(uppers))


def test_the_exact_bound_passes_a_flawless_audit_of_the_size_a_wilson_bound_would_fail():
    """At 0 of 59 the exact 95% bound is under 5% and the Wilson z = 1.96 limit is not."""
    z = 1.96
    wilson_upper_at_zero = z**2 / (59 + z**2)
    assert wilson_upper_at_zero > 0.05
    assert clopper_pearson_upper(0, 59, 0.95) < 0.05


@pytest.mark.parametrize("k, n", [(-1, 5), (6, 5), (0, -1), (-1, -1)])
def test_impossible_counts_are_refused(k, n):
    with pytest.raises(ValueError, match="0 <= k <= n"):
        clopper_pearson_upper(k, n, 0.95)


def test_fractional_counts_are_refused():
    with pytest.raises(TypeError):
        clopper_pearson_upper(1.0, 10, 0.95)


def test_numpy_integer_counts_are_accepted():
    assert clopper_pearson_upper(np.int64(3), np.int32(40), 0.95) == \
        clopper_pearson_upper(3, 40, 0.95)


@pytest.mark.parametrize("conf", [0.0, 1.0, -0.1, 1.5, math.nan])
def test_a_confidence_outside_the_unit_interval_is_refused(conf):
    with pytest.raises(ValueError, match="conf"):
        clopper_pearson_upper(1, 10, conf)


# ------------------------------------------------------------------ audit_ladder


@pytest.mark.parametrize("tol, conf, expected", REFERENCE_LADDER)
def test_the_ladder_matches_the_reference_values(tol, conf, expected):
    assert audit_ladder(tol, conf, max_k=4) == expected
    assert audit_ladder(tol, conf) == expected[:3]


@pytest.mark.parametrize("tol, conf, _", REFERENCE_LADDER)
def test_each_rung_is_the_smallest_size_that_passes(tol, conf, _):
    for k, n in enumerate(audit_ladder(tol, conf, max_k=4)):
        assert clopper_pearson_upper(k, n, conf) < tol <= clopper_pearson_upper(k, n - 1, conf)


def test_the_ladder_climbs_with_each_event_and_with_confidence():
    lad95, lad99 = audit_ladder(0.05, 0.95, max_k=5), audit_ladder(0.05, 0.99, max_k=5)
    assert all(a < b for a, b in pairwise(lad95))
    assert all(a < b for a, b in zip(lad95, lad99, strict=True))


def test_the_first_rung_at_no_events_has_its_closed_form():
    # 1 - (1 - conf)**(1/n) < tol  <=>  n > log(1 - conf) / log(1 - tol)
    for tol, conf in ((0.05, 0.95), (0.05, 0.99), (0.01, 0.95), (0.3, 0.6)):
        assert audit_ladder(tol, conf, max_k=0) == [
            math.floor(math.log(1 - conf) / math.log(1 - tol)) + 1
        ]


@pytest.mark.parametrize("tol, conf", [(0.0, 0.99), (1.0, 0.99), (0.05, 1.0), (0.05, 0.0)])
def test_the_ladder_refuses_settings_no_audit_could_ever_satisfy(tol, conf):
    with pytest.raises(ValueError, match="must lie in"):
        audit_ladder(tol, conf)


def test_the_ladder_refuses_a_size_beyond_its_search_limit():
    with pytest.raises(ValueError, match="no audit size up to 58"):
        audit_ladder(0.05, 0.95, max_n=58)
    assert audit_ladder(0.05, 0.95, max_k=0, max_n=59) == [59]


def test_the_ladder_refuses_a_negative_event_count():
    with pytest.raises(ValueError, match="max_k"):
        audit_ladder(0.05, 0.95, max_k=-1)


def test_a_bound_equal_to_the_tolerance_does_not_pass():
    """At 0 of 1 the 95% bound is exactly 0.95. The ladder needs the bound strictly below the
    tolerance, so at a tolerance of 0.95 one clip is not enough and two are."""
    assert clopper_pearson_upper(0, 1, 0.95) == 0.95
    assert audit_ladder(0.95, 0.95, max_k=0) == [2]
    assert clopper_pearson_upper(0, 2, 0.95) < 0.95


def test_the_confidence_level_must_be_given():
    with pytest.raises(TypeError):
        clopper_pearson_upper(1, 10)


def _false_clean_rate(p, conf, tol, first, last):
    """Exact chance that a group with true error rate `p` is called clean when the bound is
    re-checked after every clip from `first` to `last`, stopping at the first pass.
    """
    dist = np.zeros(last + 2)
    dist[0] = 1.0                       # probability of k wrong so far, among paths still going
    passed = 0.0
    for n in range(1, last + 1):
        dist[1:] = dist[1:] * (1 - p) + dist[:-1] * p
        dist[0] *= 1 - p
        if n >= first:
            k = 0
            while k < n and beta.ppf(conf, k + 1, n - k) < tol:
                k += 1
            passed += dist[:k].sum()
            dist[:k] = 0.0
    return passed


def test_rechecking_after_every_clip_spends_several_times_what_the_checkpoints_do():
    """Why the checkpoints exist. At the tolerance, re-reading the 99% bound after every clip
    from 90 to 800 passes a group with probability 0.054, five times 1 - conf, and 0.20 at 95%;
    one look at 90 spends 0.01. The library's checkpoints at the same settings stay within
    1 - conf, and its own recursion agrees with this one on a single look."""
    assert _false_clean_rate(0.05, 0.99, 0.05, 90, 800) == pytest.approx(0.0542, abs=5e-4)
    assert _false_clean_rate(0.05, 0.95, 0.05, 90, 800) == pytest.approx(0.1998, abs=5e-4)
    one_look = _false_clean_rate(0.05, 0.99, 0.05, 90, 90)
    assert one_look == pytest.approx(0.0099, abs=5e-4)
    assert false_clean_probability([90], 0.05) == pytest.approx(one_look, rel=1e-9)
    for conf in (0.99, 0.95):
        rungs = checkpoints(0.05, conf, 2, 90)
        assert false_clean_probability(rungs, 0.05) <= 1 - conf
        assert _false_clean_rate(0.05, conf, 0.05, 90, 800) > 3 * (1 - conf)
