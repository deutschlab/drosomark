"""The checkpoint rule's placement and its false-clean chance, checked against independent
references: a one-clip-at-a-time binomial recursion with a linear scan, and a recursion over a
finite set of clips drawn without replacement."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import beta

from drosomark.config import load_config
from drosomark.stats.bounds import (
    audit_ladder,
    checkpoints,
    clopper_pearson_upper,
    false_clean_probability,
    finite_clean_probability,
    round_alpha,
)

CONF, TOL, SLIPS, MIN_FIRST = 0.99, 0.05, 2, 90


# ------------------------------------------------------------------------ the references

def ref_false_clean(rungs: list[int], p: float, max_slips: int | None = None) -> float:
    """One clip at a time: the chance of each wrong count among paths not yet clean, absorbing
    the paths with at most k wrong at checkpoint k."""
    top = len(rungs) - 1 if max_slips is None else max_slips
    dist = np.zeros(top + 2)          # the last cell collects counts past the allowance
    dist[0] = 1.0
    out, at = 0.0, 0
    for k, n in enumerate(rungs):
        while at < n:
            nxt = dist * (1 - p)
            nxt[1:] += dist[:-1] * p
            nxt[-1] += dist[-1] * p
            dist, at = nxt, at + 1
        out += dist[:k + 1].sum()
        dist[:k + 1] = 0.0
    return float(out)


def ref_ladder(tol: float, level: float, k: int) -> int:
    """The smallest n whose exact bound with k wrong is below tol, by linear scan."""
    n = k + 1
    while beta.ppf(level, k + 1, n - k) >= tol:
        n += 1
    return n


def ref_checkpoints(tol: float, level: float, max_slips: int, min_first: int) -> list[int]:
    """Each checkpoint by linear scan from its floor until the cumulative false-clean chance at
    `tol` is within (k + 1) / (max_slips + 1) of 1 - level."""
    alpha = 1.0 - level
    out: list[int] = []
    for k in range(max_slips + 1):
        n = max(ref_ladder(tol, level, k), min_first, out[-1] + 1 if out else 1)
        while ref_false_clean(out + [n], tol, max_slips) > alpha * (k + 1) / (max_slips + 1):
            n += 1
        out.append(n)
    return out


def ref_false_clean_finite(rungs: list[int], n_clips: int, n_wrong: int) -> float:
    """The exact chance that a uniform shuffle of `n_clips` clips, `n_wrong` of them wrong, is
    called clean at a checkpoint: drawn one clip at a time without replacement. Checkpoints past
    `n_clips` are never reached; such a group ends as a census, which is exact."""
    top = len(rungs) - 1
    dist = np.zeros(top + 2)
    dist[0] = 1.0
    out, at = 0.0, 0
    for k, n in enumerate(rungs):
        if n > n_clips:
            break
        while at < n:
            w = np.arange(top + 2)
            left = n_clips - at
            q = np.clip((n_wrong - w) / left, 0.0, 1.0)
            q[-1] = min(1.0, max(0.0, (n_wrong - (top + 1)) / left))
            nxt = dist * (1 - q)
            nxt[1:] += dist[:-1] * q[:-1]
            nxt[-1] += dist[-1] * q[-1]
            dist, at = nxt, at + 1
        out += dist[:k + 1].sum()
        dist[:k + 1] = 0.0
    return float(out)


# ------------------------------------------------------------------------- the defaults

# Computed by the references above, and by a second recursion written separately from this file.
DEFAULT_ROUNDS = {1: [125, 162, 193], 2: [139, 177, 210], 3: [152, 193, 227],
                  4: [166, 207, 244]}


@pytest.mark.parametrize("round_no, expected", sorted(DEFAULT_ROUNDS.items()))
def test_the_default_checkpoints_of_each_round(round_no, expected):
    level = 1 - round_alpha(CONF, round_no)
    got = checkpoints(TOL, level, SLIPS, MIN_FIRST)
    assert got == expected
    assert ref_checkpoints(TOL, level, SLIPS, MIN_FIRST) == expected
    assert false_clean_probability(got, TOL) <= round_alpha(CONF, round_no)


def test_round_one_spends_its_pinned_false_clean_chance():
    fc = false_clean_probability(DEFAULT_ROUNDS[1], TOL)
    assert fc == pytest.approx(0.00498245, abs=5e-9)
    assert ref_false_clean(DEFAULT_ROUNDS[1], TOL) == pytest.approx(fc, rel=1e-10)


GRID = [(tol, conf, slips, first)
        for tol in (0.05, 0.1, 0.2)
        for conf in (0.9, 0.95, 0.99)
        for slips in (0, 1, 2)
        for first in (1, 30)]


@pytest.mark.parametrize("tol, conf, slips, first", GRID)
def test_checkpoints_match_a_linear_scan_reference(tol, conf, slips, first):
    assert checkpoints(tol, conf, slips, first) == ref_checkpoints(tol, conf, slips, first)


@pytest.mark.parametrize("tol, conf, slips, first", GRID)
def test_the_false_clean_chance_matches_a_one_clip_recursion(tol, conf, slips, first):
    rungs = checkpoints(tol, conf, slips, first)
    for p in (0.0, tol / 2, tol, 2 * tol, 1.0):
        assert false_clean_probability(rungs, p) == pytest.approx(ref_false_clean(rungs, p),
                                                                  abs=1e-12)


@pytest.mark.parametrize("tol, conf, slips, first", GRID)
def test_every_checkpoint_s_exact_bound_is_strictly_below_the_tolerance(tol, conf, slips, first):
    rungs = checkpoints(tol, conf, slips, first)
    for k, n in enumerate(rungs):
        assert clopper_pearson_upper(k, n, conf) < tol, (k, n)
    assert all(b > a for a, b in zip(rungs, rungs[1:], strict=False))
    assert rungs[0] >= first


def test_the_false_clean_chance_falls_as_the_true_rate_rises():
    rungs = DEFAULT_ROUNDS[1]
    rates = np.linspace(TOL, 0.5, 46)
    fc = [false_clean_probability(rungs, p) for p in rates]
    assert all(b < a for a, b in zip(fc, fc[1:], strict=False))


def test_a_flawless_group_is_always_clean_and_a_nearly_flawless_one_usually():
    """At p = 0.01 the rule passes a group with probability 0.714, the value both references
    give at the default round-1 checkpoints."""
    rungs = DEFAULT_ROUNDS[1]
    assert false_clean_probability(rungs, 0.0) == 1.0
    pass_rate = false_clean_probability(rungs, 0.01)
    assert pass_rate == pytest.approx(0.714047, abs=1e-6)
    assert ref_false_clean(rungs, 0.01) == pytest.approx(pass_rate, rel=1e-10)


# ------------------------------------------------------------------- without replacement

def _finite_grid(rungs: list[int]) -> list[int]:
    return sorted({*range(rungs[0], rungs[-1] + 40), *range(rungs[-1] + 40, 3001, 37), 5000})


@pytest.mark.parametrize("round_no", [1, 2])
def test_drawing_from_a_finite_set_never_beats_the_binomial_false_clean_chance(round_no):
    """For every set of N clips with at least the tolerance of them wrong, the shuffled
    checkpoint rule calls the set clean no more often than the binomial chance at the tolerance,
    which is within the round's alpha."""
    rungs = DEFAULT_ROUNDS[round_no]
    bound = false_clean_probability(rungs, TOL)
    assert bound <= round_alpha(CONF, round_no)
    worst = 0.0
    for n_clips in _finite_grid(rungs):
        wrong = math.ceil(TOL * n_clips - 1e-12)
        for d in (wrong, wrong + 3):
            v = ref_false_clean_finite(rungs, n_clips, min(d, n_clips))
            assert v <= bound + 1e-12, (n_clips, d, v, bound)
            worst = max(worst, v)
    assert worst > 0.5 * bound, "the grid reaches sets where the chance is close to the bound"


def test_the_finite_recursion_tends_to_the_binomial_one():
    """The reference's own control: for a very large set at the tolerance it gives the binomial
    value, so it is not too low by construction."""
    rungs = DEFAULT_ROUNDS[1]
    n_clips = 2_000_000
    v = ref_false_clean_finite(rungs, n_clips, int(TOL * n_clips))
    assert v == pytest.approx(false_clean_probability(rungs, TOL), rel=1e-3)


@pytest.mark.parametrize("n_clips, n_wrong", [(130, 7), (150, 8), (193, 10), (260, 13),
                                              (400, 20), (180, 2), (200, 1), (125, 0), (90, 3)])
def test_the_finite_chance_matches_the_without_replacement_reference(n_clips, n_wrong):
    rungs = DEFAULT_ROUNDS[1]
    want = ref_false_clean_finite(rungs, n_clips, n_wrong)
    assert finite_clean_probability(rungs, n_clips, n_wrong) == pytest.approx(want, abs=1e-12)


def test_the_finite_chance_tends_to_the_binomial_one_and_differs_below_the_last_checkpoint():
    rungs = DEFAULT_ROUNDS[1]
    big = 2_000_000
    assert finite_clean_probability(rungs, big, big // 100) == pytest.approx(
        false_clean_probability(rungs, 0.01), rel=1e-3)
    # 180 clips, 2 wrong: the last checkpoint (193) is never reached, so the binomial pass chance
    # at 2/180 does not describe the group, while a census of it is clean.
    small = finite_clean_probability(rungs, 180, 2)
    assert abs(small - false_clean_probability(rungs, 2 / 180)) > 0.05
    assert finite_clean_probability(rungs, 180, 2, census_tol=TOL) == 1.0
    assert finite_clean_probability(rungs, 180, 9, census_tol=TOL) == pytest.approx(
        finite_clean_probability(rungs, 180, 9)), "a census at the tolerance is not clean"
    assert finite_clean_probability(rungs, 100, 1) == 0.0, "no checkpoint is reached"


@pytest.mark.parametrize("args", [(0, 0), (10, 11), (10, -1)])
def test_a_finite_group_outside_its_range_is_refused(args):
    with pytest.raises(ValueError, match="n_wrong <= n_clips"):
        finite_clean_probability([4, 6], *args)


def test_per_group_seeded_orders_pass_as_often_as_the_finite_chance_says():
    """The shuffle the spot-check uses: one group's clips ordered by a seed of its own, judged by
    `judge_group`. Over many seeds the share called clean at a checkpoint matches the exact
    without-replacement chance, which is within the binomial one for a group at the
    tolerance."""
    from drosomark.protocol.review import audit as au
    from drosomark.protocol.review.candidates import seeded_order

    rungs = checkpoints(0.1, 0.9, 2, 1)
    n_clips, n_wrong, n_seeds = 200, 20, 6000
    keys = [f"c{i:02d}" for i in range(n_clips)]
    wrong = set(keys[:n_wrong])
    flagged = {k: k in wrong for k in keys}
    rule = au.Rule(1, 0.8, 0.1, 2, 1, 0, 10, tuple(rungs), seed_drawn=True)
    clean = 0
    for s in range(n_seeds):
        seeds = {"G": s} if s % 2 else au.group_seeds(rule, ["G"])
        seq = au.order_by_group(keys, lambda k: "G", seeds)
        assert seq == seeded_order(keys, seeds["G"])
        ga = au.judge_group(seq, set(keys), flagged, rungs, 0.9, 0.1, lambda _: None,
                            pile_closed=False)
        clean += ga.state == au.CLEAN
    want = finite_clean_probability(rungs, n_clips, n_wrong)
    assert want == pytest.approx(ref_false_clean_finite(rungs, n_clips, n_wrong), abs=1e-12)
    se = math.sqrt(want * (1 - want) / n_seeds)
    assert abs(clean / n_seeds - want) < 4 * se, (clean / n_seeds, want)
    assert 0.03 < want <= false_clean_probability(rungs, 0.1) <= 0.1


# ------------------------------------------------------------------------------- guards

@pytest.mark.parametrize("rungs", [[], [0, 5], [5, 5], [5, 3], [3, 4, 4]])
def test_checkpoints_that_do_not_rise_from_one_are_refused(rungs):
    with pytest.raises(ValueError, match="rising whole numbers from 1"):
        false_clean_probability(rungs, 0.05)


@pytest.mark.parametrize("p", [-0.01, 1.01, float("nan")])
def test_a_rate_outside_the_unit_interval_is_refused(p):
    with pytest.raises(ValueError, match=r"p must lie in \[0, 1\]"):
        false_clean_probability([10, 20], p)


@pytest.mark.parametrize("round_no", [0, -1])
def test_a_round_number_below_one_is_refused(round_no):
    with pytest.raises(ValueError, match="round_no must be at least 1"):
        round_alpha(0.99, round_no)


def test_a_first_checkpoint_below_one_is_refused():
    with pytest.raises(ValueError, match="min_first must be at least 1"):
        checkpoints(0.05, 0.99, 2, 0)


def test_checkpoints_past_the_search_limit_are_refused_and_one_at_it_is_found():
    level = 1 - round_alpha(CONF, 1)
    with pytest.raises(ValueError, match="no audit size up to 170"):
        checkpoints(TOL, level, SLIPS, MIN_FIRST, max_n=170)
    with pytest.raises(ValueError, match="no checkpoint up to 192 keeps"):
        checkpoints(TOL, level, SLIPS, MIN_FIRST, max_n=192)
    assert checkpoints(TOL, level, SLIPS, MIN_FIRST, max_n=193) == DEFAULT_ROUNDS[1]
    assert checkpoints(TOL, level, SLIPS, MIN_FIRST, max_n=260) == DEFAULT_ROUNDS[1]


def test_settings_no_checkpoint_fits_are_refused_when_the_config_loads(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("audit: {tolerance: 1.0e-9}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="audit: no checkpoints fit these settings"):
        load_config(p)


def test_the_ladder_is_the_floor_the_checkpoints_start_from():
    level = 1 - round_alpha(CONF, 1)
    floor = audit_ladder(TOL, level, SLIPS)
    assert floor == [ref_ladder(TOL, level, k) for k in range(SLIPS + 1)]
    assert all(c >= f for c, f in zip(DEFAULT_ROUNDS[1], floor, strict=True))
