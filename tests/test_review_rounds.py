"""The spot-check's fixed order, its rounds, what counts as wrong, and the training gates that
follow it. The simulations run the library's own order and report functions."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from review_fixtures import KEY_EMPTY, KEY_PULSE, make_project
from test_review_library import (
    SMALL,
    _decided,
    _many,
    check,
    decide,
    group_order,
    marks,
    project,
    report,
    shown,
    stratum,
)

from drosomark import _io
from drosomark.cli import clip_files
from drosomark.config import load_config
from drosomark.protocol.review import audit as au
from drosomark.protocol.review import ledger as lg
from drosomark.protocol.review import training as tr
from drosomark.protocol.review import vocabulary as vo
from drosomark.protocol.review.candidates import Candidates
from drosomark.protocol.review.project import FOUND_WRONG_REASON, ReviewProject
from drosomark.stats.bounds import (
    checkpoints,
    clopper_pearson_upper,
    false_clean_probability,
    round_alpha,
)

ACCEPT_P = vo.Decision("accept", ("pulse",))
GATED = {**SMALL, "training": {"hold_strata": ["accepted"]}}


def _cands(keys, clusters=None) -> Candidates:
    t = pd.DataFrame({"clip_key": keys})
    if clusters is not None:
        t["c"] = clusters
    return Candidates(table=t.set_index("clip_key", drop=False), group_column=None,
                      cluster_column="c" if clusters is not None else None,
                      bucket_column=None, note_column=None, blind_columns=())


def _cfg(tmp_path, **audit):
    p = tmp_path / "c.yaml"
    p.write_text(f"audit: {audit}\n" if audit else "{}\n", encoding="utf-8")
    return load_config(p)


def _accepted(cfg) -> au.Stratum:
    return next(s for s in au.strata(cfg.schema, []) if s.key == au.ACCEPTED)


NO_GROUP = "all"


def _se(p: float, n: int) -> float:
    return math.sqrt(p * (1 - p) / n)


# =============================================================== P1: calibration of the rule

def _closed_pool_false_clean(cfg, runs: int, seed: int, round_no: int = 1) -> float:
    """A closed pool of 600 clips, each wrong with chance equal to the tolerance, checked in the
    round's order up to its last checkpoint. The share of runs called clean."""
    rng = np.random.default_rng(seed)
    keys = [f"k{i:04d}" for i in range(600)]
    cands, acc = _cands(keys), _accepted(cfg)
    order = au.audit_order(keys, cfg, round_no)
    last = au.audit_checkpoints(cfg, round_no)[-1]
    tol = float(cfg["audit"]["tolerance"])
    dec = {k: ACCEPT_P for k in keys}
    clean = 0
    for _ in range(runs):
        wrong = {k for k in keys if rng.random() < tol}
        verdicts = {k: ("not_song" if k in wrong else "good") for k in order[:last]}
        rep = au.stratum_report(cfg, acc, order, verdicts, dec, cands, round_no=round_no)
        assert rep.decided and not any(g.census for g in rep.groups.values())
        clean += rep.passed
    return clean / runs


@pytest.mark.parametrize("runs", [2500])
def test_calibration_of_the_exact_rule_at_the_defaults(runs):
    """A calibration check of the exact rule, not a test of the order: at the defaults, round 1
    calls a group at the tolerance clean at about the rule's own exact rate, 0.50%. A reflowing
    order gives the same rate here, so the order is tested by the D2 tests below. Power: with
    2500 runs the bar is 0.50% + 3 standard errors, about 0.92%, so it catches a rule that spends
    about twice its share, not a small excess; the exact recursions in test_stats_checkpoints.py
    are the precise check."""
    cfg = load_config()
    fc = false_clean_probability(au.audit_checkpoints(cfg, 1), 0.05)
    assert fc == pytest.approx(0.0049824, abs=1e-6)
    rate = _closed_pool_false_clean(cfg, runs, seed=20261116)
    assert rate <= fc + 3 * _se(fc, runs), rate


def _rounds_ever_clean(cfg, n_clips: int, policy: str, runs: int, seed: int,
                       rmax: int = 10) -> float:
    """One group of `n_clips`, each wrong with chance equal to the tolerance, through rounds 1 to
    `rmax`; each round checks its own order to its last checkpoint, or the whole pool when that
    is smaller. Policy A keeps the same wrong clips in every round; policy C draws them afresh,
    as if every clip were decided again. The share of runs ever called clean at a checkpoint. A
    census is left out: it is the pool's exact share, not a bound, and a pool at the tolerance
    rate often has fewer wrong clips than the tolerance allows."""
    rng = np.random.default_rng(seed)
    keys = [f"k{i:04d}" for i in range(n_clips)]
    cands, acc = _cands(keys), _accepted(cfg)
    dec = {k: ACCEPT_P for k in keys}
    tol = float(cfg["audit"]["tolerance"])
    orders = {r: au.audit_order(keys, cfg, r) for r in range(1, rmax + 1)}
    clean = 0
    for _ in range(runs):
        wrong = {k for k in keys if rng.random() < tol}
        for r in range(1, rmax + 1):
            if policy == "C" and r > 1:
                wrong = {k for k in keys if rng.random() < tol}
            last = au.audit_checkpoints(cfg, r)[-1]
            verdicts = {k: ("not_song" if k in wrong else "good") for k in orders[r][:last]}
            rep = au.stratum_report(cfg, acc, orders[r], verdicts, dec, cands, round_no=r)
            assert rep.decided
            census = rep.groups[NO_GROUP].census
            assert not (census and last <= n_clips), "a census needs the pool checked in full"
            if rep.passed and not census:
                clean += 1
                break
    return clean / runs


@pytest.mark.parametrize("runs, n_clips", [
    (300, 200), pytest.param(4000, 200, marks=pytest.mark.slow),
    pytest.param(2000, 600, marks=pytest.mark.slow)])
@pytest.mark.parametrize("policy", ["A", "C"])
def test_ten_rounds_together_stay_within_one_minus_conf(runs, n_clips, policy):
    """Through the library's own order and report: over 10 rounds, a group at the tolerance is
    ever called clean at a checkpoint at most 1 - conf of the time, within 3 standard errors.
    With 600 clips no round reaches a census, so this is every clean call. Power: the fast case
    (300 runs) has a bar near 2.7%, so it catches only a gross overspend such as every round
    spending the whole budget (its control below); the slow cases bring the bar to 1.5 to
    1.7%."""
    cfg = load_config()
    alpha = 1 - float(cfg["audit"]["conf"])
    rate = _rounds_ever_clean(cfg, n_clips, policy, runs, seed=20261116)
    assert rate <= alpha + 3 * _se(alpha, runs), rate


def test_the_rounds_simulation_sees_a_rule_that_spends_the_whole_budget_every_round(monkeypatch):
    """The simulation's own control: with round 1's checkpoints at the full 1 - conf reused in
    every round, policy C is called clean far more often than 1 - conf."""
    cfg = load_config()
    a = cfg["audit"]
    full = checkpoints(float(a["tolerance"]), float(a["conf"]), int(a["max_slips"]),
                       int(a["min_audited"]))
    monkeypatch.setattr(au, "audit_checkpoints", lambda cfg, round_no=1: list(full))
    runs, alpha = 300, 1 - float(a["conf"])
    rate = _rounds_ever_clean(cfg, 200, "C", runs, seed=20261116)
    assert rate > alpha + 3 * _se(alpha, runs), rate


def test_the_growth_simulation_fixes_the_order_it_checks():
    """The simulation's own control: one run's checked clips are the first clips of the order
    fixed at the first turn, whatever was decided later."""
    cfg = load_config()
    keys = [f"k{i:03d}" for i in range(30)]
    fixed = au.round_order([], keys[:20], cfg)
    grown = au.round_order(fixed, keys, cfg)
    assert grown[:20] == fixed and sorted(grown[20:]) == keys[20:]
    assert grown[20:] == au.audit_order(keys[20:], cfg)


# =============================================================== P7: clip-weighted, clustered

def _clustered_clean(cfg, runs: int, seed: int) -> tuple[float, float]:
    """4 clusters of 200 clips with 16 wrong in each, and 16 clusters of 12 with none: 64 of 992
    wrong (6.45%) although the cluster-averaged rate is 1.6%. Each run draws which clips are
    wrong and checks the order to its last checkpoint."""
    rng = np.random.default_rng(seed)
    big = [[f"b{c}_{i:03d}" for i in range(200)] for c in range(4)]
    small = [[f"s{c:02d}_{i:02d}" for i in range(12)] for c in range(16)]
    keys = [k for cl in big + small for k in cl]
    clusters = [k.split("_")[0] for k in keys]
    cands, acc = _cands(keys, clusters), _accepted(cfg)
    order = au.audit_order(keys, cfg)
    dec = {k: ACCEPT_P for k in keys}
    last = au.audit_checkpoints(cfg)[-1]
    clean = 0
    for _ in range(runs):
        wrong = {k for cl in big for k in rng.choice(cl, 16, replace=False)}
        verdicts = {k: ("not_song" if k in wrong else "good") for k in order[:last]}
        clean += au.stratum_report(cfg, acc, order, verdicts, dec, cands).passed
    return clean / runs, 64 / len(keys)


@pytest.mark.parametrize("runs, n_boot", [
    (500, 200), pytest.param(2500, 1000, marks=pytest.mark.slow)])
def test_a_clustered_pool_is_judged_on_its_share_of_clips(tmp_path, runs, n_boot):
    """The share of clips is 6.45%, above the tolerance, though the cluster-averaged rate is
    1.6%. The bound is on the share, so the pool is rarely called clean."""
    cfg = _cfg(tmp_path, n_boot=n_boot)
    rate, share = _clustered_clean(cfg, runs, seed=7)
    assert share == pytest.approx(0.0645, abs=5e-4)
    assert rate <= 0.01 + 3 * _se(0.01, runs), rate


# =============================================================== D2: the order is fixed

def test_the_order_is_fixed_at_the_first_verdict_and_never_reflows(tmp_path):
    """Fails on an order recomputed from the pool: clips that enter the stratum after the first
    verdict would reshuffle the clips already checked."""
    rp = _many(tmp_path, 12, groups=("A",), settings=SMALL)
    _decided(rp, n_accept=8, n_reject=4)
    acc = stratum(rp, "accepted")
    assert not rp.paths.order.exists(), "nothing is fixed before a verdict or a look"
    assert rp.order(acc, rp.state()) == [], "no place is read before it is fixed"
    first = shown(rp)
    assert first == au.audit_order(rp.cands.keys[:8], rp.cfg)
    check(rp, first[0], "good")
    assert list(lg.read_orders(rp.paths)[("accepted", 1)]) == first
    for k in rp.cands.keys[8:]:
        lg.reopen(rp.paths, k)
        decide(rp, k, ACCEPT_P, marks([("pulse", 4000, 2)]))
        assert rp.order(acc, rp.state()) == first
    check(rp, first[1], "good")
    assert rp.order(acc, rp.state()) == first
    assert list(lg.read_orders(rp.paths)[("accepted", 1)]) == first
    assert rp.uncovered(acc, rp.state()) == rp.cands.keys[8:]


def test_fixing_the_order_twice_writes_nothing_new(tmp_path):
    rp = _many(tmp_path, 6, groups=("A",), settings=SMALL)
    _decided(rp, n_accept=6)
    acc = stratum(rp, "accepted")
    rp.fix_order(acc)
    before = rp.paths.order.read_bytes()
    rp.fix_order(acc)
    assert rp.paths.order.read_bytes() == before
    assert len(pd.read_csv(rp.paths.order)) == 6


def test_a_clip_decided_again_after_it_entered_the_order_takes_no_verdict(tmp_path):
    """Preview then fix: the decision changed after the clip's place was fixed, so the check
    counts as wrong and a Good on the new decision is refused."""
    rp = _many(tmp_path, 6, groups=("A",), settings=SMALL)
    _decided(rp, n_accept=6)
    acc = stratum(rp, "accepted")
    rp.fix_order(acc)
    k = group_order(rp, "A")[0]
    decide(rp, k, ACCEPT_P, marks([("pulse", 4100, 2)]))
    with pytest.raises(lg.DecisionConflict, match="counts as wrong in this round"):
        check(rp, k, "good")
    rep = report(rp)
    assert rep.counted == {k: True} and rep.n_redecided == 1
    assert group_order(rp, "A")[0] == k


def test_a_round_that_is_not_clean_stays_not_clean_until_a_census(tmp_path):
    """Nothing later in the round reorders the clips, so a not-clean checkpoint stands, whatever
    is decided after it, until every clip in the order is checked: that census settles it."""
    rp = _many(tmp_path, 14, groups=("A",), settings=SMALL)
    _decided(rp, n_accept=10, n_reject=4)
    seq = group_order(rp, "A")
    for i, k in enumerate(seq[:8]):
        check(rp, k, "not_song" if i < 3 else "good")
    assert report(rp).groups["A"].state == au.NOT_CLEAN
    _decide_again(rp, rp.cands.keys[10:])
    check(rp, seq[8], "good")
    rep = report(rp)
    assert rep.groups["A"].state == au.NOT_CLEAN and rep.failed and not rep.passed
    assert group_order(rp, "A") == seq
    text = "\n".join(au.report_lines(rep))
    assert ("a result that is not clean is final for the round, unless every clip in that "
            "group's order is then checked with a verdict") in text
    check(rp, seq[9], "good")
    ga = report(rp).groups["A"]
    assert ga.census and ga.state == au.CLEAN and (ga.flagged, ga.counted) == (3, 10)


def test_a_census_of_wrong_clips_at_the_tolerance_is_not_clean(tmp_path):
    rp = _many(tmp_path, 10, groups=("A",), settings=SMALL)
    _decided(rp, n_accept=10)
    for i, k in enumerate(group_order(rp, "A")):
        check(rp, k, "not_song" if i in (0, 2, 4, 6, 8) else "good")
    ga = report(rp).groups["A"]
    assert ga.census and ga.flagged / ga.counted == 0.5 and ga.state == au.NOT_CLEAN


# =============================================================== P5: no flip on growth

def test_a_clean_gate_holds_only_the_clips_its_round_does_not_cover(tmp_path):
    """Clips that enter the stratum after the order is fixed are held, and the clips the round
    covers keep training."""
    rp = _many(tmp_path, 12, groups=("A",), settings=GATED)
    _decided(rp, n_accept=8, n_reject=4)
    first = group_order(rp, "A")
    for k in first:
        check(rp, k, "good")
    st = rp.state()
    assert report(rp).passed and "held" not in set(rp.training_table(st)["status"])
    late = rp.cands.keys[8:]
    for n, k in enumerate(late, 1):
        _decide_again(rp, [k])
        st = rp.state()
        table = rp.training_table(st).set_index("clip_key")
        rep = report(rp)
        assert rep.passed and group_order(rp, "A") == first, k
        assert rep.coverage.uncovered == n
        assert set(table.loc[first, "status"]) == {"accepted"}, k
        assert set(table.loc[late[:n], "status"]) == {"held"}, k
        assert set(table.loc[late[:n], "held_because"]) == \
            {"not covered by a clean round of Accepted clips"}
    assert "4 clip(s) not in its order are held until a round covers them" in rp.gate_lines(st)[0]
    assert (f"{len(late)} clip(s) decided after this round's order was fixed are not covered; a "
            "new round covers them.") in "\n".join(au.report_lines(report(rp)))


# =============================================================== P2, P3, D4: the census

def test_no_order_is_fixed_or_shown_until_the_group_pile_is_closed(tmp_path):
    """Decide in turns: until the last clip of the group is decided the round has no order, no
    verdict is taken and the page says how many clips are still undecided. Then the order is a
    seeded shuffle of all of them, so its start is a random sample of the clips decided."""
    rp = _many(tmp_path, 12, groups=("A",), settings={**GATED})
    acc = stratum(rp, "accepted")
    keys = rp.cands.keys
    for i, k in enumerate(keys[:-1]):
        decide(rp, k, ACCEPT_P, marks([("pulse", 4000, 2)]))
        st = rp.state()
        assert rp.order(acc, st) == []
        rp.fix_order(acc)
        assert not rp.paths.order.exists()
        with pytest.raises(lg.DecisionConflict, match="not in this round's order"):
            check(rp, k, "good")
        rep = report(rp)
        assert rep.coverage == au.Coverage(waiting=i + 1, undecided=len(keys) - i - 1)
        assert not rep.groups and not rep.passed
        assert set(rp.training_table(st).set_index("clip_key").loc[keys[:i + 1], "status"]) \
            == {"held"}
    text = "\n".join(au.report_lines(report(rp)))
    assert ("1 clip(s) are still undecided, so 11 decided clip(s) here are not in the order "
            "yet.") in text
    decide(rp, keys[-1], vo.Decision("uncertain"))
    st = rp.state()
    assert rp.order(acc, st) == []
    assert shown(rp) == au.audit_order(keys[:-1], rp.cfg)
    assert report(rp).coverage == au.Coverage()
    table = rp.training_table(st).set_index("clip_key")
    assert table.at[keys[-1], "status"] == "uncertain" and not table.at[keys[-1], "trains"]


def test_only_a_group_whose_pile_is_closed_is_ordered(tmp_path):
    rp = _many(tmp_path, 8, groups=("A", "B"), settings=SMALL)
    keys = rp.cands.keys
    a = [k for k in keys if rp.cands.group_of(k) == "A"]
    b = [k for k in keys if rp.cands.group_of(k) == "B"]
    for k in a + b[:2]:
        decide(rp, k, ACCEPT_P, marks([("pulse", 4000, 2)]))
    acc = stratum(rp, "accepted")
    st = rp.state()
    assert rp.order(acc, st) == []
    assert sorted(shown(rp)) == sorted(a)
    assert rp.coverage(acc, st) == au.Coverage(waiting=2, undecided=2)
    for k in group_order(rp, "A"):
        check(rp, k, "good")
    rep = report(rp)
    assert set(rep.groups) == {"A"} and rep.clean_so_far
    assert rep.open_groups == {"B": 2} and not rep.passed, "an open group blocks a pass"
    table = rp.training_table(rp.state()).set_index("clip_key")
    assert set(table.loc[a, "status"]) == {"accepted"}, "no gate, so the covered clips train"
    for k in b[2:]:
        decide(rp, k, vo.Decision("reject"))
    st = rp.state()
    assert shown(rp)[:len(a)] == group_order(rp, "A")
    assert set(report(rp).groups) == {"A", "B"} and not report(rp).passed


def test_a_census_of_skipped_clips_is_not_clean(tmp_path):
    rp = _many(tmp_path, 10, groups=("A",))
    _decided(rp, n_accept=10)
    for i, k in enumerate(group_order(rp, "A")):
        check(rp, k, "skip" if i < 8 else "good")
    rep = report(rp)
    ga = rep.groups["A"]
    assert not ga.census and ga.incomplete and ga.state == au.NOT_CLEAN and not rep.passed
    assert (ga.counted, ga.flagged, ga.n_skipped) == (10, 8, 8)
    assert "A census needs every clip judged by a verdict" in "\n".join(au.report_lines(rep))


def test_a_census_of_one_skip_and_many_good_is_still_not_clean(tmp_path):
    """Below the tolerance on its count, but it rests on a clip nobody judged."""
    rp = _many(tmp_path, 30, groups=("A",))
    _decided(rp, n_accept=30)
    for i, k in enumerate(group_order(rp, "A")):
        check(rp, k, "skip" if i == 5 else "good")
    ga = report(rp).groups["A"]
    assert ga.flagged / ga.counted < 0.05 and not ga.census and ga.state == au.NOT_CLEAN


def test_a_census_needs_every_clip_of_the_group_decided_even_outside_the_stratum(tmp_path):
    rp = _many(tmp_path, 5, groups=("A",))
    _decided(rp, n_accept=4)
    assert group_order(rp, "A") == [] and not report(rp).groups
    decide(rp, rp.cands.keys[4], vo.Decision("reject"))
    for k in group_order(rp, "A"):
        check(rp, k, "good")
    ga = report(rp).groups["A"]
    assert ga.census and ga.state == au.CLEAN and ga.counted == 4


def test_judge_group_makes_a_census_only_with_the_pile_closed_and_every_clip_judged():
    seq = ["a", "b", "c"]
    flagged = dict.fromkeys(seq, False)

    def judge(**kw):
        return au.judge_group(seq, set(seq), flagged, [4, 6, 8], 0.8, 0.5, lambda k: None, **kw)

    assert judge().state == au.SHORT and not judge().census
    assert judge(pile_closed=True).census and judge(pile_closed=True).state == au.CLEAN
    part = judge(pile_closed=True, judged={"a", "b"})
    assert not part.census and part.incomplete and part.state == au.NOT_CLEAN
    empty = au.judge_group([], set(), {}, [4, 6, 8], 0.8, 0.5, lambda k: None, pile_closed=True)
    assert not empty.census and empty.state == au.NOT_CLEAN


# =============================================================== D5: skips

def test_a_skip_counts_as_wrong_and_stays_wrong_for_the_round(tmp_path):
    rp = _many(tmp_path, 8, groups=("A",), settings=SMALL)
    _decided(rp, n_accept=8)
    seq = group_order(rp, "A")
    check(rp, seq[0], "skip")
    check(rp, seq[0], "good")
    rep = report(rp)
    assert rep.counted[seq[0]] is True and rep.n_skipped == 1
    assert "A skip counts as wrong" in "\n".join(au.report_lines(rep))


# =============================================================== P4, D3: rounds

def _fail_round_one(tmp_path):
    """3 wrong among the first 8 of 10: not clean at the last checkpoint, and no census."""
    rp = _many(tmp_path, 10, groups=("A",), settings=GATED)
    _decided(rp, n_accept=10)
    seq = group_order(rp, "A")
    for i, k in enumerate(seq[:8]):
        check(rp, k, "not_song" if i < 3 else "good")
    return rp, seq


def _decide_again(rp, keys):
    for k in keys:
        lg.reopen(rp.paths, k)
        decide(rp, k, ACCEPT_P, marks([("pulse", 4000, 2)]))


def test_the_gate_reopens_only_through_a_new_round(tmp_path):
    rp, seq = _fail_round_one(tmp_path)
    acc = stratum(rp, "accepted")
    st = rp.state()
    assert report(rp).groups["A"].state == au.NOT_CLEAN
    assert set(rp.training_table(st)["status"]) <= {"held", "spot_check_failed"}
    _decide_again(rp, seq[:3])
    st = rp.state()
    assert not rp.new_round_allowed(acc, st), "the wrong clips alone are not enough"
    assert sorted(rp.waiting_for_new_round(acc, st)) == sorted(seq[3:])
    with pytest.raises(lg.DecisionConflict, match="a new round opens only"):
        rp.start_round(acc, "r1")
    _decide_again(rp, seq[3:])
    st = rp.state()
    assert report(rp).groups["A"].state == au.NOT_CLEAN, "round 1 stays as it was"
    assert set(rp.training_table(st)["status"]) == {"held"}, "the gate stays closed until round 2"
    assert rp.new_round_allowed(acc, st)
    assert rp.start_round(acc, "r1") == 2
    st = rp.state()
    assert st.round_of("accepted") == 2 and rp.order(acc, st) != seq
    rep = report(rp)
    assert rep.round_no == 2 and rep.n_checked == 0 and rep.history == {1: 3}
    assert rep.rungs == au.audit_checkpoints(rp.cfg, 2) == [5, 8, 9]
    second = group_order(rp, "A")
    for k in second[:5]:
        check(rp, k, "good")
    rep, st = report(rp), rp.state()
    assert rep.passed and rep.groups["A"].counted == 5
    status = rp.training_table(st).set_index("clip_key")["status"]
    unchecked_slips = set(seq[:3]) - set(second[:5])
    assert unchecked_slips and set(seq[:3]) & set(second[:5]), "the seed gives both kinds"
    assert {k for k in seq if status[k] == "held"} == unchecked_slips, \
        "a slip decided again with the same marks trains only once a later round finds it good"
    assert {k for k in seq if status[k] == "accepted"} == set(seq) - unchecked_slips
    last = max(second.index(k) for k in unchecked_slips)
    out_of_order = second[last]
    check(rp, out_of_order, "good")
    status = rp.training_table(rp.state()).set_index("clip_key")["status"]
    assert status[out_of_order] == "held", "a Good out of order does not count, so it stays held"
    for k in second[5:last]:
        check(rp, k, "good")
    assert set(rp.training_table(rp.state())["status"]) == {"accepted"}
    assert "open, round 2 of the stratum is clean" in rp.gate_lines(st)[0]
    text = "\n".join(au.report_lines(rep))
    assert "Accepted clips, round 2:" in text
    assert "Round 1 found 3 clip(s) wrong. That round stays on record" in text
    assert "within the 0.25% round 2 may spend" not in text, "SMALL spends 10% in round 2"
    assert "within the 10% round 2 may spend" in text
    assert set(lg.read_verdicts(rp.paths)[lg.ROUND_COLUMN]) == {"1", "2"}


def test_a_clip_decided_after_the_round_failed_does_not_join_its_order(tmp_path):
    """The failed round cannot change, so a clip decided after it is not fixed into it and need
    not be decided a second time before the next round."""
    rp = _many(tmp_path, 12, groups=("A",), settings=GATED)
    _decided(rp, n_accept=10, n_reject=2)
    seq = group_order(rp, "A")
    for i, k in enumerate(seq[:8]):
        check(rp, k, "not_song" if i < 3 else "good")
    acc = stratum(rp, "accepted")
    assert report(rp).failed
    late = rp.cands.keys[10]
    _decide_again(rp, [late])
    rp.fix_order(acc)
    assert late not in lg.read_orders(rp.paths)[("accepted", 1)]
    _decide_again(rp, seq)
    st = rp.state()
    assert late not in rp.waiting_for_new_round(acc, st) and rp.new_round_allowed(acc, st)


def test_a_verdict_from_a_screen_of_the_last_round_is_refused(tmp_path):
    rp, seq = _fail_round_one(tmp_path)
    _decide_again(rp, seq)
    acc = stratum(rp, "accepted")
    rp.start_round(acc, "r1")
    k = group_order(rp, "A")[0]
    st = rp.state()
    with pytest.raises(lg.DecisionConflict, match="round 2 of this spot-check started"):
        rp.record_verdict(k, "good", acc, decision_id=st.live_id(k), round_no=1, fields={})
    lg.record_verdict(rp.paths, k, "good", stamps=rp.verdict_stamps(k),
                      fields={"stratum": "accepted", lg.ROUND_COLUMN: 1, "reviewer": "r1",
                              "audited_decision": "accept", "audited_accepted": "pulse"})
    rep = report(rp)
    assert rep.round_no == 2 and rep.n_checked == 0, "a round 1 row never counts in round 2"


def test_a_round_that_is_clean_or_still_open_offers_no_new_round(tmp_path):
    rp = _many(tmp_path, 10, groups=("A",), settings=SMALL)
    _decided(rp, n_accept=10)
    acc = stratum(rp, "accepted")
    assert not rp.new_round_allowed(acc, rp.state())
    for k in group_order(rp, "A")[:4]:
        check(rp, k, "good")
    assert report(rp).passed and not rp.new_round_allowed(acc, rp.state())


def test_a_new_round_covers_the_clips_a_clean_round_left_out_and_spends_its_own_share(tmp_path):
    rp = _many(tmp_path, 12, groups=("A",), settings=GATED)
    _decided(rp, n_accept=8, n_reject=4)
    acc = stratum(rp, "accepted")
    for k in group_order(rp, "A")[:4]:
        check(rp, k, "good")
    assert report(rp).passed and not rp.new_round_allowed(acc, rp.state())
    late = rp.cands.keys[8:]
    _decide_again(rp, late)
    st = rp.state()
    assert report(rp).passed and rp.new_round_allowed(acc, st)
    assert rp.start_round(acc, "r1") == 2
    st = rp.state()
    rep = report(rp)
    assert sorted(shown(rp)) == sorted(rp.cands.keys)
    assert rep.coverage == au.Coverage() and not rep.passed
    assert rep.rungs == au.audit_checkpoints(rp.cfg, 2) != au.audit_checkpoints(rp.cfg, 1)
    assert rep.alpha == pytest.approx(0.1) and rep.false_clean <= rep.alpha
    status = rp.training_table(st).set_index("clip_key")["status"]
    early = rp.cands.keys[:8]
    assert set(status[early]) == {"accepted"}, "round 1 was clean for these, so they stay out"
    assert set(status[late]) == {"held"}
    assert "the 8 clip(s) round 1 covered keep training" in rp.gate_lines(st)[0]
    for k in group_order(rp, "A")[:5]:
        check(rp, k, "good")
    assert report(rp).passed
    assert set(rp.training_table(rp.state())["status"]) == {"accepted"}


def test_a_coverage_round_that_fails_holds_the_whole_stratum_again(tmp_path):
    rp = _many(tmp_path, 12, groups=("A",), settings=GATED)
    _decided(rp, n_accept=8, n_reject=4)
    acc = stratum(rp, "accepted")
    for k in group_order(rp, "A")[:4]:
        check(rp, k, "good")
    _decide_again(rp, rp.cands.keys[8:])
    rp.start_round(acc, "r1")
    assert rp.state().opened_by[("accepted", 2)] == lg.COVERAGE
    for i, k in enumerate(group_order(rp, "A")[:9]):
        check(rp, k, "not_song" if i < 3 else "good")
    st = rp.state()
    assert report(rp).failed and rp.carried(acc, st)
    assert set(rp.training_table(st)["status"]) <= {"held", "spot_check_failed"}
    assert "closed, 12 clip(s) held until round 2 of the stratum is clean." in \
        rp.gate_lines(st)[0]


def test_a_round_opened_after_a_failure_carries_nothing(tmp_path):
    rp, seq = _fail_round_one(tmp_path)
    _decide_again(rp, seq)
    acc = stratum(rp, "accepted")
    rp.start_round(acc, "r1")
    st = rp.state()
    assert st.opened_by[("accepted", 2)] == lg.NOT_CLEAN_BEFORE and rp.carried(acc, st) == set()


def test_a_log_written_before_rounds_reads_as_round_one(tmp_path):
    rp = _many(tmp_path, 6, groups=("A",), settings=SMALL)
    _decided(rp, n_accept=6)
    for k in group_order(rp, "A")[:4]:
        check(rp, k, "good")
    df = pd.read_csv(rp.paths.audit, dtype=str, keep_default_na=False)
    df.drop(columns=[lg.ROUND_COLUMN]).to_csv(rp.paths.audit, index=False)
    rep = report(rp)
    assert rep.round_no == 1 and rep.passed and rep.n_checked == 4
    check(rp, group_order(rp, "A")[4], "good")
    after = pd.read_csv(rp.paths.audit, dtype=str, keep_default_na=False)
    assert after[lg.ROUND_COLUMN].tolist() == ["", "", "", "", "1"]
    assert report(rp).n_checked == 5


def test_a_round_cell_that_is_not_a_whole_number_is_refused(tmp_path):
    rp = _many(tmp_path, 2, groups=("A",))
    _decided(rp, n_accept=2)
    check(rp, rp.cands.keys[0], "good")
    df = pd.read_csv(rp.paths.audit, dtype=str, keep_default_na=False)
    df[lg.ROUND_COLUMN] = "two"
    df.to_csv(rp.paths.audit, index=False)
    with pytest.raises(ValueError, match="not a whole number"):
        rp.state()


# =============================================================== R2: held until the marks change

def _held_because(rp, k):
    row = rp.training_table(rp.state()).set_index("clip_key").loc[k]
    return row["status"], bool(row["trains"]), row["held_because"]


def test_a_clip_found_wrong_and_accepted_again_with_the_same_marks_stays_held(tmp_path):
    rp = _many(tmp_path, 6, groups=("A",), settings=SMALL)
    _decided(rp, n_accept=6)
    k = group_order(rp, "A")[0]
    check(rp, k, "not_song")
    assert _held_because(rp, k)[:2] == ("spot_check_failed", False)
    _decide_again(rp, [k])
    assert _held_because(rp, k) == ("held", False, FOUND_WRONG_REASON)
    assert f"1 clip(s) held: {FOUND_WRONG_REASON}." in rp.gate_lines(rp.state())
    lg.reopen(rp.paths, k)
    decide(rp, k, ACCEPT_P, marks([("pulse", 4100, 2)]))
    assert _held_because(rp, k) == ("accepted", True, ""), "changed marks train"
    _decide_again(rp, [k])
    assert _held_because(rp, k)[:2] == ("held", False), "the marks found wrong are back"


def test_a_reject_found_to_miss_song_and_rejected_again_stays_held(tmp_path):
    rp = _many(tmp_path, 6, groups=("A",), settings=SMALL)
    _decided(rp, n_reject=6)
    k = group_order(rp, "A", "rejected")[0]
    check(rp, k, "missed_pulse", stratum="rejected")
    lg.reopen(rp.paths, k)
    decide(rp, k, vo.Decision("reject"))
    assert _held_because(rp, k) == ("held", False, FOUND_WRONG_REASON)
    lg.reopen(rp.paths, k)
    decide(rp, k, ACCEPT_P, marks([("pulse", 100, 0)], n_ch=2))
    assert _held_because(rp, k)[:2] == ("accepted", True)


def test_a_good_from_the_same_round_or_another_stratum_does_not_release_a_held_clip(tmp_path):
    rp = _many(tmp_path, 6, groups=("A",), settings=SMALL)
    _decided(rp, n_accept=6)
    k = group_order(rp, "A")[0]
    check(rp, k, "not_song")
    _decide_again(rp, [k])
    with pytest.raises(lg.DecisionConflict, match="counts as wrong in this round"):
        check(rp, k, "good")
    check(rp, k, "good", stratum="absent:sine")
    assert rp.state().found_good[k] == {("absent:sine", 1)}
    assert _held_because(rp, k)[:2] == ("held", False)
    other = group_order(rp, "A", "absent:sine")[-1]
    check(rp, other, "not_song", stratum="absent:sine")
    assert other not in rp.state().found_good, "a verdict that finds it wrong is no release"


def test_the_held_rule_compares_the_marks_stamp_and_the_round():
    """The rule on its own, against hand-built state: held while a slip's stamp is the live one,
    released by a good of the same stratum in a later round only."""
    from drosomark.protocol.review.project import ReviewState

    def held(found, good, stamp="s1", verdict=None):
        row = pd.Series({"annotation_stamp": stamp, "decision_id": "d"})
        st = ReviewState(decisions={"k": ACCEPT_P}, rows={"k": row},
                         verdicts={"k": verdict} if verdict else {}, verdict_rows={},
                         stale_decisions=0, stale_verdicts=0, found_wrong={"k": found},
                         found_good={"k": good})
        return ReviewProject.found_wrong_unchanged(None, st) == ["k"]

    assert held({("accepted", 1, "s1")}, set())
    assert not held({("accepted", 1, "s0")}, set())
    assert held({("accepted", 1, "s0"), ("accepted", 2, "s1")}, {("accepted", 2)})
    assert not held({("accepted", 1, "s1")}, {("accepted", 2)})
    assert held({("accepted", 1, "s1")}, {("accepted", 1)})
    assert held({("accepted", 1, "s1")}, {("absent:sine", 2)})
    assert held({("accepted", 2, "s1")}, {("accepted", 1)})
    assert not held({("accepted", 1, "s1")}, set(), verdict="not_song"), \
        "a live slip is already spot_check_failed"
    assert not held({("accepted", 1, "")}, set(), stamp="")


# =============================================================== D6: verdict undo

def test_verdict_undo_is_refused_once_the_clip_was_decided_again(tmp_path):
    """Undoing the verdict would make a found and fixed slip disappear."""
    rp = _many(tmp_path, 6, groups=("A",))
    _decided(rp, n_accept=6)
    k = group_order(rp, "A")[0]
    check(rp, k, "good")
    decide(rp, k, vo.Decision("reject"))
    with pytest.raises(lg.DecisionConflict, match="decided again since that verdict"):
        lg.undo_last_verdict(rp.paths, "r1")
    lg.reopen(rp.paths, k)
    with pytest.raises(lg.DecisionConflict, match="decided again since that verdict"):
        lg.undo_last_verdict(rp.paths, "r1")


@pytest.mark.parametrize("verdict", ["not_song", "pulse_off", "missed_sine", "skip"])
def test_a_verdict_that_counts_as_wrong_cannot_be_undone(tmp_path, verdict):
    """Taking back a wrong could only make the result less cautious."""
    rp = _many(tmp_path, 6, groups=("A",))
    _decided(rp, n_accept=6)
    k = group_order(rp, "A")[0]
    check(rp, k, verdict)
    with pytest.raises(lg.DecisionConflict, match="only a Good can be undone.*more cautious"):
        rp.undo_last_verdict("r1")
    with pytest.raises(lg.DecisionConflict, match="only a Good can be undone"):
        lg.undo_last_verdict(rp.paths, "r1")
    assert len(pd.read_csv(rp.paths.audit)) == 1


def test_a_slip_then_undo_then_good_cannot_turn_a_failed_round_clean(tmp_path):
    """The review's path: a slip fails the round; undo is refused, so a Good cannot replace it."""
    rp = _many(tmp_path, 3, groups=("A",))
    _decided(rp, n_accept=3)
    o = group_order(rp, "A")
    check(rp, o[0], "good")
    check(rp, o[1], "good")
    check(rp, o[2], "not_song")
    assert report(rp).failed
    with pytest.raises(lg.DecisionConflict):
        rp.undo_last_verdict("r1")
    check(rp, o[2], "good")
    rep = report(rp)
    assert rep.failed and not rep.passed and rep.groups["A"].flagged == 1


def test_a_good_is_undone_only_while_its_group_has_no_result(tmp_path):
    rp = _many(tmp_path, 6, groups=("A",), settings=SMALL)
    _decided(rp, n_accept=6)
    seq = group_order(rp, "A")
    for k in seq[:3]:
        check(rp, k, "good")
    assert report(rp).groups["A"].state == au.SHORT
    assert rp.undo_last_verdict("r1") == seq[2], "a mis-click before any result is taken back"
    check(rp, seq[2], "good")
    check(rp, seq[3], "good")
    assert report(rp).groups["A"].state == au.CLEAN
    with pytest.raises(lg.DecisionConflict, match="already has a result"):
        rp.undo_last_verdict("r1")
    assert report(rp).passed and len(pd.read_csv(rp.paths.audit)) == 4


def test_a_good_after_a_census_cannot_be_undone(tmp_path):
    rp = _many(tmp_path, 3, groups=("A",))
    _decided(rp, n_accept=3)
    for k in group_order(rp, "A"):
        check(rp, k, "good")
    assert report(rp).groups["A"].census
    with pytest.raises(lg.DecisionConflict, match="already has a result"):
        rp.undo_last_verdict("r1")


def test_verdict_undo_is_refused_for_a_verdict_of_an_earlier_round(tmp_path):
    rp, seq = _fail_round_one(tmp_path)
    _decide_again(rp, seq)
    rp.start_round(stratum(rp, "accepted"), "r1")
    with pytest.raises(lg.DecisionConflict, match="decided again since that verdict"):
        lg.undo_last_verdict(rp.paths, "r1")
    k = seq[0]
    lg.record_verdict(rp.paths, k, "good", stamps=rp.verdict_stamps(k),
                      fields={"stratum": "accepted", lg.ROUND_COLUMN: 1, "reviewer": "r1"})
    with pytest.raises(lg.DecisionConflict, match="earlier spot-check round"):
        lg.undo_last_verdict(rp.paths, "r1")
    assert len(pd.read_csv(rp.paths.audit)) == 9


# =============================================================== G1, G2: bucket gates

BUCKETS = {**SMALL, "audit": {**SMALL["audit"], "bucket_column": "src"}}


def test_a_held_bucket_no_candidate_has_is_refused_at_open(tmp_path):
    settings = {**BUCKETS, "training": {"hold_rejects": True, "hold_reject_buckets": ["rnd"]}}
    with pytest.raises(ValueError, match=r"lists \['rnd'\], which no candidate has"):
        _many(tmp_path, 6, settings=settings, extra={"src": ["det", "rand"] * 3})


def test_a_reject_bucket_gate_is_judged_on_the_rejects_of_its_bucket_only(tmp_path):
    settings = {**BUCKETS, "training": {"hold_rejects": True, "hold_reject_buckets": ["rand"]}}
    rp = _many(tmp_path, 16, groups=("A",), settings=settings,
               extra={"src": ["det", "rand"] * 8})
    _decided(rp, n_reject=16)
    rand = stratum(rp, "rejected:bucket:rand")
    assert rand.bucket == "rand" and rand.kind == vo.REJECT
    assert set(rp.pool(rand, rp.state())) == {k for k in rp.cands.keys
                                              if rp.cands.bucket_of(k) == "rand"}
    misses = 0
    for k in group_order(rp, "A", "rejected"):
        det = rp.cands.bucket_of(k) == "det"
        check(rp, k, "missed_pulse" if det and misses < 3 else "good", stratum="rejected")
        misses += det
        if report(rp, "rejected").failed:
            break
    assert report(rp, "rejected").failed
    st = rp.state()
    assert "rejects with bucket rand: closed, 8 clip(s) held" in rp.gate_lines(st)[0]
    for k in group_order(rp, "A", "rejected:bucket:rand")[:4]:
        check(rp, k, "good", stratum="rejected:bucket:rand")
    st = rp.state()
    status = rp.training_table(st).set_index("clip_key")["status"]
    assert "rejects with bucket rand: open" in rp.gate_lines(st)[0]
    assert set(status[[k for k in rp.cands.keys if rp.cands.bucket_of(k) == "rand"]]) == \
        {"negative"}


def test_a_reject_bucket_gate_stays_closed_on_a_miss_in_its_own_bucket(tmp_path):
    settings = {**BUCKETS, "training": {"hold_rejects": True, "hold_reject_buckets": ["rand"]}}
    rp = _many(tmp_path, 16, groups=("A",), settings=settings,
               extra={"src": ["det", "rand"] * 8})
    _decided(rp, n_reject=16)
    for i, k in enumerate(group_order(rp, "A", "rejected:bucket:rand")):
        check(rp, k, "missed_sine" if i < 4 else "good", stratum="rejected:bucket:rand")
    st = rp.state()
    assert report(rp, "rejected:bucket:rand").failed
    assert "rejects with bucket rand: closed" in rp.gate_lines(st)[0]


def test_a_new_bucket_value_moves_no_count(tmp_path):
    rp = _many(tmp_path, 7, groups=("A",), settings=BUCKETS,
               extra={"src": ["det", "rand"] * 3 + ["aaa"]})
    full = pd.read_csv(rp.root / "candidates.csv", dtype=str)
    full.iloc[:6].to_csv(rp.root / "candidates.csv", index=False)
    rp = project(rp.root)
    _decided(rp, n_accept=6)
    for k in rp.cands.keys[:6]:
        b = rp.cands.bucket_of(k)
        check(rp, k, "not_song" if k == rp.cands.keys[0] else "good", stratum=f"bucket:{b}")

    def counts(rp):
        st = rp.state()
        return {s.key: (rp.report(s, st).n_checked, rp.report(s, st).pooled.n_flagged)
                for s in rp.strata() if s.bucket}

    before = counts(rp)
    assert before == {"bucket:det": (3, 1), "bucket:rand": (3, 0)}
    full.to_csv(rp.root / "candidates.csv", index=False)
    after = counts(project(rp.root))
    assert after == {**before, "bucket:aaa": (0, 0)}


# =============================================================== G3: training needs the gates

def test_a_training_table_needs_the_held_clips_passed_by_name(tmp_path):
    """`held` has no default and is keyword-only, so a caller cannot build the table without
    writing down what the gates hold; an empty mapping is a choice the caller makes."""
    rp = _many(tmp_path, 2, groups=("A",))
    st = rp.state()
    with pytest.raises(TypeError):
        tr.training_table(rp.cands, st.decisions, st.rows, st.verdicts, rp.schema)
    with pytest.raises(TypeError):
        tr.training_table(rp.cands, st.decisions, st.rows, st.verdicts, rp.schema, {})
    assert len(tr.training_table(rp.cands, st.decisions, st.rows, st.verdicts, rp.schema,
                                 held={})) == 2


# =============================================================== S1: the reject seconds

def test_the_reject_seconds_rest_on_the_clips_the_report_counts(tmp_path):
    """A miss found and then fixed by accepting the clip stays counted in the report, and in the
    seconds beside it."""
    rp = _many(tmp_path, 6, groups=("A",), settings=SMALL)
    _decided(rp, n_reject=6)
    seq = group_order(rp, "A", "rejected")
    for i, k in enumerate(seq):
        check(rp, k, "missed_pulse" if i == 0 else "good", stratum="rejected")
    lg.reopen(rp.paths, seq[0])
    decide(rp, seq[0], ACCEPT_P, marks([("pulse", 100, 0)], n_ch=2))
    rep = report(rp, "rejected")
    got = au.wrong_clip_seconds(rep.counted, lambda k: 0.6)
    assert rep.pooled.n_flagged == sum(rep.counted.values()) == 1
    assert got.share == pytest.approx(rep.pooled.n_flagged / rep.pooled.n_audited)
    assert (got.n_wrong, got.n_counted, got.n_unread) == (1, rep.pooled.n_audited, 0)


# =============================================================== S3: replace on each platform

def test_a_permission_error_is_retried_on_windows_only(tmp_path, monkeypatch):
    calls = []

    def refuse(src, dest):
        calls.append(dest)
        raise PermissionError("held open")

    monkeypatch.setattr(_io.os, "replace", refuse)
    monkeypatch.setattr(_io.time, "sleep", lambda s: None)
    monkeypatch.setattr(_io.os, "name", "posix")
    with pytest.raises(PermissionError, match="held open"):
        _io._replace("a", tmp_path / "b")
    assert len(calls) == 1
    calls.clear()
    monkeypatch.setattr(_io.os, "name", "nt")
    with pytest.raises(PermissionError, match="another program has it open"):
        _io._replace("a", tmp_path / "b")
    assert len(calls) == _io.REPLACE_TRIES


# =============================================================== the project wiring

def test_the_cli_report_shows_the_round(tmp_path):
    from drosomark.cli import audit_report_lines
    root = make_project(tmp_path)
    rp = ReviewProject.open(load_config(root / "config.yaml"), root, clip_files(root))
    decide(rp, KEY_PULSE, ACCEPT_P, marks([("pulse", 4000, 2)]))
    decide(rp, KEY_EMPTY, vo.Decision("reject"))
    text = "\n".join(audit_report_lines(load_config(root / "config.yaml"), root))
    assert "Accepted clips, round 1:" in text and "Rejected clips: was song missed?, round 1:" \
        in text


ROUND_FIGURES = {1: ([125, 162, 193], 0.0049824), 2: ([139, 177, 210], 0.0024999),
                 3: ([152, 193, 227], 0.0012431)}


@pytest.mark.parametrize("round_no", [1, 2, 3])
def test_each_round_has_its_own_checkpoints_and_the_report_quotes_its_figure(round_no):
    cfg = load_config()
    rungs, fc = ROUND_FIGURES[round_no]
    assert au.audit_checkpoints(cfg, round_no) == rungs
    assert false_clean_probability(rungs, 0.05) == pytest.approx(fc, abs=1e-7)
    assert fc <= round_alpha(0.99, round_no) == pytest.approx(0.01 / 2 ** round_no)
    keys = [f"k{i}" for i in range(4)]
    rep = au.stratum_report(cfg, _accepted(cfg), keys, {}, dict.fromkeys(keys, ACCEPT_P),
                            _cands(keys), round_no=round_no)
    assert rep.rungs == rungs and rep.false_clean == pytest.approx(fc, abs=1e-7)
    text = "\n".join(au.report_lines(rep))
    assert (f"Checkpoints of round {round_no}: a group is clean with none wrong among its first "
            f"{rungs[0]},") in text
    assert (f"this rule calls the group clean with probability at most {fc * 100:.3g}%, within "
            f"the {0.01 / 2 ** round_no * 100:.3g}% round {round_no} may spend") in text
    assert "so while audit.conf is unchanged all rounds together stay within 1%." in text
    assert "0.98%" not in text


@pytest.mark.parametrize("audit", [{}, {"tolerance": 0.5, "conf": 0.6, "min_audited": 1},
                                   {"tolerance": 0.5, "conf": 0.8, "min_audited": 3},
                                   {"tolerance": 0.1, "conf": 0.95, "max_slips": 0,
                                    "min_audited": 1}])
def test_all_rounds_together_stay_within_one_minus_conf(tmp_path, audit):
    """Exact: the false-clean chances of rounds 1 to 20 add up to at most 1 - conf, and each
    round spends at most half of what the round before it could."""
    cfg = _cfg(tmp_path, **audit)
    a = cfg["audit"]
    alpha, tol = 1 - float(a["conf"]), float(a["tolerance"])
    each = [false_clean_probability(au.audit_checkpoints(cfg, r), tol) for r in range(1, 21)]
    assert sum(each) <= alpha
    assert all(0 < x <= alpha / 2 ** r for r, x in enumerate(each, 1))
    assert sum(each) > alpha / 4, "the rounds spend a real share of the budget"




# =============================================================== each round keeps its own rule

def _set_audit(rp, **audit):
    """Rewrite the project's config with new audit settings and open it again."""
    import yaml
    path = rp.root / "config.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["audit"] = {**cfg.get("audit", {}), **audit}
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return project(rp.root)


def _review_scenario(cfg):
    """The review's scenario: 400 clips, wrong at positions 100, 140 and 180 of the round-1
    order, checked to the last default checkpoint."""
    keys = [f"k{i:04d}" for i in range(400)]
    order = au.audit_order(keys, cfg, 1)
    wrong = {order[100], order[140], order[180]}
    verdicts = {k: ("not_song" if k in wrong else "good") for k in order[:193]}
    return keys, order, verdicts


@pytest.mark.parametrize("change", [{"conf": 0.95}, {"tolerance": 0.08}, {"max_slips": 3}])
def test_a_round_is_judged_by_the_rule_it_started_with(tmp_path, change):
    cfg = load_config()
    stored = au.Rule.from_config(cfg, 1)
    keys, order, verdicts = _review_scenario(cfg)
    dec = dict.fromkeys(keys, ACCEPT_P)
    acc = _accepted(cfg)
    rep = au.stratum_report(cfg, acc, order, verdicts, dec, _cands(keys))
    assert rep.groups[NO_GROUP].state == au.NOT_CLEAN and rep.rungs == [125, 162, 193]
    changed = _cfg(tmp_path, **change)
    loose = au.stratum_report(changed, acc, order, verdicts, dec, _cands(keys))
    if "max_slips" not in change:
        assert loose.groups[NO_GROUP].state == au.CLEAN, "the change would pass it"
    kept = au.stratum_report(changed, acc, order, verdicts, dec, _cands(keys), rule=stored)
    assert kept.groups[NO_GROUP].state == au.NOT_CLEAN and kept.rungs == [125, 162, 193]
    assert kept.conf == 0.99 and kept.tolerance == 0.05 and kept.level == pytest.approx(0.995)


def test_the_project_stores_round_one_s_rule_and_keeps_it_after_the_config_changes(tmp_path):
    rp = _many(tmp_path, 12, groups=("A",), settings=GATED)
    _decided(rp, n_accept=12)
    assert lg.read_round_rows(rp.paths) == {}, "nothing is stored before the order is fixed"
    seq = group_order(rp, "A")
    for i, k in enumerate(seq[:8]):
        check(rp, k, "not_song" if i in (3, 5, 6) else "good")
    rows = lg.read_round_rows(rp.paths)
    assert list(rows) == [("accepted", 1)] and rows[("accepted", 1)]["checkpoints"] == "4|6|8"
    assert rows[("accepted", 1)]["opened_by"] == lg.FIRST
    assert report(rp).groups["A"].state == au.NOT_CLEAN
    rp = _set_audit(rp, tolerance=0.7)
    st = rp.state()
    assert au.Rule.from_config(rp.cfg, 1).checkpoints == (3, 4, 5)
    fresh = au.stratum_report(rp.cfg, stratum(rp, "accepted"), rp.order(stratum(rp, "accepted"),
                                                                         st),
                              st.by_stratum["accepted"], st.decisions, rp.cands,
                              st.slips.get("accepted", set()))
    assert fresh.groups["A"].state == au.CLEAN, "judged by the new config it would pass"
    rep = report(rp)
    assert rep.groups["A"].state == au.NOT_CLEAN and rep.rungs == [4, 6, 8] and rep.failed
    assert rep.tolerance == 0.5 and rep.conf == 0.6
    assert ("Round 1 is judged by the settings it started with (conf 0.6, tolerance 0.5), not "
            "the current ones.") in au.report_lines(rep)
    assert set(rp.training_table(st)["status"]) <= {"held", "spot_check_failed"}
    assert group_order(rp, "A") == seq
    _decide_again(rp, seq)
    assert rp.start_round(stratum(rp, "accepted"), "r1") == 2
    rep = report(rp)
    assert rep.tolerance == 0.7 and rep.rungs == list(au.Rule.from_config(rp.cfg, 2).checkpoints)
    assert not any("judged by the settings it started with" in n for n in rep.notes)
    assert lg.read_round_rows(rp.paths)[("accepted", 2)]["opened_by"] == lg.NOT_CLEAN_BEFORE


def test_a_seed_change_does_not_move_a_group_ordered_later_in_the_round(tmp_path):
    """The round's seed is stored with it, so a group whose pile closes after a seed change is
    ordered with the round's own seed."""
    rp = _many(tmp_path, 8, groups=("A", "B"), settings=SMALL)
    keys = rp.cands.keys
    a = [k for k in keys if rp.cands.group_of(k) == "A"]
    b = [k for k in keys if rp.cands.group_of(k) == "B"]
    for k in a:
        decide(rp, k, ACCEPT_P, marks([("pulse", 4000, 2)]))
    check(rp, group_order(rp, "A")[0], "good")
    rp = _set_audit(rp, seed=99)
    for k in b:
        decide(rp, k, ACCEPT_P, marks([("pulse", 4000, 2)]))
    order = shown(rp)
    assert order[len(a):] == au.audit_order(b, load_config(), 1)
    assert order[len(a):] != au.audit_order(b, rp.cfg, 1)


def test_stored_settings_that_cannot_be_read_are_refused(tmp_path):
    rp = _many(tmp_path, 4, groups=("A",), settings=SMALL)
    _decided(rp, n_accept=4)
    check(rp, group_order(rp, "A")[0], "good")
    df = pd.read_csv(rp.paths.rounds, dtype=str, keep_default_na=False)
    df["checkpoints"] = "6|4"
    df.to_csv(rp.paths.rounds, index=False)
    with pytest.raises(ValueError, match="stored settings of spot-check round 1 cannot be read"):
        rp.state()


# =============================================================== open groups are never silent

@pytest.mark.parametrize("gated", [False, True])
def test_a_group_with_undecided_clips_is_listed_and_blocks_a_pass(tmp_path, gated):
    """The review's C2 scenario: group B has one clip undecided and three decided."""
    rp = _many(tmp_path, 8, groups=("A", "B"), settings=GATED if gated else SMALL)
    keys = rp.cands.keys
    for k in keys[:7]:
        decide(rp, k, ACCEPT_P, marks([("pulse", 4000, 2)]))
    for k in group_order(rp, "A"):
        check(rp, k, "good")
    st = rp.state()
    rep = report(rp)
    assert set(rep.groups) == {"A"} and rep.clean_so_far and rep.open_groups == {"B": 1}
    assert not rep.passed and rep.gated is gated
    text = "\n".join(au.report_lines(rep))
    assert "B: 1 clip(s) still undecided, not audited yet." in text
    assert "Every group passed" not in text
    assert ("Every group in the order is clean, but 1 group(s) still have undecided clips and "
            "are not audited yet, so the stratum has not passed.") in text
    table = rp.training_table(st).set_index("clip_key")
    b_done = [k for k in keys[:7] if rp.cands.group_of(k) == "B"]
    a_keys = [k for k in keys if rp.cands.group_of(k) == "A"]
    assert set(table.loc[a_keys, "status"]) == {"accepted"}
    if gated:
        assert "A training gate holds the decided clips of these groups" in text
        assert set(table.loc[b_done, "status"]) == {"held"}
        assert set(table.loc[b_done, "held_because"]) == {
            "its group still has undecided clips, so no round of Accepted clips has checked it "
            "yet"}
    else:
        assert ("No training gate holds this stratum, so the decided clips of these groups train "
                "without being audited.") in text
        assert set(table.loc[b_done, "status"]) == {"accepted"}


def test_open_groups_are_listed_even_while_results_are_hidden(tmp_path):
    rp = _many(tmp_path, 8, groups=("A", "B"), settings=SMALL)
    for k in rp.cands.keys[:7]:
        decide(rp, k, ACCEPT_P, marks([("pulse", 4000, 2)]))
    rep = report(rp)
    assert rep.short and rep.open_groups == {"B": 1}
    text = "\n".join(au.report_lines(rep, lambda g: f"group-{g}"))
    assert "group-B: 1 clip(s) still undecided, not audited yet." in text
    assert "group-A:" not in text


# =============================================================== the census

def _two_groups(n_a, n_b):
    keys = [f"a{i:03d}" for i in range(n_a)] + [f"b{i:03d}" for i in range(n_b)]
    t = pd.DataFrame({"clip_key": keys, "g": [k[0] for k in keys]})
    return keys, Candidates(table=t.set_index("clip_key", drop=False), group_column="g",
                            cluster_column=None, bucket_column=None, note_column=None,
                            blind_columns=())


def test_the_census_does_not_depend_on_group_size():
    """180 and 200 clips, each with 3 wrong and every clip checked: the same answer. Before the
    whole of the larger group is checked, its last checkpoint says not clean."""
    cfg = load_config()
    keys, cands = _two_groups(180, 200)
    order = au.audit_order(keys, cfg)
    seqs = {g: [k for k in order if k[0] == g] for g in "ab"}
    wrong = {seqs["a"][i] for i in (100, 140, 170)} | {seqs["b"][i] for i in (100, 140, 180)}
    dec = dict.fromkeys(keys, ACCEPT_P)
    acc = _accepted(cfg)
    part = {k: ("not_song" if k in wrong else "good") for k in seqs["b"][:193]}
    rep = au.stratum_report(cfg, acc, order, part, dec, cands)
    assert rep.groups["b"].state == au.NOT_CLEAN and not rep.groups["b"].census
    every = {k: ("not_song" if k in wrong else "good") for k in keys}
    rep = au.stratum_report(cfg, acc, order, every, dec, cands)
    a, b = rep.groups["a"], rep.groups["b"]
    assert a.census and b.census and a.state == b.state == au.CLEAN
    assert (a.flagged, a.counted, b.flagged, b.counted) == (3, 180, 3, 200)


def test_a_census_says_which_clips_it_covers(tmp_path):
    """Uncertain closes the pile; deciding it later leaves it outside the order, and the census
    line says so."""
    rp = _many(tmp_path, 6, groups=("A",), settings=GATED)
    ks = rp.cands.keys
    for k in ks[:5]:
        decide(rp, k, ACCEPT_P, marks([("pulse", 4000, 2)]))
    decide(rp, ks[5], vo.Decision("uncertain"))
    for k in group_order(rp, "A"):
        check(rp, k, "good")
    assert "A: all 5 checked, 0 wrong" in "\n".join(au.report_lines(report(rp)))
    _decide_again(rp, [ks[5]])
    rep = report(rp)
    ga = rep.groups["A"]
    assert ga.census and ga.n_uncovered == 1 and ga.counted == 5
    text = "\n".join(au.report_lines(rep))
    assert "A: all 5 in the order checked; 1 decided later are not covered" in text
    assert "A: all 5 checked" not in text
    table = rp.training_table(rp.state()).set_index("clip_key")
    assert table.at[ks[5], "status"] == "held"


@pytest.mark.parametrize("round_no, label", [(1, "99.5%"), (2, "99.75%")])
def test_the_bounds_are_printed_at_the_round_s_level(round_no, label):
    cfg = load_config()
    keys = [f"k{i:03d}" for i in range(300)]
    order = au.audit_order(keys, cfg, round_no)
    rungs = au.audit_checkpoints(cfg, round_no)
    verdicts = dict.fromkeys(order[:rungs[0]], "good")
    rep = au.stratum_report(cfg, _accepted(cfg), order, verdicts, dict.fromkeys(keys, ACCEPT_P),
                            _cands(keys), round_no=round_no)
    level = 1 - round_alpha(0.99, round_no)
    ga = rep.groups[NO_GROUP]
    assert ga.state == au.CLEAN and ga.upper == clopper_pearson_upper(0, rungs[0], level)
    assert ga.upper != clopper_pearson_upper(0, rungs[0], 0.99)
    text = "\n".join(au.report_lines(rep))
    assert f"{label} upper bound {ga.upper * 100:.1f}%, read at the checkpoint" in text
    assert f"one-sided {label} Clopper-Pearson figure over the pooled sample" in text
    assert "exact one-sided" not in text


def test_a_good_in_a_group_that_is_not_clean_cannot_be_undone(tmp_path):
    rp = _many(tmp_path, 10, groups=("A",), settings=SMALL)
    _decided(rp, n_accept=10)
    seq = group_order(rp, "A")
    for i, k in enumerate(seq[:8]):
        check(rp, k, "not_song" if i < 3 else "good")
    assert report(rp).groups["A"].state == au.NOT_CLEAN
    with pytest.raises(lg.DecisionConflict, match="already has a result"):
        rp.undo_last_verdict("r1")


def test_a_covered_clip_decided_again_is_not_carried_into_the_coverage_round(tmp_path):
    rp = _many(tmp_path, 12, groups=("A",), settings=GATED)
    _decided(rp, n_accept=8, n_reject=4)
    acc = stratum(rp, "accepted")
    for k in group_order(rp, "A")[:4]:
        check(rp, k, "good")
    _decide_again(rp, rp.cands.keys[8:])
    rp.start_round(acc, "r1")
    early = rp.cands.keys[0]
    _decide_again(rp, [early])
    st = rp.state()
    assert early not in rp.carried(acc, st) and len(rp.carried(acc, st)) == 7
    assert rp.training_table(st).set_index("clip_key").at[early, "status"] == "held"


def test_a_coverage_round_is_offered_while_another_group_is_open(tmp_path):
    """Group A is clean with a clip decided after its order was fixed; group B still has an
    undecided clip. Only a new round covers A's late clip, so one is offered."""
    rp = _many(tmp_path, 8, groups=("A", "B"), settings=SMALL)
    keys = rp.cands.keys
    a = [k for k in keys if rp.cands.group_of(k) == "A"]
    b = [k for k in keys if rp.cands.group_of(k) == "B"]
    for k in a[:-1] + b[:-1]:
        decide(rp, k, ACCEPT_P, marks([("pulse", 4000, 2)]))
    decide(rp, a[-1], vo.Decision("uncertain"))
    for k in group_order(rp, "A"):
        check(rp, k, "good")
    _decide_again(rp, [a[-1]])
    st = rp.state()
    rep = report(rp)
    assert rep.clean_so_far and not rep.passed and rep.open_groups == {"B": 1}
    assert rp.uncovered(stratum(rp, "accepted"), st) == [a[-1]]
    assert rp.new_round_allowed(stratum(rp, "accepted"), st)


# ================================================== what a round freezes: its order and settings

FAILING = {"audit": {"conf": 0.8, "tolerance": 0.3, "min_audited": 5, "max_slips": 0},
           "training": {"hold_strata": ["accepted"]}}   # round 1: one checkpoint, at 7


def test_a_group_that_closes_after_its_round_failed_gets_its_order_fixed_before_it_is_shown(
        tmp_path):
    """Group A fails, then group B closes. B's order is fixed when it is shown, so a B clip
    decided again after it was shown counts as wrong and B cannot reach clean on a sample the
    reviewer corrected after looking."""
    rp = _many(tmp_path, 30, settings=FAILING)
    acc = stratum(rp, "accepted")
    a = [k for k in rp.cands.keys if rp.cands.group_of(k) == "A"]
    b = [k for k in rp.cands.keys if rp.cands.group_of(k) == "B"]
    for k in a + b[:-1]:
        decide(rp, k, ACCEPT_P, marks([("pulse", 4000, 0)], n_ch=2))
    n0 = rp.rule(acc, rp.state()).checkpoints[0]
    seq_a = group_order(rp, "A")
    check(rp, seq_a[0], "not_song")
    for k in seq_a[1:n0]:
        check(rp, k, "good")
    assert report(rp).failed
    decide(rp, b[-1], ACCEPT_P, marks([("pulse", 4000, 0)], n_ch=2))
    fixed = rp.fix_order(acc, "r1")                 # the app does this before it shows a clip
    shown = group_order(rp, "B")
    assert fixed == rp.fixed(acc, rp.state())
    assert set(b) <= set(fixed), "every clip of the closed group has its place"
    lg.reopen(rp.paths, shown[0])
    decide(rp, shown[0], vo.Decision("reject"))
    assert group_order(rp, "B") == shown, "a clip decided again keeps its place"
    for k in shown[1:n0]:
        check(rp, k, "good")
    rep = report(rp)
    assert rep.groups["B"].state == au.NOT_CLEAN and rep.n_redecided == 1


def _failed_two_groups(tmp_path, settings=FAILING):
    """Groups A and B, every clip accepted; A not clean at its checkpoint, B clean."""
    rp = _many(tmp_path, 24, settings=settings)
    for k in rp.cands.keys:
        decide(rp, k, ACCEPT_P, marks([("pulse", 4000, 0)], n_ch=2))
    n0 = rp.rule(stratum(rp, "accepted"), rp.state()).checkpoints[0]
    seq_a, seq_b = group_order(rp, "A"), group_order(rp, "B")
    for k in seq_a[:n0] + seq_b[:n0]:
        check(rp, k, "not_song" if k == seq_a[n0 - 1] else "good")
    rep = report(rp)
    assert rep.failed and rep.groups["A"].state == au.NOT_CLEAN
    return rp


def _rewrite(rp, changes):
    """Rewrite the project's config with `changes` merged in per section, and open it again."""
    import yaml
    path = rp.root / "config.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    for sec, values in changes.items():
        cfg[sec] = {**cfg.get(sec, {}), **values}
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return project(rp.root)


def _defaults():
    import yaml

    from drosomark.config import default_config_text
    return yaml.safe_load(default_config_text())


# A changed value for each stored setting, with any setting it needs to stay valid.
CHANGED = {
    "audit.conf": {"audit": {"conf": 0.5}},
    "audit.tolerance": {"audit": {"tolerance": 0.6}},
    "audit.min_audited": {"audit": {"min_audited": 1}},
    "audit.max_slips": {"audit": {"max_slips": 3}},
    "audit.n_boot": {"audit": {"n_boot": 200}},
    "audit.seed": {"audit": {"seed": 7}},
    "audit.draw_seed": {"audit": {"draw_seed": True}},
    "audit.review_seed": {"audit": {"review_seed": 7}},
    "audit.group_column": {"audit": {"group_column": None}},
    "audit.cluster_column": {"audit": {"cluster_column": None}},
    "audit.bucket_column": {"audit": {"bucket_column": "rig_day", "blind_columns": ["genotype"]}},
    "audit.blind_columns": {"audit": {"blind_columns": []}},
    "training.hold_strata": {"training": {"hold_strata": []}},
    "training.hold_rejects": {"training": {"hold_rejects": True}},
    "training.hold_reject_buckets": {"training": {"hold_rejects": True,
                                                  "hold_reject_buckets": ["c0"]},
                                     "audit": {"bucket_column": "rig_day",
                                               "blind_columns": ["genotype"]}},
}
STORED = [f"{sec}.{k}" for sec in au.STORED_SECTIONS for k in _defaults()[sec]]


def test_every_stored_setting_has_a_changed_value_to_test():
    assert sorted(CHANGED) == sorted(STORED), "add a changed value for each new setting"


@pytest.mark.parametrize("name", STORED)
def test_a_setting_changed_after_a_failure_leaves_the_round_failed_and_judged_alike(tmp_path,
                                                                                    name):
    """Each stored setting, changed after the round failed, leaves the round's report as it was:
    failed, the same groups, counts, checkpoints and clustering. A changed grouping says so."""
    rp = _failed_two_groups(tmp_path)
    before = report(rp)
    sec, key = name.split(".")
    current = rp.cfg[sec][key]
    rp2 = _rewrite(rp, CHANGED[name])
    assert rp2.cfg[sec][key] != current, "the change changes the setting"
    rep = report(rp2)
    assert rep.failed and not rep.passed
    assert {g: (a.state, a.counted, a.flagged) for g, a in rep.groups.items()} == \
        {g: (a.state, a.counted, a.flagged) for g, a in before.groups.items()}
    assert (rep.rungs, rep.tolerance, rep.conf, rep.clustered, rep.n_pool) == \
        (before.rungs, before.tolerance, before.conf, before.clustered, before.n_pool)
    if name in au.GROUPING_SETTINGS:
        assert any("keeps the grouping it started with" in n and name in n for n in rep.notes)
    if sec == "training":
        assert any("training gates differ" in n and name in n for n in rep.notes)


def test_the_round_stores_its_whole_audit_and_training_settings(tmp_path):
    rp = _failed_two_groups(tmp_path)
    row = lg.read_round_rows(rp.paths)[("accepted", 1)]
    stored = au.load_settings(row[lg.SETTINGS_COLUMN], "round 1")
    assert stored == au.round_settings(rp.cfg)
    assert set(stored["audit"]) == set(_defaults()["audit"])
    assert set(stored["training"]) == set(_defaults()["training"])


def test_a_stored_settings_cell_that_cannot_be_read_is_refused(tmp_path):
    rp = _failed_two_groups(tmp_path)
    df = pd.read_csv(rp.paths.rounds, dtype=str, keep_default_na=False)
    df[lg.SETTINGS_COLUMN] = '{"audit": {}}'
    df.to_csv(rp.paths.rounds, index=False)
    with pytest.raises(ValueError, match="stored settings of spot-check round 1"):
        rp.state()


def test_a_round_stored_without_settings_is_grouped_by_the_config_until_its_order_is_fixed(
        tmp_path):
    """A round row written before settings were stored is grouped by the current config. The next
    order fix stores the current settings with the round's own rule, and from then on a config
    change does not regroup it."""
    rp = _failed_two_groups(tmp_path)
    acc = stratum(rp, "accepted")
    df = pd.read_csv(rp.paths.rounds, dtype=str, keep_default_na=False)
    rule_row = dict(df.iloc[0])
    df = df.drop(columns=[lg.SETTINGS_COLUMN])
    df.to_csv(rp.paths.rounds, index=False)
    rp = _rewrite(rp, {"audit": {"group_column": None, "conf": 0.5}})
    assert set(report(rp).groups) == {"all"}, "no stored settings: the config's grouping"
    rp.fix_order(acc, "r1")
    rows = lg.read_round_rows(rp.paths)
    assert rows[("accepted", 1)]["checkpoints"] == rule_row["checkpoints"]
    stored = au.load_settings(rows[("accepted", 1)][lg.SETTINGS_COLUMN], "round 1")
    assert stored["audit"]["group_column"] is None
    assert stored["audit"]["conf"] == float(rule_row["conf"]) != 0.5, "the round's own rule"
    rp = _rewrite(rp, {"audit": {"group_column": "genotype"}})
    rep = report(rp)
    assert set(rep.groups) == {"all"}
    assert any("keeps the grouping it started with" in n for n in rep.notes)


def test_regroup_takes_the_stored_columns_keeps_blind_columns_blind_and_refuses_a_missing_one():
    from drosomark.protocol.review.candidates import regroup
    t = pd.DataFrame({"clip_key": ["a", "b"], "g": ["x", "y"], "d": ["1", "2"], "e": ["", "3"]})
    cands = Candidates(table=t.set_index("clip_key", drop=False), group_column="g",
                       cluster_column="d", bucket_column=None, note_column=None,
                       blind_columns=("g",))
    v = regroup(cands, {"group_column": "d", "cluster_column": None, "bucket_column": "g",
                        "blind_columns": ["d"]}, "round 1")
    assert (v.group_column, v.cluster_column, v.bucket_column) == ("d", None, "g")
    assert v.blind_columns == ("d", "g") and v.group_of("b") == "2" and v.bucket_of("a") == "x"
    with pytest.raises(ValueError, match="does not have"):
        regroup(cands, {"group_column": "gone"}, "round 1")
    with pytest.raises(ValueError, match="row 2 has a blank 'e'"):
        regroup(cands, {"cluster_column": "e"}, "round 1")


def test_a_new_round_stores_its_settings_when_it_starts(tmp_path):
    rp = _failed_two_groups(tmp_path)
    _decide_again(rp, list(rp.fixed(stratum(rp, "accepted"), rp.state())))
    assert rp.start_round(stratum(rp, "accepted"), "r1") == 2
    row = lg.read_round_rows(rp.paths)[("accepted", 2)]
    assert au.load_settings(row[lg.SETTINGS_COLUMN], "round 2") == au.round_settings(rp.cfg)


def test_a_closed_group_is_not_in_the_order_before_fix_order_and_blocks_a_pass(tmp_path):
    """`order` hands out only fixed places, so no caller can see which clips of a closed group
    come first before they are fixed. Until then the group counts as not checked yet."""
    rp = _many(tmp_path, 8, groups=("A", "B"), settings=GATED)
    acc = stratum(rp, "accepted")
    a = [k for k in rp.cands.keys if rp.cands.group_of(k) == "A"]
    b = [k for k in rp.cands.keys if rp.cands.group_of(k) == "B"]
    for k in a + b[:-1]:
        decide(rp, k, ACCEPT_P, marks([("pulse", 4000, 2)]))
    for k in group_order(rp, "A"):
        check(rp, k, "good")
    decide(rp, b[-1], ACCEPT_P, marks([("pulse", 4000, 2)]))
    st = rp.state()
    assert not set(b) & set(rp.order(acc, st)), "a closed group's places are not readable yet"
    assert rp.needs_fix(acc, st)
    rep = report(rp)
    assert rep.groups["A"].state == au.CLEAN and rep.groups["B"].state == au.SHORT
    assert not rep.passed and not rep.clean_so_far
    assert rep.in_run.isdisjoint(b) and not set(rep.counted) & set(b)
    table = rp.training_table(st).set_index("clip_key")
    assert set(table.loc[b, "status"]) == {"held"}
    rp.fix_order(acc, "r1")
    st = rp.state()
    assert set(b) <= set(rp.order(acc, st)) and not rp.needs_fix(acc, st)
