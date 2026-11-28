"""What a clean round covers, the stored rule it is judged by, the drawn order seed and what the
rounds of a stratum spend together."""
from __future__ import annotations

import pandas as pd
import pytest
import yaml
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
    stratum,
)
from test_review_rounds import GATED, _decide_again

from drosomark.protocol.review import audit as au
from drosomark.protocol.review import ledger as lg
from drosomark.protocol.review import vocabulary as vo
from drosomark.protocol.review.candidates import seeded_order


def _clean_round_one(tmp_path, settings=GATED, n=12):
    """One group of `n` accepted clips, clean at round 1's first checkpoint (4 at SMALL)."""
    rp = _many(tmp_path, n, groups=("A",), settings=settings)
    _decided(rp, n_accept=n)
    order = group_order(rp, "A")
    for k in order[:4]:
        check(rp, k, "good")
    assert report(rp).passed
    return rp, order


# ================================================================ a clean round's coverage

def test_a_clip_decided_again_after_a_clean_round_is_held_until_a_round_covers_it(tmp_path):
    rp, order = _clean_round_one(tmp_path)
    acc = stratum(rp, "accepted")
    assert set(rp.training_table(rp.state())["status"]) == {"accepted"}
    again = order[6:]
    _decide_again(rp, again)
    st = rp.state()
    assert report(rp).passed, "the run that made the round clean is unchanged"
    table = rp.training_table(st).set_index("clip_key")
    assert set(table.loc[again, "status"]) == {"held"}
    assert set(table.loc[again, "held_because"]) == {
        "not covered by a clean round of Accepted clips"}
    assert set(table.loc[order[:6], "status"]) == {"accepted"}
    assert sorted(rp.uncovered(acc, st)) == sorted(again)
    assert rp.new_round_allowed(acc, st)
    assert rp.start_round(acc, "r1") == 2
    st = rp.state()
    assert st.opened_by[("accepted", 2)] == lg.COVERAGE
    assert rp.carried(acc, st) == set(order[:6]), "only clips still on their old decision carry"


def test_a_covered_clip_still_on_its_decision_keeps_training(tmp_path):
    """The control: nothing decided again, nothing held, no new round."""
    rp, _ = _clean_round_one(tmp_path)
    st = rp.state()
    assert rp.uncovered(stratum(rp, "accepted"), st) == []
    assert not rp.new_round_allowed(stratum(rp, "accepted"), st)
    assert rp.held(st) == {}


# ================================================================ the stored rule

def _rounds_frame(rp) -> pd.DataFrame:
    return pd.read_csv(rp.paths.rounds, dtype=str, keep_default_na=False)


def test_stored_checkpoints_that_rise_but_are_not_the_settings_own_are_refused(tmp_path):
    rp, _ = _clean_round_one(tmp_path)
    df = _rounds_frame(rp)
    assert df.loc[0, "checkpoints"] == "4|6|8"
    df.loc[0, "checkpoints"] = "1|2|3"
    df.to_csv(rp.paths.rounds, index=False)
    with pytest.raises(ValueError, match=r"checkpoints of spot-check round 1 \(1\|2\|3\) are not "
                                         r"the ones its stored settings give \(4\|6\|8\)"):
        rp.state()


def test_a_stored_rule_with_its_own_checkpoints_reads_back():
    row = {"conf": "0.6", "tolerance": "0.5", "max_slips": "2", "min_audited": "1",
           "seed": "5", "n_boot": "10", "checkpoints": "4|6|8", "seed_source": au.DRAWN}
    rule = au.Rule.from_row(row, 1)
    assert rule.checkpoints == (4, 6, 8) and rule.seed_drawn
    with pytest.raises(ValueError, match="round 2"):
        au.Rule.from_row(row, 2)


# ================================================================ the drawn seed

DRAWN = {"audit": {**SMALL["audit"], "draw_seed": True}}


def _stored_seeds(rp, key="accepted", round_no=1):
    return lg.read_order_seeds(rp.paths)[(key, round_no)]


def test_a_round_draws_its_seed_when_its_order_is_first_fixed_and_can_be_reproduced(tmp_path):
    rp = _many(tmp_path, 10, groups=("A",), settings=DRAWN)
    _decided(rp, n_accept=10)
    order = group_order(rp, "A")
    row = lg.read_round_rows(rp.paths)[("accepted", 1)]
    rule = au.Rule.from_row(row, 1)
    assert row["seed_source"] == au.DRAWN and rule.seed_drawn
    assert rule.seed != rp.cfg["audit"]["seed"]
    seeds = set(_stored_seeds(rp).values())
    assert len(seeds) == 1 and None not in seeds
    assert order == seeded_order(rp.cands.keys, seeds.pop()), "reproducible after"
    assert group_order(rp, "A") == order, "fixed once"
    other = _many(tmp_path / "other", 10, groups=("A",), settings=DRAWN)
    _decided(other, n_accept=10)
    group_order(other, "A")
    assert au.Rule.from_row(lg.read_round_rows(other.paths)[("accepted", 1)], 1).seed != rule.seed
    notes = report(rp).notes
    assert not any("audit.seed" in n for n in notes)
    assert not any("judged by the settings it started with" in n for n in notes)


def test_a_later_group_s_order_cannot_be_computed_from_what_is_stored_before_it_closes(tmp_path):
    """Group A closes first and its order is fixed; group B is still open. Nothing stored then
    (the round's seed, A's seed) gives B's order: B's seed is drawn only when B closes."""
    rp = _many(tmp_path, 20, groups=("A", "B"), settings=DRAWN)
    keys = rp.cands.keys
    a_keys = [k for k in keys if rp.cands.group_of(k) == "A"]
    b_keys = [k for k in keys if rp.cands.group_of(k) == "B"]
    for k in a_keys:
        decide(rp, k, vo.Decision("accept", ("pulse",)), marks([("pulse", 4000, 2)]))
    for k in b_keys[:-1]:
        decide(rp, k, vo.Decision("accept", ("pulse",)), marks([("pulse", 4000, 2)]))
    a_order = group_order(rp, "A")
    assert group_order(rp, "B") == [], "B's pile is open, so it has no order yet"
    rule = au.Rule.from_row(lg.read_round_rows(rp.paths)[("accepted", 1)], 1)
    known = {rule.seed, au.round_seed(rule.seed, 1), *_stored_seeds(rp).values()}
    decide(rp, b_keys[-1], vo.Decision("accept", ("pulse",)), marks([("pulse", 4000, 2)]))
    b_order = group_order(rp, "B")
    assert group_order(rp, "A") == a_order, "A's order stays as fixed"
    seeds = _stored_seeds(rp)
    b_seed = {seeds[k] for k in b_keys}
    assert len(b_seed) == 1
    b_seed = b_seed.pop()
    assert b_seed not in known, "B's seed was drawn when B closed"
    assert b_order == seeded_order(b_keys, b_seed), "B's order follows its own stored seed"
    assert a_order == seeded_order(a_keys, seeds[a_keys[0]])
    assert all(b_order != seeded_order(b_keys, s) for s in known), \
        "no seed stored before B closed gives B's order"


def test_group_seeds_are_drawn_per_group_only_with_a_drawn_rule():
    drawn = au.Rule(1, 0.6, 0.5, 2, 1, 7, 10, (4, 6, 8), seed_drawn=True)
    fixed = au.Rule(2, 0.6, 0.5, 2, 1, 7, 10, (5, 7, 9))
    got = au.group_seeds(drawn, ["A", "B"])
    assert set(got) == {"A", "B"} and got["A"] != got["B"]
    assert au.group_seeds(fixed, ["A", "B"]) == dict.fromkeys("AB", au.round_seed(7, 2))
    keys = [f"k{i}" for i in range(30)]
    one = au.order_by_group(keys, lambda k: "A" if int(k[1:]) % 2 else "B", {"A": 3, "B": 3})
    assert one == seeded_order(keys, 3), "one seed for every group is the round's order"


def test_an_order_written_without_group_seeds_reads_as_it_stands(tmp_path):
    rp = _many(tmp_path, 10, groups=("A",), settings=DRAWN)
    _decided(rp, n_accept=10)
    order = group_order(rp, "A")
    df = pd.read_csv(rp.paths.order, dtype=str, keep_default_na=False)
    df.drop(columns=[lg.GROUP_SEED_COLUMN]).to_csv(rp.paths.order, index=False)
    assert rp.order(stratum(rp, "accepted"), rp.state()) == order
    assert set(_stored_seeds(rp).values()) == {None}


def test_a_round_ordered_by_audit_seed_says_the_seed_was_known_in_advance(tmp_path):
    rp, order = _clean_round_one(tmp_path)
    assert lg.read_round_rows(rp.paths)[("accepted", 1)]["seed_source"] == au.CONFIGURED
    assert order == au.audit_order(rp.cands.keys, rp.cfg)
    assert any("follows audit.seed (0), which was set before the decisions were made" in n
               for n in report(rp).notes)


def test_a_later_round_draws_its_own_seed(tmp_path):
    rp, order = _clean_round_one(tmp_path, settings={**GATED, **DRAWN})
    _decide_again(rp, order[6:])
    rp.start_round(stratum(rp, "accepted"), "r1")
    rows = lg.read_round_rows(rp.paths)
    one, two = (au.Rule.from_row(rows[("accepted", q)], q) for q in (1, 2))
    assert two.seed_drawn and two.seed != one.seed
    order_two = group_order(rp, "A")
    s1, s2 = (set(_stored_seeds(rp, round_no=q).values()) for q in (1, 2))
    assert len(s1) == len(s2) == 1 and s1 != s2, "each round's group draws its own seed"
    assert not ({one.seed, two.seed} & s2), "not the rounds' stored seeds"
    assert order_two == seeded_order(sorted(order_two), s2.pop()), "round 2 follows its seed"


# ================================================================ what the rounds spend

def test_the_report_adds_up_the_stored_rounds_and_warns_when_settings_raised_the_total(tmp_path):
    loose = {"audit": {"tolerance": 0.5, "conf": 0.5, "min_audited": 1},
             "training": {"hold_strata": ["accepted"]}}
    rp, order = _clean_round_one(tmp_path, settings=loose)
    text = "\n".join(au.report_lines(report(rp)))
    assert "may spend 25% in all: round 1 25% at tolerance 50.0%." in text
    assert "WARNING" not in text
    _decide_again(rp, order[6:])
    path = rp.root / "config.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["audit"]["conf"] = 0.7
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    rp = project(rp.root)
    rp.start_round(stratum(rp, "accepted"), "r1")
    rep = report(rp)
    assert rep.spent == [(1, pytest.approx(0.25), 0.5), (2, pytest.approx(0.075), 0.5)]
    text = "\n".join(au.report_lines(rep))
    assert "may spend 32.5% in all: round 1 25% at tolerance 50.0%, round 2 7.5% at tolerance " \
           "50.0%." in text
    assert "WARNING: that is more than the 30% the current audit.conf allows" in text


def test_rounds_at_different_tolerances_say_the_total_has_no_single_tolerance():
    rep = au.StratumReport(stratum=au.Stratum("accepted", "A", "accept"), n_pool=0, n_skipped=0,
                           n_checked=0, n_out_of_order=0, pooled=au.Pooled(0, 0, 1.0, None),
                           groups={}, rungs=[1], false_clean=0.0, conf=0.99, tolerance=0.05,
                           clustered=False, spent=[(1, 0.005, 0.05), (2, 0.0025, 0.1)],
                           budget=0.01)
    line = au.spent_line(rep)
    assert "0.75% in all" in line and "tolerances differ" in line and "WARNING" not in line
