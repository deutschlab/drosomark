"""The review library without a page: decisions and verdicts, candidates and proposals, edits,
the ledger, what trains, and the spot-check's bound."""
from __future__ import annotations

import threading

import numpy as np
import pandas as pd
import pytest
from review_fixtures import FS, KEY_EMPTY, KEY_PULSE, THREE, TIMES, make_project, write_proposals

from drosomark.cli import clip_files
from drosomark.config import load_config
from drosomark.protocol import marks as mk
from drosomark.protocol.review import audit as au
from drosomark.protocol.review import editing as ed
from drosomark.protocol.review import ledger as lg
from drosomark.protocol.review import vocabulary as vo
from drosomark.protocol.review.candidates import (
    keys_matching,
    read_candidates,
    read_proposals,
    screen_key,
    seeded_order,
)
from drosomark.protocol.review.project import ReviewProject
from drosomark.protocol.review.training import training_status
from drosomark.schema import LabelSchema
from drosomark.stats.bounds import clopper_pearson_upper, round_alpha

SCHEMA = load_config().schema


def project(root):
    return ReviewProject.open(load_config(root / "config.yaml"), root, clip_files(root))


def marks(points=(), intervals=(), schema=SCHEMA, fs=FS, n_ch=9) -> mk.Marks:
    m = mk.Marks(fs=fs, schema=schema, n_channels=n_ch)
    for name, n, ch in points:
        m.add_point(name, n, ch)
    for name, a, b, ch in intervals:
        m.add_interval(name, a, b, ch)
    return m


def decide(rp, key, decision, m=None, seen=None):
    return lg.record_decision(rp.paths, rp.schema, key, decision, m, seen_id=seen,
                              stamps=rp.decision_stamps(key), fields={"reviewer": "r1"})


# =============================================================== the vocabulary

def test_an_unknown_decision_or_class_is_a_hard_error():
    """A typo must not fall through and silently drop a reviewer's decision."""
    with pytest.raises(ValueError, match="unknown decision"):
        vo.decision_from_row({"decision": "acept", "accepted": "", "hand": ""}, SCHEMA)
    with pytest.raises(ValueError, match="not in"):
        vo.decision_from_row({"decision": "accept", "accepted": "puls", "hand": ""}, SCHEMA)
    assert vo.decision_from_row({"decision": "accept", "accepted": "sine|pulse", "hand": "pulse"},
                                SCHEMA) == vo.Decision("accept", ("pulse", "sine"), ("pulse",))


@pytest.mark.parametrize("kind, acc, hand, match", [
    ("accept", (), (), "at least one class"), ("reject", ("pulse",), (), "carries no classes"),
    ("uncertain", (), ("pulse",), "carries no classes"),
    ("accept", ("pulse",), ("sine",), "not among the accepted")])
def test_a_decision_that_says_two_things_is_refused(kind, acc, hand, match):
    with pytest.raises(ValueError, match=match):
        vo.Decision(kind, acc, hand)


def test_an_accept_records_unmarked_classes_as_absent_and_uncertain_claims_nothing():
    """`examined` is what turns 'no sine here' into a usable negative; a clip set aside attests
    nothing about any class."""
    acc = vo.Decision("accept", ("pulse",))
    assert acc.examined(SCHEMA) == ("pulse", "sine") and acc.absent(SCHEMA) == ("sine",)
    assert vo.Decision("reject").absent(SCHEMA) == ("pulse", "sine")
    assert vo.Decision("uncertain").examined(SCHEMA) == ()


def test_the_verdicts_follow_the_classes_and_the_decision():
    three = LabelSchema.from_config(THREE)
    v = vo.verdict_vocabulary(three)
    assert list(v)[:2] == ["good", "not_song"]
    assert {"tick_off", "hum_off", "buzz_off", "missed_tick", "missed_hum", "missed_buzz"} <= set(v)
    acc = vo.Decision("accept", ("hum",))
    assert vo.verdicts_for(acc, three) == ["good", "not_song", "hum_off", "missed_tick",
                                           "missed_hum", "missed_buzz"]
    assert vo.verdicts_for(vo.Decision("reject"), three) == ["good", "missed_tick", "missed_hum",
                                                             "missed_buzz"]
    assert vo.verdicts_for(vo.Decision("uncertain"), three) == []


def test_only_a_miss_contaminates_a_reject_and_everything_but_good_contaminates_an_accept():
    """'Not song' agrees with a reject, and a reject has no marks to be off."""
    acc, rej = vo.Decision("accept", ("pulse",)), vo.Decision("reject")
    for v in vo.verdict_vocabulary(SCHEMA):
        assert vo.contaminates(v, acc) is (v != "good"), v
    assert vo.contaminates("missed_sine", rej) and vo.contaminates("missed_pulse", rej)
    assert not vo.contaminates("good", rej) and not vo.contaminates("not_song", rej)
    assert not vo.contaminates("skip", acc) and not vo.contaminates("skip", rej)


def test_classes_whose_verdicts_would_share_a_name_are_refused():
    clash = LabelSchema.from_config([
        {"name": "missed", "kind": "point", "hotkey": "M", "span_s": 0.03, "colour": "#000000"},
        {"name": "off", "kind": "point", "hotkey": "O", "span_s": 0.03, "colour": "#000000"}])
    with pytest.raises(ValueError, match="same name"):
        vo.verdict_vocabulary(clash)


def test_a_verdict_that_does_not_apply_is_refused():
    with pytest.raises(ValueError, match="does not apply"):
        vo.check_verdict("pulse_off", vo.Decision("reject"), SCHEMA)
    vo.check_verdict("skip", vo.Decision("reject"), SCHEMA)


# =============================================================== candidates, order and keys

def test_candidates_are_read_with_their_columns_and_refused_when_a_column_is_missing(tmp_path):
    root = make_project(tmp_path)
    rp = project(root)
    assert rp.cands.keys == [KEY_PULSE, KEY_EMPTY]
    assert rp.cands.group_of(KEY_EMPTY) == "GENOTYPE_HIDDEN_BETA"
    assert rp.cands.cluster_of(KEY_PULSE) == "rigday0" and rp.cands.channel_of(KEY_PULSE) == 2
    cfg = load_config(root / "config.yaml")
    t = pd.read_csv(root / "candidates.csv").drop(columns="rig_day")
    t.to_csv(root / "candidates.csv", index=False)
    with pytest.raises(ValueError, match="audit.cluster_column names the column 'rig_day'"):
        read_candidates(root / "candidates.csv", cfg, clip_files(root))


@pytest.mark.parametrize("edit, match", [
    (lambda t: t.assign(clip_key=["nope", KEY_EMPTY]), "no file in clips"),
    (lambda t: t.assign(clip_key=[KEY_PULSE, KEY_PULSE]), "repeats a clip_key"),
    (lambda t: t.assign(genotype=["x", " "]), "blank 'genotype'"),
    (lambda t: t.assign(channel=["2", "-1"]), "not a whole number"),
    (lambda t: t.drop(columns="clip_key"), "no `clip_key` column")])
def test_a_candidate_table_that_cannot_be_used_is_refused(tmp_path, edit, match):
    root = make_project(tmp_path)
    t = edit(pd.read_csv(root / "candidates.csv", dtype=str))
    t.to_csv(root / "candidates.csv", index=False)
    with pytest.raises(ValueError, match=match):
        read_candidates(root / "candidates.csv", load_config(root / "config.yaml"),
                        clip_files(root))


def test_the_review_order_is_seeded_by_key_and_survives_adding_a_clip():
    """Keyed by name, so the relative order holds when a clip is added and any prefix stays a
    random sample of the whole."""
    keys = [f"k{i}" for i in range(50)]
    a = seeded_order(keys, 42)
    assert a == seeded_order(list(reversed(keys)), 42) and a != seeded_order(keys, 43)
    b = seeded_order(keys + ["new"], 42)
    assert [k for k in b if k != "new"] == a
    assert sorted(a) == sorted(keys)


def test_the_spot_check_order_is_a_plain_seeded_shuffle_and_each_round_has_its_own():
    """Not spread over clusters, so the bound is on the share of clips, not on a
    cluster-averaged rate."""
    cfg = load_config()
    keys = [f"k{i}" for i in range(40)]
    seed = cfg["audit"]["seed"]
    assert au.audit_order(keys, cfg) == seeded_order(keys, seed)
    assert au.audit_order(keys, cfg, 1) == au.audit_order(list(reversed(keys)), cfg, 1)
    two = au.audit_order(keys, cfg, 2)
    assert sorted(two) == sorted(keys) and two != au.audit_order(keys, cfg, 1)
    assert two == au.audit_order(keys, cfg, 2), "a round's order is reproducible"
    assert au.round_seed(seed, 1) == seed and au.round_seed(seed, 2) != au.round_seed(seed, 3)


def test_a_key_from_either_screen_finds_its_clip_and_a_shared_key_returns_both(monkeypatch):
    """The pile shows keys under `audit.review_seed` and the spot-check under `audit.seed`; a key
    copied from either, in any case and with spaces, must resolve."""
    names = ["clip-one", "clip-two"]
    pile, spot = screen_key(names[0], 42), screen_key(names[0], 0)
    assert pile != spot and len(pile) == 6
    assert keys_matching(pile, names, (42, 0)) == [names[0]]
    assert keys_matching(f"  {spot.upper()} ", names, (42, 0)) == [names[0]]
    assert keys_matching("zzzzzz", names, (42, 0)) == []
    from drosomark.protocol.review import candidates as ca
    monkeypatch.setattr(ca, "screen_key", lambda k, s: "abcdef")
    assert ca.keys_matching("abcdef", names, (42, 0)) == sorted(names)


# =============================================================== proposals

def test_proposals_are_read_into_samples_with_the_default_channel(tmp_path):
    root = make_project(tmp_path)
    p = write_proposals(root, "x", [("pulse", 0.40003, 0.40003), ("sine", 0.5, 0.9),
                                    ("pulse", 0.40003, None)])
    m = read_proposals(p, SCHEMA, FS, 20_000, 9, default_channel=4)
    assert m.points["pulse"] == [(4000, 4)], "a repeated point is kept once, rounded to a sample"
    assert m.intervals["sine"] == [(5000, 9000, 4)]


@pytest.mark.parametrize("rows, match", [
    ([("chirp", 0.1, 0.1)], "not a class"), ([("pulse", 0.1, 0.2)], "stop must equal"),
    ([("pulse", 2.5, 2.5)], "outside the clip"), ([("pulse", 2.0, 2.0)], "outside the clip"),
    ([("sine", 0.9, 0.5)], "does not end after"),
    ([("sine", 1.5, 2.5)], "runs outside"), ([("pulse", "x", "x")], "not a time"),
    ([("pulse", 0.1, 0.1, 9)], "channel '9'")])
def test_a_proposal_that_cannot_be_drawn_is_refused_by_row(tmp_path, rows, match):
    root = make_project(tmp_path)
    p = write_proposals(root, "x", rows)
    with pytest.raises(ValueError, match=match):
        read_proposals(p, SCHEMA, FS, 20_000, 9, where="clip abc")


def test_a_missing_proposals_file_is_refused_never_read_as_none(tmp_path):
    """A missing file could mean the detector never ran; a header-only file says it proposed
    nothing."""
    with pytest.raises(FileNotFoundError, match="no proposals file"):
        read_proposals(tmp_path / "x.csv", SCHEMA, FS, 100, 1)
    (tmp_path / "y.csv").write_text("name,start_seconds,stop_seconds\n")
    assert read_proposals(tmp_path / "y.csv", SCHEMA, FS, 100, 1).is_empty()


# =============================================================== edits

def test_a_point_click_removes_a_mark_puts_a_removed_proposal_back_and_adds_elsewhere():
    props = marks([("pulse", 4000, 2), ("pulse", 4400, 2)])
    work = ed.copy_marks(props)
    out = ed.point_click(work, props, "pulse", 4005, 0, tol=20)
    assert out.edit == ("pulse", (4000, 2), None)
    mk.apply_edit(work, out.edit)
    out = ed.point_click(work, props, "pulse", 3990, 0, tol=20)
    assert out.edit == ("pulse", None, (4000, 2)), "the proposal comes back as proposed"
    out = ed.point_click(work, props, "pulse", 6000, 5, tol=20)
    assert out.edit == ("pulse", None, (6000, 5))


def test_an_added_point_is_snapped_to_the_tallest_envelope_peak_and_an_add_onto_a_mark_is_refused():
    env = np.zeros(10_000)
    env[6005], env[6004], env[6006] = 1.0, 0.5, 0.5
    env[5990], env[5989], env[5991] = 0.3, 0.1, 0.1
    assert ed.snap_to_peak(env, 6000, 20) == 6005
    assert ed.snap_to_peak(env, 6000, 0) == 6000
    assert ed.snap_to_peak(np.zeros(10), 5, 3) == 5, "a flat window keeps the click"
    props = marks([("pulse", 6005, 2)])
    work = ed.copy_marks(props)
    mk.apply_edit(work, ("pulse", (6005, 2), None))
    out = ed.point_click(work, props, "pulse", 6000, 2, tol=2, snap=lambda n: 6005)
    assert out.edit == ("pulse", None, (6005, 2))
    work2 = marks([("pulse", 6005, 2)])
    out = ed.point_click(work2, marks(), "pulse", 5900, 2, tol=20, snap=lambda n: 6001)
    assert out.edit is None and "already marked" in out.message


def test_two_interval_clicks_make_one_interval_in_time_order():
    work = marks()
    first = ed.interval_click(work, "sine", 12_000, 3, grab=50, pending=None)
    assert first.edit is None and first.pending == {"start": 12_000, "channel": 3}
    second = ed.interval_click(work, "sine", 9_000, 5, grab=50, pending=first.pending)
    assert second.edit == ("sine", None, (9_000, 12_000, 3)), "the start's channel is kept"
    same = ed.interval_click(work, "sine", 12_000, 3, grab=50, pending=first.pending)
    assert same.edit is None and same.pending == first.pending


def test_a_click_near_an_edge_picks_it_up_and_the_next_click_moves_it_but_not_past_the_other():
    work = marks(intervals=[("sine", 2000, 3000, 1)])
    up = ed.interval_click(work, "sine", 2990, 0, grab=20, pending=None)
    assert up.pending == {"item": (2000, 3000, 1), "side": 1} and up.edit is None
    down = ed.interval_click(work, "sine", 3500, 0, grab=20, pending=up.pending)
    assert down.edit == ("sine", (2000, 3000, 1), (2000, 3500, 1))
    bad = ed.interval_click(work, "sine", 1000, 0, grab=20, pending=up.pending)
    assert bad.edit is None and bad.pending == up.pending, "the edge may not cross the other"


def test_no_class_removes_every_mark_and_putting_back_restores_the_proposals():
    props = marks([("pulse", 100, 0), ("pulse", 300, 0)], [("sine", 500, 900, 0)])
    work = ed.copy_marks(props)
    for e in ed.drop_class(work, "pulse"):
        mk.apply_edit(work, e)
    assert work.points["pulse"] == [] and work.intervals["sine"] == [(500, 900, 0)]
    for e in ed.restore_class(work, props, "pulse"):
        mk.apply_edit(work, e)
    assert work.points["pulse"] == props.points["pulse"]


def test_problems_name_overlaps_and_points_inside_another_class():
    tol = 20
    near = marks(intervals=[("sine", 100, 500, 0), ("sine", 530, 900, 0)])
    assert any("nearly touch" in p for p in ed.problems(near, True, tol))
    gap = marks(intervals=[("sine", 100, 500, 0), ("sine", 541, 900, 0)])
    assert ed.problems(gap, True, tol) == []
    inside = marks([("pulse", 300, 0), ("pulse", 110, 0), ("pulse", 950, 0)],
                   [("sine", 100, 500, 0)])
    probs = ed.problems(inside, True, tol)
    assert len(probs) == 1 and probs[0].startswith("1 pulse mark(s) (0.030"), probs
    assert ed.problems(inside, False, tol) == [], "allowed when classes may overlap"
    three = LabelSchema.from_config(THREE)
    both = marks(intervals=[("hum", 100, 500, 0), ("buzz", 400, 900, 0)], schema=three)
    assert any("overlaps a hum" in p or "overlaps a buzz" in p for p in ed.problems(both, True, 1))


def test_authorship_is_a_new_point_or_an_interval_that_is_not_a_proposal():
    """An accepted proposal is the detector's: scoring a detector against it is circular. A
    point class is the reviewer's once any mark is new; an interval class only when none of its
    intervals is a proposal within the tolerance."""
    props = marks([("pulse", 100, 0), ("pulse", 300, 0)], [("sine", 1000, 2000, 0)])
    work = ed.copy_marks(props)
    assert ed.hand_classes(work, props, 20) == ()
    mk.apply_edit(work, ("pulse", (300, 0), None))
    assert ed.hand_classes(work, props, 20) == (), "removing a proposal authors nothing"
    mk.apply_edit(work, ("pulse", None, (500, 1)))
    assert ed.hand_classes(work, props, 20) == ("pulse",)
    nudged = marks(intervals=[("sine", 1010, 1995, 0)])
    assert ed.hand_classes(nudged, props, 20) == (), "a nudge inside the tolerance"
    moved = marks(intervals=[("sine", 1100, 2000, 0)])
    assert ed.hand_classes(moved, props, 20) == ("sine",)
    split = marks(intervals=[("sine", 1000, 2000, 0), ("sine", 3000, 4000, 0)])
    assert ed.hand_classes(split, props, 20) == (), "one interval is still the proposal"
    assert ed.hand_classes(marks(intervals=[("sine", 10, 20, 0)]), marks(), 1) == ("sine",)


def test_counts_record_what_was_offered_beside_what_was_written():
    props = marks([("pulse", 100, 0), ("pulse", 300, 0)], [("sine", 1000, 2000, 0)])
    work = marks([("pulse", 100, 0), ("pulse", 700, 0)])
    c = ed.counts(work, props)
    assert c == {"proposed": {"pulse": 2, "sine": 1}, "written": {"pulse": 2, "sine": 0},
                 "added": {"pulse": 1, "sine": 0}, "dropped": {"pulse": 1, "sine": 1}}
    assert ed.count_cell(c["proposed"]) == "pulse=2|sine=1"


# =============================================================== the ledger

def test_a_decision_writes_its_marks_then_its_stamped_row(tmp_path):
    root = make_project(tmp_path)
    rp = project(root)
    m = marks([("pulse", 4000, 2), ("pulse", 4400, 2)], [("sine", 10_000, 12_000, 2)])
    row = decide(rp, KEY_PULSE, vo.Decision("accept", ("pulse", "sine")), m, seen="")
    back = mk.read_marks(rp.paths.annotation(KEY_PULSE), FS, SCHEMA, 9)
    assert back.points == m.points and back.intervals == m.intervals
    assert row["examined"] == "pulse|sine" and row["accepted"] == "pulse|sine"
    assert row["clip_stamp"] == lg.file_stamp(rp.clip_paths[KEY_PULSE])
    assert row["proposal_stamp"] == lg.file_stamp(rp.paths.proposals(KEY_PULSE))
    assert row["annotation_stamp"] == lg.file_stamp(rp.paths.annotation(KEY_PULSE))
    st = rp.state()
    assert st.decisions[KEY_PULSE].accepted == ("pulse", "sine")


def test_a_reject_writes_a_header_only_file_and_uncertain_writes_none(tmp_path):
    rp = project(make_project(tmp_path))
    decide(rp, KEY_PULSE, vo.Decision("reject"))
    assert rp.paths.annotation(KEY_PULSE).read_text() == "name,start_seconds,stop_seconds,channel\n"
    decide(rp, KEY_PULSE, vo.Decision("uncertain"))
    assert not rp.paths.annotation(KEY_PULSE).exists()


@pytest.mark.parametrize("decision, m, match", [
    (vo.Decision("accept", ("pulse",)), None, "needs the marks"),
    (vo.Decision("accept", ("pulse", "sine")), "pulse_only", "carry"),
    (vo.Decision("reject"), "pulse_only", "writes no marks")])
def test_a_decision_that_cannot_be_written_as_meant_writes_nothing(tmp_path, decision, m, match):
    rp = project(make_project(tmp_path))
    given = marks([("pulse", 4000, 2)]) if m == "pulse_only" else None
    with pytest.raises(ValueError, match=match):
        decide(rp, KEY_PULSE, decision, given)
    assert not rp.paths.annotation(KEY_PULSE).exists() and not rp.paths.decisions.exists()


def test_undo_reopens_a_clip_decided_twice_and_leaves_other_clips_alone(tmp_path):
    """Removing only the last row would leave the earlier decision standing with its marks file
    gone, so the clip would never return to the pile."""
    rp = project(make_project(tmp_path))
    decide(rp, KEY_PULSE, vo.Decision("reject"))
    decide(rp, KEY_EMPTY, vo.Decision("reject"))
    decide(rp, KEY_PULSE, vo.Decision("accept", ("pulse",)), marks([("pulse", 4000, 2)]))
    assert lg.undo_last_decision(rp.paths, "r1") == KEY_PULSE
    left = pd.read_csv(rp.paths.decisions, dtype=str)
    assert left["clip_key"].tolist() == [KEY_EMPTY]
    assert not rp.paths.annotation(KEY_PULSE).exists()
    assert rp.paths.annotation(KEY_EMPTY).exists()


def test_undo_of_the_only_decision_leaves_a_readable_empty_ledger(tmp_path):
    rp = project(make_project(tmp_path))
    decide(rp, KEY_PULSE, vo.Decision("reject"))
    cols = list(pd.read_csv(rp.paths.decisions).columns)
    assert lg.undo_last_decision(rp.paths, "r1") == KEY_PULSE
    after = pd.read_csv(rp.paths.decisions)
    assert after.empty and list(after.columns) == cols


def test_undo_with_no_ledger_a_header_only_one_or_an_empty_file_returns_nothing(tmp_path):
    rp = project(make_project(tmp_path))
    assert lg.undo_last_decision(rp.paths, "r1") is None
    rp.paths.make()
    rp.paths.decisions.write_text(",".join(lg.DECISION_COLUMNS) + "\n")
    assert lg.undo_last_decision(rp.paths, "r1") is None
    rp.paths.decisions.write_bytes(b"")
    assert lg.undo_last_decision(rp.paths, "r1") is None


def test_reopen_reaches_any_clip_and_an_undecided_one_changes_nothing(tmp_path):
    rp = project(make_project(tmp_path))
    assert lg.reopen(rp.paths, KEY_PULSE) is False and not rp.paths.decisions.exists()
    decide(rp, KEY_PULSE, vo.Decision("reject"))
    decide(rp, KEY_EMPTY, vo.Decision("reject"))
    before = rp.paths.decisions.read_bytes()
    assert lg.reopen(rp.paths, "not-decided") is False
    assert rp.paths.decisions.read_bytes() == before
    assert lg.reopen(rp.paths, KEY_PULSE) is True
    assert pd.read_csv(rp.paths.decisions)["clip_key"].tolist() == [KEY_EMPTY]


def test_a_decision_on_a_screen_older_than_the_ledger_is_refused(tmp_path):
    """Two tabs on one clip: the second press carries the state its screen read, and the
    ledger has moved on, so it writes nothing rather than replace a decision it never saw."""
    rp = project(make_project(tmp_path))
    first = decide(rp, KEY_PULSE, vo.Decision("reject"), seen="")
    with pytest.raises(lg.DecisionConflict, match="another window"):
        decide(rp, KEY_PULSE, vo.Decision("uncertain"), seen="")
    assert len(pd.read_csv(rp.paths.decisions)) == 1
    decide(rp, KEY_PULSE, vo.Decision("uncertain"), seen=first["decision_id"])
    with pytest.raises(lg.DecisionConflict):
        lg.reopen(rp.paths, KEY_PULSE, seen_id=first["decision_id"])


def test_verdict_writers_in_parallel_lose_no_row(tmp_path):
    """Each verdict write holds the lock across read, change and replace."""
    rp = project(make_project(tmp_path))
    rp.paths.make()
    errors = []

    def write(i):
        try:
            lg.record_verdict(rp.paths, KEY_PULSE, "good", stamps={"clip_stamp": str(i)},
                              fields={"reviewer": "r1"})
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
    threads = [threading.Thread(target=write, args=(i,)) for i in range(24)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert sorted(pd.read_csv(rp.paths.audit, dtype=str)["clip_stamp"].astype(int)) == list(
        range(24))


def test_a_column_the_ledger_lacks_is_added_and_older_rows_are_not_back_filled(tmp_path):
    """A new column is added at the end and left empty on the rows written before it. Every value
    lands in its own column whatever the order of the keys."""
    rp = project(make_project(tmp_path))
    decide(rp, KEY_PULSE, vo.Decision("reject"))
    lg.record_decision(rp.paths, SCHEMA, KEY_EMPTY, vo.Decision("reject"), None, seen_id=None,
                       stamps={"clip_stamp": "s2", "proposal_stamp": "p2"},
                       fields={"zz_new": "x", "reviewer": "r2"})
    back = pd.read_csv(rp.paths.decisions, dtype=str, keep_default_na=False)
    assert back.columns[-1] == "zz_new" and back["zz_new"].tolist() == ["", "x"]
    assert back.loc[1, "clip_stamp"] == "s2" and back.loc[1, "reviewer"] == "r2"


def test_a_ledger_whose_columns_sit_in_another_order_gets_each_value_in_its_column(tmp_path):
    rp = project(make_project(tmp_path))
    decide(rp, KEY_PULSE, vo.Decision("reject"))
    df = pd.read_csv(rp.paths.decisions, dtype=str, keep_default_na=False)
    df[list(reversed(df.columns))].to_csv(rp.paths.decisions, index=False)
    lg.record_decision(rp.paths, SCHEMA, KEY_EMPTY, vo.Decision("reject"), None, seen_id=None,
                       stamps={"clip_stamp": "s2", "proposal_stamp": "p2"},
                       fields={"reviewer": "r2"})
    back = pd.read_csv(rp.paths.decisions, dtype=str, keep_default_na=False)
    assert back.loc[1, "clip_key"] == KEY_EMPTY and back.loc[1, "clip_stamp"] == "s2"
    assert back.loc[1, "reviewer"] == "r2" and back.loc[1, "decision"] == "reject"


def test_rewriting_the_ledger_keeps_hex_and_zero_padded_values_as_written(tmp_path):
    """A hash such as 5e00200 reads as a number and 0123 loses its zero unless every rewrite
    reads text."""
    rp = project(make_project(tmp_path))
    for stamp in ("5e00200", "0123"):
        lg.record_decision(rp.paths, SCHEMA, KEY_PULSE, vo.Decision("reject"), None, seen_id=None,
                           stamps={"clip_stamp": stamp}, fields={})
    lg.record_decision(rp.paths, SCHEMA, KEY_EMPTY, vo.Decision("reject"), None, seen_id=None,
                       stamps={"clip_stamp": "1e10"}, fields={})
    lg.reopen(rp.paths, KEY_EMPTY)
    got = pd.read_csv(rp.paths.decisions, dtype=str)["clip_stamp"].tolist()
    assert got == ["5e00200", "0123"]


def test_a_decision_on_a_rebuilt_clip_or_new_proposals_goes_stale_and_comes_back(tmp_path):
    """A rebuilt clip must not inherit the verdicts of the old one; the decision is ignored, not
    deleted, and stands again once the files return to what it judged."""
    root = make_project(tmp_path)
    rp = project(root)
    decide(rp, KEY_PULSE, vo.Decision("reject"))
    assert KEY_PULSE in rp.state().decisions
    prop = rp.paths.proposals(KEY_PULSE)
    saved = prop.read_bytes()
    prop.write_text(prop.read_text().replace("0.44", "0.45"))
    st = rp.state()
    assert KEY_PULSE not in st.decisions and st.stale_decisions == 1
    prop.write_bytes(saved)
    assert KEY_PULSE in rp.state().decisions
    clip = rp.clip_paths[KEY_PULSE]
    data = np.load(clip)
    np.savez(clip, data=data["data"] * 2, samplerate=data["samplerate"])
    assert KEY_PULSE not in rp.state().decisions


def test_a_large_file_replaced_with_the_same_size_and_time_gets_a_new_stamp(tmp_path):
    import os
    f = tmp_path / "big.bin"
    f.write_bytes(b"a" * lg.STAMP_CACHE_MIN_BYTES)
    s = f.stat()
    first = lg.file_stamp(f)
    g = tmp_path / "new.bin"
    g.write_bytes(b"b" * lg.STAMP_CACHE_MIN_BYTES)
    os.utime(g, ns=(s.st_atime_ns, s.st_mtime_ns))
    os.replace(g, f)
    assert lg.file_stamp(f) != first


def test_stamps_match_only_the_files_they_were_made_against(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text("x\n1\n")
    s = lg.file_stamp(f)
    assert lg.stamp_matches({"clip_stamp": s}, {"clip_stamp": lg.file_stamp(f)})
    f.write_text("x\n2\n")
    assert not lg.stamp_matches({"clip_stamp": s}, {"clip_stamp": lg.file_stamp(f)})
    assert not lg.stamp_matches({}, {"clip_stamp": s})
    assert not lg.stamp_matches({"clip_stamp": float("nan")}, {"clip_stamp": "nan"})
    assert lg.file_stamp(tmp_path / "gone") == "missing"


def test_the_live_verdict_is_chosen_stamp_first_then_latest(tmp_path):
    """'Missed sine' on version A, 'good' on version B, then back to byte-identical A: keeping the
    last row first and then dropping it as stale would lose the still-valid A verdict."""
    df = pd.DataFrame([{"clip_key": "r1", "verdict": "missed_sine", "clip_stamp": "A"},
                       {"clip_key": "r1", "verdict": "good", "clip_stamp": "B"}])
    rows, stale = lg.live_rows(df, lambda k: {"clip_stamp": "A"})
    assert rows["r1"]["verdict"] == "missed_sine" and stale == 0
    rows, stale = lg.live_rows(df, lambda k: {"clip_stamp": "C"})
    assert rows == {} and stale == 1


def test_a_verdict_goes_stale_when_its_clip_is_decided_again_with_other_marks(tmp_path):
    rp = project(make_project(tmp_path))
    decide(rp, KEY_PULSE, vo.Decision("accept", ("pulse",)), marks([("pulse", 4000, 2)]))
    lg.record_verdict(rp.paths, KEY_PULSE, "pulse_off", stamps=rp.verdict_stamps(KEY_PULSE),
                      fields={})
    assert rp.state().verdicts == {KEY_PULSE: "pulse_off"}
    decide(rp, KEY_PULSE, vo.Decision("accept", ("pulse",)), marks([("pulse", 4100, 2)]))
    st = rp.state()
    assert st.verdicts == {} and st.stale_verdicts == 1


def test_a_clip_decided_again_the_same_way_does_not_get_its_old_verdict_back(tmp_path):
    """Every reject writes the same bytes, so the marks alone cannot tell two rejects apart; the
    verdict also names the decision it judged."""
    rp = project(make_project(tmp_path))
    decide(rp, KEY_PULSE, vo.Decision("reject"))
    lg.record_verdict(rp.paths, KEY_PULSE, "missed_pulse", stamps=rp.verdict_stamps(KEY_PULSE),
                      fields={"audited_decision": "reject"})
    assert rp.state().verdicts == {KEY_PULSE: "missed_pulse"}
    lg.reopen(rp.paths, KEY_PULSE)
    decide(rp, KEY_PULSE, vo.Decision("reject"))
    st = rp.state()
    assert st.verdicts == {} and training_status(st.decisions[KEY_PULSE], None) == "negative"


def test_a_verdict_that_does_not_fit_the_live_decision_is_ignored_not_fatal(tmp_path):
    rp = project(make_project(tmp_path))
    row = decide(rp, KEY_PULSE, vo.Decision("reject"))
    lg.record_verdict(rp.paths, KEY_PULSE, "pulse_off",
                      stamps=rp.verdict_stamps(KEY_PULSE, row["decision_id"]), fields={})
    st = rp.state()
    assert st.verdicts == {} and st.stale_verdicts == 1


def test_undo_takes_back_only_this_reviewers_last_decision(tmp_path):
    rp = project(make_project(tmp_path))
    lg.record_decision(rp.paths, SCHEMA, KEY_PULSE, vo.Decision("reject"), None, seen_id=None,
                       stamps={}, fields={"reviewer": "r1"})
    lg.record_decision(rp.paths, SCHEMA, KEY_EMPTY, vo.Decision("reject"), None, seen_id=None,
                       stamps={}, fields={"reviewer": "r2"})
    seen = []
    assert lg.undo_last_decision(rp.paths, "r1", before=seen.append) == KEY_PULSE
    assert seen == [KEY_PULSE] and rp.paths.annotation(KEY_EMPTY).exists()
    assert lg.undo_last_decision(rp.paths, "r1") is None


def test_undo_refuses_a_clip_decided_again_by_another_reviewer_and_keeps_their_row(tmp_path):
    rp = project(make_project(tmp_path))
    decide(rp, KEY_PULSE, vo.Decision("reject"))
    lg.record_decision(rp.paths, SCHEMA, KEY_PULSE, vo.Decision("uncertain"), None, seen_id=None,
                       stamps=rp.decision_stamps(KEY_PULSE), fields={"reviewer": "r2"})
    before = rp.paths.decisions.read_bytes()
    with pytest.raises(lg.DecisionConflict, match="decided again since"):
        lg.undo_last_decision(rp.paths, "r1")
    assert rp.paths.decisions.read_bytes() == before


def test_undo_refuses_a_clip_that_also_holds_another_reviewers_decision(tmp_path):
    """Removing every row of the clip would delete the other reviewer's decision."""
    rp = project(make_project(tmp_path))
    lg.record_decision(rp.paths, SCHEMA, KEY_PULSE, vo.Decision("uncertain"), None, seen_id=None,
                       stamps=rp.decision_stamps(KEY_PULSE), fields={"reviewer": "r2"})
    decide(rp, KEY_PULSE, vo.Decision("reject"))
    before = rp.paths.decisions.read_bytes()
    with pytest.raises(lg.DecisionConflict, match="another reviewer's"):
        lg.undo_last_decision(rp.paths, "r1")
    assert rp.paths.decisions.read_bytes() == before


def test_undo_refuses_a_screen_that_did_not_see_the_reviewers_last_decision(tmp_path):
    rp = project(make_project(tmp_path))
    first = decide(rp, KEY_PULSE, vo.Decision("reject"))
    decide(rp, KEY_EMPTY, vo.Decision("reject"))
    with pytest.raises(lg.DecisionConflict, match="another window"):
        lg.undo_last_decision(rp.paths, "r1", seen_id=first["decision_id"])
    assert len(pd.read_csv(rp.paths.decisions)) == 2
    own = lg.last_own_id(lg.read_decisions(rp.paths), "r1")
    assert lg.undo_last_decision(rp.paths, "r1", seen_id=own) == KEY_EMPTY


def test_verdict_undo_removes_only_the_reviewers_own_last_verdict(tmp_path):
    rp = project(make_project(tmp_path))
    assert lg.undo_last_verdict(rp.paths, "r1") is None
    lg.record_verdict(rp.paths, KEY_PULSE, "good", stamps={}, fields={"reviewer": "r1"})
    lg.record_verdict(rp.paths, KEY_PULSE, "good", stamps={}, fields={"reviewer": "r1"})
    lg.record_verdict(rp.paths, KEY_EMPTY, "good", stamps={}, fields={"reviewer": "r2"})
    assert lg.undo_last_verdict(rp.paths, "r1") == KEY_PULSE
    left = pd.read_csv(rp.paths.audit, dtype=str)
    assert left[["verdict", "reviewer"]].values.tolist() == [["good", "r1"], ["good", "r2"]]
    stale = lg.read_verdicts(rp.paths).iloc[0]["verdict_id"]
    lg.record_verdict(rp.paths, KEY_EMPTY, "good", stamps={}, fields={"reviewer": "r1"})
    with pytest.raises(lg.DecisionConflict, match="another window"):
        lg.undo_last_verdict(rp.paths, "r1", seen_id=stale)
    assert len(pd.read_csv(rp.paths.audit)) == 3
    assert lg.undo_last_verdict(rp.paths, "r3") is None


def test_reopen_removes_every_row_of_the_clip_and_no_other(tmp_path):
    rp = project(make_project(tmp_path))
    decide(rp, KEY_PULSE, vo.Decision("reject"))
    lg.record_decision(rp.paths, SCHEMA, KEY_PULSE, vo.Decision("uncertain"), None, seen_id=None,
                       stamps=rp.decision_stamps(KEY_PULSE), fields={"reviewer": "r2"})
    decide(rp, KEY_EMPTY, vo.Decision("reject"))
    decide(rp, KEY_PULSE, vo.Decision("accept", ("pulse",)), marks([("pulse", 4000, 2)]))
    assert lg.reopen(rp.paths, KEY_PULSE) is True
    assert pd.read_csv(rp.paths.decisions)["clip_key"].tolist() == [KEY_EMPTY]
    assert KEY_PULSE not in rp.state().decisions


def test_the_conflict_check_and_the_write_share_one_lock(tmp_path, monkeypatch):
    """Two screens that both read an undecided clip press at once: one decision is saved and the
    other is refused. Reading slowly widens the gap a check outside the lock would fall into."""
    import time
    rp = project(make_project(tmp_path))
    rp.paths.make()
    real = lg.read_log

    def slow(*a, **kw):
        time.sleep(0.05)
        return real(*a, **kw)
    monkeypatch.setattr(lg, "read_log", slow)
    results = []

    def press(kind):
        try:
            decide(rp, KEY_PULSE, vo.Decision(kind), seen="")
            results.append("ok")
        except lg.DecisionConflict:
            results.append("conflict")
    threads = [threading.Thread(target=press, args=(k,)) for k in ("reject", "uncertain")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == ["conflict", "ok"]
    assert len(pd.read_csv(rp.paths.decisions)) == 1


def test_a_crash_between_the_marks_and_the_row_leaves_marks_nothing_trains_on(tmp_path,
                                                                            monkeypatch):
    rp = project(make_project(tmp_path))
    decide(rp, KEY_PULSE, vo.Decision("accept", ("pulse",)), marks([("pulse", 4000, 2)]))

    def crash(*a, **kw):
        raise OSError("power cut")
    monkeypatch.setattr(lg, "atomic_csv", crash)
    with pytest.raises(OSError):
        decide(rp, KEY_PULSE, vo.Decision("accept", ("pulse",)), marks([("pulse", 4400, 2)]))
    monkeypatch.undo()
    with pytest.raises(ValueError, match="changed since its decision"):
        rp.export_training(tmp_path / "train")
    assert not (tmp_path / "train").exists()


def test_a_ledger_with_a_missing_column_or_an_unknown_decision_is_refused(tmp_path):
    rp = project(make_project(tmp_path))
    rp.paths.make()
    rp.paths.decisions.write_text("clip_key,decision\nx,accept\n")
    with pytest.raises(ValueError, match="not written by drosomark review"):
        rp.state()
    decide_cols = ",".join(lg.DECISION_COLUMNS)
    rp.paths.decisions.write_text(decide_cols + "\n")
    lg.record_decision(rp.paths, SCHEMA, KEY_PULSE, vo.Decision("reject"), None, seen_id=None,
                       stamps=rp.decision_stamps(KEY_PULSE), fields={})
    text = rp.paths.decisions.read_text().replace(",reject,", ",rejekt,")
    rp.paths.decisions.write_text(text)
    with pytest.raises(ValueError, match="unknown decision 'rejekt'"):
        rp.state()


# =============================================================== what trains

@pytest.mark.parametrize("decision, verdict, want", [
    (None, None, "undecided"), (None, "good", "undecided"),
    (vo.Decision("uncertain"), "good", "uncertain"),
    (vo.Decision("accept", ("pulse",)), None, "accepted"),
    (vo.Decision("accept", ("pulse",)), "good", "accepted"),
    (vo.Decision("accept", ("pulse",)), "skip", "accepted"),
    (vo.Decision("accept", ("pulse",)), "missed_sine", "spot_check_failed"),
    (vo.Decision("accept", ("pulse",)), "not_song", "spot_check_failed"),
    (vo.Decision("reject"), None, "negative"), (vo.Decision("reject"), "not_song", "negative"),
    (vo.Decision("reject"), "missed_pulse", "spot_check_failed")])
def test_a_human_decision_is_the_only_way_in_and_a_verdict_can_only_keep_a_clip_out(
        decision, verdict, want):
    assert training_status(decision, verdict) == want


def test_the_training_export_round_trips_through_the_marks_reader(tmp_path):
    root = make_project(tmp_path)
    rp = project(root)
    m = marks([("pulse", int(t * FS), 2) for t in TIMES], [("sine", 12_000, 15_000, 1)])
    decide(rp, KEY_PULSE, vo.Decision("accept", ("pulse", "sine"), ("sine",)), m)
    decide(rp, KEY_EMPTY, vo.Decision("reject"))
    out = tmp_path / "train"
    manifest = rp.export_training(out)
    man = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    assert man["clip_key"].tolist() == [KEY_PULSE, KEY_EMPTY]
    assert man["status"].tolist() == ["accepted", "negative"]
    assert man.loc[0, "hand"] == "sine" and man.loc[1, "examined"] == "pulse|sine"
    back = mk.read_marks(out / f"{KEY_PULSE}_annotations.csv", FS, SCHEMA, 9)
    assert back.points == m.points and back.intervals == m.intervals
    assert mk.read_marks(out / f"{KEY_EMPTY}_annotations.csv", FS, SCHEMA, 9).is_empty()


def test_the_export_refuses_marks_changed_after_their_decision_and_writes_nothing(tmp_path):
    rp = project(make_project(tmp_path))
    decide(rp, KEY_PULSE, vo.Decision("accept", ("pulse",)), marks([("pulse", 4000, 2)]))
    ann = rp.paths.annotation(KEY_PULSE)
    ann.write_text(ann.read_text() + "pulse,0.5,0.5,2\n")
    with pytest.raises(ValueError, match="changed since its decision"):
        rp.export_training(tmp_path / "train")
    assert not (tmp_path / "train").exists()


def test_the_export_goes_only_into_an_empty_folder(tmp_path):
    """A file left by an earlier export would sit beside the new one and train by mistake."""
    rp = project(make_project(tmp_path))
    decide(rp, KEY_EMPTY, vo.Decision("reject"))
    out = tmp_path / "t"
    rp.export_training(out)
    with pytest.raises(ValueError, match="is not empty"):
        rp.export_training(out)


def test_a_failed_spot_check_keeps_a_clip_out_of_the_export(tmp_path):
    rp = project(make_project(tmp_path))
    decide(rp, KEY_PULSE, vo.Decision("accept", ("pulse",)), marks([("pulse", 4000, 2)]))
    decide(rp, KEY_EMPTY, vo.Decision("reject"))
    lg.record_verdict(rp.paths, KEY_EMPTY, "missed_sine", stamps=rp.verdict_stamps(KEY_EMPTY),
                      fields={})
    man = pd.read_csv(rp.export_training(tmp_path / "t"), keep_default_na=False)
    assert man.loc[man["trains"], "clip_key"].tolist() == [KEY_PULSE]
    assert man.set_index("clip_key").at[KEY_EMPTY, "status"] == "spot_check_failed"
    assert man.set_index("clip_key").at[KEY_EMPTY, "annotation_file"] == ""
    assert not (tmp_path / "t" / f"{KEY_EMPTY}_annotations.csv").exists()


# =============================================================== the spot-check

SMALL = {"audit": {"tolerance": 0.5, "conf": 0.6, "min_audited": 1}}   # round 1: 4, 6, 8


def _decided(rp, n_accept=0, n_reject=0):
    keys = rp.cands.keys
    for k in keys[:n_accept]:
        decide(rp, k, vo.Decision("accept", ("pulse",)), marks([("pulse", 4000, 2)]))
    for k in keys[n_accept:n_accept + n_reject]:
        decide(rp, k, vo.Decision("reject"))


def _many(tmp_path, n, groups=("A", "B"), clusters=4, settings=None, extra=None):
    keys = [f"clip{i:03d}" for i in range(n)]
    root = make_project(tmp_path, keys=keys, dur_s=0.6, n_ch=2,
                        proposals={k: [] for k in keys},
                        candidates={"genotype": [groups[i % len(groups)] for i in range(n)],
                                    "rig_day": [f"c{i % clusters}" for i in range(n)],
                                    "channel": [0] * n, **(extra or {})},
                        settings=settings)
    return project(root)


def check(rp, k, v, stratum="accepted", reviewer="r1"):
    """A verdict from `stratum` on the clip's live decision, as the app records it."""
    st = rp.state()
    d = st.decisions[k]
    s = next(x for x in rp.strata() if x.key == stratum)
    return rp.record_verdict(k, v, s, decision_id=st.live_id(k), round_no=st.round_of(stratum),
                             fields={"reviewer": reviewer, "audited_decision": d.kind,
                                     "audited_accepted": vo.join(d.accepted)})


def stratum(rp, key):
    return next(s for s in rp.strata() if s.key == key)


def report(rp, key="accepted"):
    return rp.report(stratum(rp, key), rp.state())


def shown(rp, key="accepted"):
    """The round's order as the app shows it: fixed first, then read."""
    rp.fix_order(stratum(rp, key), "r1")
    return rp.order(stratum(rp, key), rp.state())


def group_order(rp, g, key="accepted"):
    return [k for k in shown(rp, key) if rp.cands.group_of(k) == g]


def test_each_stratum_holds_exactly_its_clips(tmp_path):
    rp = _many(tmp_path, 6, settings={"audit": {"bucket_column": "src"}},
               extra={"src": ["det", "det", "rand", "rand", "det", "rand"]})
    k = rp.cands.keys
    decide(rp, k[0], vo.Decision("accept", ("pulse",)), marks([("pulse", 100, 0)], n_ch=2))
    decide(rp, k[1], vo.Decision("accept", ("sine",)), marks(intervals=[("sine", 100, 900, 0)],
                                                             n_ch=2))
    decide(rp, k[2], vo.Decision("accept", ("pulse", "sine")),
           marks([("pulse", 100, 0)], [("sine", 1000, 2000, 0)], n_ch=2))
    decide(rp, k[3], vo.Decision("reject"))
    decide(rp, k[4], vo.Decision("uncertain"))
    st = rp.state()
    pools = {s.key: rp.pool(s, st) for s in rp.strata()}
    assert pools["accepted"] == k[:3]
    assert pools["absent:sine"] == [k[0]] and pools["absent:pulse"] == [k[1]]
    assert pools["bucket:det"] == k[:2] and pools["bucket:rand"] == [k[2]], "keyed by value"
    assert pools["rejected"] == [k[3]]
    first = {s.key: s.first_look for s in rp.strata()}
    assert first == {"accepted": True, "absent:pulse": False, "absent:sine": False,
                     "bucket:det": True, "bucket:rand": True, "rejected": False}


def test_the_audit_order_is_seeded_by_the_audit_seed_not_the_review_seed(tmp_path):
    rp = _many(tmp_path, 30, groups=("A",), clusters=30)
    _decided(rp, n_accept=30)
    order = shown(rp)
    a = rp.cfg["audit"]
    assert order == seeded_order(rp.cands.keys, a["seed"])
    assert order != seeded_order(rp.cands.keys, a["review_seed"])


def test_the_bound_per_group_is_the_exact_clopper_pearson_bound_of_stats_bounds(tmp_path):
    """End to end: verdicts in the log, through the live filter, to the same numbers
    `clopper_pearson_upper` gives for the same counts."""
    rp = _many(tmp_path, 10)
    _decided(rp, n_accept=10)
    verdicts = ["good"] * 7 + ["missed_sine", "pulse_off", "skip"]
    for k, v in zip(rp.cands.keys, verdicts, strict=True):
        check(rp, k, v)
    rep = report(rp)
    level = 1 - round_alpha(rp.cfg["audit"]["conf"], 1)
    assert rep.level == pytest.approx(level) and level == pytest.approx(0.995)
    for g in ("A", "B"):
        ks = [k for k in rp.cands.keys if rp.cands.group_of(k) == g]
        bad = sum(v != "good" for k, v in zip(rp.cands.keys, verdicts, strict=True)
                  if rp.cands.group_of(k) == g)
        ga = rep.groups[g]
        assert (ga.counted, ga.flagged) == (len(ks), bad), "a skip counts as wrong"
        assert ga.upper == clopper_pearson_upper(bad, len(ks), level)
    assert rep.groups["A"].census, "every clip of A is decided and judged"
    assert not rep.groups["B"].census and rep.groups["B"].incomplete, "a census rests on no skip"
    assert rep.groups["B"].state == au.NOT_CLEAN
    assert rep.pooled.n_audited == 10 and rep.pooled.n_flagged == 3 and rep.n_skipped == 1
    assert rep.pooled.upper == clopper_pearson_upper(3, 10, level)
    assert rep.groups["B"].n_skipped == 1 and rep.groups["A"].n_skipped == 0


def test_a_group_is_clean_at_its_first_checkpoint_and_not_one_clip_before(tmp_path):
    rp = _many(tmp_path, 20, settings=SMALL)
    _decided(rp, n_accept=20)
    assert report(rp).rungs == [4, 6, 8]
    for g in ("A", "B"):
        for k in group_order(rp, g)[:3]:
            check(rp, k, "good")
    rep = report(rp)
    assert not rep.passed and rep.short == {"A": 1, "B": 1}
    check(rp, group_order(rp, "A")[3], "good")
    rep = report(rp)
    assert rep.groups["A"].state == au.CLEAN and rep.groups["A"].counted == 4
    assert rep.groups["B"].state == au.SHORT and not rep.closed
    check(rp, group_order(rp, "B")[3], "good")
    rep = report(rp)
    assert rep.closed and rep.passed and rep.decided


def test_a_check_out_of_order_counts_only_once_every_clip_before_it_is_checked(tmp_path):
    """Jumping ahead must not let a reviewer pick which clips form the sample."""
    rp = _many(tmp_path, 10, groups=("A",), settings=SMALL)
    _decided(rp, n_accept=10)
    seq = group_order(rp, "A")
    for k in seq[1:6]:
        check(rp, k, "good")
    rep = report(rp)
    ga = rep.groups["A"]
    assert (ga.run, ga.n_checked, ga.state) == (0, 5, au.SHORT)
    assert rep.n_out_of_order == 5
    assert "5 clip(s) checked out of order do not count" in "\n".join(au.report_lines(rep))
    check(rp, seq[0], "good")
    ga = report(rp).groups["A"]
    assert (ga.run, ga.state, ga.counted) == (6, au.CLEAN, 4)


def test_a_slip_moves_the_group_to_the_next_checkpoint_and_past_the_last_it_is_not_clean(tmp_path):
    rp = _many(tmp_path, 12, groups=("A",), settings=SMALL)
    _decided(rp, n_accept=12)
    seq = group_order(rp, "A")
    check(rp, seq[0], "not_song")
    for k in seq[1:4]:
        check(rp, k, "good")
    ga = report(rp).groups["A"]
    assert (ga.state, ga.need, ga.missing) == (au.OPEN, 6, 2)
    check(rp, seq[4], "good")
    check(rp, seq[5], "good")
    ga = report(rp).groups["A"]
    assert (ga.state, ga.checkpoint, ga.counted, ga.flagged) == (au.CLEAN, 1, 6, 1)
    rp2 = _many(tmp_path / "b", 12, groups=("A",), settings=SMALL)
    _decided(rp2, n_accept=12)
    seq = group_order(rp2, "A")
    for i, k in enumerate(seq[:8]):
        check(rp2, k, "not_song" if i in (0, 1, 2) else "good")
    rep = report(rp2)
    assert rep.groups["A"].state == au.NOT_CLEAN and rep.decided and not rep.passed
    text = "\n".join(au.report_lines(rep))
    assert "A: 3 of 8 wrong at the last checkpoint (8)" in text
    assert "check more" not in text.lower()


def test_a_group_with_nothing_checked_reads_as_short(tmp_path):
    rp = _many(tmp_path, 4)
    _decided(rp, n_accept=4)
    check(rp, group_order(rp, "A")[0], "good")
    rep = report(rp)
    assert set(rep.groups) == {"A", "B"} and rep.groups["B"].run == 0
    assert rep.groups["B"].state == au.SHORT and not rep.closed


def test_the_report_names_no_group_while_any_is_short_and_says_the_real_need(tmp_path):
    rp = _many(tmp_path, 6)
    _decided(rp, n_accept=6)
    check(rp, group_order(rp, "A")[0], "good")
    rep = report(rp)
    text = "\n".join(au.report_lines(rep))
    assert "A:" not in text and "B:" not in text
    first = rep.rungs[0]
    assert (f"2 of 2 group(s) still need checks (up to 3 more; a group needs {first} checked "
            "clips, or every clip if it has fewer once all its clips are decided)") in text
    shown = "\n".join(au.report_lines(rep, reveal_open=True))
    assert "A: 0 of 1 wrong so far" in shown and "every clip (3), as it has fewer" in shown


def test_a_fully_checked_small_group_is_a_census_with_its_exact_rate(tmp_path):
    """A group smaller than the first checkpoint is checked in full: its exact rate is shown
    with no bound, and it is clean only when that rate is below the tolerance."""
    rp = _many(tmp_path, 4)
    _decided(rp, n_accept=4)
    for k in rp.cands.keys:
        check(rp, k, "good")
    rep = report(rp)
    text = "\n".join(au.report_lines(rep))
    assert rep.closed and rep.passed
    assert "A: all 2 checked, 0 wrong (0.0%), the exact share of these clips with no bound" in text
    assert "clean, as it is below the tolerance of 5.0%" in text
    assert "Every group passed" in text
    rp = _many(tmp_path / "b", 4)
    _decided(rp, n_accept=4)
    for i, k in enumerate(rp.cands.keys):
        check(rp, k, "not_song" if i == 0 else "good")
    rep = report(rp)
    text = "\n".join(au.report_lines(rep))
    assert rep.decided and not rep.passed
    assert "A: all 2 checked, 1 wrong (50.0%)" in text and "not clean, as it is not below" in text
    assert "check more" not in text.lower()


def test_a_census_rate_equal_to_the_tolerance_is_not_clean(tmp_path):
    rp = _many(tmp_path, 4, settings=SMALL)
    _decided(rp, n_accept=4)
    for k in rp.cands.keys:
        check(rp, k, "not_song" if rp.cands.group_of(k) == "A" and k == group_order(rp, "A")[0]
              else "good")
    ga = report(rp).groups["A"]
    assert ga.census and ga.flagged / ga.counted == 0.5 == rp.cfg["audit"]["tolerance"]
    assert ga.state == au.NOT_CLEAN


def test_a_slip_stays_counted_in_the_stratum_it_was_found_in_after_the_clip_moves(tmp_path):
    """Fixing a slip by rejecting the clip moves it out of the accepted stratum. The slip stays
    there, and the clip is not a missed song on a correct reject."""
    rp = _many(tmp_path, 4)
    _decided(rp, n_accept=4)
    k = group_order(rp, "A")[0]
    check(rp, k, "not_song")
    decide(rp, k, vo.Decision("reject"))
    st = rp.state()
    assert k not in st.verdicts and st.slips == {"accepted": {k}}
    acc, rej = report(rp, "accepted"), report(rp, "rejected")
    assert k in rp.order(stratum(rp, "accepted"), st)
    assert (acc.pooled.n_audited, acc.pooled.n_flagged) == (1, 1)
    assert rej.n_checked == 0 and rej.pooled.n_flagged == 0
    assert training_status(st.decisions[k], st.verdicts.get(k)) == "negative"


def test_a_slip_in_absent_stays_there_after_the_missed_class_is_added(tmp_path):
    rp = _many(tmp_path, 4)
    _decided(rp, n_accept=4)
    k = group_order(rp, "A", "absent:sine")[0]
    check(rp, k, "missed_sine", stratum="absent:sine")
    decide(rp, k, vo.Decision("accept", ("pulse", "sine")),
           marks([("pulse", 4000, 0)], [("sine", 100, 900, 0)], n_ch=2))
    st = rp.state()
    assert k not in rp.pool(stratum(rp, "absent:sine"), st)
    rep = report(rp, "absent:sine")
    assert (rep.pooled.n_audited, rep.pooled.n_flagged) == (1, 1)
    assert report(rp, "accepted").n_checked == 0, "a verdict counts only where it was recorded"
    assert training_status(st.decisions[k], st.verdicts.get(k)) == "accepted", \
        "the decided-again clip trains with its new marks"


def test_a_clip_decided_again_after_it_entered_the_order_counts_as_wrong(tmp_path):
    """An old Good never vouches for a new decision, and the clip keeps its place: it counts as
    wrong in the round, so changing a checked clip cannot remove it from the sample."""
    rp = _many(tmp_path, 4)
    _decided(rp, n_accept=4)
    k = group_order(rp, "A")[0]
    check(rp, k, "good")
    assert report(rp).n_checked == 1 and report(rp).pooled.n_flagged == 0
    decide(rp, k, vo.Decision("accept", ("pulse",)), marks([("pulse", 4100, 2)]))
    rep = report(rp)
    assert rp.state().slips == {} and k in rp.redecided(stratum(rp, "accepted"), rp.state())
    assert group_order(rp, "A")[0] == k, "deciding again never moves a clip"
    assert (rep.n_checked, rep.n_redecided, rep.pooled.n_flagged) == (1, 1, 1)
    assert "decided again after they entered this round's order" in "\n".join(
        au.report_lines(rep))


def test_a_verdict_counts_only_in_the_stratum_it_was_recorded_from(tmp_path):
    """A clip in two strata checked from one is not a check of the other, so each stratum's
    checked clips stay a prefix of its own order."""
    rp = _many(tmp_path, 4)
    _decided(rp, n_accept=4)
    k = group_order(rp, "A")[0]
    assert k == group_order(rp, "A", "absent:sine")[0]
    check(rp, k, "good", stratum="accepted")
    assert report(rp, "accepted").n_checked == 1
    assert report(rp, "absent:sine").n_checked == 0
    check(rp, k, "missed_sine", stratum="absent:sine")
    assert report(rp, "absent:sine").pooled.n_flagged == 1
    assert report(rp, "accepted").pooled.n_flagged == 0
    assert rp.state().verdicts[k] == "missed_sine", "a slip anywhere keeps the clip out"


def test_a_slip_on_another_version_of_the_clip_file_is_dropped(tmp_path):
    rp = _many(tmp_path, 4)
    _decided(rp, n_accept=4)
    k = rp.cands.keys[0]
    check(rp, k, "not_song")
    decide(rp, k, vo.Decision("reject"))
    assert rp.state().slips == {"accepted": {k}}
    clip = rp.clip_paths[k]
    data = np.load(clip)
    np.savez(clip, data=data["data"] * 2, samplerate=data["samplerate"])
    assert rp.state().slips == {}


def test_a_skip_stays_in_the_order_and_counts_as_wrong(tmp_path):
    rp = _many(tmp_path, 6, groups=("A",), settings=SMALL)
    _decided(rp, n_accept=6)
    seq = group_order(rp, "A")
    check(rp, seq[0], "skip")
    rep = report(rp)
    assert rep.n_skipped == 1 and rep.groups["A"].n_pool == 6 and rep.groups["A"].run == 1
    assert rep.pooled.n_flagged == 1 and rep.counted == {seq[0]: True}
    text = "\n".join(au.report_lines(rep))
    assert "1 clip(s) skipped" in text and "A skip counts as wrong" in text
    check(rp, seq[1], "not_song")
    rep = report(rp)
    assert rep.n_skipped == 1 and rep.pooled.n_flagged == 2


def _clustered_slips(tmp_path, n_clusters, which):
    """One group, `n_clusters` clusters taken in turn along the order, checked in order to the
    last checkpoint, with the slips on the clips at the positions `which(seq, clusters)`
    returns."""
    rp = _many(tmp_path, 12, groups=("A",), clusters=n_clusters, settings=SMALL)
    first = au.audit_order(rp.cands.keys, rp.cfg)
    t = pd.read_csv(rp.root / "candidates.csv", dtype=str, keep_default_na=False)
    t["rig_day"] = [f"c{first.index(k) % n_clusters}" for k in t["clip_key"]]
    t.to_csv(rp.root / "candidates.csv", index=False)
    rp = project(rp.root)
    _decided(rp, n_accept=12)
    seq = group_order(rp, "A")
    bad = which(seq, [rp.cands.cluster_of(k) for k in seq])
    for i, k in enumerate(seq[:8]):
        check(rp, k, "not_song" if i in bad else "good")
    return rp


def _first_two_of_one_cluster(seq, clusters):
    c = clusters[0]
    return [i for i, x in enumerate(clusters) if x == c][:2]


def _both_of_the_smallest_cluster(seq, clusters):
    """The two clips of the cluster with the fewest clips among the first eight."""
    head = clusters[:8]
    c = min(sorted(set(head)), key=head.count)
    return [i for i, x in enumerate(head) if x == c][:2]


def test_clean_is_not_said_when_the_cluster_bootstrap_disagrees(tmp_path):
    """Two slips in one of three clusters: the exact count passes the last checkpoint, but the
    cluster bootstrap reaches the tolerance, so the group is not clean."""
    rp = _clustered_slips(tmp_path, 3, _both_of_the_smallest_cluster)
    rep = report(rp)
    ga = rep.groups["A"]
    assert ga.counted == 8 and ga.flagged == 2 and ga.upper < rep.tolerance
    assert ga.boot is not None and ga.boot > rep.tolerance, ga.boot
    assert ga.state == au.NOT_CLEAN and ga.boot_blocked and rep.bootstrap_disagrees
    assert not rep.passed
    text = "\n".join(au.report_lines(rep))
    assert "Every group passed" not in text


def test_a_bootstrap_exactly_at_the_tolerance_does_not_pass(tmp_path):
    """Two clusters, two slips in one: every resample's rate is 0, 1/4 or 1/2, and the 80%
    quantile is exactly the tolerance of 1/2."""
    rp = _clustered_slips(tmp_path, 2, _first_two_of_one_cluster)
    rep = report(rp)
    ga = rep.groups["A"]
    assert ga.flagged == 2 and ga.boot == rep.tolerance == 0.5
    assert ga.state == au.NOT_CLEAN and rep.bootstrap_disagrees
    assert not au.boot_passes(0.5, 0.5) and au.boot_passes(0.49, 0.5) and au.boot_passes(None, 0.5)


def test_the_checkpoint_rule_on_every_sequence_matches_the_exact_false_clean_chance():
    """Run the group rule on all 2**8 outcomes at the checkpoints 4, 6, 8: the chance of a clean
    call at p equals `false_clean_probability`, so the number on screen is the rule's own."""
    import itertools

    from drosomark.stats.bounds import false_clean_probability
    rungs = [4, 6, 8]
    for p in (0.5, 0.3):
        total = 0.0
        for bits in itertools.product((0, 1), repeat=8):
            seq = [f"k{i}" for i in range(8)]
            flagged = {k: bool(b) for k, b in zip(seq, bits, strict=True)}
            ga = au.judge_group(seq + ["k8"], set(seq), flagged, rungs, 0.8, 0.5,
                                lambda keys: None)
            if ga.state == au.CLEAN:
                total += p ** sum(bits) * (1 - p) ** (8 - sum(bits))
        assert total == pytest.approx(false_clean_probability(rungs, p), abs=1e-12)


def test_the_cluster_bootstrap_is_reported_only_when_something_is_flagged(tmp_path):
    rp = _many(tmp_path, 12)
    _decided(rp, n_accept=12)
    for k in rp.cands.keys:
        check(rp, k, "good")
    rep = report(rp)
    assert rep.pooled.boot is None and all(g.boot is None for g in rep.groups.values())
    rp = _many(tmp_path / "b", 12)
    _decided(rp, n_accept=12)
    for i, k in enumerate(group_order(rp, "A")):
        check(rp, k, "not_song" if i == 0 else "good")
    rep = report(rp)
    assert rep.pooled.boot is not None and 0 < rep.pooled.boot <= 1
    assert any("clusters" in n for n in rep.notes), "few clusters must be said"


def test_only_the_live_verdicts_are_counted(tmp_path):
    """A verdict made on marks since changed is ignored by the report as by training."""
    rp = _many(tmp_path, 2)
    _decided(rp, n_accept=2)
    k = rp.cands.keys[0]
    check(rp, k, "good")
    lg.record_verdict(rp.paths, k, "good", stamps={"clip_stamp": "old",
                                                    "annotation_stamp": "old"},
                      fields={"stratum": "accepted"})
    rep = report(rp)
    assert rep.n_checked == 1 and rep.pooled.n_flagged == 0


def test_the_estimand_and_the_checkpoint_rule_are_said_plainly(tmp_path):
    rp = _many(tmp_path, 4)
    _decided(rp, n_accept=4)
    text = "\n".join(au.report_lines(report(rp)))
    assert "share of the group's clips in this stratum that would teach something wrong" in text
    assert "averaged over clusters" not in text and "spread" not in text
    assert "cluster bootstrap below the tolerance" in text
    assert ("A group whose order is checked in full is a census: the exact share for the clips in "
            "its order, with no bound, and no claim about clips not yet recorded.") in text
    assert "covers the clips in the round's order" in text
    assert "A clip that enters the stratum after its group's order is fixed is not covered" in text
    assert "Checkpoints of round 1: a group is clean with none wrong among its first 125, at " \
           "most 1 wrong among its first 162, or at most 2 wrong among its first 193 checked " \
           "clips" in text
    assert ("When each clip in the order is wrong with a chance equal to the tolerance of 5.0%, "
            "this rule calls the group clean with probability at most 0.498%, within the 0.5% "
            "round 1 may spend. Each round may spend half of what the round before it could, so "
            "while audit.conf is unchanged all rounds together stay within 1%.") in text
    assert ("If at least the tolerance of the clips in the order are wrong, the shuffle leads the "
            "checkpoints to call the group clean with at most the chance the round may spend, "
            "however many clips it has.") in text
    assert "several strata may together spend a multiple of 1 - conf" in text
    assert "The bootstrap can only block; it adds nothing to the guarantee." in text
    assert "Reading the bound after every clip" not in text
    unclustered = _many(tmp_path / "u", 4, settings={"audit": {"cluster_column": None}})
    _decided(unclustered, n_accept=4)
    plain = "\n".join(au.report_lines(report(unclustered)))
    assert "share of the group's clips in this stratum" in plain
    assert "cluster bootstrap" not in plain


def test_the_reject_report_counts_seconds_and_leaves_out_an_unreadable_clip():
    counted = {"u1": True, "u2": False, "u3": True, "f1": False}
    secs = {"u1": 20.0, "u2": 25.0, "u3": 3.0, "f1": 2.0}
    got = au.wrong_clip_seconds(counted, secs.get)
    assert got == au.WrongSeconds(share=pytest.approx(23 / 50), wrong_s=23.0, counted_s=50.0,
                                  n_wrong=2, n_counted=4, n_unread=0)
    got = au.wrong_clip_seconds(counted, {"u1": 20.0, "f1": 2.0}.get)
    assert (got.share, got.wrong_s, got.counted_s) == (pytest.approx(20 / 22), 20.0, 22.0)
    assert (got.n_wrong, got.n_counted, got.n_unread) == (1, 2, 2)
    assert not hasattr(au, "missed_seconds")


def test_a_miss_on_a_reject_counts_in_the_rejected_stratum_only(tmp_path):
    rp = _many(tmp_path, 4)
    _decided(rp, n_accept=2, n_reject=2)
    k = rp.cands.keys[2]
    check(rp, k, "missed_pulse", stratum="rejected")
    st = rp.state()
    reps = {s.key: rp.report(s, st) for s in rp.strata()}
    assert reps["rejected"].pooled.n_flagged == 1
    assert reps["accepted"].pooled.n_audited == 0


def test_the_report_quotes_no_fixed_confidence_level():
    import inspect
    src = inspect.getsource(au)
    for stale in ("95%", "99%", "59", "93 with one"):
        assert stale not in src, stale


# =============================================================== training gates

def test_with_no_gate_a_decided_clip_trains_at_once(tmp_path):
    rp = _many(tmp_path, 4)
    _decided(rp, n_accept=2, n_reject=2)
    st = rp.state()
    table = rp.training_table(st)
    assert table["status"].tolist() == ["accepted", "accepted", "negative", "negative"]
    assert rp.held(st) == {}
    assert rp.gate_lines(st) == ["Training gates: none. A decided clip trains unless a verdict "
                                 "found its marks wrong."]


def test_a_stratum_gate_holds_its_clips_until_the_stratum_is_clean(tmp_path):
    rp = _many(tmp_path, 8, settings={**SMALL, "training": {"hold_strata": ["absent:sine"]}})
    _decided(rp, n_accept=6, n_reject=2)
    st = rp.state()
    table = rp.training_table(st).set_index("clip_key")
    held = rp.pool(stratum(rp, "absent:sine"), st)
    assert set(held) == set(rp.cands.keys[:6])
    assert set(table.loc[held, "status"]) == {"held"} and not table.loc[held, "trains"].any()
    assert set(table.loc[rp.cands.keys[6:], "status"]) == {"negative"}
    assert "closed, 6 clip(s) held" in rp.gate_lines(st)[0]
    for k in shown(rp, "absent:sine"):
        check(rp, k, "good", stratum="absent:sine")
    st = rp.state()
    assert report(rp, "absent:sine").passed
    assert set(rp.training_table(st)["status"]) == {"accepted", "negative"}
    assert "open, round 1 of the stratum is clean" in rp.gate_lines(st)[0]


def test_a_reject_gate_holds_only_the_rejects_of_its_buckets(tmp_path):
    settings = {**SMALL, "audit": {**SMALL["audit"], "bucket_column": "src"},
                "training": {"hold_rejects": True, "hold_reject_buckets": ["rand"]}}
    rp = _many(tmp_path, 6, settings=settings,
               extra={"src": ["det", "rand", "det", "rand", "det", "rand"]})
    _decided(rp, n_accept=2, n_reject=4)
    st = rp.state()
    status = rp.training_table(st).set_index("clip_key")["status"]
    for k in rp.cands.keys[2:]:
        want = "held" if rp.cands.bucket_of(k) == "rand" else "negative"
        assert status[k] == want, k
    assert set(status[rp.cands.keys[:2]]) == {"accepted"}
    assert "rejects with bucket rand: closed, 2 clip(s) held" in rp.gate_lines(st)[0]


def test_a_reject_gate_with_no_bucket_list_holds_every_reject(tmp_path):
    rp = _many(tmp_path, 4, settings={"training": {"hold_rejects": True}})
    _decided(rp, n_accept=2, n_reject=2)
    status = rp.training_table(rp.state())["status"].tolist()
    assert status == ["accepted", "accepted", "held", "held"]


def test_an_earlier_slip_on_the_live_decision_keeps_the_clip_out_after_a_later_good(tmp_path):
    rp = _many(tmp_path, 2)
    _decided(rp, n_accept=2)
    k = rp.cands.keys[0]
    check(rp, k, "not_song", stratum="accepted")
    check(rp, k, "good", stratum="absent:sine")
    st = rp.state()
    assert st.verdicts[k] == "not_song"
    assert training_status(st.decisions[k], st.verdicts[k]) == "spot_check_failed"


# =============================================================== the export

def test_an_export_with_a_bad_second_clip_writes_nothing(tmp_path):
    rp = project(make_project(tmp_path))
    decide(rp, KEY_PULSE, vo.Decision("accept", ("pulse",)), marks([("pulse", 4000, 2)]))
    decide(rp, KEY_EMPTY, vo.Decision("reject"))
    rp.paths.annotation(KEY_EMPTY).unlink()
    out = tmp_path / "train"
    with pytest.raises(ValueError, match="missing"):
        rp.export_training(out)
    assert not out.exists()
    assert not list(tmp_path.glob(".train.*")), "no temporary folder is left behind"


def test_an_export_refuses_marks_whose_classes_differ_from_the_decision(tmp_path):
    rp = project(make_project(tmp_path))
    decide(rp, KEY_PULSE, vo.Decision("accept", ("pulse",)), marks([("pulse", 4000, 2)]))
    df = pd.read_csv(rp.paths.decisions, dtype=str, keep_default_na=False)
    df.loc[0, "accepted"] = "pulse|sine"
    df.to_csv(rp.paths.decisions, index=False)
    with pytest.raises(ValueError, match=r"carries \['pulse'\], but its decision names"):
        rp.export_training(tmp_path / "train")
    assert not (tmp_path / "train").exists()


def test_an_export_round_trips_every_sample_index_at_44_1_khz(tmp_path):
    fs = 44_100
    root = make_project(tmp_path, fs=fs, n_ch=2, dur_s=1.0, fmt="wav", proposals={})
    rp = project(root)
    rng = np.random.default_rng(7)
    samples = sorted(set(rng.integers(0, fs, 300).tolist()))
    m = marks([("pulse", int(n), int(n) % 2) for n in samples], fs=fs, n_ch=2)
    decide(rp, KEY_PULSE, vo.Decision("accept", ("pulse",)), m)
    out = tmp_path / "train"
    rp.export_training(out)
    back = mk.read_marks(out / f"{KEY_PULSE}_annotations.csv", fs, SCHEMA, 2)
    assert back.points["pulse"] == m.points["pulse"]


def test_the_manifest_carries_the_group_cluster_and_bucket_columns_blind_ones_too(tmp_path):
    root = make_project(tmp_path, settings={"audit": {"bucket_column": "src"}},
                       candidates={"src": ["det", "rand"]})
    rp = project(root)
    decide(rp, KEY_PULSE, vo.Decision("reject"))
    man = pd.read_csv(rp.export_training(tmp_path / "t"), dtype=str)
    assert {"genotype", "rig_day", "src"} <= set(man.columns)
    assert man.loc[0, "genotype"] == "GENOTYPE_HIDDEN_ALPHA"


# ================================================================ partial examination

def test_an_accept_can_leave_classes_unexamined_and_they_are_not_absent(tmp_path):
    rp = _many(tmp_path, 4, groups=("A",), settings=SMALL)
    k = rp.cands.keys
    part = vo.decision_from("accept", ["pulse"], [], rp.schema, unexamined=["sine"])
    assert part.examined(rp.schema) == ("pulse",) and part.absent(rp.schema) == ()
    assert part.label() == "Accept: pulse (sine not examined)"
    assert "missed_sine" not in vo.verdicts_for(part, rp.schema)
    decide(rp, k[0], part, marks([("pulse", 4000, 2)]))
    decide(rp, k[1], vo.Decision("accept", ("pulse",)), marks([("pulse", 4000, 2)]))
    row = pd.read_csv(rp.paths.decisions, dtype=str, keep_default_na=False).iloc[0]
    assert row["examined"] == "pulse"
    st = rp.state()
    assert st.decisions[k[0]] == part and st.decisions[k[1]].unexamined == ()
    assert rp.pool(stratum(rp, "absent:sine"), st) == [k[1]], \
        "an unexamined class does not place the clip in its absent stratum"
    assert k[0] in rp.pool(stratum(rp, "accepted"), st)
    table = rp.training_table(st).set_index("clip_key")
    assert table.at[k[0], "examined"] == "pulse" and table.at[k[1], "examined"] == "pulse|sine"


def test_an_accept_row_with_a_blank_examined_cell_reads_as_every_class_examined():
    schema = load_config().schema
    row = {"decision": "accept", "accepted": "pulse", "hand": "", "examined": ""}
    assert vo.decision_from_row(row, schema).examined(schema) == ("pulse", "sine")
    assert vo.decision_from_row({"decision": "accept", "accepted": "pulse"},
                                schema).unexamined == ()
    with pytest.raises(ValueError, match="not in"):
        vo.decision_from_row({**row, "examined": "pulse|buzz"}, schema)


@pytest.mark.parametrize("kind, accepted, unexamined, match", [
    ("reject", (), ("sine",), "only an accept"),
    ("accept", ("pulse",), ("pulse",), "carry marks"),
])
def test_unexamined_classes_that_contradict_the_decision_are_refused(kind, accepted, unexamined,
                                                                     match):
    with pytest.raises(ValueError, match=match):
        vo.Decision(kind, accepted, (), unexamined)


def test_the_marks_signature_is_the_same_on_windows(monkeypatch):
    """pandas ends rows with the OS line ending unless told; the signature must not."""
    import os
    m = marks(points=[("pulse", 100, 0)], intervals=[("sine", 200, 900, 1)])
    here = ed.signature(m)
    monkeypatch.setattr(os, "linesep", "\r\n")
    assert ed.signature(m) == here
