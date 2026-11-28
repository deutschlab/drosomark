"""The training export: every candidate in the manifest with where its decision came from, the
export record, the detector record, where each mark came from, and the commands around it."""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
import pytest
import yaml
from review_fixtures import FS, KEY_EMPTY, KEY_PULSE, TIMES, make_project
from test_cli_review import _decide_both, run
from test_review_library import _decided, _many, check, decide, group_order, marks, project
from test_review_rounds import ACCEPT_P

from drosomark import cli
from drosomark.config import load_config
from drosomark.protocol import marks as mk
from drosomark.protocol.provenance import file_sha256, resolved_config_sha256
from drosomark.protocol.review import editing as ed
from drosomark.protocol.review import ledger as lg
from drosomark.protocol.review import training as tr
from drosomark.protocol.review import vocabulary as vo
from drosomark.protocol.review.candidates import read_detector

SCHEMA = load_config().schema


def _manifest(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("clip_key")


# ================================================================ the manifest

def test_the_manifest_lists_every_candidate_with_its_decision_s_provenance(tmp_path):
    rp = project(make_project(tmp_path, keys=("a1", "a2", "a3")))
    row = decide(rp, "a1", vo.Decision("accept", ("pulse",)), marks([("pulse", 4000, 2)]))
    decide(rp, "a2", vo.Decision("uncertain"))
    man = _manifest(rp.export_training(tmp_path / "t"))
    assert list(man.index) == ["a1", "a2", "a3"]
    assert man["status"].tolist() == ["accepted", "uncertain", "undecided"]
    assert man["trains"].tolist() == ["True", "False", "False"]
    assert man["annotation_file"].tolist() == ["a1_annotations.csv", "", ""]
    for col in tr.DECISION_FIELDS:
        assert man.at["a1", col] == row[col], col
    assert man.at["a1", "detector_stamp"] == lg.MISSING
    assert list(man.columns[:len(tr.MANIFEST_COLUMNS) - 1]) == list(tr.MANIFEST_COLUMNS[1:])
    assert {"channel", "genotype", "rig_day"} <= set(man.columns), "every candidate column"


def test_the_manifest_carries_the_live_verdict_s_stratum_and_round_and_coverage(tmp_path):
    rp = _many(tmp_path, 8, groups=("A",), settings={"audit": {"tolerance": 0.5, "conf": 0.6,
                                                               "min_audited": 1}})
    _decided(rp, n_accept=8)
    order = group_order(rp, "A")
    for k in order[:4]:
        check(rp, k, "good")
    man = _manifest(rp.export_training(tmp_path / "t"))
    assert man.at[order[0], "audit_stratum"] == "accepted"
    assert man.at[order[0], "audit_round"] == "1"
    assert man.at[order[5], "audit_stratum"] == "", "no verdict, no stratum"
    assert "accepted" in man.at[order[5], "clean_strata"].split("|")
    holding = {"accepted", "absent:sine"}
    assert set(man.at[order[5], "clean_strata"].split("|")) < holding
    assert man.at[order[5], "covered_by_clean_round"] == "False", "absent:sine has no round"


def test_keep_columns_chooses_the_candidate_columns_and_a_clash_is_refused(tmp_path):
    root = make_project(tmp_path, settings={"export": {"keep_columns": ["rig_day"]}},
                       candidates={"note": ["x", "y"]})
    rp = project(root)
    decide(rp, KEY_EMPTY, vo.Decision("reject"))
    man = _manifest(rp.export_training(tmp_path / "t"))
    assert "rig_day" in man.columns and "note" not in man.columns and "channel" not in man.columns
    clash = project(make_project(tmp_path / "c", candidates={"status": ["x", "y"]}))
    with pytest.raises(ValueError, match=r"has the column\(s\) \['status'\]"):
        clash.export_training(tmp_path / "c" / "t")
    assert not (tmp_path / "c" / "t").exists()
    absent = project(make_project(tmp_path / "m", settings={"export": {"keep_columns": ["nope"]}}))
    with pytest.raises(ValueError, match=r"export.keep_columns names \['nope'\]"):
        absent.export_training(tmp_path / "m" / "t")


def test_keep_columns_that_are_not_a_list_of_names_are_refused(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("export: {keep_columns: rig_day}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="export.keep_columns must be a list"):
        load_config(p)


# ================================================================ the export record

def test_the_export_record_hashes_what_the_export_rests_on(tmp_path):
    root = make_project(tmp_path)
    rp = _decide_both(root)
    out = tmp_path / "t"
    rp.export_training(out)
    rec = json.loads((out / tr.EXPORT_RECORD).read_text(encoding="utf-8"))
    assert rec["config"]["sha256"] == resolved_config_sha256(rp.cfg.raw)
    assert rec["config"]["settings"] == json.loads(json.dumps(rp.cfg.raw))
    assert rec["files_sha256"]["decisions.csv"] == file_sha256(rp.paths.decisions)
    assert rec["files_sha256"]["candidates.csv"] == file_sha256(root / "candidates.csv")
    assert rec["files_sha256"]["audit.csv"] is None and rec["detector"] is None
    assert rec["tool"]["version"] and len(rec["tool"]["sha256"]) == 64
    assert rec["counts"] == {"accepted": 1, "negative": 1, "undecided": 0, "uncertain": 0,
                             "spot_check_failed": 0, "held": 0}
    assert rec["trains"] == 2
    assert any(line.startswith("training:") for line in rec["audit_report"])
    assert rec["export_utc"].endswith("+00:00")
    audio = rec["audio"]
    assert audio["mean_removed_for_display_only"] is True
    assert audio["readers"] == {".npz": "drosomark.readers.npz.NpzReader"}
    assert audio["clips_sha256"] == {k: file_sha256(rp.clip_paths[k]) for k in rp.cands.keys}


def test_the_export_checks_parses_and_copies_one_read_of_each_marks_file(tmp_path, monkeypatch):
    """An edit landing after the checks cannot reach the export: the bytes copied are the bytes
    stamp-checked and parsed."""
    root = make_project(tmp_path)
    rp = _decide_both(root)
    ann = rp.paths.annotation(KEY_PULSE)
    good = ann.read_bytes()
    real = tr.read_annotation
    parsed = []

    def parse_then_edit(path, schema, *a, **k):
        out = real(path, schema, *a, **k)
        if path == ann:
            parsed.append(k.get("data"))
            ann.write_bytes(good + b"tampered\n")
        return out

    monkeypatch.setattr(tr, "read_annotation", parse_then_edit)
    out = tmp_path / "t"
    rp.export_training(out)
    assert parsed == [good], "the parsed bytes are the bytes read for the stamp"
    assert (out / ann.name).read_bytes() == good


def test_the_settings_hash_is_set_under_the_packaged_defaults_and_follows_every_setting():
    a, b = load_config().raw, load_config().raw
    assert resolved_config_sha256(a) == resolved_config_sha256(b)
    assert len(resolved_config_sha256(a)) == 64
    b["audit"]["tolerance"] = 0.06
    assert resolved_config_sha256(a) != resolved_config_sha256(b)


def test_a_failure_mid_write_leaves_no_output_and_no_temporary_folder(tmp_path, monkeypatch):
    rp = _decide_both(make_project(tmp_path))
    written = []
    real = tr.atomic_bytes

    def text(data, path):
        written.append(path.name)
        return real(data, path)

    def boom(*_a, **_k):
        assert written, "the clip files are written first"
        raise OSError("disk full")

    monkeypatch.setattr(tr, "atomic_bytes", text)
    monkeypatch.setattr(tr, "atomic_csv", boom)
    out = tmp_path / "train"
    with pytest.raises(OSError, match="disk full"):
        rp.export_training(out)
    assert len(written) == 2
    assert not out.exists()
    assert not list(tmp_path.glob(".train.*")), "no temporary folder is left behind"


# ================================================================ the detector record

def test_the_detector_record_is_stamped_on_each_decision_and_carried_by_the_export(tmp_path):
    root = make_project(tmp_path)
    det = {"name": "pulse-finder", "version": "1.2", "parameters_sha256": "ab" * 32,
           "timing": "peak"}
    (root / "proposals" / "detector.json").write_text(json.dumps(det), encoding="utf-8")
    rp = _decide_both(root)
    stamp = lg.file_stamp(rp.paths.detector)
    rows = pd.read_csv(rp.paths.decisions, dtype=str, keep_default_na=False)
    assert set(rows["detector_stamp"]) == {stamp}
    out = tmp_path / "t"
    rp.export_training(out)
    rec = json.loads((out / tr.EXPORT_RECORD).read_text(encoding="utf-8"))
    assert rec["detector"] == det == read_detector(root)
    assert rec["files_sha256"]["detector.json"] == file_sha256(rp.paths.detector)
    assert set(_manifest(out / tr.MANIFEST_FILE)["detector_stamp"]) == {stamp}


@pytest.mark.parametrize("text, match", [
    ("[1, 2]", "one JSON object"), ("{", "not valid JSON"), ('{"name": "x"}', "`version`"),
    ('{"name": "x", "version": "1", "timing": 3}', "`timing`")])
def test_a_detector_record_that_cannot_be_read_is_refused_when_the_project_opens(tmp_path, text,
                                                                                 match):
    root = make_project(tmp_path)
    (root / "proposals" / "detector.json").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        project(root)


# ================================================================ where each mark came from

def test_each_accepted_mark_says_whether_it_was_proposed_moved_or_added(tmp_path):
    tol, window = 20, 50
    props = marks([("pulse", 4000, 2), ("pulse", 4400, 2), ("pulse", 6000, 2)],
                  [("sine", 10_000, 12_000, 1), ("sine", 14_000, 15_000, 1)])
    work = marks([("pulse", 4000, 2), ("pulse", 5000, 2), ("pulse", 6030, 2)],
                 [("sine", 10_010, 11_990, 1), ("sine", 14_000, 14_500, 1),
                  ("sine", 17_000, 18_000, 1)])
    assert ed.mark_origins(work, props, tol, window) == [
        "proposed", "added", "moved", "proposed", "moved", "added"]
    assert ed.mark_origins(work, props, tol)[:3] == ["proposed", "added", "added"], \
        "with no window a point placed again off its proposal reads as added"
    assert ed.hand_classes(work, props, tol) == ("pulse",), \
        "a point class with one added mark is hand; an interval class with a proposal kept is not"
    rp = project(make_project(tmp_path))
    decision = vo.Decision("accept", ("pulse", "sine"), ed.hand_classes(work, props, tol))
    lg.record_decision(rp.paths, rp.schema, KEY_PULSE, decision, work, seen_id=None,
                       stamps=rp.decision_stamps(KEY_PULSE), fields={}, proposals=props, tol=tol,
                       point_window=window)
    path = rp.paths.annotation(KEY_PULSE)
    frame = pd.read_csv(path)
    assert "source" not in frame.columns
    assert frame[lg.ORIGIN_COLUMN].tolist() == ed.mark_origins(work, props, tol, window)
    back = mk.read_marks(path, FS, SCHEMA, 9)
    assert back.points == work.points and back.intervals == work.intervals
    assert len(mk.read_annotation(path, SCHEMA)) == 6
    man = _manifest(rp.export_training(tmp_path / "t"))
    got = {c: man.at[KEY_PULSE, c] for c in ("pulse_proposed", "pulse_moved", "pulse_added",
                                             "sine_proposed", "sine_moved", "sine_added")}
    assert got == {"pulse_proposed": "1", "pulse_moved": "1", "pulse_added": "1",
                   "sine_proposed": "1", "sine_moved": "1", "sine_added": "1"}
    assert man.at[KEY_PULSE, "hand"] == "pulse"


def test_each_proposal_accounts_for_at_most_one_written_mark():
    tol, window = 20, 50
    props = marks([("pulse", 4000, 2)], [("sine", 10_000, 12_000, 1)])
    work = marks([("pulse", 4000, 2), ("pulse", 4030, 2), ("pulse", 3990, 2)],
                 [("sine", 10_005, 11_995, 1), ("sine", 10_010, 11_990, 1)])
    got = ed.mark_origins(work, props, tol, window)
    assert got[:3] == ["added", "proposed", "added"], \
        "a kept proposal is not also moved to a mark beside it (points in sample order)"
    assert sorted(got[3:]) == ["added", "proposed"], "two intervals on one proposal: one is it"
    split = marks(intervals=[("sine", 10_000, 10_900, 1), ("sine", 11_100, 12_000, 1)])
    assert sorted(ed.mark_origins(split, props, tol, window)) == ["added", "moved"], \
        "a proposal split in two is moved once"


def test_a_marks_file_written_without_proposals_has_blank_origin_counts(tmp_path):
    rp = project(make_project(tmp_path))
    decide(rp, KEY_PULSE, vo.Decision("accept", ("pulse",)),
           marks([("pulse", int(t * FS), 2) for t in TIMES]))
    assert lg.ORIGIN_COLUMN not in pd.read_csv(rp.paths.annotation(KEY_PULSE)).columns
    man = _manifest(rp.export_training(tmp_path / "t"))
    assert man.at[KEY_PULSE, "pulse_proposed"] == ""


# ================================================================ statuses through an export

def test_training_status_over_every_decision_verdict_and_hold():
    decisions = [None, vo.Decision("uncertain"), vo.Decision("reject"), ACCEPT_P]
    verdicts = [None, vo.GOOD, vo.NOT_SONG, vo.SKIP, "missed_pulse", "pulse_off"]
    for d, v, held in itertools.product(decisions, verdicts, (False, True)):
        got = tr.training_status(d, v, held)
        if d is None:
            want = "undecided"
        elif d.kind == vo.UNCERTAIN:
            want = "uncertain"
        elif v is not None and vo.contaminates(v, d):
            want = "spot_check_failed"
        elif held:
            want = "held"
        else:
            want = "accepted" if d.kind == vo.ACCEPT else "negative"
        assert got == want, (d, v, held)
        if d is not None and d.kind == vo.REJECT and v in (vo.NOT_SONG, vo.SKIP, vo.GOOD):
            assert got != "spot_check_failed", "only a missed class keeps a reject out"
    assert {s for s, t in tr.TRAINS.items() if t} == {"accepted", "negative"}


def test_only_the_statuses_that_train_reach_the_export_s_marks(tmp_path):
    keys = ("c0", "c1", "c2", "c3", "c4")
    rp = project(make_project(tmp_path, keys=keys))
    decide(rp, "c0", ACCEPT_P, marks([("pulse", 4000, 2)]))
    decide(rp, "c1", vo.Decision("reject"))
    decide(rp, "c2", vo.Decision("uncertain"))
    decide(rp, "c3", vo.Decision("reject"))
    lg.record_verdict(rp.paths, "c3", "missed_pulse", stamps=rp.verdict_stamps("c3"), fields={})
    out = tmp_path / "t"
    man = _manifest(rp.export_training(out))
    assert man["status"].to_dict() == {"c0": "accepted", "c1": "negative", "c2": "uncertain",
                                       "c3": "spot_check_failed", "c4": "undecided"}
    for k, status in man["status"].items():
        assert (man.at[k, "trains"] == "True") == tr.TRAINS[status]
        assert (out / f"{k}_annotations.csv").exists() == tr.TRAINS[status], k


def test_a_reject_is_never_offered_not_song():
    reject = vo.Decision("reject")
    assert vo.NOT_SONG not in vo.verdicts_for(reject, SCHEMA)
    with pytest.raises(ValueError, match="does not apply"):
        vo.check_verdict(vo.NOT_SONG, reject, SCHEMA)


# ================================================================ the commands

def test_export_warns_for_a_stratum_that_is_not_clean_and_still_exports_clips(capsys, tmp_path):
    rp = _many(tmp_path, 8, groups=("A",), settings={"audit": {"tolerance": 0.5, "conf": 0.6,
                                                               "min_audited": 1}})
    _decided(rp, n_accept=8)
    order = group_order(rp, "A")
    for i, k in enumerate(order):
        check(rp, k, "not_song" if i in (0, 1, 2, 3, 4) else "good")
    code, out, err = run(capsys, "export", "--dir", rp.root, "--out", tmp_path / "t")
    assert code == 0, err
    assert "Training gates: none." in out
    assert ("WARNING: Accepted clips: round 1 is NOT CLEAN, and 3 clip(s) of this stratum "
            "train.") in out
    clean = _many(tmp_path / "ok", 8, groups=("A",), settings={
        "audit": {"tolerance": 0.5, "conf": 0.6, "min_audited": 1}})
    _decided(clean, n_accept=8)
    for k in group_order(clean, "A")[:4]:
        check(clean, k, "good")
    code, out, _ = run(capsys, "export", "--dir", clean.root, "--out", tmp_path / "ok" / "t")
    assert code == 0 and "WARNING: Accepted clips" not in out
    assert "WARNING: Accepted with no sine: round 1 is not checked to a result yet" in out


def test_init_review_turns_the_training_gates_on(capsys, tmp_path):
    code, _, err = run(capsys, "init", tmp_path / "p", "--review", "--annotators", "r1")
    assert code == 0, err
    cfg = load_config(tmp_path / "p" / "config.yaml")
    assert cfg["training"]["hold_rejects"] is True
    assert cfg["training"]["hold_strata"] == [f"absent:{c}" for c in cfg.schema.names]
    assert cfg["assignment"]["annotators"] == ["r1"]
    assert load_config()["training"]["hold_rejects"] is False, "the library default stays off"
    text = (tmp_path / "p" / "config.yaml").read_text(encoding="utf-8")
    assert yaml.safe_load(text)["training"]["hold_strata"] == ["absent:pulse", "absent:sine"]


def test_review_refuses_a_marking_project(capsys, tmp_path, launched):
    root = make_project(tmp_path)
    (root / "annotations").mkdir()
    (root / "annotations" / "reviewed.csv").write_text("x\n", encoding="utf-8")
    code, _, err = run(capsys, "review", "--dir", root, "--reviewer", "r1")
    assert code == 1 and "is a marking project" in err and launched[0] == []


@pytest.fixture
def launched(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(cli.subprocess, "run", lambda cmd, check=False: calls.append(cmd))
    return calls, None


def _gold(tmp_path, keys, table=None):
    root = make_project(tmp_path, name="gold", keys=keys)
    if table is not None:
        pd.DataFrame(table).to_csv(root / "clips.csv", index=False)
    return root


def _train(tmp_path, keys, table=None):
    root = make_project(tmp_path, name="train", keys=keys)
    if table is not None:
        pd.DataFrame(table).to_csv(root / "clips.csv", index=False)
    return root


def _table(keys, recording, starts, n, groups, column="recording"):
    return {"clip_key": keys, column: [recording] * len(keys), "start_sample": starts,
            "n_samples": [n] * len(keys), "group": groups}


def _retone(root, key, scale=0.5):
    """Give a clip different audio, so no two fixture clips share a sha256 by accident."""
    f = root / "clips" / f"{key}.npz"
    with np.load(f) as z:
        d = {n: z[n] for n in z.files}
    name = next(n for n in d if d[n].ndim == 2)
    d[name] = d[name] * scale + 0.001
    np.savez(f, **d)


def _two(tmp_path, gtable, ttable, gkeys=("g1", "g2"), tkeys=("t1", "t2")):
    g, t = _gold(tmp_path, gkeys, gtable), _train(tmp_path, tkeys, ttable)
    for k in tkeys:
        _retone(t, k)
    return g, t


def test_check_disjoint_refuses_a_shared_key_and_says_what_it_could_not_compare(capsys, tmp_path):
    g, t = _gold(tmp_path, ("g1", "both")), _train(tmp_path, ("t1", "both"))
    code, out, err = run(capsys, "check-disjoint", "--gold", g, "--train", t)
    assert code == 1 and "overlap: 1 clip key(s) in both: both" in out
    assert "not compared: recording: no" in out and "not disjoint" in err


def test_check_disjoint_without_a_clips_table_exits_2_not_0(capsys, tmp_path):
    g, t = _two(tmp_path, None, None)
    code, out, err = run(capsys, "check-disjoint", "--gold", g, "--train", t)
    assert code == 2 and "not compared: recording: no" in out
    assert "disjoint in everything compared" not in out
    code, out, _ = run(capsys, "check-disjoint", "--gold", g, "--train", t, "--by", "key")
    assert code == 0 and "compared: audio sha256: 2 clip(s)" in out


def test_check_disjoint_flags_any_shared_recording_and_gives_overlapping_spans_as_detail(
        capsys, tmp_path):
    g, t = _two(tmp_path, _table(["g1", "g2"], "rec1", [0, 5000], 1000, ["f1", "f2"]),
                _table(["t1", "t2"], "rec1", [1000, 7000], 1000, ["f3", "f4"]))
    code, out, _ = run(capsys, "check-disjoint", "--gold", g, "--train", t)
    assert code == 1 and "overlap: 1 recording(s) in both: rec1" in out, \
        "two clips of one recording that do not overlap still share the recording"
    assert "overlapping span" not in out
    t2 = _train(tmp_path / "x", ("t1", "t2"),
                _table(["t1", "t2"], "rec1", [4500, 9000], 1000, ["f3", "f4"]))
    for k in ("t1", "t2"):
        _retone(t2, k)
    code, out, _ = run(capsys, "check-disjoint", "--gold", g, "--train", t2)
    assert code == 1 and "rec1: 1 overlapping span pair(s), g2 and t1" in out, \
        "a training span that starts before the test span and runs into it"
    t3 = _train(tmp_path / "y", ("t1", "t2"),
                _table(["t1", "t2"], "rec2", [0, 5000], 1000, ["f1", "f4"]))
    for k in ("t1", "t2"):
        _retone(t3, k)
    code, out, _ = run(capsys, "check-disjoint", "--gold", g, "--train", t3)
    assert code == 0 and "disjoint in everything compared." in out
    code, out, _ = run(capsys, "check-disjoint", "--gold", g, "--train", t3, "--by",
                       "group:group")
    assert code == 1 and "overlap: 1 `group` value(s) in both: f1" in out
    code, out, _ = run(capsys, "check-disjoint", "--gold", g, "--train", t3, "--by",
                       "group:fly")
    assert code == 2 and "not compared: group:fly: no `fly` column" in out


def test_check_disjoint_compares_several_group_columns(capsys, tmp_path):
    gt = {**_table(["g1", "g2"], "r1", [0, 0], 10, ["f1", "f2"]), "day": ["d1", "d2"]}
    tt = {**_table(["t1", "t2"], "r2", [0, 0], 10, ["f3", "f4"]), "day": ["d2", "d3"]}
    g, t = _two(tmp_path, gt, tt)
    code, out, _ = run(capsys, "check-disjoint", "--gold", g, "--train", t, "--by", "group:group",
                       "--by", "group:day")
    assert code == 1 and "overlap: 1 `day` value(s) in both: d2" in out
    assert "compared: `group` values" in out and "compared: `recording` values" in out
    with pytest.raises(SystemExit) as exc:
        cli.main(["check-disjoint", "--gold", str(g), "--train", str(t), "--by", "fly"])
    assert exc.value.code == 2 and "group:<column>" in capsys.readouterr().err


def test_check_disjoint_reports_clips_missing_from_clips_csv(capsys, tmp_path):
    g, t = _two(tmp_path, _table(["g1", "g2"], "r1", [0, 0], 10, ["f1", "f2"]),
                _table(["t1"], "r2", [0], 10, ["f3"]))
    code, out, _ = run(capsys, "check-disjoint", "--gold", g, "--train", t)
    assert code == 2
    assert "not compared: 1 clip(s) of the training set are not listed in" in out and "t2" in out


def test_check_disjoint_finds_identical_audio_under_another_name(capsys, tmp_path):
    g = _gold(tmp_path, ("g1", "g2"), _table(["g1", "g2"], "r1", [0, 0], 10, ["f1", "f2"]))
    t = _train(tmp_path, ("t1", "t2"), _table(["t1", "t2"], "r2", [0, 0], 10, ["f3", "f4"]))
    _retone(t, "t2")
    (t / "clips" / "t1.npz").write_bytes((g / "clips" / "g2.npz").read_bytes())
    code, out, _ = run(capsys, "check-disjoint", "--gold", g, "--train", t)
    assert code == 1 and "overlap: 1 pair(s) of clips hold identical audio: g2 and t1" in out


def test_check_disjoint_takes_a_bare_clips_csv_as_the_training_set(capsys, tmp_path):
    g = _gold(tmp_path, ("g1", "g2"), _table(["g1", "g2"], "r1", [0, 0], 10, ["f1", "f2"]))
    ext = tmp_path / "elsewhere"
    ext.mkdir()
    sha = file_sha256(g / "clips" / "g1.npz")
    pd.DataFrame({"clip_key": ["x1", "x2"], "recording": ["r9", "r9"],
                  "sha256": [sha, "0" * 64]}).to_csv(ext / "clips.csv", index=False)
    code, out, _ = run(capsys, "check-disjoint", "--gold", g, "--train", ext / "clips.csv")
    assert code == 1 and "identical audio: g1 and x1" in out
    pd.DataFrame({"clip_key": ["x1"], "recording": ["r9"]}).to_csv(ext / "clips.csv",
                                                                  index=False)
    code, out, _ = run(capsys, "check-disjoint", "--gold", g, "--train", ext / "clips.csv")
    assert code == 2 and "1 clip(s) of the training set have no audio file" in out
    audio = ext / "audio"
    audio.mkdir()
    (audio / "x1.npz").write_bytes((g / "clips" / "g2.npz").read_bytes())
    code, out, _ = run(capsys, "check-disjoint", "--gold", g, "--train", ext / "clips.csv",
                       "--train-clips", audio)
    assert code == 1 and "identical audio: g2 and x1" in out


def test_a_clips_csv_with_the_old_source_column_is_read_as_recording(capsys, tmp_path):
    g, t = _two(tmp_path, _table(["g1", "g2"], "rec1", [0, 5000], 1000, ["f1", "f2"]),
                _table(["t1", "t2"], "rec1", [1000, 7000], 1000, ["f3", "f4"], column="source"))
    code, out, _ = run(capsys, "check-disjoint", "--gold", g, "--train", t)
    assert code == 1 and "overlap: 1 recording(s) in both: rec1" in out
    assert "the column `source` is read as `recording`" in out
