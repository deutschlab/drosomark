"""Marks: held on the sample grid, edited one action at a time, written and read back exactly."""
from __future__ import annotations

import os
import re
import threading

import numpy as np
import pytest

from drosomark._io import is_lock_file
from drosomark.config import load_config
from drosomark.protocol import marks as mk
from drosomark.schema import LabelClass, LabelSchema

FS = 10_000
SCHEMA = load_config().schema                       # pulse (point), sine (interval)
THREE = LabelSchema((LabelClass("pulse", "point", "P", 0.03125, "#d62728"),
                     LabelClass("click", "point", "C", 0.03125, "#1f77b4"),
                     LabelClass("sine", "interval", "S", 0.125, "#2ca02c")))
HEADER = "name,start_seconds,stop_seconds,channel\n"


def new(n_channels=9, schema=SCHEMA, fs=FS):
    return mk.Marks(fs=fs, schema=schema, n_channels=n_channels)


def read(p, n_channels=9, schema=SCHEMA, n_samples=None):
    return mk.read_marks(p, FS, schema, n_channels, n_samples=n_samples)


def _marks():
    m = new()
    m.add_point("pulse", 50_123, 3)
    m.add_point("pulse", 12_000, 0)
    m.add_interval("sine", 25_000, 32_500, 8)
    return m


def _file(tmp_path, body, header=HEADER, name="a.csv"):
    p = tmp_path / name
    p.write_text(header + body, encoding="utf-8")
    return p


# ---------------------------------------------------------------- the file and its readers

def test_the_written_file_has_exact_times_and_the_scoring_reader_accepts_it(tmp_path):
    """The file holds exact n / fs times in schema and time order, and the scorer accepts it."""
    p = mk.annotation_path(tmp_path, "clip01")
    assert p == tmp_path / "clip01_annotations.csv"
    mk.write_marks(_marks(), p)
    ann = mk.read_annotation(p, SCHEMA)
    assert list(ann.columns) == mk.COLUMNS
    assert ann["name"].tolist() == ["pulse", "pulse", "sine"]
    pulses = ann[ann["name"] == "pulse"]
    assert pulses["start_seconds"].tolist() == [1.2, 5.0123]
    assert (pulses["start_seconds"] == pulses["stop_seconds"]).all()
    assert pulses["channel"].tolist() == [0, 3]
    assert ann[ann["name"] == "sine"][["start_seconds", "stop_seconds", "channel"]] \
        .values.tolist() == [[2.5, 3.25, 8]]
    assert ann.attrs["n_placeholder_rows"] == 0


def test_marks_survive_a_write_and_read_back_unchanged(tmp_path):
    p = tmp_path / "a.csv"
    m = _marks()
    mk.write_marks(m, p)
    back = read(p)
    assert back.points == m.points and back.intervals == m.intervals


def test_many_marks_on_a_long_clip_round_trip_exactly_and_rewrite_to_the_same_bytes(tmp_path):
    """Random marks on a 30-minute clip read back exactly and rewrite to identical bytes."""
    fs, n = 44_100, 44_100 * 1800
    rng = np.random.default_rng(7)
    m = mk.Marks(fs=fs, schema=THREE, n_channels=4)
    for s in rng.choice(n, 300, replace=False):
        m.add_point(str(rng.choice(["pulse", "click"])), int(s), int(rng.integers(4)))
    for a in rng.choice(n - 10_000, 40, replace=False):
        m.add_interval("sine", int(a), int(a + rng.integers(1, 10_000)), int(rng.integers(4)))
    p = tmp_path / "a.csv"
    fp = mk.write_marks(m, p)
    back = mk.read_marks(p, fs, THREE, 4, n_samples=n)
    assert back.points == m.points and back.intervals == m.intervals
    assert sum(map(len, back.points.values())) == 300 and len(back.intervals["sine"]) == 40
    assert mk.write_marks(back, tmp_path / "b.csv") == fp


def test_an_empty_clip_is_written_as_a_header_that_reads_as_no_marks(tmp_path):
    p = tmp_path / "a.csv"
    mk.write_marks(new(), p)
    assert p.read_bytes() == b"name,start_seconds,stop_seconds,channel\n"
    assert mk.read_annotation(p, SCHEMA).empty
    assert read(p).is_empty()


def test_a_missing_file_or_a_template_resumes_with_no_marks(tmp_path):
    assert read(tmp_path / "missing.csv").is_empty()
    t = _file(tmp_path, "", header="name,start_seconds,stop_seconds\n")
    assert read(t).is_empty()


@pytest.mark.parametrize("header, body, match", [
    ("name,start_seconds,stop_seconds\n", "pulse,1.0,1.0\n", r"\['channel'\]"),
    (HEADER, "pulse,1.0,1.0,-1\n", "machine-seeded"),
    (HEADER, "pulse,1.00005,1.00005,2\n", "sample grid"),
    (HEADER, "pulse,1.0,1.1,2\n", "sample-grid point"),
    (HEADER, "pulse,1.0,,2\n", "sample-grid point"),
    (HEADER, "Pulse,1.0,1.0,2\n", "unknown mark name 'Pulse'"),
    (HEADER, "sine,1.0,1.0,2\n", "stop > start"),
    (HEADER, "sine,2.0,1.0,2\n", "stop > start"),
    (HEADER, "sine,1.0,,2\n", "not a sample-grid time"),
    (HEADER, "pulse,1.0,1.0,2\npulse,1.0,1.0,5\n", "already"),
    (HEADER, "sine,1.0,2.0,2\nsine,1.0,2.0,2\n", "already marked"),
])
def test_a_file_this_tool_did_not_write_is_refused_not_adopted(tmp_path, header, body, match):
    with pytest.raises(ValueError, match=match):
        read(_file(tmp_path, body, header=header))


def test_a_refusal_names_the_csv_line(tmp_path):
    p = _file(tmp_path, "pulse,1.0,1.0,2\npulse,2.0,2.0,2\npulse,3.00005,3.00005,2\n")
    with pytest.raises(ValueError, match="row 4"):
        read(p)


@pytest.mark.parametrize("value", ["2.7", "", "x"])
def test_a_channel_that_is_not_a_whole_number_is_refused_on_load(tmp_path, value):
    with pytest.raises(ValueError, match="not a whole channel number"):
        read(_file(tmp_path, f"pulse,1.0,1.0,{value}\n"))


@pytest.mark.parametrize("body, match", [
    ("start_seconds,stop_seconds,channel\n1.0,1.0,0\n", r"\['name'\]"),
    ("name,stop_seconds,channel\npulse,1.0,0\n", r"\['start_seconds'\]"),
    (HEADER + "sine,,0.0,-1\npulse,1.0,1.0,2\n", "placeholder rows"),
])
def test_a_file_with_missing_columns_or_placeholder_rows_is_refused_with_a_reason(
        tmp_path, body, match):
    with pytest.raises(ValueError, match=match):
        read(_file(tmp_path, body, header=""))


@pytest.mark.parametrize("header", ["not,a,marks\n", "name,start,stop,channel\n",
                                    "start_seconds,stop_seconds,channel\n", "channel\n"])
def test_a_header_only_file_with_the_wrong_header_is_refused_not_read_as_no_marks(tmp_path,
                                                                                  header):
    p = _file(tmp_path, "", header=header)
    with pytest.raises(ValueError, match=r"its header has no .* name,start_seconds,stop_seconds,"
                                         r"channel"):
        read(p)


def test_a_zero_byte_file_is_refused_on_resume_not_read_as_no_marks(tmp_path):
    p = tmp_path / "a.csv"
    p.write_bytes(b"")
    with pytest.raises(ValueError, match="not even a header row"):
        read(p)


@pytest.mark.parametrize("row", ["sine,19.0,25.0,1", "pulse,21.0,21.0,1", "sine,-0.5,1.0,1",
                                 "pulse,20.0,20.0,1"])
def test_a_mark_outside_the_clip_is_refused_on_load(tmp_path, row):
    """A point at exactly the clip length, one past the last sample, is refused on load."""
    with pytest.raises(ValueError, match="outside the clip|runs outside"):
        read(_file(tmp_path, row + "\n"), n_samples=200_000)


def test_marks_at_the_very_edges_of_the_clip_are_accepted(tmp_path):
    p = _file(tmp_path, "pulse,0.0,0.0,0\npulse,19.9999,19.9999,0\nsine,0.0,20.0,1\n")
    m = read(p, n_samples=200_000)
    assert m.points["pulse"] == [(0, 0), (199_999, 0)] and m.intervals["sine"] == [(0, 200_000, 1)]


def test_a_sine_edge_off_the_sample_grid_is_refused_on_add_and_on_load(tmp_path):
    m = new()
    with pytest.raises(ValueError, match="sample grid"):
        m.add_interval("sine", 12_345.5, 15_000, 2)
    with pytest.raises(ValueError, match="sample grid"):
        read(_file(tmp_path, "sine,1.23455,1.5,2\n"))


# ---------------------------------------------------------------- channels and classes

def test_a_mark_needs_a_real_channel_and_an_interval_needs_a_length():
    m = new()
    for bad in (9, -1, 2.5, "1", True):
        with pytest.raises(ValueError, match="channel"):
            m.add_point("pulse", 10, bad)
    with pytest.raises(ValueError, match="stop > start"):
        m.add_interval("sine", 10_000, 10_000, 0)
    assert m.is_empty()


def test_a_four_channel_clip_takes_channels_0_to_3_and_refuses_4(tmp_path):
    m = new(n_channels=4)
    m.add_point("pulse", 100, 3)
    with pytest.raises(ValueError, match=r"channel must be 0\.\.3, got 4"):
        m.add_point("pulse", 200, 4)
    with pytest.raises(ValueError, match=r"0\.\.3"):
        m.add_interval("sine", 0, 10, 4)
    p = _file(tmp_path, "pulse,1.0,1.0,3\npulse,2.0,2.0,8\n")
    with pytest.raises(ValueError, match=r"row 3.*0\.\.3, got 8"):
        read(p, n_channels=4)
    assert read(p, n_channels=9).points["pulse"] == [(10_000, 3), (20_000, 8)]


def test_a_class_used_as_the_wrong_kind_or_not_in_the_schema_is_refused():
    m = new()
    with pytest.raises(ValueError, match="'sine' is a interval class, not a point class"):
        m.add_point("sine", 10, 0)
    with pytest.raises(ValueError, match="'pulse' is a point class, not a interval class"):
        m.add_interval("pulse", 10, 20, 0)
    with pytest.raises(ValueError, match="unknown mark name 'tone'"):
        m.add_point("tone", 10, 0)
    with pytest.raises(ValueError, match="does not hold"):
        mk.Marks(fs=FS, schema=SCHEMA, n_channels=2, points={"sine": [(1, 0)]})


def test_initial_marks_given_to_the_constructor_pass_the_same_checks():
    m = mk.Marks(fs=FS, schema=SCHEMA, n_channels=2, points={"pulse": [(30, 1), (10, 0)]})
    assert m.points["pulse"] == [(10, 0), (30, 1)] and m.intervals == {"sine": []}
    with pytest.raises(ValueError, match="already"):
        mk.Marks(fs=FS, schema=SCHEMA, n_channels=2, points={"pulse": [(10, 1), (10, 0)]})
    with pytest.raises(ValueError, match="n_channels"):
        mk.Marks(fs=FS, schema=SCHEMA, n_channels=0)
    with pytest.raises(ValueError, match="fs"):
        mk.Marks(fs=10_000.5, schema=SCHEMA, n_channels=2)


def test_a_three_class_schema_keeps_each_class_apart(tmp_path):
    """Duplicates are per class, and a three-class file round-trips in schema order."""
    m = mk.Marks(fs=FS, schema=THREE, n_channels=4)
    m.add_point("click", 500, 2)
    m.add_point("pulse", 500, 1)
    m.add_point("pulse", 100, 0)
    m.add_interval("sine", 1000, 2000, 3)
    with pytest.raises(ValueError, match="a click mark is already"):
        m.add_point("click", 500, 0)
    assert m.marked_classes() == {"pulse", "click", "sine"}
    p = tmp_path / "a.csv"
    mk.write_marks(m, p)
    assert [ln.split(",")[0] for ln in p.read_text().splitlines()[1:]] == \
        ["pulse", "pulse", "click", "sine"]
    back = mk.read_marks(p, FS, THREE, 4)
    assert back.points == {"pulse": [(100, 0), (500, 1)], "click": [(500, 2)]}
    assert back.intervals == {"sine": [(1000, 2000, 3)]}
    assert mk.marked_classes(p, THREE) == {"pulse", "click", "sine"}
    with pytest.raises(ValueError, match="unknown mark name 'click'"):
        read(p, n_channels=4)                         # the two-class schema has no click


# ---------------------------------------------------------------- warnings, never edits

def test_near_duplicate_points_are_reported_not_removed():
    """At a 2 ms warning, marks 1.5 ms apart are flagged, 2.5 ms apart are not, and none removed."""
    m = new()
    for n in (1000, 1015, 2000, 2025):
        m.add_point("pulse", n, 0)
    assert m.near_duplicates("pulse", 2.0) == [(0, 1)]
    assert len(m.points["pulse"]) == 4


def test_near_duplicates_span_channels_and_exactly_the_tolerance_is_not_flagged():
    """Near duplicates span channels, and a gap of exactly the tolerance is not flagged."""
    m = new()
    for n, c in ((1000, 0), (1010, 5), (3000, 0), (3020, 0)):
        m.add_point("pulse", n, c)
    assert m.near_duplicates("pulse", 2.0) == [(0, 1)]


def test_near_duplicates_are_per_class():
    m = mk.Marks(fs=FS, schema=THREE, n_channels=2)
    m.add_point("pulse", 1000, 0)
    m.add_point("click", 1001, 0)
    assert m.near_duplicates("pulse", 2.0) == [] and m.near_duplicates("click", 2.0) == []


def test_overlapping_or_touching_intervals_are_reported():
    m = new()
    for a, b in [(10_000, 20_000), (15_000, 30_000), (30_000, 40_000), (50_000, 60_000)]:
        m.add_interval("sine", a, b, 0)
    assert m.overlapping_intervals("sine") == [(0, 1), (1, 2)]


def test_overlaps_between_intervals_that_are_not_neighbours_are_reported():
    m = new()
    for a, b in [(10_000, 50_000), (20_000, 30_000), (40_000, 60_000)]:
        m.add_interval("sine", a, b, 0)
    assert m.overlapping_intervals("sine") == [(0, 1), (0, 2)]


def test_intervals_are_held_and_written_in_time_order(tmp_path):
    m = new()
    m.add_interval("sine", 50_000, 60_000, 1)
    m.add_interval("sine", 10_000, 20_000, 2)
    assert [s[0] for s in m.intervals["sine"]] == [10_000, 50_000]
    p = tmp_path / "a.csv"
    mk.write_marks(m, p)
    assert read(p).intervals["sine"] == [(10_000, 20_000, 2), (50_000, 60_000, 1)]


# ---------------------------------------------------------------- edits and undo

def test_one_point_marked_twice_on_the_same_sample_is_refused():
    m = new()
    m.add_point("pulse", 100_000, 0)
    with pytest.raises(ValueError, match="already"):
        m.add_point("pulse", 100_000, 4)
    assert m.points["pulse"] == [(100_000, 0)]


def test_the_same_interval_twice_is_refused_whatever_the_channel():
    m = new()
    m.add_interval("sine", 10_000, 20_000, 0)
    with pytest.raises(ValueError, match="already marked"):
        m.add_interval("sine", 10_000, 20_000, 3)
    assert m.intervals["sine"] == [(10_000, 20_000, 0)]


def test_an_edge_edit_is_one_edit_and_one_undo_restores_the_interval():
    m = new()
    m.add_interval("sine", 10_000, 20_000, 3)
    edit = ("sine", (10_000, 20_000, 3), (10_000, 25_000, 3))
    mk.apply_edit(m, edit)
    assert m.intervals["sine"] == [(10_000, 25_000, 3)]
    mk.apply_edit(m, mk.invert_edit(edit))
    assert m.intervals["sine"] == [(10_000, 20_000, 3)]


def test_deleting_one_interval_leaves_the_others_exactly_as_they_were():
    m = new()
    m.add_interval("sine", 20_000, 30_000, 1)
    m.add_interval("sine", 50_000, 60_000, 2)
    mk.apply_edit(m, ("sine", (20_000, 30_000, 1), None))
    assert m.intervals["sine"] == [(50_000, 60_000, 2)]


def test_adding_a_mark_records_an_edit_that_undo_reverses():
    m = new()
    edit = ("pulse", None, (123, 4))
    mk.apply_edit(m, edit)
    assert m.points["pulse"] == [(123, 4)]
    mk.apply_edit(m, mk.invert_edit(edit))
    assert m.is_empty()
    with pytest.raises(ValueError, match="unknown edit kind 'tone'"):
        mk.apply_edit(m, ("tone", None, (1, 2)))


def test_a_refused_edit_leaves_every_mark_where_it_was():
    """A refused edit leaves every mark where it was."""
    m = new()
    m.add_interval("sine", 10_000, 15_000, 2)
    m.add_interval("sine", 30_000, 40_000, 2)
    m.add_point("pulse", 5, 0)
    m.add_point("pulse", 9, 0)
    for edit in [("sine", (10_000, 15_000, 2), (15_000, 15_000, 2)),    # zero length
                 ("sine", (10_000, 15_000, 2), (30_000, 40_000, 2)),    # onto another interval
                 ("sine", (10_000, 15_000, 2), (10_000, 16_000, 9)),    # no such channel
                 ("pulse", (5, 0), (9, 0)),                             # onto an occupied sample
                 ("pulse", (6, 0), None),                               # deleting what is not there
                 ("sine", (10_000, 15_000, 2), (1, 2))]:                # a malformed new mark
        with pytest.raises(ValueError):
            mk.apply_edit(m, edit)
        assert m.intervals["sine"] == [(10_000, 15_000, 2), (30_000, 40_000, 2)]
        assert m.points["pulse"] == [(5, 0), (9, 0)]


# ---------------------------------------------------------------- writing safely

def test_a_failed_write_leaves_no_tmp_file_behind(tmp_path, monkeypatch):
    p = tmp_path / "g_annotations.csv"

    def refuse(src, dst):
        raise PermissionError("locked")

    monkeypatch.setattr(os, "replace", refuse)
    with pytest.raises(PermissionError):
        mk.write_marks(_marks(), p)
    assert [f for f in tmp_path.iterdir() if not is_lock_file(f)] == []


def test_the_fingerprint_changes_when_the_file_does(tmp_path):
    p = tmp_path / "a.csv"
    assert mk.fingerprint(p) is None
    f1 = mk.write_marks(_marks(), p)
    assert f1 == mk.fingerprint(p)
    m = _marks()
    m.add_point("pulse", 77, 1)
    mk.write_marks(m, p)
    assert mk.fingerprint(p) not in (None, f1)


def test_a_write_is_refused_when_the_file_changed_since_it_was_read(tmp_path):
    p = tmp_path / "a.csv"
    seen = mk.write_marks(_marks(), p)
    p.write_text(HEADER + "pulse,9.0,9.0,1\n")                 # another tab saved meanwhile
    before = p.read_bytes()
    with pytest.raises(mk.StaleFileError, match="changed since it was read"):
        mk.write_marks(_marks(), p, expected_fingerprint=seen)
    assert p.read_bytes() == before
    with pytest.raises(mk.StaleFileError):
        mk.write_marks(_marks(), tmp_path / "new.csv", expected_fingerprint=seen)
    assert mk.write_marks(_marks(), tmp_path / "new.csv", expected_fingerprint=None)


def test_commit_applies_and_writes_one_edit_and_refuses_a_stale_file(tmp_path):
    p = tmp_path / "a.csv"
    m = new()
    fp = mk.commit_edit(m, ("pulse", None, (100, 2)), p, None)
    assert fp == mk.fingerprint(p) and read(p).points["pulse"] == [(100, 2)]
    p.write_text(HEADER)                                        # changed elsewhere
    with pytest.raises(mk.StaleFileError):
        mk.commit_edit(m, ("pulse", None, (200, 2)), p, fp)
    assert m.points["pulse"] == [(100, 2)]
    assert p.read_text() == HEADER


def test_commit_undoes_the_edit_in_memory_when_the_write_fails(tmp_path, monkeypatch):
    p = tmp_path / "a.csv"
    m = new()
    fp = mk.commit_edit(m, ("pulse", None, (100, 2)), p, None)
    monkeypatch.setattr(os, "replace", lambda src, dst: (_ for _ in ()).throw(OSError("x")))
    with pytest.raises(OSError):
        mk.commit_edit(m, ("pulse", (100, 2), (150, 2)), p, fp)
    assert m.points["pulse"] == [(100, 2)] and mk.fingerprint(p) == fp
    assert sorted(f.name for f in tmp_path.iterdir() if not is_lock_file(f)) == ["a.csv"]


def _race(tmp_path, monkeypatch, write):
    """Two tabs that both read the same file, each held after its stale check until the other has
    passed its own, then let go. Returns each tab's result (a fingerprint or the error)."""
    p = tmp_path / "c_annotations.csv"
    fp0 = mk.write_marks(new(), p)
    tabs = {"A": read(p), "B": read(p)}
    gate = threading.Barrier(2, timeout=2)
    real = mk.apply_edit

    def held(marks, edit):
        try:
            gate.wait()
        except threading.BrokenBarrierError:
            pass                    # the other tab is held by the lock: that is the point
        real(marks, edit)

    monkeypatch.setattr(mk, "apply_edit", held)
    res = {}

    def go(name, n):
        try:
            res[name] = write(tabs[name], ("pulse", None, (n, 0)), p, fp0)
        except Exception as exc:                    # noqa: BLE001 - the result is the error
            res[name] = exc

    ts = [threading.Thread(target=go, args=("A", 100)),
          threading.Thread(target=go, args=("B", 200))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return p, res


def test_two_tabs_saving_one_clip_never_both_succeed(tmp_path, monkeypatch):
    p, res = _race(tmp_path, monkeypatch, mk.commit_edit)
    ok = [v for v in res.values() if isinstance(v, str)]
    stale = [v for v in res.values() if isinstance(v, mk.StaleFileError)]
    assert len(ok) == 1 and len(stale) == 1, res
    # The one that says saved is the one in the file, and its fingerprint is the file's.
    assert ok[0] == mk.fingerprint(p)
    assert len(read(p).points["pulse"]) == 1


def test_two_writers_checking_one_fingerprint_never_both_write(tmp_path, monkeypatch):
    def write(marks, edit, p, fp):
        mk.apply_edit(marks, edit)
        return mk.write_marks(marks, p, expected_fingerprint=fp)

    # Here the barrier sits before the write's own check, so both reach the check; the lock
    # still lets only one pass it.
    p, res = _race(tmp_path, monkeypatch, write)
    assert sorted(type(v).__name__ for v in res.values()) == ["StaleFileError", "str"], res


def test_the_returned_fingerprint_is_of_the_bytes_written_not_a_re_read(tmp_path, monkeypatch):
    p = tmp_path / "a.csv"
    m = _marks()
    want = mk.sha256_of(mk.marks_bytes(m))
    monkeypatch.setattr(mk, "fingerprint", lambda path: "re-read")
    assert mk.write_marks(m, p) == want


@pytest.mark.parametrize("name", ["null", "nan", "na"])
def test_a_class_named_like_a_missing_value_reads_back(tmp_path, name):
    schema = LabelSchema((LabelClass(name, "point", "P", 0.03125, "#000000"),
                          LabelClass("sine", "interval", "S", 0.125, "#2ca02c")))
    m = new(schema=schema)
    m.add_point(name, 100, 1)
    p = tmp_path / "a.csv"
    mk.write_marks(m, p)
    assert read(p, schema=schema).points[name] == [(100, 1)]
    assert set(mk.read_annotation(p, schema)["name"]) == {name}
    assert mk.marked_classes(p, schema) == {name}


@pytest.mark.parametrize("body, match", [
    ("pulse,0.00005,0.00005,0\n", "not on the sample grid"),
    ("pulse,1.0,1.0,0\n", "outside the clip"),
    ("sine,0.5,1.0001,0\n", "runs outside the clip"),
    ("pulse,-0.1,-0.1,0\n", "before the clip"),
])
def test_read_annotation_given_the_clip_refuses_marks_off_it(tmp_path, body, match):
    p = tmp_path / "a.csv"
    p.write_text(HEADER + body)
    mk.read_annotation(p, SCHEMA)                       # without the clip: accepted
    with pytest.raises(ValueError, match=match):
        mk.read_annotation(p, SCHEMA, fs=FS, n_samples=FS)


def test_read_annotation_given_the_clip_accepts_its_last_sample_and_a_full_interval(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text(HEADER + f"pulse,{(FS - 1) / FS},{(FS - 1) / FS},0\nsine,0.0,1.0,0\n")
    assert len(mk.read_annotation(p, SCHEMA, fs=FS, n_samples=FS)) == 2


def test_read_annotation_reads_the_bytes_given_not_the_file(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text(HEADER)
    got = mk.read_annotation(p, SCHEMA, data=(HEADER + "pulse,0.1,0.1,0\n").encode())
    assert list(got["name"]) == ["pulse"]


@pytest.mark.parametrize("key", ["", "a/b", "..", "a\\b"])
def test_a_clip_key_that_could_leave_the_folder_is_refused(tmp_path, key):
    with pytest.raises(ValueError, match="clip key"):
        mk.annotation_path(tmp_path, key)


# ---------------------------------------------------------------- notes

def test_a_note_is_one_line_in_the_notes_format(tmp_path):
    notes = tmp_path / "notes.md"
    mk.append_note(notes, "c7d3ab19c4e0182ff", "4.10 5.05 205  high tone,\nunmarked")
    mk.append_note(notes, "c0125f9940aac3fc2", "tone on the line at ~4.2 s")
    lines = notes.read_text(encoding="utf-8").splitlines()
    assert lines == ["c7d3ab19c4e0182ff  4.10 5.05 205 high tone, unmarked",
                     "c0125f9940aac3fc2  tone on the line at ~4.2 s"]
    assert all(re.fullmatch(r"c[0-9a-f]{16}  \S.*", ln) for ln in lines)
    with pytest.raises(ValueError, match="empty note"):
        mk.note_line("c7d3ab19c4e0182ff", "   ")
    with pytest.raises(ValueError, match="clip key"):
        mk.note_line("two words", "text")


# ---------------------------------------------------------------- the scoring reader

def test_a_machine_seeded_row_is_refused_and_a_real_channel_passes(tmp_path):
    with pytest.raises(ValueError, match="machine-seeded"):
        mk.read_annotation(_file(tmp_path, "pulse,0.10,0.10,-1\n"), SCHEMA)
    assert len(mk.read_annotation(_file(tmp_path, "pulse,0.10,0.10,4\n", name="b.csv"),
                                  SCHEMA)) == 1


def test_a_placeholder_row_is_dropped_and_counted(tmp_path):
    p = _file(tmp_path, "pulse,1.234,1.234,3\npulse,1.290,1.290,3\nsine,,0.0,-1\n")
    ann = mk.read_annotation(p, SCHEMA)
    assert ann.attrs["n_placeholder_rows"] == 1
    assert ann["start_seconds"].tolist() == [1.234, 1.290]
    assert mk.marked_classes(p, SCHEMA) == {"pulse"}


@pytest.mark.parametrize("cell", ["-1", ""])
def test_a_placeholder_is_recognised_whatever_the_channel_cell_holds(tmp_path, cell):
    p = _file(tmp_path, f"pulse,1.234,1.234,3\nsine,,0.0,{cell}\n")
    assert mk.read_annotation(p, SCHEMA).attrs["n_placeholder_rows"] == 1
    assert mk.marked_classes(p, SCHEMA) == {"pulse"}


def test_a_file_carrying_only_placeholders_has_no_marked_class(tmp_path):
    p = _file(tmp_path, "pulse,,,-1\nsine,,0.0,-1\n")
    ann = mk.read_annotation(p, SCHEMA)
    assert ann.empty and ann.attrs["n_placeholder_rows"] == 2
    assert mk.marked_classes(p, SCHEMA) == set()


def test_the_named_row_is_the_csv_line_even_after_placeholders_were_dropped(tmp_path):
    p = _file(tmp_path, "sine,,0.0,-1\npulse,inf,inf,3\n")
    with pytest.raises(ValueError, match="row 3"):
        mk.read_annotation(p, SCHEMA)


@pytest.mark.parametrize("row", ["pulse,,,3", "pulse,inf,inf,3", "sine,2.0,,3", "sine,2.0,1.0,3",
                                 "pulse,2.0,1.0,3"])
def test_a_corrupt_bound_is_refused_naming_the_row(tmp_path, row):
    """A row with a corrupt start or stop is refused, naming the row."""
    with pytest.raises(ValueError, match="row 2"):
        mk.read_annotation(_file(tmp_path, row + "\n"), SCHEMA)


def test_a_truncated_last_row_is_refused_and_the_intact_file_still_reads(tmp_path):
    p = _file(tmp_path, "pulse,1.5,1.5,3.0\npulse,2.")
    with pytest.raises(ValueError, match=r"row 3 is a pulse mark whose `stop_seconds`"):
        mk.read_annotation(p, SCHEMA)
    p.write_text(HEADER + "pulse,1.5,1.5,3.0\npulse,2.0,2.0,3.0\n")
    assert mk.read_annotation(p, SCHEMA)["start_seconds"].tolist() == [1.5, 2.0]


def test_a_file_without_a_channel_column_is_accepted_but_a_missing_time_is_refused(tmp_path):
    """A file with no `channel` column is accepted, but a row with no time in it is refused."""
    ok = _file(tmp_path, "pulse,1.0,1.0\n", header="name,start_seconds,stop_seconds\n")
    assert len(mk.read_annotation(ok, SCHEMA)) == 1
    bad = _file(tmp_path, "pulse,1.0,1.0\nsine,,0.0\n", header="name,start_seconds,stop_seconds\n",
                name="b.csv")
    with pytest.raises(ValueError, match=r"NO `channel` column, so it was not written by this"):
        mk.read_annotation(bad, SCHEMA)


def test_an_unknown_name_is_refused_by_the_scoring_reader(tmp_path):
    p = _file(tmp_path, "pulse,1.0,1.0,0\npulse_manual,2.0,2.0,0\n")
    with pytest.raises(ValueError, match=r"\['pulse_manual'\] are not in \['pulse', 'sine'\]"):
        mk.read_annotation(p, SCHEMA)
    assert mk.marked_classes(_file(tmp_path, "click,1.0,1.0,0\n", name="b.csv"), THREE) == {"click"}


def test_missing_bound_columns_and_an_empty_file_name_the_file(tmp_path):
    p = _file(tmp_path, "pulse,1.0,0\n", header="name,start_seconds,channel\n")
    with pytest.raises(ValueError, match=r"\['stop_seconds'\]"):
        mk.read_annotation(p, SCHEMA)
    e = tmp_path / "w_annotations.csv"
    e.write_bytes(b"")
    with pytest.raises(ValueError, match="not even a header row") as exc:
        mk.read_annotation(e, SCHEMA)
    assert "w_annotations.csv" in str(exc.value)


# ---------------------------------------------------------------- constructor and sample grid

def test_initial_intervals_given_to_the_constructor_are_kept_and_checked():
    m = mk.Marks(fs=FS, schema=SCHEMA, n_channels=2,
                 intervals={"sine": [(500, 900, 1), (100, 300, 0)]})
    assert m.intervals["sine"] == [(100, 300, 0), (500, 900, 1)]
    with pytest.raises(ValueError, match="stop > start"):
        mk.Marks(fs=FS, schema=SCHEMA, n_channels=2, intervals={"sine": [(300, 100, 0)]})


def test_near_duplicates_at_44_1_khz_count_in_whole_samples():
    """At 44.1 kHz, 5 ms is 220.5 samples: 220 apart is a pair and 221 is not."""
    m = new(fs=44_100)
    for s in (1000, 1220, 2000, 2221):
        m.add_point("pulse", s, 0)
    assert m.near_duplicates("pulse", 5.0) == [(0, 1)]
    assert mk.close_pairs([1000, 1220, 2000, 2221], 44_100, 5.0) == [(0, 1)]


def test_close_pairs_needs_time_order():
    with pytest.raises(ValueError, match="time order"):
        mk.close_pairs([5, 1], FS, 5.0)


def test_a_time_a_hundredth_of_a_sample_off_the_grid_is_refused():
    with pytest.raises(ValueError, match="not on the sample grid"):
        mk.seconds_to_sample((1000 + 0.01) / FS, FS)
    assert mk.seconds_to_sample(1000 / FS, FS) == 1000


def test_a_valid_mark_a_day_into_a_250_khz_recording_is_accepted(tmp_path):
    """A valid mark more than a day into a 250 kHz recording is accepted despite float error."""
    fs = 250_000
    n = 33_295_562_357                  # 37 h in; (n / fs) * fs is 3.8e-6 samples from n
    assert n > fs * 86_400
    assert abs((n / fs) * fs - n) > mk.GRID_TOL_SAMPLES, "premise: the absolute floor refuses it"
    assert mk.seconds_to_sample(n / fs, fs) == n
    m = new(n_channels=1, fs=fs)
    m.add_point("pulse", n, 0)
    p = tmp_path / "a.csv"
    mk.write_marks(m, p)
    assert mk.read_marks(p, fs, SCHEMA, 1).points["pulse"] == [(n, 0)]


@pytest.mark.parametrize("row", ["pulse,-0.1,-0.1,0", "sine,-0.2,0.5,0"])
def test_a_mark_before_the_clip_is_refused_on_load_without_a_clip_length(tmp_path, row):
    with pytest.raises(ValueError, match="before the clip's first sample"):
        read(_file(tmp_path, row + "\n"))


def test_a_mark_one_sample_before_the_clip_is_refused_by_the_scoring_reader(tmp_path):
    p = tmp_path / "k_annotations.csv"
    p.write_bytes(b"name,start_seconds,stop_seconds,channel\npulse,-0.0001,-0.0001,0\n")
    with pytest.raises(ValueError, match="before the clip's first sample"):
        mk.read_annotation(p, SCHEMA, fs=10_000)


def test_writers_of_one_folder_share_one_lock(tmp_path):
    import threading
    import time
    p = tmp_path / "a1" / "k_annotations.csv"
    held, when = threading.Event(), {}

    def hold():
        with mk.folder_lock(p.parent):
            held.set()
            time.sleep(0.3)
            when["released"] = time.monotonic()

    t = threading.Thread(target=hold)
    t.start()
    held.wait(5)
    mk.write_marks(new(), p)
    done = time.monotonic()
    t.join(5)
    assert done >= when["released"]
    assert [f.name for f in p.parent.iterdir() if f.name.endswith(".lock")] == [".marks.lock"]


def test_a_negative_sample_is_refused_when_added():
    with pytest.raises(ValueError, match="before the clip's first sample"):
        new().add_point("pulse", -1, 0)


def test_a_seeded_row_is_named_by_its_csv_line_after_placeholders_and_marks(tmp_path):
    p = _file(tmp_path, "sine,,0.0,-1\npulse,0.1,0.1,2\npulse,0.2,0.2,-1\n")
    with pytest.raises(ValueError, match=r"\(e\.g\. row 4\)"):
        mk.read_annotation(p, SCHEMA)


def test_a_file_with_marks_but_no_name_column_is_refused(tmp_path):
    p = _file(tmp_path, "0.1,0.1,0\n", header="start_seconds,stop_seconds,channel\n")
    with pytest.raises(ValueError, match="no `name` column"):
        mk.read_annotation(p, SCHEMA)


@pytest.mark.parametrize("row, why", [("pulse,0.1,0.2,0", "differs from its start"),
                                      ("pulse,0.1,0.1,1.5", "channel 1.5, which is not a whole"),
                                      ("pulse,0.1,0.1,", "blank channel"),
                                      ("sine,0.1,0.2,x", "not a whole channel")])
def test_the_scoring_reader_refuses_a_bad_point_or_channel(tmp_path, row, why):
    with pytest.raises(ValueError, match=why):
        mk.read_annotation(_file(tmp_path, row + "\n"), SCHEMA)


def test_the_scoring_reader_refuses_a_channel_past_a_known_count(tmp_path):
    p = _file(tmp_path, "pulse,0.1,0.1,8\n")
    assert len(mk.read_annotation(p, SCHEMA)) == 1
    assert len(mk.read_annotation(p, SCHEMA, n_channels=9)) == 1
    with pytest.raises(ValueError, match="carries channel 8, but the clip has 8"):
        mk.read_annotation(p, SCHEMA, n_channels=8)


def test_an_interval_keeps_its_length_in_the_scoring_reader(tmp_path):
    assert len(mk.read_annotation(_file(tmp_path, "sine,0.1,0.4,0\n"), SCHEMA)) == 1


def test_a_zero_length_interval_is_refused_by_the_scoring_reader(tmp_path):
    p = tmp_path / "k_annotations.csv"
    p.write_bytes(b"name,start_seconds,stop_seconds,channel\nsine,0.2,0.2,0\n")
    with pytest.raises(ValueError, match="covers no time"):
        mk.read_annotation(p, SCHEMA)
