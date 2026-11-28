"""The sign-off ledger: what the reader refuses, and that each sign-off refusal writes nothing."""
import hashlib
import os
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime

import pandas as pd
import pytest

from drosomark._io import file_lock
from drosomark.config import load_config
from drosomark.protocol.ledger import (
    CHANGED,
    CURRENT,
    REVIEW_COLUMNS,
    REVIEW_LEDGER,
    UNVERIFIED,
    SignOffRefused,
    count_double_annotated,
    own_ledger_rows,
    read_ledger,
    read_ledger_from_config,
    sign_off,
    sign_off_from_config,
    signed_state,
)
from drosomark.protocol.queue import assigned_clip_keys
from drosomark.schema import LabelSchema

SCHEMA = load_config().schema
QUEUE = ["kq", "ka", "kz", "km", "kb"]
ROSTER = ["a1", "a2"]
FS = 10_000
HEADER_ROW = "name,start_seconds,stop_seconds,channel\n"
SHA0 = "0" * 64
WHEN = datetime(2026, 11, 1, 12, 0, 0, tzinfo=UTC)


def row(**kw):
    r = {"clip_key": "kq", "annotator": "a1", "classes": "pulse|sine",
         "reviewed_utc": "2026-11-01T12:00:00+00:00", "convention_version": "v1",
         "convention_sha256": SHA0}
    r.update(kw)
    return r


def write_ledger(path, rows, columns=REVIEW_COLUMNS):
    pd.DataFrame(rows, columns=list(columns)).to_csv(path, index=False, lineterminator="\n")
    return path


@pytest.fixture
def ledger(tmp_path):
    return tmp_path / "annotations" / REVIEW_LEDGER


@pytest.fixture
def conv(tmp_path):
    p = tmp_path / "convention.md"
    p.write_bytes(b"CONVENTION VERSION: `v1`.\nMark the largest excursion.\n")
    return p


def annotations(ledger, annotator, keys=QUEUE, body=""):
    """Write header-only (or `body`) annotation files for `keys` beside the ledger, where none
    exists yet.
    """
    d = ledger.parent / annotator
    d.mkdir(parents=True, exist_ok=True)
    for k in keys:
        f = d / f"{k}_annotations.csv"
        if not f.exists():
            f.write_text(HEADER_ROW + body, encoding="utf-8", newline="\n")
    return d


def sign(ledger, conv, keys, annotator="a1", version="v1", assigned=None, annotators=ROSTER,
         schema=SCHEMA, clip_rate=lambda _k: FS, **kw):
    folder = annotations(ledger, annotator) if annotator.strip() else ledger.parent / "x"
    return sign_off(ledger, annotator, keys, schema=schema, annotators=annotators,
                    queue_keys=QUEUE, assigned=QUEUE if assigned is None else assigned,
                    annotator_dir=folder, clip_rate=clip_rate, duplicate_warn_ms=5.0,
                    convention_version=version, convention_path=conv, utc=WHEN, **kw)


def rows_of(ledger):
    return read_ledger(ledger, SCHEMA, ROSTER)


# ------------------------------------------------------------- reading: absent, empty, populated

def test_absent_is_none_and_a_header_only_ledger_is_an_empty_frame(tmp_path):
    p = tmp_path / REVIEW_LEDGER
    assert read_ledger(p, SCHEMA, ROSTER) is None
    write_ledger(p, [])
    led = read_ledger(p, SCHEMA, ROSTER)
    assert led is not None and led.empty and list(led.columns) == list(REVIEW_COLUMNS)


def test_a_zero_byte_ledger_is_refused_not_read_as_empty(tmp_path):
    p = tmp_path / REVIEW_LEDGER
    p.write_bytes(b"")
    with pytest.raises(ValueError, match="not even a header"):
        read_ledger(p, SCHEMA, ROSTER)


def test_a_ledger_with_an_older_header_and_rows_is_refused_and_names_the_columns(tmp_path):
    p = tmp_path / REVIEW_LEDGER
    p.write_text("clip_key,annotator,classes,reviewed_utc\nkq,a1,pulse|sine,2026-11-01\n",
                 encoding="utf-8")
    with pytest.raises(ValueError, match="convention_version.*do not delete"):
        read_ledger(p, SCHEMA, ROSTER)


def test_every_cell_reads_as_a_string(tmp_path):
    """A clip key of digits reads as a string, so `007` and `7` stay two clips."""
    p = write_ledger(tmp_path / REVIEW_LEDGER, [row(clip_key="007")])
    assert read_ledger(p, SCHEMA, ROSTER)["clip_key"].tolist() == ["007"]


# ------------------------------------------------------------ reading: rows that record nothing

def test_an_unknown_class_name_is_refused(tmp_path):
    """A class name not in the schema, such as `Pulse` for `pulse`, is refused."""
    p = write_ledger(tmp_path / REVIEW_LEDGER, [row(classes="Pulse")])
    with pytest.raises(ValueError, match="'Pulse'.* not in"):
        read_ledger(p, SCHEMA, ROSTER)


def test_an_empty_part_of_the_classes_cell_is_refused(tmp_path):
    p = write_ledger(tmp_path / REVIEW_LEDGER, [row(classes="pulse|")])
    with pytest.raises(ValueError, match="not in"):
        read_ledger(p, SCHEMA, ROSTER)


def test_the_classes_are_those_of_the_schema_not_a_fixed_pair(tmp_path):
    schema = LabelSchema.from_config([
        {"name": "click", "kind": "point", "hotkey": "C", "span_s": 0.05, "colour": "#000"},
        {"name": "hum", "kind": "interval", "hotkey": "H", "span_s": 0.2, "colour": "#111"}])
    p = write_ledger(tmp_path / REVIEW_LEDGER, [row(classes="click|hum")])
    assert len(read_ledger(p, schema, ROSTER)) == 1
    with pytest.raises(ValueError, match="not in"):
        read_ledger(p, SCHEMA, ROSTER)


@pytest.mark.parametrize("col", ["clip_key", "annotator", "classes", "reviewed_utc"])
def test_a_blank_field_is_refused(tmp_path, col):
    p = write_ledger(tmp_path / REVIEW_LEDGER, [row(**{col: ""})])
    with pytest.raises(ValueError, match=f"empty `{col}`"):
        read_ledger(p, SCHEMA, ROSTER)


@pytest.mark.parametrize("col", ["clip_key", "annotator", "convention_version"])
def test_whitespace_around_a_field_is_refused(tmp_path, col):
    """A field with surrounding whitespace, such as `a1 `, is refused."""
    p = write_ledger(tmp_path / REVIEW_LEDGER, [row(), row(**{col: row()[col] + " "})])
    with pytest.raises(ValueError, match=f"whitespace\\s+in `{col}`"):
        read_ledger(p, SCHEMA, ROSTER)


@pytest.mark.parametrize("version, sha", [("v1", ""), ("", SHA0)])
def test_half_a_convention_stamp_is_refused(tmp_path, version, sha):
    p = write_ledger(tmp_path / REVIEW_LEDGER,
                     [row(convention_version=version, convention_sha256=sha)])
    with pytest.raises(ValueError, match="only one of"):
        read_ledger(p, SCHEMA, ROSTER)


def test_an_empty_stamp_is_read_and_refused_only_when_a_convention_is_required(tmp_path):
    p = write_ledger(tmp_path / REVIEW_LEDGER, [row(convention_version="", convention_sha256="")])
    assert len(read_ledger(p, SCHEMA, ROSTER)) == 1
    with pytest.raises(ValueError, match="no convention stamp"):
        read_ledger(p, SCHEMA, ROSTER, convention_required=True)


@pytest.mark.parametrize("sha", ["0" * 63, "A" * 64, "g" * 64, "unknown"])
def test_a_sha_that_is_not_64_lowercase_hex_is_refused(tmp_path, sha):
    p = write_ledger(tmp_path / REVIEW_LEDGER, [row(convention_sha256=sha)])
    with pytest.raises(ValueError, match="not 64 lowercase hex"):
        read_ledger(p, SCHEMA, ROSTER)


def test_a_repeated_clip_and_annotator_is_refused(tmp_path):
    p = write_ledger(tmp_path / REVIEW_LEDGER, [row(), row(classes="pulse")])
    with pytest.raises(ValueError, match="repeat a \\(clip_key, annotator\\)"):
        read_ledger(p, SCHEMA, ROSTER)


def test_an_annotator_outside_the_roster_is_refused_when_a_roster_is_given(tmp_path):
    p = write_ledger(tmp_path / REVIEW_LEDGER, [row(), row(annotator="a1_pass3")])
    assert len(read_ledger(p, SCHEMA, ["a1", "a1_pass3"])) == 2
    with pytest.raises(ValueError, match="a1_pass3.*not in the roster"):
        read_ledger(p, SCHEMA, annotators=["a1", "a2"])


# ------------------------------------------------------------------------- sign-off: the row

def test_a_sign_off_writes_one_row_per_clip_with_the_convention_stamp(ledger, conv):
    res = sign(ledger, conv, ["kq", "ka"])
    led = rows_of(ledger)
    assert led["clip_key"].tolist() == ["kq", "ka"]
    assert set(led["annotator"]) == {"a1"} and set(led["classes"]) == {"pulse|sine"}
    assert set(led["reviewed_utc"]) == {"2026-11-01T12:00:00+00:00"}
    assert set(led["convention_version"]) == {"v1"}
    assert set(led["convention_sha256"]) == {hashlib.sha256(conv.read_bytes()).hexdigest()}
    assert res.created and res.path == ledger and len(res.rows) == 2


def test_the_ledger_is_written_with_lf_line_endings(ledger, conv):
    sign(ledger, conv, ["kq"])
    data = ledger.read_bytes()
    assert b"\r\n" not in data and data.count(b"\n") == 2


def test_classes_default_to_the_schema_and_are_stored_deduplicated_in_schema_order(ledger, conv):
    sign(ledger, conv, ["kq"])
    sign(ledger, conv, ["ka"], classes="sine,pulse,pulse")
    sign(ledger, conv, ["kz"], classes=["sine"])
    assert rows_of(ledger)["classes"].tolist() == ["pulse|sine", "pulse|sine", "sine"]


def test_the_default_classes_follow_a_three_class_schema(ledger, conv):
    schema = LabelSchema.from_config([
        {"name": n, "kind": "point", "hotkey": h, "span_s": 0.1, "colour": "#000"}
        for n, h in (("pulse", "P"), ("sine", "S"), ("click", "C"))])
    sign(ledger, conv, ["kq"], schema=schema)
    assert read_ledger(ledger, schema, ROSTER)["classes"].tolist() == ["pulse|sine|click"]


def test_with_no_convention_configured_the_stamps_are_empty(ledger):
    sign(ledger, None, ["kq"], version=None)
    led = rows_of(ledger)
    assert led["convention_version"].tolist() == [""]
    assert led["convention_sha256"].tolist() == [""]


def test_a_hand_added_column_survives_the_next_sign_off(ledger, conv):
    sign(ledger, conv, ["kq"])
    led = pd.read_csv(ledger, dtype=str, keep_default_na=False).assign(note="edge unclear")
    led.to_csv(ledger, index=False)
    sign(ledger, conv, ["ka"])
    after = rows_of(ledger)
    assert after.columns.tolist() == [*REVIEW_COLUMNS, "note"]
    assert after["note"].tolist() == ["edge unclear", ""]


def test_the_counts_restrict_to_the_queue_and_count_people(ledger, conv):
    write_ledger(ledger.parent.mkdir(parents=True) or ledger,
                 [row(clip_key="gone", annotator="a2",
                      convention_sha256=hashlib.sha256(conv.read_bytes()).hexdigest())])
    sign(ledger, conv, ["kq", "ka"], annotator="a2")
    res = sign(ledger, conv, ["kq"], annotator="a1")
    assert (res.n_mine, res.n_assigned, res.n_any, res.n_queue, res.n_double) == (1, 5, 2, 5, 1)
    assert not res.created
    assert any("1 carry sign-offs from two or more people" in s for s in res.lines())


# -------------------------------------------------------------------- sign-off: the refusals

def test_a_second_sign_off_by_the_same_annotator_is_refused_and_the_first_is_kept(ledger, conv):
    """A repeat sign-off by one annotator is refused and the first row is kept."""
    sign(ledger, conv, ["kq"], classes="pulse,sine")
    before = ledger.read_bytes()
    with pytest.raises(SignOffRefused, match="already carry a sign-off by 'a1'"):
        sign(ledger, conv, ["ka", "kq"], classes="pulse")
    assert ledger.read_bytes() == before


def test_a_second_annotator_may_sign_off_the_same_clip(ledger, conv):
    sign(ledger, conv, ["kq"], annotator="a1")
    sign(ledger, conv, ["kq"], annotator="a2")
    assert count_double_annotated(rows_of(ledger)) == 1


def test_a_wrong_convention_version_is_refused_before_anything_is_written(ledger, conv):
    with pytest.raises(SignOffRefused, match="'v0' does not match.*declares 'v1'"):
        sign(ledger, conv, ["kq"], version="v0")
    assert not ledger.exists()


@pytest.mark.parametrize("version", [None, "", "  "])
def test_a_missing_version_is_refused_when_a_convention_is_configured(ledger, conv, version):
    with pytest.raises(SignOffRefused, match="version you\\s+marked under is required"):
        sign(ledger, conv, ["kq"], version=version)
    assert not ledger.exists()


def test_a_version_given_with_no_convention_configured_is_refused(ledger):
    with pytest.raises(SignOffRefused, match="no convention is configured"):
        sign(ledger, None, ["kq"], version="v1")
    assert not ledger.exists()


def test_a_crlf_convention_is_refused_and_the_ledger_is_unchanged(ledger, conv, tmp_path):
    sign(ledger, conv, ["kq"])
    before = ledger.read_bytes()
    crlf = tmp_path / "crlf.md"
    crlf.write_bytes(conv.read_bytes().replace(b"\n", b"\r\n"))
    with pytest.raises(SignOffRefused, match="Windows line endings.*Nothing was written"):
        sign(ledger, crlf, ["ka"])
    assert ledger.read_bytes() == before


def test_a_missing_convention_file_is_refused(ledger, tmp_path):
    with pytest.raises(SignOffRefused, match="cannot read"):
        sign(ledger, tmp_path / "absent.md", ["kq"])
    assert not ledger.exists()


def test_a_clip_never_assigned_to_the_annotator_is_refused(ledger, conv):
    assigned = assigned_clip_keys(QUEUE, "a2", "prefix:2", "a1")
    assert assigned == ["kq", "ka"]
    sign(ledger, conv, ["kq", "ka"], annotator="a2", assigned=assigned)
    with pytest.raises(SignOffRefused, match="never assigned to annotator 'a2'"):
        sign(ledger, conv, ["kz"], annotator="a2", assigned=assigned)
    assert rows_of(ledger)["clip_key"].tolist() == ["kq", "ka"]


def test_one_unknown_key_in_a_batch_writes_nothing(ledger, conv):
    with pytest.raises(SignOffRefused, match="in no row of the queue"):
        sign(ledger, conv, ["kq", "ka", "typo"])
    assert not ledger.exists()


def test_the_same_clip_twice_in_one_call_is_refused(ledger, conv):
    with pytest.raises(SignOffRefused, match="given twice"):
        sign(ledger, conv, ["kq", "kq"])
    assert not ledger.exists()


def test_no_clip_at_all_is_refused(ledger, conv):
    with pytest.raises(SignOffRefused, match="no clip"):
        sign(ledger, conv, [])


@pytest.mark.parametrize("classes", ["quiver", "pulse,Pulse", "", " , "])
def test_a_class_outside_the_schema_is_refused(ledger, conv, classes):
    with pytest.raises(SignOffRefused, match="non-empty subset"):
        sign(ledger, conv, ["kq"], classes=classes)
    assert not ledger.exists()


@pytest.mark.parametrize("who, why", [("   ", "blank"), ("a 1", "whitespace"),
                                      ("../a1", "path separator"), (".a1", "dot")])
def test_an_annotator_id_that_cannot_name_a_row_and_a_folder_is_refused(ledger, conv, who, why):
    with pytest.raises(SignOffRefused, match=why):
        sign(ledger, conv, ["kq"], annotator=who)
    assert not ledger.exists()


def test_an_annotator_outside_a_given_roster_is_refused(ledger, conv):
    with pytest.raises(SignOffRefused, match="unknown annotator 'a3'"):
        sign(ledger, conv, ["kq"], annotator="a3", annotators=["a1", "a2"])
    sign(ledger, conv, ["kq"], annotator="a2", annotators=["a1", "a2"])


def test_a_clip_signed_under_another_convention_cannot_gain_a_second_record(ledger, conv):
    """A clip signed off under one convention cannot be signed off under another."""
    sign(ledger, conv, ["kq"], annotator="a1")
    conv.write_bytes(b"CONVENTION VERSION: `v2`.\nMark the onset.\n")
    with pytest.raises(SignOffRefused, match="under a different convention"):
        sign(ledger, conv, ["kq"], annotator="a2", version="v2")
    sign(ledger, conv, ["ka"], annotator="a2", version="v2")
    assert rows_of(ledger)["clip_key"].tolist() == ["kq", "ka"]


def test_a_clip_signed_under_the_same_version_but_other_bytes_is_refused(ledger, conv):
    """A clip signed off under the same version but different convention bytes is refused."""
    sign(ledger, conv, ["kq"], annotator="a1")
    conv.write_bytes(b"CONVENTION VERSION: `v1`.\nMark the onset instead.\n")
    with pytest.raises(SignOffRefused, match="under a different convention"):
        sign(ledger, conv, ["kq"], annotator="a2")


def test_an_unreadable_ledger_stops_the_sign_off_and_is_left_as_it_is(ledger, conv):
    ledger.parent.mkdir(parents=True)
    write_ledger(ledger, [row(), row()])
    before = ledger.read_bytes()
    with pytest.raises(ValueError, match="repeat a"):
        sign(ledger, conv, ["ka"])
    assert ledger.read_bytes() == before


# ---------------------------------------------------------------- double annotation, own rows

def test_double_annotation_counts_people_not_ids():
    led = pd.DataFrame({"clip_key": ["k1", "k1", "k2"], "annotator": ["a1", "a1_pass2", "a1"]})
    assert count_double_annotated(led) == 1
    assert count_double_annotated(led, person_of={"a1_pass2": "a1"}) == 0
    led2 = pd.DataFrame({"clip_key": ["k1", "k1"], "annotator": ["a1", "a2"]})
    assert count_double_annotated(led2, person_of={"a1_pass2": "a1"}) == 1
    assert count_double_annotated(None) == 0
    assert count_double_annotated(led.iloc[:0]) == 0


HEADER = b"clip_key,annotator,classes,reviewed_utc,convention_version,convention_sha256\n"


def test_own_rows_are_this_annotators_rows_byte_for_byte(tmp_path):
    led = tmp_path / REVIEW_LEDGER
    a1 = [b"gA,a1,pulse|sine,2026-11-01T00:00:00+00:00,v," + SHA0.encode() + b"\n",
          b'gB,a1,"pulse|sine",2026-11-01T00:01:00+00:00,v,' + SHA0.encode() + b"\n"]
    a1p2 = [b"gA,a1_pass2,pulse|sine,2026-11-02T00:00:00+00:00,v," + SHA0.encode() + b"\n"]
    led.write_bytes(HEADER + a1[0] + a1p2[0] + a1[1])
    assert own_ledger_rows(led, "a1") == HEADER + b"".join(a1)
    assert own_ledger_rows(led, "a1_pass2") == HEADER + b"".join(a1p2)
    assert own_ledger_rows(led, "a2") is None


def test_own_rows_keep_crlf_and_skip_a_blank_line(tmp_path):
    led = tmp_path / REVIEW_LEDGER
    led.write_bytes(b"clip_key,annotator\r\ngA,a1\r\n\r\ngB,a2\r\n")
    assert own_ledger_rows(led, "a1") == b"clip_key,annotator\r\ngA,a1\r\n"


def test_own_rows_refuse_a_row_that_spans_two_lines(tmp_path):
    led = tmp_path / REVIEW_LEDGER
    led.write_bytes(b"clip_key,annotator,classes\ngA,a2,\"pulse\nsine\"\n")
    with pytest.raises(ValueError, match="does not parse on its own line"):
        own_ledger_rows(led, "a2")


@pytest.mark.parametrize("data, why", [(b"", "empty"),
                                       (b"clip_key,who\ngA,a1\n", "no `annotator`")])
def test_own_rows_refuse_a_ledger_they_cannot_split(tmp_path, data, why):
    led = tmp_path / REVIEW_LEDGER
    led.write_bytes(data)
    with pytest.raises(ValueError, match=why):
        own_ledger_rows(led, "a1")


def test_own_rows_of_a_written_ledger_read_back_as_a_valid_ledger(ledger, conv, tmp_path):
    sign(ledger, conv, ["kq", "ka"], annotator="a1")
    sign(ledger, conv, ["kq"], annotator="a2")
    mine = tmp_path / "mine.csv"
    mine.write_bytes(own_ledger_rows(ledger, "a2"))
    back = read_ledger(mine, SCHEMA, ROSTER)
    assert back["clip_key"].tolist() == ["kq"] and back["annotator"].tolist() == ["a2"]


# ------------------------------------------------------------------- sign-off: concurrent writers

def test_concurrent_sign_offs_of_different_clips_all_keep_their_rows(tmp_path):
    keys = [f"k{i:02d}" for i in range(40)]
    ledger = tmp_path / "annotations" / REVIEW_LEDGER
    folder = annotations(ledger, "a1", keys)
    done, failed = [], []

    def one(k):
        try:
            sign_off(ledger, "a1", [k], schema=SCHEMA, annotators=ROSTER, queue_keys=keys,
                     assigned=keys, annotator_dir=folder, clip_rate={k: FS},
                     duplicate_warn_ms=5.0)
            done.append(k)
        except Exception as exc:          # recorded, so the assertion below names it
            failed.append(repr(exc))

    threads = [threading.Thread(target=one, args=(k,)) for k in keys]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert failed == [] and sorted(done) == keys
    assert sorted(rows_of(ledger)["clip_key"]) == keys
    assert not list(ledger.parent.glob("*.tmp"))


def test_the_same_clip_signed_twice_at_once_is_recorded_exactly_once(ledger, conv):
    annotations(ledger, "a1")
    results = []

    def one():
        try:
            sign(ledger, conv, ["kq"])
            results.append("ok")
        except SignOffRefused as exc:
            results.append("already" if "already carry a sign-off" in str(exc) else repr(exc))

    threads = [threading.Thread(target=one) for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == ["already"] * 11 + ["ok"]
    assert rows_of(ledger)["clip_key"].tolist() == ["kq"]


def test_the_ledger_lock_excludes_another_process(tmp_path):
    target = tmp_path / REVIEW_LEDGER
    held = tmp_path / "held"
    code = ("import sys, time, pathlib\n"
            "from drosomark._io import file_lock\n"
            "with file_lock(sys.argv[1]):\n"
            "    pathlib.Path(sys.argv[2]).write_text('x')\n"
            "    time.sleep(3)\n")
    proc = subprocess.Popen([sys.executable, "-c", code, str(target), str(held)])
    try:
        deadline = time.monotonic() + 20
        while not held.exists():
            assert time.monotonic() < deadline, "the child never took the lock"
            time.sleep(0.01)
        with pytest.raises(TimeoutError, match="stayed locked"):
            with file_lock(target, timeout_s=0.2):
                pass
    finally:
        proc.wait(timeout=20)
    with file_lock(target, timeout_s=1.0):        # released when the holder exits
        pass


# ------------------------------------------------------- sign-off: the annotation files are read

def test_a_clip_with_no_marks_file_is_signed_off_as_examined_and_empty(ledger, conv):
    folder = annotations(ledger, "a1", keys=["kq"])
    res = sign_off(ledger, "a1", ["kq", "ka"], schema=SCHEMA, annotators=ROSTER, queue_keys=QUEUE,
                   assigned=QUEUE, annotator_dir=folder, clip_rate=lambda _k: FS,
                   duplicate_warn_ms=5.0, convention_version="v1", convention_path=conv)
    made = folder / "ka_annotations.csv"
    assert made.read_text() == HEADER_ROW
    assert res.emptied == ("ka",) and "every class examined, none present" in " ".join(res.lines())
    led = rows_of(ledger)
    assert led.set_index("clip_key").loc["ka", "annotation_sha256"] == \
        hashlib.sha256(HEADER_ROW.encode()).hexdigest()


def test_a_refused_sign_off_writes_no_empty_marks_file(ledger, conv):
    folder = annotations(ledger, "a1", keys=["kq"], body="pulse,0.1,0.1,-1\n")
    with pytest.raises(SignOffRefused, match="machine-seeded"):
        sign_off(ledger, "a1", ["ka", "kq"], schema=SCHEMA, annotators=ROSTER, queue_keys=QUEUE,
                 assigned=QUEUE, annotator_dir=folder, clip_rate=lambda _k: FS,
                 duplicate_warn_ms=5.0, convention_version="v1", convention_path=conv)
    assert not (folder / "ka_annotations.csv").exists() and not ledger.exists()


@pytest.mark.parametrize("body, why", [("pulse,0.1,0.1,-1\n", "machine-seeded"),
                                       ("Pulse,0.1,0.1,0\n", "not in"),
                                       ("pulse,0.1,0.2,0\n", "differs from its start"),
                                       ("pulse,0.1,0.1,1.5\n", "not a whole channel")])
def test_a_file_the_scoring_reader_refuses_is_refused_at_sign_off(ledger, conv, body, why):
    annotations(ledger, "a1", keys=["kq"], body=body)
    with pytest.raises(SignOffRefused, match=f"cannot be read as an annotation.*{why}"):
        sign(ledger, conv, ["kq"])
    assert not ledger.exists()


def test_a_channel_past_the_clips_count_is_refused_when_the_count_is_known(ledger, conv):
    annotations(ledger, "a1", keys=["kq"], body="pulse,0.1,0.1,4\n")
    with pytest.raises(SignOffRefused, match="carries channel 4, but the clip has 4"):
        sign(ledger, conv, ["kq"], clip_channels={"kq": 4})
    sign(ledger, conv, ["kq"], clip_channels={"kq": 5})


@pytest.mark.parametrize("fs, gap, refused", [(10_000, 49, True), (10_000, 50, False),
                                              (44_100, 220, True), (44_100, 221, False)])
def test_two_point_marks_closer_than_the_warning_are_refused(ledger, conv, fs, gap, refused):
    """Point marks closer than the duplicate warning are refused, counted in whole samples."""
    a, b = 1000, 1000 + gap
    annotations(ledger, "a1", keys=["kq"],
                body=f"pulse,{a / fs!r},{a / fs!r},0\npulse,{b / fs!r},{b / fs!r},3\n")
    if refused:
        with pytest.raises(SignOffRefused, match="1 pair\\(s\\) of pulse marks closer than 5 ms"):
            sign(ledger, conv, ["kq"], clip_rate={"kq": fs})
        assert not ledger.exists()
    else:
        sign(ledger, conv, ["kq"], clip_rate={"kq": fs})
        assert rows_of(ledger)["clip_key"].tolist() == ["kq"]


def test_a_close_pair_in_a_class_the_pass_does_not_cover_is_not_refused(ledger, conv):
    annotations(ledger, "a1", keys=["kq"], body="pulse,0.1,0.1,0\npulse,0.1001,0.1001,0\n")
    sign(ledger, conv, ["kq"], classes="sine")
    assert rows_of(ledger)["classes"].tolist() == ["sine"]


def test_one_bad_file_in_a_batch_writes_nothing(ledger, conv):
    annotations(ledger, "a1", keys=["kq"])
    annotations(ledger, "a1", keys=["ka"], body="pulse,0.1,0.1,-1\n")
    with pytest.raises(SignOffRefused):
        sign(ledger, conv, ["kq", "ka"])
    assert not ledger.exists()


def test_a_clip_with_no_known_rate_is_refused(ledger, conv):
    annotations(ledger, "a1", keys=["kq"], body="pulse,0.1,0.1,0\n")
    with pytest.raises(SignOffRefused, match="no sample rate is known for clip kq"):
        sign(ledger, conv, ["kq"], clip_rate={})


# --------------------------------------------------- sign-off: roster and convention when reading

def test_with_a_convention_configured_an_unstamped_row_already_there_is_refused(ledger, conv):
    ledger.parent.mkdir(parents=True)
    write_ledger(ledger, [row(clip_key="kz", convention_version="", convention_sha256="")])
    before = ledger.read_bytes()
    with pytest.raises(SignOffRefused, match="no convention stamp"):
        sign(ledger, conv, ["kq"])
    assert ledger.read_bytes() == before


@pytest.mark.parametrize("roster, err", [(None, "roster must be a list"), ([], "empty"),
                                         ("a1", "roster must be a list")])
def test_a_sign_off_needs_a_roster(ledger, conv, roster, err):
    with pytest.raises(SignOffRefused, match=err):
        sign(ledger, conv, ["kq"], annotators=roster)
    assert not ledger.exists()


def test_reading_a_ledger_needs_a_roster(tmp_path):
    p = write_ledger(tmp_path / REVIEW_LEDGER, [row()])
    with pytest.raises(TypeError):
        read_ledger(p, SCHEMA)
    with pytest.raises(ValueError, match="empty"):
        read_ledger(p, SCHEMA, [])


def test_an_unrostered_row_already_in_the_ledger_stops_the_sign_off(ledger, conv):
    ledger.parent.mkdir(parents=True)
    sha = hashlib.sha256(conv.read_bytes()).hexdigest()
    write_ledger(ledger, [row(clip_key="kz", annotator="a9", convention_sha256=sha)])
    before = ledger.read_bytes()
    with pytest.raises(SignOffRefused, match="'a9'.*not in the roster"):
        sign(ledger, conv, ["kq"])
    assert ledger.read_bytes() == before


def test_a_claimed_version_must_equal_the_declared_one_not_prefix_it(ledger, tmp_path):
    conv10 = tmp_path / "c10.md"
    conv10.write_bytes(b"CONVENTION VERSION: `v10`.\n")
    with pytest.raises(SignOffRefused, match="'v1' does not match.*declares 'v10'"):
        sign(ledger, conv10, ["kq"], version="v1")
    sign(ledger, conv10, ["kq"], version="v10")


def test_a_whitespace_only_time_is_refused(tmp_path):
    p = write_ledger(tmp_path / REVIEW_LEDGER, [row(reviewed_utc="   ")])
    with pytest.raises(ValueError, match="empty `reviewed_utc`"):
        read_ledger(p, SCHEMA, ROSTER)


def test_explicit_classes_are_stored_in_schema_order_not_alphabetical_or_given(ledger, conv):
    schema = LabelSchema.from_config([
        {"name": n, "kind": k, "hotkey": h, "span_s": 0.1, "colour": "#000"}
        for n, k, h in (("zeta", "point", "Z"), ("alpha", "interval", "A"),
                        ("mid", "point", "M"))])
    sign(ledger, conv, ["kq"], schema=schema, classes="mid,alpha,zeta")
    assert read_ledger(ledger, schema, ROSTER)["classes"].tolist() == ["zeta|alpha|mid"]


def test_lf_line_endings_hold_on_a_platform_whose_default_is_crlf(ledger, conv, monkeypatch):
    monkeypatch.setattr(os, "linesep", "\r\n")
    sign(ledger, conv, ["kq"])
    sign(ledger, conv, ["ka"])
    data = ledger.read_bytes()
    assert b"\r" not in data and data.count(b"\n") == 3


def test_the_counts_count_one_persons_two_ids_once_and_count_my_own_clips(ledger, conv):
    roster = ["a1", "a1_pass2", "a2"]
    sign(ledger, conv, ["kq"], annotator="a1", annotators=roster)
    res = sign(ledger, conv, ["kq"], annotator="a1_pass2", annotators=roster)
    assert res.n_double == 1
    res = sign(ledger, conv, ["ka"], annotator="a1_pass2", annotators=roster,
               person_of={"a1_pass2": "a1"})
    assert res.n_double == 0
    assigned = assigned_clip_keys(QUEUE, "a2", "prefix:3", "a1")
    res = sign(ledger, conv, ["kq", "kz"], annotator="a2", annotators=roster, assigned=assigned,
               person_of={"a1_pass2": "a1"})
    assert (res.n_mine, res.n_assigned, res.n_double) == (2, 3, 1)


# ------------------------------------------------------------- the config-driven entry point

def _project(tmp_path, conv, text):
    cfg_file = tmp_path / "project.yaml"
    cfg_file.write_text(f"convention: {{path: {conv.name}}}\n" + text, encoding="utf-8")
    pd.DataFrame({"order": range(1, len(QUEUE) + 1), "clip_key": QUEUE}).to_csv(
        tmp_path / "queue.csv", index=False)
    return load_config(cfg_file)


def test_the_config_entry_point_derives_the_assignment_from_the_queue(ledger, conv, tmp_path):
    cfg = _project(tmp_path, conv, "assignment: {annotators: [a1, a2, a2b], "
                   "rule: 'prefix:2', coverage_annotator: a1, person_of: {a2b: a2}}\n")
    folder = annotations(ledger, "a2")

    def go(keys, who="a2", folder=folder):
        return sign_off_from_config(cfg, ledger, who, keys, queue_path=tmp_path / "queue.csv",
                                    clip_set=QUEUE, annotator_dir=folder,
                                    clip_rate=lambda _k: FS, convention_version="v1")

    res = go(["kq", "ka"])
    assert (res.n_mine, res.n_assigned, res.n_queue) == (2, 2, 5)
    with pytest.raises(SignOffRefused, match="never assigned to annotator 'a2'"):
        go(["kz"])
    with pytest.raises(SignOffRefused, match="unknown annotator 'a3'"):
        go(["kq"], who="a3", folder=annotations(ledger, "a3"))
    res = go(["kq"], who="a2b", folder=annotations(ledger, "a2b"))
    assert res.n_double == 0                       # a2b is a second pass of a2
    assert read_ledger_from_config(cfg, ledger)["annotator"].tolist() == ["a2", "a2", "a2b"]


def test_the_config_entry_point_refuses_a_queue_naming_other_clips(ledger, conv, tmp_path):
    cfg = _project(tmp_path, conv, "assignment: {annotators: [a1]}\n")
    folder = annotations(ledger, "a1")
    with pytest.raises(SignOffRefused, match="name different clips.*e.g. kb has no clip"):
        sign_off_from_config(cfg, ledger, "a1", ["kq"], queue_path=tmp_path / "queue.csv",
                             clip_set=QUEUE[:-1], annotator_dir=folder, clip_rate=lambda _k: FS,
                             convention_version="v1")
    assert not ledger.exists()


def test_the_config_entry_point_refuses_when_no_roster_is_configured(ledger, conv, tmp_path):
    cfg = _project(tmp_path, conv, "")
    with pytest.raises(SignOffRefused, match="roster is empty"):
        sign_off_from_config(cfg, ledger, "a1", ["kq"], queue_path=tmp_path / "queue.csv",
                             clip_set=QUEUE, annotator_dir=annotations(ledger, "a1"),
                             clip_rate=lambda _k: FS, convention_version="v1")


def test_reading_through_the_config_requires_a_stamp_when_a_convention_is_set(ledger, conv,
                                                                              tmp_path):
    cfg = _project(tmp_path, conv, "assignment: {annotators: [a1]}\n")
    ledger.parent.mkdir(parents=True)
    write_ledger(ledger, [row(convention_version="", convention_sha256="")])
    with pytest.raises(ValueError, match="no convention stamp"):
        read_ledger_from_config(cfg, ledger)


def test_a_file_held_open_elsewhere_is_replaced_once_it_is_free(tmp_path, monkeypatch):
    """On Windows, os.replace fails while another program holds the file; the rename waits a
    little and goes through once the file is free."""
    import os

    from drosomark import _io
    calls = []
    real = os.replace
    src, dest = tmp_path / "new.tmp", tmp_path / "decisions.csv"
    src.write_text("x\n")

    def busy(a, b):
        calls.append(b)
        if len(calls) < 3:
            raise PermissionError("in use")
        return real(a, b)
    monkeypatch.setattr(_io.os, "replace", busy)
    monkeypatch.setattr(_io, "REPLACE_WAIT_S", 0.0)
    monkeypatch.setattr(_io.os, "name", "nt")
    _io._replace(str(src), dest)
    monkeypatch.undo()
    assert dest.read_text() == "x\n" and len(calls) == 3


def test_a_file_that_stays_held_says_which_file_to_close(tmp_path, monkeypatch):
    """On Windows, a file still held after the wait is refused with a message naming it, and the
    PermissionError is kept as the cause."""
    from drosomark import _io

    def busy(a, b):
        raise PermissionError("in use")
    dest = tmp_path / "decisions.csv"
    monkeypatch.setattr(_io.os, "replace", busy)
    monkeypatch.setattr(_io, "REPLACE_WAIT_S", 0.0)
    monkeypatch.setattr(_io.os, "name", "nt")
    with pytest.raises(PermissionError, match="Close any program that has decisions.csv open") \
            as caught:
        _io._replace(str(tmp_path / "new.tmp"), dest)
    monkeypatch.undo()
    assert isinstance(caught.value.__cause__, PermissionError)


def test_a_refused_replace_leaves_no_temporary_file(tmp_path, monkeypatch):
    from drosomark import _io

    def busy(a, b):
        raise PermissionError("in use")
    monkeypatch.setattr(_io.os, "replace", busy)
    monkeypatch.setattr(_io, "REPLACE_WAIT_S", 0.0)
    # On Windows the refusal is reworded to say which file to close.
    with pytest.raises(PermissionError, match="in use|another program has it open"):
        _io.atomic_text("x\n", tmp_path / "decisions.csv")
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------------------ sign-off: the marks it vouches for

def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_row_records_the_sha256_of_the_marks_it_signed(ledger, conv):
    folder = annotations(ledger, "a1", keys=["kq"], body="pulse,0.1,0.1,0\n")
    sign(ledger, conv, ["kq"])
    led = rows_of(ledger)
    assert list(led.columns) == list(REVIEW_COLUMNS)
    assert led["annotation_sha256"].iloc[0] == _sha(folder / "kq_annotations.csv")
    assert signed_state(led, folder, "kq", "a1") == CURRENT
    assert signed_state(led, folder, "kq", "a2") is None


def test_an_edit_after_sign_off_reads_as_changed_and_signing_again_replaces_the_row(ledger, conv):
    folder = annotations(ledger, "a1", keys=["kq", "ka"])
    sign(ledger, conv, ["kq", "ka"])
    f = folder / "kq_annotations.csv"
    f.write_text(HEADER_ROW + "pulse,0.2,0.2,0\n")
    assert signed_state(rows_of(ledger), folder, "kq", "a1") == CHANGED
    assert signed_state(rows_of(ledger), folder, "ka", "a1") == CURRENT
    res = sign(ledger, conv, ["kq"])
    assert res.resigned == ("kq",) and "changed since their sign-off" in " ".join(res.lines())
    led = rows_of(ledger)
    assert sorted(led["clip_key"]) == ["ka", "kq"]
    assert led.set_index("clip_key").loc["kq", "annotation_sha256"] == _sha(f)
    assert signed_state(led, folder, "kq", "a1") == CURRENT


def test_a_deleted_marks_file_reads_as_changed(ledger, conv):
    folder = annotations(ledger, "a1", keys=["kq"])
    sign(ledger, conv, ["kq"])
    (folder / "kq_annotations.csv").unlink()
    assert signed_state(rows_of(ledger), folder, "kq", "a1") == CHANGED


def test_signing_unchanged_marks_again_for_more_classes_replaces_the_row(ledger, conv):
    annotations(ledger, "a1", keys=["kq"])
    sign(ledger, conv, ["kq"], classes="pulse")
    with pytest.raises(SignOffRefused, match="these very marks and classes"):
        sign(ledger, conv, ["kq"], classes="pulse")
    res = sign(ledger, conv, ["kq"], classes="pulse,sine")
    assert res.resigned == ("kq",)
    assert rows_of(ledger)["classes"].tolist() == ["pulse|sine"]


def test_a_ledger_without_the_hash_column_reads_as_unverified_and_gains_it(ledger, conv):
    ledger.parent.mkdir(parents=True)
    old = [c for c in REVIEW_COLUMNS if c != "annotation_sha256"]
    write_ledger(ledger, [row(clip_key="kz", convention_sha256=_sha(conv))], columns=old)
    folder = annotations(ledger, "a1", keys=["kz", "kq"])
    led = rows_of(ledger)
    assert led["annotation_sha256"].tolist() == [""]
    assert signed_state(led, folder, "kz", "a1") == UNVERIFIED
    sign(ledger, conv, ["kq"])
    header = ledger.read_text().splitlines()[0].split(",")
    assert header == list(REVIEW_COLUMNS)
    after = rows_of(ledger).set_index("clip_key")
    assert after.loc["kz", "annotation_sha256"] == "" and len(after.loc["kq", "annotation_sha256"])
    res = sign(ledger, conv, ["kz"])                  # an unverified row may be signed again
    assert res.resigned == ("kz",)
    assert signed_state(rows_of(ledger), folder, "kz", "a1") == CURRENT


@pytest.mark.parametrize("sha", ["x" * 64, "A" * 64, "0" * 63])
def test_an_annotation_sha_that_is_not_64_lowercase_hex_is_refused(tmp_path, sha):
    p = write_ledger(tmp_path / REVIEW_LEDGER, [row(annotation_sha256=sha)])
    with pytest.raises(ValueError, match="annotation_sha256"):
        read_ledger(p, SCHEMA, ROSTER)


@pytest.mark.parametrize("body, samples, why", [
    ("pulse,0.00005,0.00005,0\n", None, "not on the sample grid"),
    ("sine,0.10005,0.2,0\n", None, "not on the sample grid"),
    ("pulse,1.0,1.0,0\n", FS, "outside the clip"),
    ("sine,0.5,1.5,0\n", FS, "runs outside the clip"),
])
def test_a_mark_off_the_grid_or_outside_the_clip_is_refused(ledger, conv, body, samples, why):
    annotations(ledger, "a1", keys=["kq"], body=body)
    kw = {} if samples is None else {"clip_samples": lambda _k: samples}
    with pytest.raises(SignOffRefused, match=f"cannot be read as an annotation.*{why}"):
        sign(ledger, conv, ["kq"], **kw)
    assert not ledger.exists()


def test_a_mark_on_the_last_sample_signs_off(ledger, conv):
    annotations(ledger, "a1", keys=["kq"], body=f"pulse,{(FS - 1) / FS},{(FS - 1) / FS},0\n"
                                                "sine,0.0,1.0,0\n")
    sign(ledger, conv, ["kq"], clip_samples=lambda _k: FS)


def test_the_marks_file_stays_locked_from_its_check_to_the_ledger_write(ledger, conv,
                                                                        monkeypatch):
    from drosomark.protocol import ledger as lg
    from drosomark.protocol import marks as mk
    folder = annotations(ledger, "a1", keys=["kq"])
    f = folder / "kq_annotations.csv"
    checked = f.read_bytes()
    real = lg.read_ledger
    other = {}

    def edit_meanwhile(*a, **kw):
        m = mk.Marks(fs=FS, schema=SCHEMA, n_channels=2, points={"pulse": [(500, 0)]})
        t = threading.Thread(target=lambda: other.setdefault("fp", mk.write_marks(m, f)))
        t.start()
        t.join(timeout=0.5)
        other["blocked"] = t.is_alive()
        other["thread"] = t
        return real(*a, **kw)

    monkeypatch.setattr(lg, "read_ledger", edit_meanwhile)
    sign(ledger, conv, ["kq"])
    other["thread"].join(timeout=10)
    assert other["blocked"], "another writer changed the marks between the check and the row"
    led = real(ledger, SCHEMA, ROSTER)
    assert led["annotation_sha256"].iloc[0] == hashlib.sha256(checked).hexdigest()
    assert signed_state(led, folder, "kq", "a1") == CHANGED


# ------------------------------------------------------------------ the audio and the lock

def _direct(ledger, conv, keys, folder, **kw):
    args = dict(schema=SCHEMA, annotators=ROSTER, queue_keys=keys, assigned=keys,
                annotator_dir=folder, clip_rate=lambda _k: FS, duplicate_warn_ms=5.0,
                convention_version="v1", convention_path=conv, utc=WHEN)
    args.update(kw)
    return sign_off(ledger, "a1", keys, **args)


def test_a_sign_off_records_the_audio_its_marks_were_made_on(ledger, conv):
    annotations(ledger, "a1", keys=["kq"])
    sign(ledger, conv, ["kq"], clip_samples=lambda _k: 2 * FS,
         clip_sha256=lambda _k: "ab" * 32)
    r = rows_of(ledger).iloc[0]
    assert (r["clip_sha256"], r["samplerate"], r["n_samples"]) == ("ab" * 32, str(FS),
                                                                   str(2 * FS))


@pytest.mark.parametrize("col, cell", [("clip_sha256", "xyz"), ("samplerate", "0"),
                                       ("n_samples", "1.5")])
def test_a_ledger_with_a_bad_audio_cell_is_refused(tmp_path, col, cell):
    p = write_ledger(tmp_path / REVIEW_LEDGER, [row(**{col: cell})])
    with pytest.raises(ValueError, match=col):
        read_ledger(p, SCHEMA, ROSTER)


def test_a_clip_with_no_marks_file_and_no_known_rate_is_refused(ledger, conv):
    folder = ledger.parent / "a1"
    with pytest.raises(SignOffRefused, match="no sample rate is known for clip kn"):
        _direct(ledger, conv, ["kn"], folder, clip_rate={})
    assert not ledger.exists() and not (folder / "kn_annotations.csv").exists()


def test_a_marks_file_other_than_the_one_shown_is_refused(ledger, conv):
    folder = annotations(ledger, "a1", keys=["kq"])
    shown = mk_sha(folder / "kq_annotations.csv")
    (folder / "kq_annotations.csv").write_text(HEADER_ROW + "pulse,0.1,0.1,0\n",
                                               encoding="utf-8")
    with pytest.raises(SignOffRefused, match="other than the one shown"):
        _direct(ledger, conv, ["kq"], folder, expected_sha256={"kq": shown})
    assert not ledger.exists()
    with pytest.raises(SignOffRefused, match="other than the one shown"):
        _direct(ledger, conv, ["kn"], folder, expected_sha256={"kn": shown})
    assert not (folder / "kn_annotations.csv").exists()
    _direct(ledger, conv, ["kq"], folder,
            expected_sha256={"kq": mk_sha(folder / "kq_annotations.csv")})
    _direct(ledger, conv, ["kn"], folder, expected_sha256={"kn": None})
    assert (folder / "kn_annotations.csv").is_file()


def mk_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_failed_ledger_write_removes_the_empty_marks_files_it_wrote(ledger, conv, monkeypatch):
    from drosomark.protocol import ledger as lg
    folder = ledger.parent / "a1"

    def boom(*a, **kw):
        raise OSError("disk full")

    monkeypatch.setattr(lg, "atomic_csv", boom)
    with pytest.raises(OSError, match="disk full"):
        _direct(ledger, conv, ["kn", "ko"], folder)
    assert not ledger.exists()
    assert not [f for f in folder.glob("*_annotations.csv")]


def test_a_refused_sign_off_message_reads_as_sentences(ledger, conv):
    annotations(ledger, "a1", keys=["kq"], body="pulse,0.1,0.2,0\n")
    with pytest.raises(SignOffRefused) as e:
        sign(ledger, conv, ["kq"])
    assert ". Nothing was written." in str(e.value) and ".. " not in str(e.value)


@pytest.mark.skipif(os.name == "nt", reason="RLIMIT_NOFILE is POSIX")
def test_signing_off_many_clips_holds_few_files_open(ledger, conv):
    import resource
    keys = [f"k{i:03d}" for i in range(300)]
    folder = annotations(ledger, "a1", keys=keys)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    n_open = len(os.listdir("/dev/fd"))
    resource.setrlimit(resource.RLIMIT_NOFILE, (n_open + 40, hard))
    try:
        res = _direct(ledger, conv, keys, folder)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    assert len(res.rows) == 300


def test_a_sign_off_refused_after_the_file_checks_writes_no_empty_marks_file(ledger, conv):
    folder = annotations(ledger, "a1", keys=["kq"])
    kw = dict(queue_keys=["kq", "kb"], assigned=["kq", "kb"])
    _direct(ledger, conv, ["kq"], folder, **kw)
    with pytest.raises(SignOffRefused, match="already carry a sign-off"):
        _direct(ledger, conv, ["kq", "kb"], folder, **kw)
    assert not (folder / "kb_annotations.csv").exists()


def test_the_row_hash_is_of_the_bytes_checked_even_when_an_unlocked_edit_lands_meanwhile(
        ledger, conv, monkeypatch):
    from drosomark.protocol import ledger as lg
    folder = annotations(ledger, "a1", keys=["kq"])
    f = folder / "kq_annotations.csv"
    checked = f.read_bytes()
    real = lg.read_ledger

    def edit_meanwhile(*a, **kw):
        f.write_bytes(checked + b"pulse,0.2,0.2,0\n")      # a hand edit takes no lock
        return real(*a, **kw)

    monkeypatch.setattr(lg, "read_ledger", edit_meanwhile)
    sign(ledger, conv, ["kq"])
    assert rows_of(ledger)["annotation_sha256"].iloc[0] == hashlib.sha256(checked).hexdigest()
