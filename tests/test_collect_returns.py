"""Collecting return zips into a project: only the named annotator's work, newer work never
rolled back, and nothing written when a zip is refused."""
import zipfile

import numpy as np
import pandas as pd
import pytest
from scipy.io import wavfile

from drosomark import cli
from drosomark._io import file_lock
from drosomark.config import load_config
from drosomark.protocol.ledger import REVIEW_LEDGER
from drosomark.protocol.returns import COLLECTED_FILE, collect_return, package_return

FS = 10_000
HEADER = "clip_key,annotator,classes,reviewed_utc,convention_version,convention_sha256\n"
EMPTY = "name,start_seconds,stop_seconds,channel\n"


def project(root, keys=("k1", "k2")):
    assert cli.main(["init", str(root), "--annotators", "a1,a2"]) == 0
    for k in keys:
        wavfile.write(root / "clips" / f"{k}.wav", FS, np.zeros((FS, 2), dtype=np.float32))
    return root


def marks(n):
    return EMPTY + "".join(f"pulse,0.{i + 1},0.{i + 1},0\n" for i in range(n))


def zip_of(tmp_path, who, stamp, files, rows):
    """A return zip from `who`, packed at `stamp`, with `files` and ledger `rows`
    ((clip, time) pairs)."""
    src = tmp_path / f"src_{who}_{stamp}"
    folder = src / "annotations" / who
    folder.mkdir(parents=True)
    for name, text in files.items():
        (folder / name).write_text(text, newline="\n")
    led = src / "annotations" / REVIEW_LEDGER
    led.write_text(HEADER + "".join(f"{k},{who},pulse|sine,{t},," + "\n" for k, t in rows),
                   newline="\n")
    archive, _ = package_return(folder, led, tmp_path / "zips", who, stamp)
    return archive


def ledger(p):
    return pd.read_csv(p / "annotations" / REVIEW_LEDGER, dtype=str, keep_default_na=False)


T1, T2 = "2026-11-01T10:00:00+00:00", "2026-11-02T10:00:00+00:00"


def test_two_annotators_each_bring_their_own_marks_and_rows(tmp_path):
    p = project(tmp_path / "p")
    cfg = load_config(p / "config.yaml")
    z1 = zip_of(tmp_path, "a1", "20261101T100000Z", {"k1_annotations.csv": marks(1)},
                [("k1", T1)])
    z2 = zip_of(tmp_path, "a2", "20261101T110000Z", {"k1_annotations.csv": marks(2)},
                [("k1", T1)])
    got = [collect_return(z, p, cfg) for z in (z1, z2)]
    assert [(g.annotator, g.newer, g.files, g.rows_added) for g in got] == \
        [("a1", True, 1, 1), ("a2", True, 1, 1)]
    led = ledger(p)
    pairs = sorted(zip(led["clip_key"], led["annotator"], strict=True))
    assert pairs == [("k1", "a1"), ("k1", "a2")]
    assert (p / "annotations" / "a1" / "k1_annotations.csv").read_text() == marks(1)
    assert (p / "annotations" / "a2" / "k1_annotations.csv").read_text() == marks(2)
    rec = pd.read_csv(p / "annotations" / COLLECTED_FILE, dtype=str)
    assert dict(zip(rec["annotator"], rec["packed_utc"], strict=True)) == {
        "a1": "20261101T100000Z", "a2": "20261101T110000Z"}


def test_an_older_zip_arriving_after_a_newer_one_rolls_nothing_back(tmp_path):
    p = project(tmp_path / "p")
    cfg = load_config(p / "config.yaml")
    old = zip_of(tmp_path, "a1", "20261101T100000Z", {"k1_annotations.csv": marks(1)},
                 [("k1", T1)])
    new = zip_of(tmp_path, "a1", "20261102T100000Z",
                 {"k1_annotations.csv": marks(3), "k2_annotations.csv": marks(1)},
                 [("k1", T2), ("k2", T2)])
    assert collect_return(new, p, cfg).newer
    late = collect_return(old, p, cfg)
    assert not late.newer and late.files == 0 and late.rows_added == 0 and late.rows_kept == 1
    assert "not newer than the last return collected from a1" in late.line()
    assert (p / "annotations" / "a1" / "k1_annotations.csv").read_text() == marks(3)
    led = ledger(p)
    assert dict(zip(led["clip_key"], led["reviewed_utc"], strict=True)) == {"k1": T2, "k2": T2}
    rec = pd.read_csv(p / "annotations" / COLLECTED_FILE, dtype=str)
    assert list(rec["packed_utc"]) == ["20261102T100000Z"]


def test_a_newer_row_replaces_the_projects_older_row_for_that_clip(tmp_path):
    p = project(tmp_path / "p")
    cfg = load_config(p / "config.yaml")
    (p / "annotations" / REVIEW_LEDGER).write_text(HEADER + f"k1,a1,pulse|sine,{T1},,\n"
                                                   f"k1,a2,pulse|sine,{T1},,\n")
    z = zip_of(tmp_path, "a1", "20261102T100000Z", {"k1_annotations.csv": marks(1)},
               [("k1", T2)])
    got = collect_return(z, p, cfg)
    assert got.rows_added == 1 and got.rows_kept == 0
    led = ledger(p)
    assert len(led) == 2
    assert dict(zip(led["annotator"], led["reviewed_utc"], strict=True)) == {"a1": T2, "a2": T1}


def test_collecting_the_same_zip_twice_changes_nothing(tmp_path):
    p = project(tmp_path / "p")
    cfg = load_config(p / "config.yaml")
    z = zip_of(tmp_path, "a1", "20261101T100000Z", {"k1_annotations.csv": marks(1)},
               [("k1", T1)])
    collect_return(z, p, cfg)
    before = {f: f.read_bytes() for f in (p / "annotations").rglob("*") if f.is_file()}
    again = collect_return(z, p, cfg)
    assert not again.newer and again.rows_added == 0
    assert {f: f.read_bytes() for f in (p / "annotations").rglob("*") if f.is_file()} == before


def raw_zip(path, members):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    return path


def nothing_written(p):
    assert not (p / "annotations" / REVIEW_LEDGER).exists()
    assert not (p / "annotations" / COLLECTED_FILE).exists()
    # A folder holding only lock files holds no work.
    assert [d.name for d in (p / "annotations").iterdir()
            if not d.name.endswith(".lock")
            and not (d.is_dir() and all(f.name.endswith(".lock") for f in d.iterdir()))] == []


@pytest.mark.parametrize("members, match", [
    ({"annotations/a1/k1_annotations.csv": EMPTY, "annotations/a2/k1_annotations.csv": EMPTY},
     "not in a1's folder"),
    ({"annotations/a1/../a2/k1_annotations.csv": EMPTY}, "not in a1's folder"),
    ({"annotations/a1/k1_annotations.csv": EMPTY, "reviewed.csv": HEADER}, "not in a1's folder"),
    ({"annotations/a1/k1_annotations.csv": EMPTY,
      "reviewed_a1.csv": HEADER + f"k1,a2,pulse|sine,{T1},,\n"}, "ledger rows of \\['a2'\\]"),
    ({"annotations/a1/Clip_1_annotations.csv": "A", "annotations/a1/clip_1_annotations.csv": "B"},
     "differ only in case"),
])
def test_a_zip_holding_anything_but_its_annotators_own_work_is_refused_whole(tmp_path, members,
                                                                              match):
    p = project(tmp_path / "p")
    z = raw_zip(tmp_path / "return_a1_20261101T100000Z.zip", members)
    with pytest.raises(ValueError, match=match):
        collect_return(z, p, load_config(p / "config.yaml"))
    nothing_written(p)


@pytest.mark.parametrize("name", ["a1.zip", "return_a1.zip", "return_a1_2026-11-01.zip"])
def test_a_zip_not_named_as_pack_names_it_is_refused(tmp_path, name):
    p = project(tmp_path / "p")
    z = raw_zip(tmp_path / name, {"annotations/a1/k1_annotations.csv": EMPTY})
    with pytest.raises(ValueError, match="not named return_<annotator>_<time>.zip"):
        collect_return(z, p, load_config(p / "config.yaml"))
    nothing_written(p)


def test_a_member_that_differs_in_case_from_a_file_already_there_is_refused(tmp_path):
    p = project(tmp_path / "p")
    (p / "annotations" / "a1").mkdir()
    (p / "annotations" / "a1" / "K1_annotations.csv").write_text("mine\n")
    z = raw_zip(tmp_path / "return_a1_20261101T100000Z.zip",
                {"annotations/a1/k1_annotations.csv": EMPTY})
    with pytest.raises(ValueError, match="differ only in case"):
        collect_return(z, p, load_config(p / "config.yaml"))
    assert (p / "annotations" / "a1" / "K1_annotations.csv").read_text() == "mine\n"
    assert not (p / "annotations" / COLLECTED_FILE).exists()


def test_rows_the_ledger_reader_would_refuse_are_refused_before_any_write(tmp_path):
    p = project(tmp_path / "p")
    z = raw_zip(tmp_path / "return_a1_20261101T100000Z.zip",
                {"annotations/a1/k1_annotations.csv": EMPTY,
                 "reviewed_a1.csv": HEADER + f"k1,a1,trill,{T1},,\n"})
    with pytest.raises(ValueError, match="trill"):
        collect_return(z, p, load_config(p / "config.yaml"))
    nothing_written(p)


def test_an_annotator_outside_the_roster_is_refused(tmp_path):
    p = project(tmp_path / "p")
    z = zip_of(tmp_path, "a9", "20261101T100000Z", {"k1_annotations.csv": EMPTY}, [("k1", T1)])
    with pytest.raises(ValueError, match="not in the roster"):
        collect_return(z, p, load_config(p / "config.yaml"))
    nothing_written(p)


def test_collecting_waits_for_the_ledger_lock(tmp_path):
    p = project(tmp_path / "p")
    z = zip_of(tmp_path, "a1", "20261101T100000Z", {"k1_annotations.csv": EMPTY}, [("k1", T1)])
    with file_lock(p / "annotations" / REVIEW_LEDGER), pytest.raises(TimeoutError):
        collect_return(z, p, load_config(p / "config.yaml"))
    assert not (p / "annotations" / REVIEW_LEDGER).exists()


def test_collecting_waits_while_the_annotators_marks_are_being_written(tmp_path):
    import threading
    import time

    from drosomark.protocol.marks import folder_lock
    p = project(tmp_path / "p")
    z = zip_of(tmp_path, "a1", "20261101T100000Z", {"k1_annotations.csv": marks(1)}, [("k1", T1)])
    held, when = threading.Event(), {}

    def hold():
        with folder_lock(p / "annotations" / "a1"):
            held.set()
            time.sleep(0.5)
            when["released"] = time.monotonic()

    t = threading.Thread(target=hold)
    t.start()
    held.wait(5)
    collect_return(z, p, load_config(p / "config.yaml"))
    done = time.monotonic()
    t.join(5)
    assert done >= when["released"], "the marks were written while their folder was locked"
    assert (p / "annotations" / "a1" / "k1_annotations.csv").read_text() == marks(1)



# ---------------------------------------------------------------- pack times and hand-outs

def test_two_packs_in_one_second_get_two_names_and_neither_is_replaced(tmp_path):
    from datetime import UTC, datetime

    from drosomark.protocol.returns import new_pack_stamp
    src = tmp_path / "annotations" / "a1"
    src.mkdir(parents=True)
    (src / "k1_annotations.csv").write_text(marks(1), newline="\n")
    now = datetime(2026, 11, 1, 10, 0, 0, 123456, tzinfo=UTC)
    out = tmp_path / "zips"
    s1 = new_pack_stamp(out, "a1", now)
    z1, _ = package_return(src, tmp_path / "none.csv", out, "a1", s1)
    (src / "k1_annotations.csv").write_text(marks(2), newline="\n")
    s2 = new_pack_stamp(out, "a1", now)
    z2, _ = package_return(src, tmp_path / "none.csv", out, "a1", s2)
    assert (s1, s2) == ("20261101T100000_123456Z", "20261101T100000_123456Z-2")
    assert z1 != z2 and z1.is_file() and z2.is_file()
    with pytest.raises(ValueError, match="never replaced"):
        package_return(src, tmp_path / "none.csv", out, "a1", s1)
    p = project(tmp_path / "p")
    cfg = load_config(p / "config.yaml")
    assert collect_return(z1, p, cfg).newer and collect_return(z2, p, cfg).newer
    assert (p / "annotations" / "a1" / "k1_annotations.csv").read_text() == marks(2)
    assert not collect_return(z1, p, cfg).newer


def test_stamps_order_by_time_and_counter_across_both_formats():
    from drosomark.protocol.returns import stamp_order
    seq = ["20261101T100000Z", "20261101T100000_000001Z", "20261101T100000_000001Z-2",
           "20261101T100000_000001Z-10", "20261101T100001Z"]
    assert sorted(seq, key=stamp_order) == seq
    assert stamp_order("20261101T100000Z") == stamp_order("20261101T100000_000000Z")


def test_a_zip_with_the_same_pack_time_but_other_content_is_refused(tmp_path):
    p = project(tmp_path / "p")
    cfg = load_config(p / "config.yaml")
    z = zip_of(tmp_path, "a1", "20261101T100000_000000Z", {"k1_annotations.csv": marks(1)},
               [("k1", T1)])
    collect_return(z, p, cfg)
    before = {f: f.read_bytes() for f in (p / "annotations").rglob("*") if f.is_file()}
    other = raw_zip(tmp_path / "x" / z.name if (tmp_path / "x").mkdir() is None else None,
                    {"annotations/a1/k1_annotations.csv": marks(3)})
    with pytest.raises(ValueError, match="same pack time.*other content"):
        collect_return(other, p, cfg)
    assert {f: f.read_bytes() for f in (p / "annotations").rglob("*") if f.is_file()} == before
    # A whole-second stamp names the same time, so it is the same pack time.
    same = raw_zip(tmp_path / "x" / "return_a1_20261101T100000Z.zip",
                   {"annotations/a1/k1_annotations.csv": marks(3)})
    with pytest.raises(ValueError, match="same pack time"):
        collect_return(same, p, cfg)


def test_a_record_without_the_zip_hash_still_reads(tmp_path):
    p = project(tmp_path / "p")
    cfg = load_config(p / "config.yaml")
    (p / "annotations" / COLLECTED_FILE).write_text(
        "annotator,packed_utc,archive\na1,20261101T100000Z,return_a1_20261101T100000Z.zip\n")
    z = zip_of(tmp_path, "a1", "20261102T100000Z", {"k1_annotations.csv": marks(1)},
               [("k1", T1)])
    assert collect_return(z, p, cfg).newer
    rec = pd.read_csv(p / "annotations" / COLLECTED_FILE, dtype=str, keep_default_na=False)
    assert list(rec.columns) == ["annotator", "packed_utc", "archive", "archive_sha256"]
    assert len(rec["archive_sha256"].iloc[0]) == 64


def test_pack_leaves_lock_files_out(tmp_path):
    from drosomark.protocol import marks as mk
    src = tmp_path / "annotations" / "a1"
    m = mk.Marks(fs=FS, schema=load_config().schema, n_channels=2)
    mk.write_marks(m, mk.annotation_path(src, "k1"))
    assert any(f.name.endswith(".lock") for f in src.iterdir())
    _, names = package_return(src, tmp_path / "none.csv", tmp_path / "out", "a1", "T")
    assert names == ["annotations/a1/k1_annotations.csv"]


def test_collecting_flags_signed_clips_whose_marks_changed_or_carry_no_hash(tmp_path):
    import hashlib
    p = project(tmp_path / "p")
    cfg = load_config(p / "config.yaml")
    good = hashlib.sha256(marks(1).encode()).hexdigest()
    src = tmp_path / "src" / "annotations" / "a1"
    src.mkdir(parents=True)
    (src / "k1_annotations.csv").write_text(marks(1), newline="\n")
    (src / "k2_annotations.csv").write_text(marks(2), newline="\n")     # edited after its sign-off
    led = src.parent / REVIEW_LEDGER
    led.write_text("clip_key,annotator,classes,reviewed_utc,convention_version,convention_sha256,"
                   f"annotation_sha256\nk1,a1,pulse|sine,{T1},,,{good}\n"
                   f"k2,a1,pulse|sine,{T1},,,{good}\n")
    z, _ = package_return(src, led, tmp_path / "zips", "a1", "20261101T100000Z")
    got = collect_return(z, p, cfg)
    assert got.changed == ("k2",) and got.unverified == ()
    assert "changed since their sign-off (e.g. k2)" in got.line()
    old = zip_of(tmp_path, "a2", "20261101T100000Z", {"k1_annotations.csv": marks(1)},
                 [("k1", T1)])
    assert collect_return(old, p, cfg).unverified == ("k1",)


def _signed_project(tmp_path):
    p = project(tmp_path / "p")
    for who, n in (("a1", 1), ("a2", 2)):
        d = p / "annotations" / who
        d.mkdir()
        (d / "k1_annotations.csv").write_text(marks(n))
    (p / "annotations" / REVIEW_LEDGER).write_text(
        HEADER + f"k1,a1,pulse|sine,{T1},,\nk1,a2,pulse|sine,{T1},,\n")
    (p / "annotations" / COLLECTED_FILE).write_text("annotator,packed_utc,archive\n")
    (p / "returns").mkdir()
    (p / "returns" / "return_a2_20261101T100000Z.zip").write_bytes(b"PK")
    return p


def test_a_handout_carries_no_trace_of_another_annotator(tmp_path):
    from drosomark.protocol.returns import make_handout
    p = _signed_project(tmp_path)
    out = tmp_path / "for_a1"
    written = make_handout(p, "a1", out, load_config(p / "config.yaml")).paths
    assert "annotations/a1/k1_annotations.csv" in written and "config.yaml" in written
    assert not (out / "annotations" / "a2").exists() and not (out / "returns").exists()
    assert not (out / "annotations" / COLLECTED_FILE).exists()
    assert (out / "annotations" / REVIEW_LEDGER).read_text() == \
        HEADER + f"k1,a1,pulse|sine,{T1},,\n"
    for f in (out / "annotations").rglob("*"):
        assert not f.is_file() or b",a2," not in f.read_bytes(), f
    assert (out / "clips" / "k1.wav").read_bytes() == (p / "clips" / "k1.wav").read_bytes()
    # A new annotator gets the clips and no ledger at all.
    fresh = make_handout(p, "a3", tmp_path / "for_a3", load_config(p / "config.yaml")).paths
    assert not any(w.startswith("annotations/") for w in fresh)


def test_a_handout_refuses_a_folder_that_is_not_empty_or_lies_in_the_project(tmp_path):
    from drosomark.protocol.returns import make_handout
    p = _signed_project(tmp_path)
    full = tmp_path / "full"
    full.mkdir()
    (full / "keep.txt").write_text("mine\n")
    with pytest.raises(ValueError, match="not an empty folder"):
        make_handout(p, "a1", full, load_config(p / "config.yaml"))
    assert [f.name for f in full.iterdir()] == ["keep.txt"]
    with pytest.raises(ValueError, match="inside the project"):
        make_handout(p, "a1", p / "handout", load_config(p / "config.yaml"))
    assert not (p / "handout").exists()
    assert [f.name for f in tmp_path.iterdir() if f.name.endswith(".tmp")] == []


def test_a_failed_handout_leaves_nothing(tmp_path, monkeypatch):
    import shutil

    from drosomark.protocol import returns
    p = _signed_project(tmp_path)
    calls = []

    def fail_second(src, dst, **kw):
        calls.append(src)
        if len(calls) == 2:
            raise OSError("disk full")
        return shutil.copyfile(src, dst)

    monkeypatch.setattr(returns.shutil, "copy2", fail_second)
    with pytest.raises(OSError, match="disk full"):
        returns.make_handout(p, "a1", tmp_path / "out", load_config(p / "config.yaml"))
    assert not (tmp_path / "out").exists()
    assert [f.name for f in tmp_path.iterdir() if f.name.startswith(".")] == []


def test_a_handout_copies_only_what_marking_needs(tmp_path):
    from drosomark.protocol.returns import make_handout
    p = _signed_project(tmp_path)
    (p / "gold").mkdir()
    (p / "gold" / "manifest.csv").write_text("clip_key\nk1\n")
    (p / "answers.csv").write_text("name,start_seconds\npulse,0.1\n")
    (p / "clips" / "answers.csv").write_text("name,start_seconds\npulse,0.1\n")
    (p / "clips" / "k1_annotations.csv").write_text(EMPTY)
    (p / "clips" / "k1.json").write_text('{"samplerate": 10000}')
    (p / "clips" / "sub").mkdir()
    (p / "clips" / "sub" / "x.wav").write_bytes(b"x")
    (p / "notes.txt").write_text("private\n")
    (p / "annotations" / "a1" / "k1_annotations.csv.lock").write_bytes(b"")
    (p / "config.yaml.lock").write_bytes(b"")
    out = tmp_path / "for_a1"
    h = make_handout(p, "a1", out, load_config(p / "config.yaml"))
    got = sorted(f.relative_to(out).as_posix() for f in out.rglob("*") if f.is_file())
    assert got == sorted(h.paths)
    assert got == ["README.txt", "annotation_queue.csv", "annotations/a1/k1_annotations.csv",
                   f"annotations/{REVIEW_LEDGER}", "clips/k1.json", "clips/k1.wav",
                   "clips/k2.wav", "config.yaml"]


def test_a_handout_refuses_a_review_project(tmp_path):
    from drosomark.protocol.returns import make_handout
    p = _signed_project(tmp_path)
    (p / "review").mkdir()
    with pytest.raises(ValueError, match="review project"):
        make_handout(p, "a1", tmp_path / "out", load_config(p / "config.yaml"))
    assert not (tmp_path / "out").exists()


def test_a_handout_refuses_a_settings_file_outside_the_project(tmp_path):
    from drosomark.protocol.returns import make_handout
    p = _signed_project(tmp_path)
    outside = tmp_path / "rig.yaml"
    outside.write_bytes((p / "config.yaml").read_bytes())
    with pytest.raises(ValueError, match="outside the project"):
        make_handout(p, "a1", tmp_path / "out", load_config(outside))
    assert not (tmp_path / "out").exists()
