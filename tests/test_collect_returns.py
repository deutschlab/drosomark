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
        (folder / name).write_text(text)
    led = src / "annotations" / REVIEW_LEDGER
    led.write_text(HEADER + "".join(f"{k},{who},pulse|sine,{t},," + "\n" for k, t in rows))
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
    assert [d.name for d in (p / "annotations").iterdir()
            if not d.name.endswith(".lock")] == []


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

