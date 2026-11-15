"""The return zip: exactly the annotator's folder and their own ledger rows, nothing else."""
import zipfile

import pytest

from drosomark.protocol.ledger import REVIEW_LEDGER
from drosomark.protocol.returns import package_return

HEADER = b"clip_key,annotator,classes,reviewed_utc,convention_version,convention_sha256\n"
SHA0 = b"0" * 64


def folder(tmp_path, who, files=None):
    d = tmp_path / "annotations" / who
    d.mkdir(parents=True)
    for name, text in (files or {"notes.md": "x  y\n"}).items():
        (d / name).parent.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(text, encoding="utf-8")
    return d


def test_the_zip_holds_exactly_the_folder_and_the_annotators_own_rows(tmp_path):
    d = folder(tmp_path, "a1", {"kq_annotations.csv": "name,start_seconds\n",
                                "ka_annotations.csv": "name,start_seconds\npulse,0.1\n",
                                "marking_tool.log": "t  tool=mark\n"})
    (tmp_path / "annotations" / "a2").mkdir()
    (tmp_path / "annotations" / "a2" / "kq_annotations.csv").write_text("other\n")
    (tmp_path / "elsewhere.txt").write_text("not mine\n")
    led = tmp_path / "annotations" / REVIEW_LEDGER
    mine = b"kq,a1,pulse|sine,2026-11-01T00:00:00+00:00,v," + SHA0 + b"\n"
    theirs = b"kq,a2,pulse|sine,2026-11-01T00:00:00+00:00,v," + SHA0 + b"\n"
    led.write_bytes(HEADER + theirs + mine)
    archive, names = package_return(d, led, tmp_path / "out", "a1", "20261101T000000Z")
    assert archive == tmp_path / "out" / "return_a1_20261101T000000Z.zip"
    assert names == ["annotations/a1/ka_annotations.csv", "annotations/a1/kq_annotations.csv",
                     "annotations/a1/marking_tool.log", "reviewed_a1.csv"]
    with zipfile.ZipFile(archive) as z:
        assert z.namelist() == names
        assert z.read("reviewed_a1.csv") == HEADER + mine
        for n in names[:3]:
            assert z.read(n) == (d / n.rsplit("/", 1)[1]).read_bytes()
    assert not list((tmp_path / "out").glob("*.tmp"))


def test_each_id_sharing_one_ledger_ships_only_its_own_rows(tmp_path):
    led = tmp_path / "annotations" / REVIEW_LEDGER
    rows = {"a1": [b"gA,a1,pulse|sine,2026-11-01T00:00:00+00:00,v," + SHA0 + b"\n",
                   b'gB,a1,"pulse|sine",2026-11-01T00:01:00+00:00,v,' + SHA0 + b"\n"],
            "a1_pass2": [b"gA,a1_pass2,pulse|sine,2026-11-02T00:00:00+00:00,v," + SHA0 + b"\n"]}
    for who in rows:
        folder(tmp_path, who)
    led.write_bytes(HEADER + rows["a1"][0] + rows["a1_pass2"][0] + rows["a1"][1])
    for who in rows:
        archive, names = package_return(tmp_path / "annotations" / who, led, tmp_path / "out",
                                        who, "T")
        with zipfile.ZipFile(archive) as z:
            assert z.read(f"reviewed_{who}.csv") == HEADER + b"".join(rows[who])


def test_no_ledger_or_no_row_of_mine_leaves_the_record_out(tmp_path):
    d = folder(tmp_path, "a2")
    led = tmp_path / "annotations" / REVIEW_LEDGER
    _, names = package_return(d, led, tmp_path / "out", "a2", "T")
    assert names == ["annotations/a2/notes.md"]
    led.write_bytes(HEADER + b"gA,a1,pulse,2026-11-01T00:00:00+00:00,v," + SHA0 + b"\n")
    _, names = package_return(d, led, tmp_path / "out", "a2", "T2")
    assert names == ["annotations/a2/notes.md"]


def test_subfolders_travel_with_slash_names(tmp_path):
    d = folder(tmp_path, "a2", {"notes.md": "x\n", "sub/extra.txt": "z\n"})
    _, names = package_return(d, tmp_path / "none.csv", tmp_path / "out", "a2", "T")
    assert names == ["annotations/a2/notes.md", "annotations/a2/sub/extra.txt"]
    assert not any("\\" in n for n in names)


def test_an_empty_folder_is_refused(tmp_path):
    d = tmp_path / "annotations" / "a2"
    d.mkdir(parents=True)
    with pytest.raises(ValueError, match="nothing to send back"):
        package_return(d, tmp_path / "r.csv", tmp_path / "out", "a2", "T")
    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").iterdir())


def test_an_output_folder_inside_the_annotators_folder_is_refused(tmp_path):
    d = folder(tmp_path, "a2")
    with pytest.raises(ValueError, match="inside"):
        package_return(d, tmp_path / "r.csv", d / "returns", "a2", "T")
    assert not (d / "returns").exists()


def test_a_ledger_row_that_spans_two_lines_is_refused(tmp_path):
    d = folder(tmp_path, "a2")
    led = tmp_path / "annotations" / REVIEW_LEDGER
    led.write_bytes(b"clip_key,annotator,classes\ngA,a2,\"pulse\nsine\"\n")
    with pytest.raises(ValueError, match="does not parse on its own line"):
        package_return(d, led, tmp_path / "out", "a2", "T")
    assert not list((tmp_path / "out").glob("*")) if (tmp_path / "out").exists() else True


@pytest.mark.parametrize("who, stamp, why", [("a/2", "T", "path separator"),
                                             ("a2", "2026 11 01", "stamp"),
                                             ("a2", "../x", "stamp"),
                                             ("a2", "2026-11-01T12:00:00", "stamp"),
                                             ("a2", ".hidden", "stamp")])
def test_an_id_or_stamp_that_cannot_be_a_file_name_is_refused(tmp_path, who, stamp, why):
    d = folder(tmp_path, "a2")
    with pytest.raises(ValueError, match=why):
        package_return(d, tmp_path / "r.csv", tmp_path / "out", who, stamp)
