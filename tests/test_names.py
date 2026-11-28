"""One rule for every name that becomes a file name: clip keys and annotator ids."""
import pytest

from drosomark.protocol import marks as mk
from drosomark.protocol.names import check_annotator_id, check_clip_key
from drosomark.protocol.returns import package_return

GOOD = ["c7d3ab19c4e0182ff", "rec-01_ch.3", "007", "A1", "x"]
# Each bad name with a word its refusal must contain.
BAD = [("", "blank"), ("   ", "blank"), ("a b", "whitespace"), ("a\tb", "whitespace"),
       ("a/b", "path separator"), ("a\\b", "path separator"), (".hidden", "dot"),
       ("..", "dot"), ("a:b", "Windows"), ("a*b", "Windows"), ("a?b", "Windows"),
       ('a"b', "Windows"), ("a<b", "Windows"), ("a>b", "Windows"), ("a|b", "Windows"),
       ("café", "ASCII"), ("a#b", "ASCII"), ("ends.", "ends with a dot"),
       ("CON", "device"), ("nul.rec", "device"), ("com1", "device"), ("LPT9", "device")]


@pytest.mark.parametrize("name", GOOD)
def test_a_plain_name_passes_both_rules(name):
    assert check_clip_key(name) == name
    assert check_annotator_id(name) == name


@pytest.mark.parametrize("name, why", BAD)
def test_a_name_some_filesystem_refuses_is_refused_by_both_rules(name, why):
    with pytest.raises(ValueError, match=why):
        check_clip_key(name)
    with pytest.raises(ValueError, match=why):
        check_annotator_id(name)


@pytest.mark.parametrize("name, why", BAD)
def test_every_user_of_a_clip_key_applies_the_one_rule(tmp_path, name, why):
    with pytest.raises(ValueError, match=why):
        mk.annotation_path(tmp_path, name)
    with pytest.raises(ValueError, match=why):
        mk.note_line(name, "text")


def test_a_backslash_in_an_annotator_id_is_refused_by_the_return_packager(tmp_path):
    d = tmp_path / "a2"
    d.mkdir()
    (d / "k_annotations.csv").write_text("name,start_seconds,stop_seconds,channel\n")
    with pytest.raises(ValueError, match="path separator"):
        package_return(d, tmp_path / "r.csv", tmp_path / "out", "a\\2", "T")


def test_the_longest_allowed_name_makes_every_file_the_tool_writes(tmp_path):
    from drosomark._io import atomic_text, file_lock
    from drosomark.protocol.names import MAX_NAME_BYTES
    key = "k" * MAX_NAME_BYTES
    p = mk.annotation_path(tmp_path, check_clip_key(key))
    with file_lock(p):
        atomic_text("name,start_seconds,stop_seconds,channel\n", p)
    assert p.is_file()
    who = "a" * MAX_NAME_BYTES
    (tmp_path / who).mkdir()
    (tmp_path / who / "notes.md").write_text("x\n")
    archive, _ = package_return(tmp_path / who, tmp_path / "none.csv", tmp_path / "out",
                                check_annotator_id(who), "20261101T100000_000000Z-99")
    assert archive.is_file()


@pytest.mark.parametrize("check", [check_clip_key, check_annotator_id])
def test_a_name_too_long_for_its_files_is_refused(check):
    from drosomark.protocol.names import FILE_NAME_MAX_BYTES, MAX_NAME_BYTES
    check("k" * MAX_NAME_BYTES)
    with pytest.raises(ValueError, match=f"at most {MAX_NAME_BYTES} fit"):
        check("k" * (MAX_NAME_BYTES + 1))
    # The marks file of a key one past the limit set by the filesystem would not be writable.
    assert len(f"{'k' * (FILE_NAME_MAX_BYTES - 15)}_annotations.csv") > FILE_NAME_MAX_BYTES
    with pytest.raises(ValueError, match="file-name limit"):
        check("k" * (FILE_NAME_MAX_BYTES - 15))
