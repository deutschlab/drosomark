"""The convention stamp: the version line, the refusal of CRLF, and the hash of the bytes."""
import hashlib

import pytest

from drosomark.config import load_config
from drosomark.protocol.convention import (
    DEFAULT_VERSION_PATTERN,
    NO_CONVENTION,
    ConventionError,
    check_convention,
    compile_version_pattern,
    configured_convention,
    stamp_from_config,
    version_of,
)

BODY = "# Marking rules\nCONVENTION VERSION: `2026-08-24`.\nMark the largest excursion.\n"


def conv(tmp_path, text=BODY, name="convention.md"):
    p = tmp_path / name
    p.write_bytes(text.encode("utf-8"))
    return p


def test_the_default_pattern_is_the_one_the_packaged_settings_carry():
    assert load_config()["convention"]["version_pattern"] == DEFAULT_VERSION_PATTERN


def test_the_stamp_is_the_declared_version_and_the_sha256_of_the_bytes(tmp_path):
    p = conv(tmp_path)
    s = check_convention(p)
    assert s.version == "2026-08-24"
    assert s.sha256 == hashlib.sha256(BODY.encode("utf-8")).hexdigest()
    assert s.path == p and s.configured


def test_crlf_is_refused_and_the_same_text_with_lf_is_not(tmp_path):
    """CRLF is refused and the same text with LF accepted, though both read alike."""
    lf = conv(tmp_path, BODY, "lf.md")
    crlf = conv(tmp_path, BODY.replace("\n", "\r\n"), "crlf.md")
    assert lf.read_text().splitlines() == crlf.read_text().splitlines()
    assert hashlib.sha256(lf.read_bytes()).digest() != hashlib.sha256(crlf.read_bytes()).digest()
    check_convention(lf)
    with pytest.raises(ConventionError, match="Windows line endings"):
        check_convention(crlf)


def test_crlf_on_any_line_is_refused_not_only_the_first(tmp_path):
    p = tmp_path / "c.md"
    p.write_bytes(b"# rules\nCONVENTION VERSION: `v1`.\nMark the centre.\r\n")
    with pytest.raises(ConventionError, match="Windows line endings"):
        check_convention(p)


def test_a_missing_file_is_refused(tmp_path):
    with pytest.raises(ConventionError, match="cannot read"):
        check_convention(tmp_path / "absent.md")


@pytest.mark.parametrize("version", ["  ", "\t"])
def test_a_blank_version_is_refused(tmp_path, version):
    """A version of only whitespace is refused."""
    with pytest.raises(ConventionError, match="or a blank one"):
        check_convention(conv(tmp_path, f"CONVENTION VERSION: `{version}`.\n"))


def test_a_file_without_a_version_line_is_refused(tmp_path):
    with pytest.raises(ConventionError, match="no version line"):
        check_convention(conv(tmp_path, "Mark the largest excursion.\n"))
    assert version_of(tmp_path / "convention.md") is None


def test_a_file_that_is_not_utf8_is_refused(tmp_path):
    p = tmp_path / "c.md"
    p.write_bytes(b"CONVENTION VERSION: `v1`.\n\xff\xfe\n")
    with pytest.raises(ConventionError, match="not UTF-8"):
        check_convention(p)


def test_the_version_pattern_is_configurable(tmp_path):
    p = conv(tmp_path, "Rules, version 3.2b\nMark the centre.\n")
    assert check_convention(p, r"version (\S+)").version == "3.2b"
    with pytest.raises(ConventionError, match="no version line"):
        check_convention(p)


def test_the_first_version_line_is_the_one_read(tmp_path):
    p = conv(tmp_path, "CONVENTION VERSION: `v2`\nolder: CONVENTION VERSION: `v1`\n")
    assert check_convention(p).version == "v2"


@pytest.mark.parametrize("pattern, why", [("version \\S+", "0 capture"),
                                          ("(v)(\\d)", "2 capture"), ("(unclosed", "not a valid")])
def test_a_pattern_without_exactly_one_group_is_refused(pattern, why):
    with pytest.raises(ConventionError, match=why):
        compile_version_pattern(pattern)


def test_no_configured_convention_gives_empty_stamps():
    cfg = load_config()
    assert cfg["convention"]["path"] is None
    assert configured_convention(cfg)[0] is None
    s = stamp_from_config(cfg)
    assert s is NO_CONVENTION and s.version == "" and s.sha256 == "" and not s.configured


def test_a_relative_convention_path_is_read_against_the_config_file(tmp_path, monkeypatch):
    proj = tmp_path / "project"
    proj.mkdir()
    conv(proj)
    cfg_file = proj / "project.yaml"
    cfg_file.write_text("convention: {path: convention.md}\n", encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    cfg = load_config(cfg_file)
    path, pattern = configured_convention(cfg)
    assert path == proj / "convention.md" and pattern == DEFAULT_VERSION_PATTERN
    assert stamp_from_config(cfg).version == "2026-08-24"


def test_a_bad_pattern_is_refused_even_with_no_convention_file(tmp_path):
    cfg_file = tmp_path / "p.yaml"
    cfg_file.write_text("convention: {path: null, version_pattern: 'no group'}\n", encoding="utf-8")
    with pytest.raises(ConventionError, match="0 capture groups"):
        configured_convention(load_config(cfg_file))


def test_a_convention_path_under_the_home_folder_is_expanded(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))   # Windows reads this one
    cfg_file = tmp_path / "p.yaml"
    cfg_file.write_text("convention: {path: ~/rules.md}\n", encoding="utf-8")
    path, _ = configured_convention(load_config(cfg_file))
    assert path == tmp_path / "rules.md"


def test_version_of_strips_the_captured_version(tmp_path):
    assert version_of(conv(tmp_path, "CONVENTION VERSION: ` v3 `\n")) == "v3"
