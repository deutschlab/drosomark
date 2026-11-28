"""File hashes, git state, the pinned-tool manifest and the tool-version log."""
import hashlib
import importlib.util
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy
import pytest

import drosomark
from drosomark.protocol import provenance as prov
from drosomark.protocol.convention import NO_CONVENTION, check_convention

WHEN = datetime(2026, 11, 1, 12, 0, 0, tzinfo=UTC)
HAS_GIT = shutil.which("git") is not None


def fake_package(tmp_path, name="pkg"):
    root = tmp_path / name
    (root / "sub" / "__pycache__").mkdir(parents=True)
    (root / "__init__.py").write_text("x = 1\n", newline="\n")
    (root / "sub" / "mod.py").write_text("y = 2\n", newline="\n")
    (root / "default.yaml").write_text("a: 1\n", newline="\n")
    (root / "sub" / "__pycache__" / "mod.cpython-312.pyc").write_bytes(b"\x00")
    (root / "sub" / "__pycache__" / "stale.py").write_text("z = 3\n", newline="\n")
    (root / "README.txt").write_text("not code\n", newline="\n")
    return root


# ------------------------------------------------------------------------------------ hashes

def test_file_sha256_matches_hashlib_across_read_blocks(tmp_path):
    p = tmp_path / "big.bin"
    data = bytes(range(256)) * 9000          # more than one 1 MiB block
    p.write_bytes(data)
    assert prov.file_sha256(p) == hashlib.sha256(data).hexdigest()


def test_the_tool_files_are_the_installed_packages_code_and_settings():
    files = prov.tool_files()
    for must in ("drosomark/__init__.py", "drosomark/default.yaml", "drosomark/config.py",
                 "drosomark/protocol/provenance.py", "drosomark/protocol/ledger.py"):
        assert must in files, must
    assert list(files) == sorted(files)
    assert not any("__pycache__" in p for p in files)
    assert all(f.is_file() and f.suffix in {".py", ".yaml"} for f in files.values())
    assert files["drosomark/__init__.py"] == Path(drosomark.__file__).resolve()


def test_only_code_and_settings_are_hashed_and_caches_are_left_out(tmp_path):
    root = fake_package(tmp_path)
    assert list(prov.tool_files(root)) == ["pkg/__init__.py", "pkg/default.yaml", "pkg/sub/mod.py"]
    h = prov.tool_hashes(root)
    assert h["pkg/sub/mod.py"] == hashlib.sha256(b"y = 2\n").hexdigest()


def test_the_combined_digest_ignores_order_and_moves_with_any_file():
    a = {"p/a.py": "1" * 64, "p/b.py": "2" * 64}
    b = dict(reversed(list(a.items())))
    assert prov.combined_sha256(a) == prov.combined_sha256(b)
    assert prov.combined_sha256(a) != prov.combined_sha256({**a, "p/b.py": "3" * 64})
    assert prov.combined_sha256(a) != prov.combined_sha256({**a, "p/c.py": "2" * 64})
    assert prov.combined_sha256(a) != prov.combined_sha256({"p/a.py": "1" * 64})


# ----------------------------------------------------------------------- the pinned manifest

def pin(tmp_path, root):
    m = tmp_path / "pinned.sha256"
    m.write_text(prov.manifest_text(prov.tool_hashes(root)), encoding="utf-8")
    return m


def test_nothing_pinned_checks_nothing():
    assert prov.check_pinned_tool(None) is None


def test_the_installed_package_passes_its_own_manifest(tmp_path):
    m = tmp_path / "pinned.sha256"
    m.write_text(prov.manifest_text(prov.tool_hashes()), encoding="utf-8")
    assert prov.check_pinned_tool(m) == prov.tool_hashes()


def test_the_manifest_is_in_sha256sum_format(tmp_path):
    root = fake_package(tmp_path)
    text = prov.manifest_text(prov.tool_hashes(root))
    want = hashlib.sha256(b"x = 1\n").hexdigest()
    assert text.splitlines()[0] == f"{want}  pkg/__init__.py"
    assert text.endswith("\n") and "\r" not in text


def test_an_edited_file_is_refused_and_named(tmp_path):
    root = fake_package(tmp_path)
    m = pin(tmp_path, root)
    assert prov.check_pinned_tool(m, root) is not None
    (root / "sub" / "mod.py").write_text("y = 3\n", newline="\n")
    with pytest.raises(prov.ToolMismatch, match="1 file\\(s\\) differ \\(pkg/sub/mod.py\\)"):
        prov.check_pinned_tool(m, root)


def test_a_removed_and_an_added_file_are_both_refused(tmp_path):
    root = fake_package(tmp_path)
    m = pin(tmp_path, root)
    (root / "default.yaml").unlink()
    with pytest.raises(prov.ToolMismatch, match="not installed \\(pkg/default.yaml\\)"):
        prov.check_pinned_tool(m, root)
    (root / "default.yaml").write_text("a: 1\n", newline="\n")
    (root / "sub" / "new.py").write_text("")
    with pytest.raises(prov.ToolMismatch, match="not pinned \\(pkg/sub/new.py\\)"):
        prov.check_pinned_tool(m, root)


def test_a_difference_of_line_endings_alone_is_named_as_such(tmp_path):
    root = fake_package(tmp_path)
    m = pin(tmp_path, root)
    (root / "sub" / "mod.py").write_bytes(b"y = 2\r\n")
    with pytest.raises(prov.ToolMismatch, match="only by Windows line endings"):
        prov.check_pinned_tool(m, root)
    (root / "sub" / "mod.py").write_bytes(b"y = 9\r\n")
    with pytest.raises(prov.ToolMismatch) as e:
        prov.check_pinned_tool(m, root)
    assert "line endings" not in str(e.value)


def test_a_missing_manifest_is_refused(tmp_path):
    with pytest.raises(prov.ToolMismatch, match="does not exist"):
        prov.check_pinned_tool(tmp_path / "absent.sha256")


@pytest.mark.parametrize("text, why", [
    ("", "lists no files"),
    ("abc  pkg/a.py\n", "line 1"),
    (f"{'0' * 64}\n", "line 1"),
    (f"{'0' * 64}  pkg/a.py\n{'1' * 64}  pkg/a.py\n", "line 2: pkg/a.py is listed twice"),
])
def test_a_malformed_manifest_is_refused(tmp_path, text, why):
    m = tmp_path / "m.sha256"
    m.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=why):
        prov.read_manifest(m)


# --------------------------------------------------------------------------------------- git

def git(repo, *args):
    return subprocess.run(["git", "-c", "user.email=t@example.invalid", "-c", "user.name=t",
                           "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout


def load_copy(dest: Path):
    """Load a copy of the provenance module from `dest`, as an installed copy would be."""
    shutil.copyfile(prov.__file__, dest)
    spec = importlib.util.spec_from_file_location(f"prov_copy_{abs(hash(dest))}", dest)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not HAS_GIT, reason="git is not installed")
def test_a_copy_tracked_by_a_repository_stamps_that_repositorys_commit(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    git(repo, "init", "-q")
    (repo / ".gitignore").write_text("__pycache__/\n")
    mod = load_copy(repo / "pkg" / "provenance.py")
    git(repo, "add", ".gitignore", "pkg/provenance.py")
    git(repo, "commit", "-qm", "c")
    head = git(repo, "rev-parse", "--short", "HEAD").strip()
    monkeypatch.chdir(tmp_path)          # the answer must not depend on where the caller stands
    assert mod.git_commit() == head
    assert mod.git_dirty() is False
    (repo / "pkg" / "provenance.py").write_text("# edited\n", encoding="utf-8")
    assert mod.git_dirty() is True


@pytest.mark.skipif(not HAS_GIT, reason="git is not installed")
def test_an_untracked_copy_inside_another_repository_is_unknown_not_that_repositorys(tmp_path):
    """An untracked copy inside another checkout reports commit `unknown` and dirty None."""
    repo = tmp_path / "other"
    (repo / "venv").mkdir(parents=True)
    git(repo, "init", "-q")
    (repo / "unrelated.txt").write_text("x")
    git(repo, "add", "unrelated.txt")
    git(repo, "commit", "-qm", "unrelated")
    assert git(repo, "rev-parse", "HEAD").strip(), "premise: the repository has a commit"
    mod = load_copy(repo / "venv" / "provenance.py")
    assert mod.git_commit() == "unknown"
    assert mod.git_dirty() is None


@pytest.mark.skipif(not HAS_GIT, reason="git is not installed")
def test_outside_any_repository_git_info_is_absent_not_an_error(tmp_path):
    outside = subprocess.run(["git", "-C", str(tmp_path), "rev-parse"], capture_output=True)
    if outside.returncode == 0:
        pytest.skip("the temporary directory is inside a git repository")
    assert prov.git_commit(tmp_path) == "unknown"
    assert prov.git_dirty(tmp_path) is None
    mod = load_copy(tmp_path / "provenance.py")
    assert mod.git_commit() == "unknown" and mod.git_dirty() is None


@pytest.mark.skipif(not HAS_GIT, reason="git is not installed")
def test_a_repository_with_no_commit_is_unknown(tmp_path):
    git(tmp_path, "init", "-q")
    assert prov.git_commit(tmp_path) == "unknown"
    assert prov.git_dirty(tmp_path) is False


def test_without_git_the_stamps_are_absent(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    assert prov.git_commit(tmp_path) == "unknown"
    assert prov.git_dirty(tmp_path) is None


# --------------------------------------------------------------------------------------- the log

def test_library_versions_name_what_is_installed_and_what_is_not():
    v = prov.library_versions(["numpy", "pyyaml", "no-such-distribution-xyz"])
    assert v["drosomark"] == drosomark.__version__
    assert v["numpy"] == numpy.__version__
    assert v["pyyaml"] != "none"
    assert v["no-such-distribution-xyz"] == "none"
    assert v["python"].count(".") == 2


def test_a_value_with_whitespace_or_a_bad_key_is_refused_and_none_is_written_none():
    assert prov.format_line({"a": None}, WHEN) == "2026-11-01T12:00:00+00:00  a=none\n"
    with pytest.raises(ValueError, match="whitespace"):
        prov.format_line({"annotator": "a 1"}, WHEN)
    with pytest.raises(ValueError, match="non-empty"):
        prov.format_line({"annotator": ""}, WHEN)
    with pytest.raises(ValueError, match="field name"):
        prov.format_line({"bad key": "x"}, WHEN)


def test_a_session_and_its_saves_read_back_from_the_log(tmp_path):
    conv = tmp_path / "convention.md"
    conv.write_bytes(b"CONVENTION VERSION: `v1`.\n")
    stamp = check_convention(conv)
    log = tmp_path / prov.TOOL_LOG
    fields = prov.log_session(log, "mark", "a1", stamp, libraries=["numpy"], utc=WHEN)
    prov.log_save(log, "kq", "f" * 64, utc=WHEN)
    prov.log_save(log, "ka", None, utc=WHEN)
    recs = prov.read_log(log)
    assert recs["torn_last_line"] is False
    s, a, b = recs["records"]
    assert s["kind"] == "tool" and s["tool"] == "mark" and s["annotator"] == "a1"
    assert s["convention_version"] == "v1" and s["convention_sha256"] == stamp.sha256
    assert s["lib:numpy"] == numpy.__version__ and s["lib:drosomark"] == drosomark.__version__
    hashes = prov.tool_hashes()
    assert {k[5:]: v for k, v in s.items() if k.startswith("file:")} == hashes
    assert s["tool_sha256"] == prov.combined_sha256(hashes)
    assert s["commit"] == prov.git_commit() and s["utc"] == WHEN.isoformat()
    assert {k: s[k] for k in fields} == fields
    assert (a["kind"], a["clip"], a["sha256"]) == ("save", "kq", "f" * 64)
    assert (b["clip"], b["sha256"], b["line"]) == ("ka", "none", 3)
    assert log.read_bytes().count(b"\n") == 3 and b"\r" not in log.read_bytes()


def test_a_session_with_no_convention_writes_none(tmp_path):
    log = tmp_path / prov.TOOL_LOG
    prov.log_session(log, "mark", "a1", NO_CONVENTION, utc=WHEN)
    s = prov.read_log(log)["records"][0]
    assert s["convention_version"] == "none" and s["convention_sha256"] == "none"


def test_a_session_line_hashes_the_package_it_is_given(tmp_path):
    root = fake_package(tmp_path)
    f = prov.session_fields("mark", "a1", NO_CONVENTION, root=root)
    assert [k for k in f if k.startswith("file:")] == [
        "file:pkg/__init__.py", "file:pkg/default.yaml", "file:pkg/sub/mod.py"]


def test_a_torn_last_line_is_dropped_and_reported(tmp_path):
    log = tmp_path / prov.TOOL_LOG
    log.write_bytes(b"t0  event=save  clip=kq  sha256=none\nt1  event=sa")
    recs = prov.read_log(log)
    assert recs["torn_last_line"] is True and len(recs["records"]) == 1


def test_crlf_and_a_byte_order_mark_read_as_the_same_lines(tmp_path):
    lf, crlf = tmp_path / "lf.log", tmp_path / "crlf.log"
    lf.write_bytes(b"t0  tool=mark  annotator=a1\nt1  event=save  clip=kq  sha256=none\n")
    crlf.write_bytes(b"\xef\xbb\xbf" + lf.read_bytes().replace(b"\n", b"\r\n"))
    assert prov.read_log(lf) == prov.read_log(crlf)


@pytest.mark.parametrize("data, why", [
    (b"t0  event=save  clip=k\xff  sha256=none\n", "not UTF-8"),
    (b"t0  event=save\x00  clip=kq\n", "NUL"),
    (b"t0  event=save  clip=kq  t1\n", "not a key=value"),
])
def test_a_damaged_line_is_refused_with_its_line_number(tmp_path, data, why):
    log = tmp_path / prov.TOOL_LOG
    log.write_bytes(b"t  tool=mark  annotator=a1\n" + data)
    with pytest.raises(ValueError, match=f"line 2: .*{why}"):
        prov.read_log(log)


def test_a_field_cannot_stand_in_for_the_line_number_or_kind(tmp_path):
    log = tmp_path / prov.TOOL_LOG
    log.write_bytes(b"t0  event=save  clip=kq  line=99  kind=tool\n")
    r = prov.read_log(log)["records"][0]
    assert r["line"] == 1 and r["kind"] == "save"
