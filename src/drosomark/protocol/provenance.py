"""Which code made a set of marks: file hashes, git state and the tool-version log.

The marks files cannot say which tool wrote them, and a tool edited between two sessions changes
what a click stores. So each annotator's folder carries a log, appended to and never rewritten:

- one SESSION line each time the tool starts (or its code or settings change), naming the tool, the
  annotator, the git commit and dirty flag, the sha256 of every file of the installed drosomark
  package, the convention's version and sha256, and the library versions;
- one SAVE line per saved change, naming the clip and the sha256 of its file after the write.

Each line is a UTC timestamp followed by whitespace-separated `key=value` fields. A value never
contains whitespace; an absent value is written `none`.

The tool files are computed from the installed package, so the list follows the code rather than a
hand-kept list. A project can pin them: a manifest of expected hashes (`sha256sum` format,
`<hex>  <path>` per line) is compared with the installed files, and any difference is refused before
a mark can be made. Git information is optional: outside a repository the commit reads `unknown` and
the dirty flag `none`.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import re
import subprocess
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import drosomark
from drosomark.protocol.convention import ConventionStamp

TOOL_LOG = "marking_tool.log"
DEFAULT_LIBRARIES: tuple[str, ...] = ("numpy", "scipy", "pandas", "pyyaml")
# The file types that decide what the tool does: its code and its packaged settings.
_TOOL_SUFFIXES = frozenset({".py", ".yaml"})
_PACKAGE_DIR = Path(drosomark.__file__).resolve().parent
_KEY = re.compile(r"^[A-Za-z0-9_.:/-]+$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class ToolMismatch(ValueError):
    """The installed tool is not the one a pinned manifest names."""


# ---------------------------------------------------------------------------------------- hashes

def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's bytes, as 64 lowercase hex characters."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tool_files(root: str | Path | None = None) -> dict[str, Path]:
    """The files of the package at `root` (default: the installed drosomark) whose bytes decide what
    the tool does, keyed by their path as `<package>/<relative path>` with `/` separators, in sorted
    order. Python sources and YAML settings; compiled caches are left out."""
    root = Path(root).resolve() if root is not None else _PACKAGE_DIR
    out = {}
    for f in root.rglob("*"):
        rel = f.relative_to(root)
        if not f.is_file() or f.suffix not in _TOOL_SUFFIXES or "__pycache__" in rel.parts:
            continue
        out[f"{root.name}/{rel.as_posix()}"] = f
    return dict(sorted(out.items()))


def tool_hashes(root: str | Path | None = None) -> dict[str, str]:
    """`{path: sha256}` for every file `tool_files` lists."""
    return {name: file_sha256(f) for name, f in tool_files(root).items()}


def combined_sha256(hashes: Mapping[str, str]) -> str:
    """One digest over a set of file hashes: sha256 of the sorted `<hex>  <path>` lines.

    It changes when any file changes, appears or disappears, and does not depend on the order the
    hashes were gathered in.
    """
    return hashlib.sha256(manifest_text(hashes).encode("utf-8")).hexdigest()


# -------------------------------------------------------------------------- the pinned manifest

def manifest_text(hashes: Mapping[str, str]) -> str:
    """The manifest for `hashes`, in `sha256sum` format, sorted by path, LF line endings."""
    return "".join(f"{h}  {p}\n" for p, h in sorted(hashes.items()))


def read_manifest(path: str | Path) -> dict[str, str]:
    """`{path: sha256}` from a manifest file. Refuses a malformed line, a repeated path or an empty
    manifest, naming the line."""
    path = Path(path)
    out: dict[str, str] = {}
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or not _HEX64.match(parts[0]) or not parts[1].strip():
            raise ValueError(f"{path}, line {i}: expected `<64 lowercase hex>  <path>`, "
                             f"got {line[:80]!r}")
        h, p = parts[0], parts[1].strip()
        if p in out:
            raise ValueError(f"{path}, line {i}: {p} is listed twice")
        out[p] = h
    if not out:
        raise ValueError(f"{path} lists no files, so it pins nothing")
    return out


def _crlf_explains(installed: Path, want: str) -> bool:
    data = installed.read_bytes()
    return b"\r\n" in data and hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() == want


def check_pinned_tool(manifest: str | Path | None,
                      root: str | Path | None = None) -> dict[str, str] | None:
    """Compare the installed tool files with a pinned manifest.

    Returns None when `manifest` is None (nothing is pinned) and the installed hashes when every
    file matches. Otherwise raises ToolMismatch naming each file that differs, is missing, or is
    installed but not pinned, and says when Windows line endings alone explain a difference.
    """
    if manifest is None:
        return None
    manifest = Path(manifest)
    if not manifest.is_file():
        raise ToolMismatch(f"the pinned tool manifest {manifest} does not exist, so the installed "
                           "tool cannot be checked against it. Nothing was changed.")
    want = read_manifest(manifest)
    files = tool_files(root)
    have = {p: file_sha256(f) for p, f in files.items()}
    differ = sorted(p for p in want.keys() & have.keys() if want[p] != have[p])
    missing = sorted(want.keys() - have.keys())
    extra = sorted(have.keys() - want.keys())
    if not (differ or missing or extra):
        return have
    parts = []
    if differ:
        crlf = [p for p in differ if _crlf_explains(files[p], want[p])]
        parts.append(f"{len(differ)} file(s) differ ({', '.join(differ[:5])})")
        if crlf:
            parts.append(f"{', '.join(crlf[:5])} differ only by Windows line endings: run "
                         "`git config core.autocrlf false` and check the files out again")
    if missing:
        parts.append(f"{len(missing)} pinned file(s) are not installed ({', '.join(missing[:5])})")
    if extra:
        parts.append(f"{len(extra)} installed file(s) are not pinned ({', '.join(extra[:5])})")
    raise ToolMismatch(
        f"the installed drosomark is not the tool pinned in {manifest}: {'; '.join(parts)}. Marks "
        "made with it could not be traced to the pinned tool. Nothing was changed. Install the "
        "pinned version, or ask whoever runs the project for a new manifest.")


# --------------------------------------------------------------------------------------- git

@lru_cache(maxsize=8)
def _tracked_here(file: Path) -> bool:
    """Does a git repository track `file` itself? Answers False outside any repository, and for an
    untracked copy (an install inside someone else's checkout), so the stamp never names a commit
    of unrelated code."""
    try:
        subprocess.run(["git", "ls-files", "--error-unmatch", file.name], cwd=str(file.parent),
                       check=True, capture_output=True, text=True, encoding="utf-8")
    except (subprocess.CalledProcessError, FileNotFoundError, NotADirectoryError, OSError):
        return False
    return True


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True,
                              text=True, encoding="utf-8").stdout
    except (subprocess.CalledProcessError, FileNotFoundError, NotADirectoryError, OSError):
        return None


def git_commit(cwd: str | Path | None = None) -> str:
    """Short commit hash of the repository holding this code, or of `cwd` when given; `unknown`
    outside a repository, in a repository with no commit, or without git."""
    here = Path(__file__).resolve()
    if cwd is None and not _tracked_here(here):
        return "unknown"
    out = _git(["rev-parse", "--short", "HEAD"], Path(cwd) if cwd is not None else here.parent)
    return out.strip() if out and out.strip() else "unknown"


def git_dirty(cwd: str | Path | None = None) -> bool | None:
    """True when that repository has uncommitted changes, None when there is no repository.

    A clean commit beside uncommitted edits would be false provenance: the code that ran cannot be
    rebuilt from that commit alone.
    """
    here = Path(__file__).resolve()
    if cwd is None and not _tracked_here(here):
        return None
    out = _git(["status", "--porcelain"], Path(cwd) if cwd is not None else here.parent)
    return None if out is None else bool(out.strip())


# --------------------------------------------------------------------------------------- the log

def library_versions(names: Iterable[str] = DEFAULT_LIBRARIES) -> dict[str, str]:
    """`{name: version}` for each installed distribution, `none` for one that is not installed,
    plus `python` and `drosomark`."""
    out = {"python": platform.python_version(), "drosomark": drosomark.__version__}
    for n in names:
        try:
            out[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            out[n] = "none"
    return out


def _value(v: object) -> str:
    if v is None:
        return "none"
    s = str(v)
    if not s or any(c.isspace() for c in s):
        raise ValueError(f"a log value must be non-empty and hold no whitespace, got {s!r}")
    return s


def format_line(fields: Mapping[str, object], utc: datetime | None = None) -> str:
    """One log line: the UTC time, then `key=value` for each field in order, ending in `\\n`."""
    stamp = (utc or datetime.now(UTC)).isoformat()
    parts = [stamp]
    for k, v in fields.items():
        if not _KEY.match(k):
            raise ValueError(f"log field name {k!r} must be letters, digits or _ . : / -")
        parts.append(f"{k}={_value(v)}")
    return "  ".join(parts) + "\n"


def session_fields(tool: str, annotator: str, convention: ConventionStamp,
                   libraries: Iterable[str] = DEFAULT_LIBRARIES,
                   root: str | Path | None = None,
                   repo: str | Path | None = None) -> dict[str, str]:
    """The fields of a session line, in the order they are written.

    `tool` names the tool (for example `mark`), `root` the package whose files are hashed (default:
    the installed drosomark) and `repo` the repository asked for the commit (default: the one that
    tracks this code, if any).
    """
    hashes = tool_hashes(root)
    dirty = git_dirty(repo)
    fields: dict[str, str] = {
        "commit": git_commit(repo),
        "dirty": "none" if dirty is None else str(dirty),
        "tool": _value(tool),
        "annotator": _value(annotator),
        "tool_sha256": combined_sha256(hashes),
        "convention_version": _value(convention.version or None),
        "convention_sha256": _value(convention.sha256 or None),
    }
    fields.update({f"lib:{k}": _value(v) for k, v in library_versions(libraries).items()})
    fields.update({f"file:{p}": h for p, h in hashes.items()})
    return fields


def _append(log: Path, line: str) -> None:
    with Path(log).open("a", encoding="utf-8", newline="\n") as f:
        f.write(line)


def log_session(log: str | Path, tool: str, annotator: str, convention: ConventionStamp,
                libraries: Iterable[str] = DEFAULT_LIBRARIES, root: str | Path | None = None,
                repo: str | Path | None = None, utc: datetime | None = None) -> dict[str, str]:
    """Append a session line to `log` and return its fields."""
    fields = session_fields(tool, annotator, convention, libraries, root, repo)
    _append(Path(log), format_line(fields, utc))
    return fields


def log_save(log: str | Path, clip_key: str, sha256: str | None,
             utc: datetime | None = None) -> None:
    """Append a save line: which clip, and its file's sha256 after the write (`none` when the
    file does not exist)."""
    _append(Path(log), format_line({"event": "save", "clip": clip_key, "sha256": sha256}, utc))


def read_log(path: str | Path) -> dict:
    """The log as `{"records": [...], "torn_last_line": bool}`.

    A record is one non-blank line: `line` (1-based), `kind` (`tool` for a session line, `save`
    for a saved change, `other` for anything else), `utc` and the line's fields. CRLF endings and a
    byte-order mark read as the same lines.

    Lines are appended whole, so a last line with no newline is a write cut off mid-line: it is
    dropped and reported. Anything else that cannot be a whole line is refused by line number:
    bytes that are not UTF-8, NUL bytes (a crash mid-write), or a token that is not `key=value`,
    which is how a torn line glued to the next one reads.
    """
    path = Path(path)
    text = path.read_bytes().decode("utf-8", errors="replace").removeprefix("﻿")
    lines = text.splitlines()
    torn = bool(lines) and not text.endswith(("\n", "\r"))
    if torn:
        lines = lines[:-1]
    out = []
    for i, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        where = f"{path}, line {i}"
        if "�" in line:
            raise ValueError(f"{where}: holds bytes that are not UTF-8; the log was damaged or "
                             "edited.")
        if "\x00" in line:
            raise ValueError(f"{where}: holds NUL bytes, the mark of a write cut off by a crash. "
                             "Do not edit the log.")
        tokens = line.split()
        loose = [t for t in tokens[1:] if "=" not in t]
        if loose:
            raise ValueError(f"{where}: {loose[0]!r} is not a key=value field, which is how a line "
                             "cut off mid-write and glued to the next one reads. Do not edit the "
                             "log.")
        fields = dict(t.split("=", 1) for t in tokens[1:])
        kind = "tool" if "tool" in fields else "save" if fields.get("event") == "save" else "other"
        # The line's own fields first, so a field cannot stand in for the line number or kind.
        out.append({**fields, "line": i, "kind": kind, "utc": tokens[0]})
    return {"records": out, "torn_last_line": torn}
