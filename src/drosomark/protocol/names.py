"""The rule for names that become file names: clip keys and annotator ids.

Allowed: ASCII letters, digits, `.`, `_` and `-`, not starting or ending with a dot, not a
Windows device name (`CON`, `NUL`, `COM1`, ...), and at most `MAX_NAME_BYTES` long. Every common
filesystem accepts such a name, and every file name the tool builds from it.
"""
from __future__ import annotations

import re
from collections.abc import Iterable

# Common filesystems refuse a file name longer than this many bytes.
FILE_NAME_MAX_BYTES = 255
# The most the tool adds to a name to make a file name: the temporary file of a return zip,
# `.return_<id>_<stamp>.zip.XXXXXXXX.tmp`, adds about 50 bytes; the rest is margin.
NAME_RESERVE_BYTES = 64
MAX_NAME_BYTES = FILE_NAME_MAX_BYTES - NAME_RESERVE_BYTES

_ALLOWED = re.compile(r"[A-Za-z0-9._-]+")
_WINDOWS_FORBIDDEN = frozenset(':*?"<>|')
_WINDOWS_DEVICES = frozenset({"con", "prn", "aux", "nul",
                              *(f"com{i}" for i in range(1, 10)),
                              *(f"lpt{i}" for i in range(1, 10))})


def _check_name(value: object, what: str) -> str:
    s = str(value)
    if not s.strip():
        raise ValueError(f"the {what} is blank.")
    if any(c.isspace() for c in s):
        raise ValueError(f"{what} {s!r} holds whitespace; it is also a file name.")
    if "/" in s or "\\" in s:
        raise ValueError(f"{what} {s!r} holds a path separator; it is also a file name.")
    if s.startswith("."):
        raise ValueError(f"{what} {s!r} starts with a dot, which hides the file it names.")
    bad = sorted({c for c in s if c in _WINDOWS_FORBIDDEN})
    if bad:
        raise ValueError(f"{what} {s!r} holds {bad}, which Windows refuses in a file name.")
    if not _ALLOWED.fullmatch(s):
        raise ValueError(f"{what} {s!r} may hold only ASCII letters, digits, '.', '_' and '-'.")
    if s.endswith("."):
        raise ValueError(f"{what} {s!r} ends with a dot, which Windows drops from a file name.")
    if s.split(".")[0].lower() in _WINDOWS_DEVICES:
        raise ValueError(f"{what} {s!r} is a device name on Windows and cannot name a file there.")
    if len(s.encode("utf-8")) > MAX_NAME_BYTES:
        raise ValueError(f"{what} {s[:24]}... is {len(s)} characters long; at most "
                         f"{MAX_NAME_BYTES} fit, since the files named after it (such as "
                         f"{s[:8]}..._annotations.csv) must stay within the "
                         f"{FILE_NAME_MAX_BYTES}-byte file-name limit. Use a shorter name.")
    return s


def check_clip_key(clip_key: object) -> str:
    """`clip_key` as a string when it can name a clip's files, else ValueError."""
    return _check_name(clip_key, "clip key")


def check_annotator_id(annotator: object) -> str:
    """`annotator` as a string when it can name a ledger row, a folder and a file, else
    ValueError."""
    return _check_name(annotator, "annotator id")


def case_clash(names: Iterable[object]) -> tuple[str, str] | None:
    """The first two of `names` that differ only in letter case, or None.

    Such names collide as files on a case-insensitive filesystem (macOS and Windows by default),
    so one would overwrite the other.
    """
    seen: dict[str, str] = {}
    for n in names:
        s = str(n)
        other = seen.setdefault(s.casefold(), s)
        if other != s:
            return other, s
    return None
