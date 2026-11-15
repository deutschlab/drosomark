"""The rule for names that become file names: clip keys and annotator ids.

A clip key names its annotation file and its notes line; an annotator id names a ledger row, a
folder and a returned zip. Both are therefore held to one rule that every common filesystem accepts:
ASCII letters, digits, `.`, `_` and `-`, not starting or ending with a dot, and not a name Windows
reserves for a device (`CON`, `NUL`, `COM1`, ...). That excludes whitespace, path separators and the
characters Windows refuses in a file name (`: * ? " < > |`).
"""
from __future__ import annotations

import re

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
    return s


def check_clip_key(clip_key: object) -> str:
    """`clip_key` as a string when it can name a clip's files, else ValueError."""
    return _check_name(clip_key, "clip key")


def check_annotator_id(annotator: object) -> str:
    """`annotator` as a string when it can name a ledger row, a folder and a file, else
    ValueError."""
    return _check_name(annotator, "annotator id")
