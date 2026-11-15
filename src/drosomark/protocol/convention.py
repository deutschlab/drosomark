"""The written marking rules a sign-off is made under: its version line and its sha256.

A project may keep its marking rules in one text file (the convention). Every sign-off then records
two things about it: the version the file declares, which is what a person reads, and the sha256 of
its bytes, which is what pins the text. A later edit can change the version line; it cannot change
what a recorded hash refers to.

The version is found by a regular expression with one capture group, set in the configuration as
`convention.version_pattern`. The default matches a line such as ``CONVENTION VERSION: `v3` ``.

Windows line endings (CRLF) are refused. Git for Windows checks text files out with CRLF unless
told otherwise, which leaves the file identical to read but changes its bytes, so every sign-off
made from that copy would record a hash that matches no file of record.

When no convention is configured (`convention.path: null`), sign-offs carry empty stamps: an empty
version and an empty sha256. That states plainly that no written rules were recorded, rather than
inventing a placeholder that could be mistaken for a real hash.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from drosomark.config import Config

DEFAULT_VERSION_PATTERN = r"CONVENTION VERSION:\s*`([^`]+)`"


class ConventionError(ValueError):
    """The convention file cannot be used to stamp a sign-off."""


@dataclass(frozen=True)
class ConventionStamp:
    """What a sign-off records about the convention: its declared version and its sha256.

    Both are empty strings, and `path` is None, when no convention is configured.
    """

    version: str
    sha256: str
    path: Path | None

    @property
    def configured(self) -> bool:
        return self.path is not None


NO_CONVENTION = ConventionStamp(version="", sha256="", path=None)


def compile_version_pattern(pattern: str) -> re.Pattern[str]:
    """Compile `pattern`, refusing one that does not have exactly one capture group."""
    try:
        rx = re.compile(pattern)
    except re.error as exc:
        raise ConventionError(f"convention.version_pattern {pattern!r} is not a valid regular "
                              f"expression: {exc}") from exc
    if rx.groups != 1:
        raise ConventionError(f"convention.version_pattern {pattern!r} has {rx.groups} capture "
                              "groups; it needs exactly one, around the version itself")
    return rx


def version_of(path: str | Path, pattern: str = DEFAULT_VERSION_PATTERN) -> str | None:
    """The version the file declares (first match, stripped), or None when it declares none."""
    m = compile_version_pattern(pattern).search(Path(path).read_text(encoding="utf-8"))
    return m.group(1).strip() if m else None


def check_convention(path: str | Path, pattern: str = DEFAULT_VERSION_PATTERN) -> ConventionStamp:
    """The stamp for the convention at `path`, or ConventionError saying why it cannot be used.

    Refused: a missing file, a file with Windows line endings anywhere in it, a file that is not
    UTF-8, and a file that declares no version or a blank one (a blank version would match an
    empty claimed version and record a pass under no stated rules).
    """
    path = Path(path)
    if not path.is_file():
        raise ConventionError(
            f"cannot read the marking convention at {path}. Set `convention.path` to the file of "
            "record, or to null to sign off with no convention stamp.")
    data = path.read_bytes()
    if b"\r\n" in data:
        raise ConventionError(
            f"{path} has Windows line endings (CRLF). Its hash will not match the same text stored "
            "with LF, so every sign-off made from this copy would record a different convention. "
            "Nothing was written. Restore the file with LF line endings (with git: "
            "`git config core.autocrlf false`, then check the file out again).")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ConventionError(f"{path} is not UTF-8 text: {exc}") from exc
    m = compile_version_pattern(pattern).search(text)
    declared = m.group(1).strip() if m else ""
    if not declared:
        raise ConventionError(
            f"{path} has no version line matching {pattern!r}, or a blank one, so a claimed "
            "version cannot be checked against it.")
    return ConventionStamp(version=declared, sha256=hashlib.sha256(data).hexdigest(), path=path)


def configured_convention(cfg: Config) -> tuple[Path | None, str]:
    """The convention path and version pattern a configuration names.

    A relative path is read against the directory of the configuration file, or against the current
    directory when the defaults are used without a file. The path is None when none is configured.
    """
    conv = cfg["convention"]
    pattern = str(conv["version_pattern"])
    compile_version_pattern(pattern)
    if conv["path"] is None:
        return None, pattern
    p = Path(str(conv["path"])).expanduser()
    if not p.is_absolute():
        p = (cfg.source.parent if cfg.source is not None else Path.cwd()) / p
    return p, pattern


def stamp_from_config(cfg: Config) -> ConventionStamp:
    """`check_convention` on the configured file, or NO_CONVENTION when none is configured."""
    path, pattern = configured_convention(cfg)
    return NO_CONVENTION if path is None else check_convention(path, pattern)
