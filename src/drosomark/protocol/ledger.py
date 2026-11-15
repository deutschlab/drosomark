"""The sign-off ledger: one row per clip and annotator, recording that a marking pass was finished.

An annotation file with no rows is the same file whether the annotator opened the clip and judged it
empty or never opened it. The ledger tells the two apart: a row says that this annotator finished
these classes on this clip, under this convention.

Columns, in order:

    clip_key, annotator, classes, reviewed_utc, convention_version, convention_sha256

`classes` is the `|`-joined list of the label classes the pass covered, so a pass over one class
does not read as a finished clip. The two convention columns record the version the convention file
declares and the sha256 of its bytes at sign-off; both are empty when no convention is configured.
Columns added by hand after these are kept on every write.

The ledger records a claim that a pass was made. It cannot show that one was: it is written at
sign-off, after the marks, by the person who made them. What it can do is refuse every row that
would be counted as work done while recording nothing checkable, and that is what the reader and
the writer here do.
"""
from __future__ import annotations

import csv
import io
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from drosomark._io import atomic_csv, file_lock
from drosomark.config import Config
from drosomark.protocol.convention import (
    DEFAULT_VERSION_PATTERN,
    NO_CONVENTION,
    check_convention,
    configured_convention,
)
from drosomark.protocol.marks import annotation_path, close_pairs, read_annotation
from drosomark.protocol.names import check_annotator_id
from drosomark.protocol.queue import assigned_clip_keys, read_queue
from drosomark.schema import LabelSchema

__all__ = ["CLASS_SEPARATOR", "REVIEW_COLUMNS", "REVIEW_LEDGER", "SignOff", "SignOffRefused",
           "check_annotator_id", "count_double_annotated", "own_ledger_rows", "read_ledger",
           "read_ledger_from_config", "sign_off", "sign_off_from_config"]

REVIEW_LEDGER = "reviewed.csv"
REVIEW_COLUMNS = ("clip_key", "annotator", "classes", "reviewed_utc",
                  "convention_version", "convention_sha256")
CLASS_SEPARATOR = "|"
_ALWAYS_FILLED = ("clip_key", "annotator", "classes", "reviewed_utc")
_TRIMMED = ("clip_key", "annotator", "classes", "convention_version", "convention_sha256")


class SignOffRefused(ValueError):
    """A sign-off was refused. Nothing was written."""


# --------------------------------------------------------------------------------------- reading

def _roster(annotators: Iterable[str] | None) -> set[str]:
    if annotators is None or isinstance(annotators, str):
        raise TypeError("the annotator roster must be a list of ids (assignment.annotators)")
    roster = {str(a) for a in annotators}
    if not roster:
        raise ValueError("the annotator roster is empty. Set assignment.annotators to the ids "
                         "allowed to sign off; without it a misspelt id counts as a new person.")
    for a in roster:
        check_annotator_id(a)
    return roster


def _check(led: pd.DataFrame, where: str, schema: LabelSchema,
           annotators: Iterable[str], convention_required: bool) -> None:
    missing = [c for c in REVIEW_COLUMNS if c not in led.columns]
    if missing:
        remedy = ("it has no data rows, so rewrite its header" if led.empty else
                  f"it has {len(led)} data row(s): migrate them by hand, and do not delete it, "
                  "since nothing else records these sign-offs")
        raise ValueError(f"{where}: missing column(s) {missing}; expected {list(REVIEW_COLUMNS)}. "
                         f"{remedy}.")
    if led.empty:
        return
    for col in _ALWAYS_FILLED:
        blank = led.index[led[col].str.strip() == ""].tolist()
        if blank:
            raise ValueError(f"{where}: {len(blank)} row(s) have an empty `{col}` (e.g. row "
                             f"{blank[0] + 2}). A sign-off with a blank field asserts a pass "
                             "nobody can attribute or check.")
    for col in _TRIMMED:
        ragged = led.index[led[col] != led[col].str.strip()].tolist()
        if ragged:
            raise ValueError(f"{where}: {len(ragged)} row(s) have leading or trailing whitespace "
                             f"in `{col}` (e.g. row {ragged[0] + 2}, {led.loc[ragged[0], col]!r}). "
                             "Two spellings of one name compare unequal, so one annotator could "
                             "be counted twice. Trim the field.")
    version_set = led["convention_version"] != ""
    sha_set = led["convention_sha256"] != ""
    half = led.index[version_set != sha_set].tolist()
    if half:
        raise ValueError(f"{where}: row {half[0] + 2} has only one of convention_version and "
                         "convention_sha256. Both are empty when no convention is configured, and "
                         "both are filled when one is.")
    if convention_required and not version_set.all():
        r = led.index[~version_set].tolist()[0]
        raise ValueError(f"{where}: row {r + 2} carries no convention stamp, but this project "
                         "marks under a convention, so which rules governed that pass is unknown.")
    bad_hex = led.index[sha_set & ~led["convention_sha256"].str.fullmatch(r"[0-9a-f]{64}")]
    if len(bad_hex):
        r = bad_hex[0]
        raise ValueError(f"{where}: row {r + 2} has convention_sha256 "
                         f"{led.loc[r, 'convention_sha256']!r}, which is not 64 lowercase hex, so "
                         "it can be compared with no file.")
    roster = {str(a) for a in annotators}
    off = sorted(set(led["annotator"]) - roster)
    if off:
        raise ValueError(f"{where}: annotator(s) {off} are not in the roster {sorted(roster)}. "
                         "A misspelt id would count as a second person.")
    parts = {c for cell in led["classes"] for c in cell.split(CLASS_SEPARATOR)}
    unknown = sorted(parts - set(schema.names))
    if unknown:
        raise ValueError(f"{where}: class name(s) {unknown} are not in {list(schema.names)}. "
                         "A pass recorded against an unknown class reviews nothing while the row "
                         "still reads as work done.")
    dupes = led.duplicated(subset=["clip_key", "annotator"], keep=False)
    if dupes.any():
        first = led.loc[dupes, ["clip_key", "annotator"]].iloc[0].to_dict()
        raise ValueError(f"{where}: {int(dupes.sum())} rows repeat a (clip_key, annotator) pair "
                         f"(e.g. {first}), which counts one pass twice. To record a re-review, "
                         "edit the existing row.")


def _parse(source: str | Path | io.StringIO, where: str) -> pd.DataFrame:
    try:
        return pd.read_csv(source, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"{where} is empty, not even a header row. That is a cut-off write: an "
                         f"empty ledger still carries the header {list(REVIEW_COLUMNS)}.") from exc


def read_ledger(path: str | Path, schema: LabelSchema, annotators: Iterable[str],
                convention_required: bool = False) -> pd.DataFrame | None:
    """The ledger at `path`, validated, with every cell as a string, or None when there is no file.

    None and an empty frame are different states: no file means nothing records which clips were
    finished, a header with no rows means the record exists and nothing is signed off yet.

    Refused: an empty file, a missing column, a blank clip, annotator, classes or time, whitespace
    around a field, a convention stamp with only one of its two fields, a sha256 that is not 64
    lowercase hex, a class not in `schema`, a repeated (clip_key, annotator), an annotator outside
    the roster `annotators`, and a row with no convention stamp when `convention_required`. An
    empty roster is refused too: it would admit no row and say nothing about why.
    """
    roster = _roster(annotators)
    path = Path(path)
    if not path.exists():
        return None
    led = _parse(path, str(path))
    _check(led, str(path), schema, roster, convention_required)
    return led


def read_ledger_from_config(cfg: Config, path: str | Path) -> pd.DataFrame | None:
    """`read_ledger` with the configured roster, requiring a convention stamp on every row when a
    convention is configured."""
    conv_path, _ = configured_convention(cfg)
    return read_ledger(path, cfg.schema, cfg["assignment"]["annotators"],
                       convention_required=conv_path is not None)


def count_double_annotated(rows: pd.DataFrame | None,
                           person_of: Mapping[str, str] | None = None) -> int:
    """Clips carrying sign-offs from two or more distinct people.

    An annotator id may be a pass rather than a person (one person marking twice, under two ids).
    `person_of` maps such ids to the person; an id it does not name is its own person. One person's
    two passes are one opinion twice, so they do not make a clip double-annotated.

    This counts clips somebody asserted they finished, not marks two people both made. The caller
    restricts `rows` to the clips being reported on; this function cannot tell which those are.
    """
    if rows is None or len(rows) == 0:
        return 0
    people = rows["annotator"].astype(str).map(lambda a: (person_of or {}).get(a, a))
    per_clip = rows.assign(_person=people).groupby("clip_key")["_person"].nunique()
    return int((per_clip > 1).sum())


def own_ledger_rows(ledger: str | Path, annotator: str) -> bytes | None:
    """This annotator's rows of the ledger, under its header, as the file's own bytes, or None when
    it holds no row of theirs.

    Lines are kept byte for byte, so a returned row is exactly the row that was signed. A blank line
    is skipped. A row that does not parse on its own line (a quoted line break) is refused, since
    its lines could not be picked out safely.
    """
    ledger = Path(ledger)
    lines = ledger.read_bytes().splitlines(keepends=True)
    if not lines:
        raise ValueError(f"{ledger} is empty, not even a header row, so it cannot be packaged.")
    header = next(csv.reader([lines[0].decode("utf-8").lstrip("﻿")]))
    if "annotator" not in header:
        raise ValueError(f"{ledger} has no `annotator` column, so its rows cannot be told apart.")
    col = header.index("annotator")
    keep = [lines[0]]
    for ln in lines[1:]:
        if not ln.strip():
            continue
        row = next(csv.reader([ln.decode("utf-8")]))
        if len(row) != len(header):
            raise ValueError(f"{ledger}: a row does not parse on its own line ({ln[:60]!r}), so "
                             "this annotator's rows cannot be picked out safely.")
        if row[col] == annotator:
            keep.append(ln)
    return b"".join(keep) if len(keep) > 1 else None


# --------------------------------------------------------------------------------------- writing

@dataclass(frozen=True)
class SignOff:
    """What one sign-off wrote, and the counts to show the annotator afterwards.

    `n_mine` and `n_assigned` count this annotator's signed and assigned clips; `n_any` the queue
    clips with at least one sign-off; `n_double` those signed off by two or more distinct people.
    """

    path: Path
    rows: pd.DataFrame
    created: bool
    n_mine: int
    n_assigned: int
    n_any: int
    n_queue: int
    n_double: int

    def lines(self) -> list[str]:
        """The sign-off as sentences, for a terminal or a status line."""
        out = []
        if self.created:
            out.append(f"created the sign-off ledger at {self.path}")
        r = self.rows.iloc[0]
        out.append(f"signed off {len(self.rows)} clip(s) for {r['annotator']!r} on "
                   f"{r['classes'].replace(CLASS_SEPARATOR, '+')} -> {self.path}")
        out.append(f"you have signed off {self.n_mine} of your {self.n_assigned} clip(s); "
                   f"{self.n_any} of {self.n_queue} in the queue carry at least one sign-off, and "
                   f"{self.n_double} carry sign-offs from two or more people.")
        return out


def _classes(classes: Iterable[str] | str | None, schema: LabelSchema) -> list[str]:
    if classes is None:
        return list(schema.names)
    raw = classes.split(",") if isinstance(classes, str) else [str(c) for c in classes]
    given = {c.strip() for c in raw if c.strip()}
    unknown = sorted(given - set(schema.names))
    if unknown or not given:
        raise SignOffRefused(f"classes must be a non-empty subset of {list(schema.names)}, got "
                             f"{classes!r}. A pass over an unknown class reviews nothing while "
                             "still reading as work done. Nothing was written.")
    return [n for n in schema.names if n in given]


PerClip = Mapping[str, int] | Callable[[str], int]


def _per_clip(source: PerClip, key: str, what: str) -> int:
    try:
        value = source(key) if callable(source) else source[key]
    except KeyError:
        raise SignOffRefused(f"no {what} is known for clip {key}. Nothing was written.") from None
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < 1:
        raise SignOffRefused(f"the {what} of clip {key} must be a positive whole number, got "
                             f"{value!r}. Nothing was written.")
    return int(value)


def _check_annotation_files(keys: Sequence[str], annotator_dir: Path, schema: LabelSchema,
                            chosen: Sequence[str], clip_rate: PerClip,
                            clip_channels: PerClip | None, duplicate_warn_ms: float) -> None:
    """Refuse the sign-off unless every clip's annotation file exists, reads for scoring, and holds
    no two marks of a signed-off point class closer than `duplicate_warn_ms`."""
    tol_ms = float(duplicate_warn_ms)
    if not tol_ms > 0:
        raise SignOffRefused(f"duplicate_warn_ms must be positive, got {duplicate_warn_ms!r}. "
                             "Nothing was written.")
    points = [c.name for c in schema.points if c.name in chosen]
    for k in keys:
        f = annotation_path(annotator_dir, k)
        if not f.is_file():
            raise SignOffRefused(
                f"no annotation file for {k} at {f}. A clip you were given always has one; if it "
                "is gone, ask before restoring it, since restoring a whole folder replaces every "
                "other mark. Nothing was written.")
        n_ch = None if clip_channels is None else _per_clip(clip_channels, k, "channel count")
        try:
            ann = read_annotation(f, schema, n_ch)
        except ValueError as exc:
            raise SignOffRefused(f"{f} cannot be read as an annotation, so signing it off would "
                                 f"record a pass over a file the scoring refuses. {exc} Nothing "
                                 "was written.") from exc
        if ann.empty or not points:
            continue
        fs = _per_clip(clip_rate, k, "sample rate")
        for name in points:
            t = np.sort(ann.loc[ann["name"].astype(str) == name, "start_seconds"]
                        .astype(float).to_numpy())
            n = np.round(t * fs).astype(np.int64).tolist()
            close = close_pairs(n, fs, tol_ms)
            if close:
                i = close[0][0]
                raise SignOffRefused(
                    f"{k} has {len(close)} pair(s) of {name} marks closer than {tol_ms:g} ms (e.g. "
                    f"{t[i]:.6f} and {t[i + 1]:.6f} s), which is one event marked twice. Delete "
                    "one of each pair, then sign off again. Nothing was written.")


def sign_off(ledger: str | Path, annotator: str, clip_keys: Sequence[str], *,
             schema: LabelSchema, annotators: Iterable[str], queue_keys: Sequence[str],
             assigned: Sequence[str], annotator_dir: str | Path, clip_rate: PerClip,
             duplicate_warn_ms: float, clip_channels: PerClip | None = None,
             classes: Iterable[str] | str | None = None,
             convention_version: str | None = None,
             convention_path: str | Path | None = None,
             version_pattern: str = DEFAULT_VERSION_PATTERN,
             person_of: Mapping[str, str] | None = None,
             utc: datetime | None = None) -> SignOff:
    """Append one row per clip in `clip_keys` for `annotator` to the ledger at `ledger`.

    `annotators` is the roster of ids allowed to sign off. `classes` defaults to every class of
    `schema` and is stored in schema order. `queue_keys` is the whole queue and `assigned` the clips
    this annotator was given; `sign_off_from_config` derives both from the queue file and the
    assignment rule, which is the way to call this unless the caller already holds them.

    Each clip's annotation file is `annotation_path(annotator_dir, clip_key)`. `clip_rate` gives
    each clip's sample rate and `clip_channels` (optional) its channel count, each as a mapping or a
    function of the clip key. With a convention configured (`convention_path`), `convention_version`
    is required and must equal the version the file declares; the file is read and hashed now, so
    the row records the rules as they stand at sign-off.

    Every refusal raises SignOffRefused before anything is written: a blank, malformed or
    unrostered annotator; unknown classes; a clip in no row of the queue, or not assigned to this
    annotator; a clip given twice; a clip with no annotation file, or one `read_annotation` refuses,
    or with two marks of a signed-off point class closer than `duplicate_warn_ms` (one event marked
    twice); a missing, CRLF or unversioned convention, or a version that does not match it; a
    version given with no convention configured; a ledger the reader refuses, including a row with
    no convention stamp when a convention is configured; a clip this annotator already signed off
    (a repeat is refused, not updated, so a later narrower pass cannot replace an earlier one
    unseen); and a clip already signed off by anyone under a different convention, so one clip's
    records are never made under two sets of rules.

    The ledger is read, checked and rewritten under a lock (`<ledger>.lock`), so sign-offs made
    at the same time by other processes or threads all keep their rows.
    """
    ledger = Path(ledger)
    try:
        roster = _roster(annotators)
        annotator = check_annotator_id(annotator)
    except (TypeError, ValueError) as exc:
        raise SignOffRefused(f"{exc} Nothing was written.") from exc
    if annotator not in roster:
        raise SignOffRefused(f"unknown annotator {annotator!r}; the roster is {sorted(roster)}. "
                             "Nothing was written.")
    chosen = _classes(classes, schema)
    keys = [str(k) for k in clip_keys]
    if not keys:
        raise SignOffRefused("no clip was given. Nothing was written.")
    if len(set(keys)) != len(keys):
        raise SignOffRefused("the same clip was given twice in one sign-off; it would make two "
                             "rows for one pass. Nothing was written.")
    queue = [str(k) for k in queue_keys]
    unknown = [k for k in keys if k not in set(queue)]
    if unknown:
        raise SignOffRefused(f"{len(unknown)} clip(s) are in no row of the queue (e.g. "
                             f"{unknown[0]}). Nothing was written.")
    mine_assigned = [str(k) for k in assigned]
    unassigned = [k for k in keys if k not in set(mine_assigned)]
    if unassigned:
        raise SignOffRefused(
            f"{len(unassigned)} clip(s) were never assigned to annotator {annotator!r} (e.g. "
            f"{unassigned[0]}); they hold {len(mine_assigned)} of {len(queue)} clips. Signing off "
            "a clip you were not given records it as opened and empty. Nothing was written.")

    if convention_path is None:
        if convention_version is not None and str(convention_version).strip():
            raise SignOffRefused(
                f"a convention version ({convention_version!r}) was given, but no convention is "
                "configured, so it cannot be checked against any file. Nothing was written.")
        stamp = NO_CONVENTION
    else:
        claimed = "" if convention_version is None else str(convention_version).strip()
        if not claimed:
            raise SignOffRefused("this project marks under a convention, so the version you "
                                 "marked under is required. Nothing was written.")
        try:
            stamp = check_convention(convention_path, version_pattern)
        except ValueError as exc:
            raise SignOffRefused(f"{exc} Nothing was written.") from exc
        if stamp.version != claimed:
            raise SignOffRefused(
                f"convention version {claimed!r} does not match {stamp.path}, which declares "
                f"{stamp.version!r}. Pass the version the convention states, or the row records a "
                "pass against rules you did not read. Nothing was written.")
    required = convention_path is not None

    _check_annotation_files(keys, Path(annotator_dir), schema, chosen, clip_rate, clip_channels,
                            duplicate_warn_ms)

    ledger.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(ledger):
        try:
            led = read_ledger(ledger, schema, roster, convention_required=required)
        except ValueError as exc:
            raise SignOffRefused(f"{exc} Nothing was written.") from exc
        created = led is None
        if led is None:
            led = pd.DataFrame(columns=list(REVIEW_COLUMNS), dtype=str)
        mine_rows = set(zip(led["clip_key"], led["annotator"], strict=True))
        repeats = [k for k in keys if (k, annotator) in mine_rows]
        if repeats:
            raise SignOffRefused(
                f"{len(repeats)} clip(s) already carry a sign-off by {annotator!r} (e.g. "
                f"{repeats[0]}). Nothing was written. To record a re-review, edit that row in "
                f"{ledger}; a second row would count one pass twice.")
        prior = led[led["clip_key"].isin(keys)]
        clash = prior[(prior["convention_version"] != stamp.version)
                      | (prior["convention_sha256"] != stamp.sha256)]
        if len(clash):
            r = clash.iloc[0]
            raise SignOffRefused(
                f"{len(clash)} clip(s) already carry a sign-off under a different convention (e.g. "
                f"{r['clip_key']}: version {r['convention_version']!r}, sha256 "
                f"{r['convention_sha256'][:12] or 'none'}; now {stamp.version!r}, "
                f"{stamp.sha256[:12] or 'none'}). A clip's records must be made under one set of "
                "rules: re-mark it under one convention rather than continuing. Nothing was "
                "written.")

        when = (utc or datetime.now(UTC)).isoformat(timespec="seconds")
        new = pd.DataFrame([{"clip_key": k, "annotator": annotator,
                             "classes": CLASS_SEPARATOR.join(chosen), "reviewed_utc": when,
                             "convention_version": stamp.version,
                             "convention_sha256": stamp.sha256}
                            for k in keys], columns=list(REVIEW_COLUMNS), dtype=str)
        extra = [c for c in led.columns if c not in REVIEW_COLUMNS]
        out = (pd.concat([led, new], ignore_index=True) if len(led) else new.assign(
            **{c: "" for c in extra}))[list(REVIEW_COLUMNS) + extra].fillna("")
        # Checked through the reader before the write, so a refused row never reaches the file.
        buf = io.StringIO()
        out.to_csv(buf, index=False, lineterminator="\n")
        buf.seek(0)
        try:
            _check(_parse(buf, str(ledger)), str(ledger), schema, roster, required)
        except ValueError as exc:
            raise SignOffRefused(f"{exc} Nothing was written.") from exc
        atomic_csv(out, ledger)

    in_queue = out[out["clip_key"].isin(set(queue))]
    signed_mine = set(in_queue.loc[in_queue["annotator"] == annotator, "clip_key"])
    return SignOff(path=ledger, rows=new, created=created,
                   n_mine=sum(1 for k in mine_assigned if k in signed_mine),
                   n_assigned=len(mine_assigned), n_any=int(in_queue["clip_key"].nunique()),
                   n_queue=len(queue), n_double=count_double_annotated(in_queue, person_of))


def sign_off_from_config(cfg: Config, ledger: str | Path, annotator: str,
                         clip_keys: Sequence[str], *, queue_path: str | Path,
                         clip_set: Iterable[str], annotator_dir: str | Path, clip_rate: PerClip,
                         classes: Iterable[str] | str | None = None,
                         convention_version: str | None = None,
                         utc: datetime | None = None) -> SignOff:
    """`sign_off` with everything the configuration decides taken from `cfg`.

    The queue is read from `queue_path` and must name exactly the clips in `clip_set`; the clips
    this annotator was given follow from it under `assignment.rule`, so a caller cannot disagree
    with the queue about who holds what. The roster, the person behind each id, the convention, the
    duplicate threshold and (when `channels.count` is set) the channel count come from `cfg` too.
    """
    a = cfg["assignment"]
    try:
        queue = read_queue(queue_path, clip_set)
        assigned = assigned_clip_keys(queue, annotator, a["rule"], a["coverage_annotator"])
        conv_path, pattern = configured_convention(cfg)
    except (OSError, ValueError) as exc:
        raise SignOffRefused(f"{exc} Nothing was written.") from exc
    n = cfg.n_channels
    return sign_off(ledger, annotator, clip_keys, schema=cfg.schema, annotators=a["annotators"],
                    queue_keys=queue, assigned=assigned, annotator_dir=annotator_dir,
                    clip_rate=clip_rate, duplicate_warn_ms=cfg["marking"]["duplicate_warn_ms"],
                    clip_channels=None if n is None else (lambda _k: n),
                    classes=classes, convention_version=convention_version,
                    convention_path=conv_path, version_pattern=pattern,
                    person_of=a["person_of"], utc=utc)
