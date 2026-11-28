"""The sign-off ledger: one row per clip and annotator, recording a finished marking pass.

An empty annotation file looks the same whether the clip was opened or not. A ledger row says this
annotator finished these classes on this clip under this convention. Columns: `clip_key, annotator,
classes, reviewed_utc, convention_version, convention_sha256, annotation_sha256, clip_sha256,
samplerate, n_samples`. `classes` is `|`-joined, the convention columns are empty when none is
configured, and extra columns are kept. `clip_sha256`, `samplerate` and `n_samples` describe the
audio the marks were made on. They are blank when the caller did not give them, and read as blank
when a ledger lacks them.

`annotation_sha256` is the sha256 of the marks file the row vouches for, as it was checked. A file
whose bytes differ reads as changed since its sign-off, and signing it off again replaces the row. A
ledger without the column, or a row with it blank, reads as unverified: the marks it vouches for
cannot be told from later edits, and the gold export refuses it until the clip is signed off again.
"""
from __future__ import annotations

import csv
import io
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from drosomark._io import atomic_bytes, atomic_csv, file_lock
from drosomark.config import Config
from drosomark.protocol.convention import (
    DEFAULT_VERSION_PATTERN,
    NO_CONVENTION,
    check_convention,
    configured_convention,
)
from drosomark.protocol.marks import (
    annotation_path,
    close_pairs,
    empty_marks_bytes,
    folder_lock,
    read_annotation,
    sha256_of,
)
from drosomark.protocol.names import check_annotator_id
from drosomark.protocol.queue import assigned_clip_keys, read_queue
from drosomark.schema import LabelSchema

__all__ = ["ANNOTATION_SHA256", "AUDIO_COLUMNS", "CHANGED", "CLASS_SEPARATOR", "CLIP_SHA256",
           "CURRENT", "N_SAMPLES", "REQUIRED_COLUMNS", "SAMPLERATE",
           "REVIEW_COLUMNS", "REVIEW_LEDGER", "SignOff", "SignOffRefused", "UNVERIFIED",
           "check_annotator_id", "check_ledger_rows", "count_double_annotated", "own_ledger_rows",
           "read_ledger", "read_ledger_from_config", "sign_off", "sign_off_from_config",
           "sign_off_state", "signed_state"]

REVIEW_LEDGER = "reviewed.csv"
ANNOTATION_SHA256 = "annotation_sha256"
# Every row has these; `annotation_sha256` is read as blank when a ledger lacks it.
REQUIRED_COLUMNS = ("clip_key", "annotator", "classes", "reviewed_utc",
                    "convention_version", "convention_sha256")
CLIP_SHA256 = "clip_sha256"
SAMPLERATE = "samplerate"
N_SAMPLES = "n_samples"
AUDIO_COLUMNS = (CLIP_SHA256, SAMPLERATE, N_SAMPLES)
REVIEW_COLUMNS = (*REQUIRED_COLUMNS, ANNOTATION_SHA256, *AUDIO_COLUMNS)
_OPTIONAL = (ANNOTATION_SHA256, *AUDIO_COLUMNS)    # read as blank when a ledger lacks them
CLASS_SEPARATOR = "|"
# What a sign-off row says of the marks file it vouches for.
CURRENT = "current"          # the file's bytes are the ones signed off
CHANGED = "changed"          # the file changed (or is gone) since the sign-off
UNVERIFIED = "unverified"    # the row records no annotation_sha256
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
    missing = [c for c in REQUIRED_COLUMNS if c not in led.columns]
    if missing:
        remedy = ("it has no data rows, so rewrite its header" if led.empty else
                  f"it has {len(led)} data row(s): migrate them by hand, and do not delete it, "
                  "since nothing else records these sign-offs")
        raise ValueError(f"{where}: missing column(s) {missing}; expected {list(REVIEW_COLUMNS)}. "
                         f"{remedy}.")
    for col in _OPTIONAL:
        if col not in led.columns:
            led[col] = ""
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
    for col in ("convention_sha256", ANNOTATION_SHA256, CLIP_SHA256):
        cell = led[col].astype(str)
        bad_hex = led.index[(cell != "") & ~cell.str.fullmatch(r"[0-9a-f]{64}")]
        if len(bad_hex):
            r = bad_hex[0]
            raise ValueError(f"{where}: row {r + 2} has {col} {led.loc[r, col]!r}, which is not "
                             "64 lowercase hex, so it can be compared with no file.")
    for col in (SAMPLERATE, N_SAMPLES):
        cell = led[col].astype(str)
        bad = led.index[(cell != "") & ~cell.str.fullmatch(r"[1-9]\d*")]
        if len(bad):
            r = bad[0]
            raise ValueError(f"{where}: row {r + 2} has {col} {led.loc[r, col]!r}, which is not "
                             "a positive whole number.")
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


def check_ledger_rows(led: pd.DataFrame, where: str, schema: LabelSchema,
                      annotators: Iterable[str], convention_required: bool) -> None:
    """Refuse ledger rows that `read_ledger` would refuse; `where` names them in the message.

    A frame without `annotation_sha256` or the audio columns gains them, blank."""
    _check(led, where, schema, _roster(annotators), convention_required)


def _parse(source: str | Path | io.StringIO, where: str) -> pd.DataFrame:
    try:
        return pd.read_csv(source, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"{where} is empty, not even a header row. That is a cut-off write: an "
                         f"empty ledger still carries the header {list(REVIEW_COLUMNS)}.") from exc


def read_ledger(path: str | Path, schema: LabelSchema, annotators: Iterable[str],
                convention_required: bool = False) -> pd.DataFrame | None:
    """The ledger at `path`, validated, every cell a string, or None when there is no file.

    Refused: an empty file or roster, a missing column, a blank or padded field, a half-filled
    convention stamp, a bad sha256, an unknown class or annotator, a repeated (clip_key, annotator),
    and a row with no stamp when `convention_required`.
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


def sign_off_state(row: Mapping[str, str], annotation_file: str | Path) -> str:
    """CURRENT when `annotation_file` holds the bytes `row` signed off, CHANGED when it differs
    or is gone, UNVERIFIED when the row records no `annotation_sha256`."""
    want = str(row.get(ANNOTATION_SHA256, "") or "")
    if not want:
        return UNVERIFIED
    f = Path(annotation_file)
    if not f.is_file():
        return CHANGED
    return CURRENT if sha256_of(f.read_bytes()) == want else CHANGED


def signed_state(rows: pd.DataFrame | None, annotator_dir: str | Path, clip_key: str,
                 annotator: str) -> str | None:
    """`sign_off_state` of `annotator`'s row for `clip_key` in `rows`, or None when there is none.

    CHANGED means the clip was edited after its sign-off and must be signed off again before it
    counts as done.
    """
    if rows is None or not len(rows):
        return None
    mine = rows[(rows["clip_key"] == clip_key) & (rows["annotator"] == annotator)]
    if mine.empty:
        return None
    return sign_off_state(mine.iloc[0], annotation_path(annotator_dir, clip_key))


def count_double_annotated(rows: pd.DataFrame | None,
                           person_of: Mapping[str, str] | None = None) -> int:
    """The number of clips signed off by two or more distinct people.

    `person_of` maps an id that is one pass of a person to that person; any other id is its own
    person. The caller restricts `rows` to the clips being reported on.
    """
    if rows is None or len(rows) == 0:
        return 0
    people = rows["annotator"].astype(str).map(lambda a: (person_of or {}).get(a, a))
    per_clip = rows.assign(_person=people).groupby("clip_key")["_person"].nunique()
    return int((per_clip > 1).sum())


def own_ledger_rows(ledger: str | Path, annotator: str) -> bytes | None:
    """This annotator's ledger rows under its header, byte for byte, or None when there are none.

    Blank lines are skipped. A row that does not parse on its own line is refused.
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

    - `n_mine`, `n_assigned`: this annotator's signed and assigned clips.
    - `n_any`: the queue clips with at least one sign-off.
    - `n_double`: the queue clips signed off by two or more distinct people.
    - `emptied`: the clips that had no marks file, for which a header-only one was written.
    - `resigned`: the clips whose earlier row was replaced, because their marks changed since it.
    """

    path: Path
    rows: pd.DataFrame
    created: bool
    n_mine: int
    n_assigned: int
    n_any: int
    n_queue: int
    n_double: int
    emptied: tuple[str, ...] = ()
    resigned: tuple[str, ...] = ()

    def lines(self) -> list[str]:
        """The sign-off as sentences, for a terminal or a status line."""
        out = []
        if self.created:
            out.append(f"created the sign-off ledger at {self.path}")
        r = self.rows.iloc[0]
        out.append(f"signed off {len(self.rows)} clip(s) for {r['annotator']!r} on "
                   f"{r['classes'].replace(CLASS_SEPARATOR, '+')} -> {self.path}")
        if self.emptied:
            out.append(f"{len(self.emptied)} clip(s) had no marks file ({_eg(self.emptied)}); an "
                       "empty one was written: every class examined, none present.")
        if self.resigned:
            out.append(f"{len(self.resigned)} clip(s) were changed since their sign-off "
                       f"({_eg(self.resigned)}); their sign-off records the marks as they are.")
        out.append(f"you have signed off {self.n_mine} of your {self.n_assigned} clip(s); "
                   f"{self.n_any} of {self.n_queue} in the queue carry at least one sign-off, and "
                   f"{self.n_double} carry sign-offs from two or more people.")
        return out


def _eg(keys: Sequence[str]) -> str:
    return keys[0] if len(keys) == 1 else f"e.g. {keys[0]}"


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
PerClipText = Mapping[str, str] | Callable[[str], str]


def _per_clip(source: PerClip, key: str, what: str) -> int:
    try:
        value = source(key) if callable(source) else source[key]
    except KeyError:
        raise SignOffRefused(f"no {what} is known for clip {key}. Nothing was written.") from None
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < 1:
        raise SignOffRefused(f"the {what} of clip {key} must be a positive whole number, got "
                             f"{value!r}. Nothing was written.")
    return int(value)


def _clip_sha(source: PerClipText, key: str) -> str:
    try:
        value = source(key) if callable(source) else source[key]
    except KeyError:
        raise SignOffRefused(f"no clip sha256 is known for clip {key}. Nothing was "
                             "written.") from None
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise SignOffRefused(f"the clip sha256 of {key} must be 64 lowercase hex, got {value!r}. "
                             "Nothing was written.")
    return value


def _check_annotation_files(keys: Sequence[str], annotator_dir: Path, schema: LabelSchema,
                            chosen: Sequence[str], rate: Mapping[str, int],
                            channels: Mapping[str, int | None],
                            samples: Mapping[str, int | None],
                            duplicate_warn_ms: float) -> dict[str, bytes | None]:
    """Each clip's marks file bytes as checked, None for a clip with no file.

    Refuses the sign-off unless every file reads for scoring, every mark is on the clip's sample
    grid (and, given a length, inside the clip), and no two marks of a signed-off point class
    are closer than `duplicate_warn_ms`. The caller holds the folder's lock.
    """
    tol_ms = float(duplicate_warn_ms)
    points = [c.name for c in schema.points if c.name in chosen]
    out: dict[str, bytes | None] = {}
    for k in keys:
        f = annotation_path(annotator_dir, k)
        if not f.is_file():
            out[k] = None
            continue
        data = f.read_bytes()
        out[k] = data
        fs = rate[k]
        try:
            ann = read_annotation(f, schema, channels[k], fs=fs, n_samples=samples[k], data=data)
        except ValueError as exc:
            raise SignOffRefused(f"{f} cannot be read as an annotation, so signing it off would "
                                 f"record a pass over a file the scoring refuses. "
                                 f"{str(exc).rstrip('.')}. Nothing was written.") from exc
        if ann.empty or not points:
            continue
        for name in points:
            t = np.sort(ann.loc[ann["name"].astype(str) == name, "start_seconds"]
                        .astype(float).to_numpy())
            at = np.round(t * fs).astype(np.int64).tolist()
            close = close_pairs(at, fs, tol_ms)
            if close:
                i = close[0][0]
                raise SignOffRefused(
                    f"{k} has {len(close)} pair(s) of {name} marks closer than {tol_ms:g} ms (e.g. "
                    f"{t[i]:.6f} and {t[i + 1]:.6f} s), which is one event marked twice. Delete "
                    "one of each pair, then sign off again. Nothing was written.")
    return out


def sign_off(ledger: str | Path, annotator: str, clip_keys: Sequence[str], *,
             schema: LabelSchema, annotators: Iterable[str], queue_keys: Sequence[str],
             assigned: Sequence[str], annotator_dir: str | Path, clip_rate: PerClip,
             duplicate_warn_ms: float, clip_channels: PerClip | None = None,
             clip_samples: PerClip | None = None,
             clip_sha256: PerClipText | None = None,
             expected_sha256: Mapping[str, str | None] | None = None,
             classes: Iterable[str] | str | None = None,
             convention_version: str | None = None,
             convention_path: str | Path | None = None,
             version_pattern: str = DEFAULT_VERSION_PATTERN,
             person_of: Mapping[str, str] | None = None,
             utc: datetime | None = None) -> SignOff:
    """Append one row per clip in `clip_keys` for `annotator` to `ledger`.

    `classes` defaults to every schema class. `clip_rate`, `clip_channels` and `clip_samples` give
    each clip's rate, channel count and length in samples, and `clip_sha256` the sha256 of its audio
    file, each as a mapping or a function of the key. The row records the rate, length and audio
    sha256. `expected_sha256` gives the sha256 of each marks file as the caller showed it (None for
    no file); a clip whose file differs is refused. `sign_off_from_config` derives `queue_keys` and
    `assigned` from the queue file.

    The annotator folder's lock (`folder_lock`) and the ledger's lock are held from the check to the
    write, so the row's `annotation_sha256` is of the bytes checked. A clip with no marks file gets
    a header-only one (every class examined, none present), removed again if the ledger write fails.
    A clip this annotator signed off is signed off again in place of its row when its marks changed
    since, its row records no hash, or its row covers fewer classes.

    Raises SignOffRefused, writing nothing, for:

    - an invalid or unrostered annotator, or unknown classes;
    - no clip, a repeated clip, or a clip not in the queue or not assigned;
    - a clip with no known rate (or length, channel count or audio sha256 when those are given);
    - an unreadable annotation file, a mark off the sample grid or outside the clip, two point marks
      closer than `duplicate_warn_ms`, or a marks file other than `expected_sha256` says;
    - a missing, CRLF or unversioned convention, a version mismatch, or a version given with none;
    - a ledger the reader refuses;
    - a clip this annotator already signed off with these very marks for these classes, or one
      signed off under another convention.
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
    annotator_dir = Path(annotator_dir)
    tol_ms = float(duplicate_warn_ms)
    if not tol_ms > 0:
        raise SignOffRefused(f"duplicate_warn_ms must be positive, got {duplicate_warn_ms!r}. "
                             "Nothing was written.")
    # Every clip's audio facts are known before any lock is taken, file or no file.
    rate = {k: _per_clip(clip_rate, k, "sample rate") for k in keys}
    channels = {k: None if clip_channels is None else _per_clip(clip_channels, k, "channel count")
                for k in keys}
    samples = {k: None if clip_samples is None else _per_clip(clip_samples, k,
                                                               "length in samples")
               for k in keys}
    audio = {k: "" if clip_sha256 is None else _clip_sha(clip_sha256, k) for k in keys}

    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as held:
        # The annotator's folder first, then the ledger: every writer takes them in this order.
        held.enter_context(folder_lock(annotator_dir))
        checked = _check_annotation_files(keys, annotator_dir, schema, chosen, rate, channels,
                                          samples, tol_ms)
        if expected_sha256 is not None:
            seen = {k: None if b is None else sha256_of(b) for k, b in checked.items()}
            moved = [k for k in keys if k not in expected_sha256 or expected_sha256[k] != seen[k]]
            if moved:
                raise SignOffRefused(
                    f"{len(moved)} clip(s) have a marks file other than the one shown (e.g. "
                    f"{moved[0]}): it changed after it was read. Reload the clip, check it, and "
                    "sign off again. Nothing was written.")
        empty = empty_marks_bytes()
        sha = {k: sha256_of(empty if b is None else b) for k, b in checked.items()}
        held.enter_context(file_lock(ledger))
        try:
            led = read_ledger(ledger, schema, roster, convention_required=required)
        except ValueError as exc:
            raise SignOffRefused(f"{exc} Nothing was written.") from exc
        created = led is None
        if led is None:
            led = pd.DataFrame(columns=list(REVIEW_COLUMNS), dtype=str)
        own = led[(led["annotator"] == annotator) & led["clip_key"].isin(keys)]
        repeats = [k for k, h, c in zip(own["clip_key"], own[ANNOTATION_SHA256],
                                        own["classes"], strict=True)
                   if h == sha[k] and set(chosen) <= set(c.split(CLASS_SEPARATOR))]
        if repeats:
            raise SignOffRefused(
                f"{len(repeats)} clip(s) already carry a sign-off by {annotator!r} of these very "
                f"marks and classes (e.g. {repeats[0]}). Nothing was written. A second row would "
                "count one pass twice.")
        resigned = tuple(k for k in keys if k in set(own["clip_key"]))
        led = led.drop(index=own.index)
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
                             "convention_sha256": stamp.sha256, ANNOTATION_SHA256: sha[k],
                             CLIP_SHA256: audio[k], SAMPLERATE: str(rate[k]),
                             N_SAMPLES: "" if samples[k] is None else str(samples[k])}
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
        emptied = tuple(k for k in keys if checked[k] is None)
        written: list[Path] = []
        try:
            for k in emptied:
                annotator_dir.mkdir(parents=True, exist_ok=True)
                atomic_bytes(empty, annotation_path(annotator_dir, k))
                written.append(annotation_path(annotator_dir, k))
            atomic_csv(out, ledger)
        except BaseException:
            for f in written:
                f.unlink(missing_ok=True)
            raise

    in_queue = out[out["clip_key"].isin(set(queue))]
    signed_mine = set(in_queue.loc[in_queue["annotator"] == annotator, "clip_key"])
    return SignOff(path=ledger, rows=new, created=created,
                   n_mine=sum(1 for k in mine_assigned if k in signed_mine),
                   n_assigned=len(mine_assigned), n_any=int(in_queue["clip_key"].nunique()),
                   n_queue=len(queue), n_double=count_double_annotated(in_queue, person_of),
                   emptied=emptied, resigned=resigned)


def sign_off_from_config(cfg: Config, ledger: str | Path, annotator: str,
                         clip_keys: Sequence[str], *, queue_path: str | Path,
                         clip_set: Iterable[str], annotator_dir: str | Path, clip_rate: PerClip,
                         clip_samples: PerClip | None = None,
                         clip_sha256: PerClipText | None = None,
                         expected_sha256: Mapping[str, str | None] | None = None,
                         classes: Iterable[str] | str | None = None,
                         convention_version: str | None = None,
                         utc: datetime | None = None) -> SignOff:
    """`sign_off` with the queue, assignment, roster, `person_of`, convention, duplicate threshold
    and channel count taken from `cfg`. The queue at `queue_path` must name exactly `clip_set`.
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
                    clip_samples=clip_samples, clip_sha256=clip_sha256,
                    expected_sha256=expected_sha256, classes=classes,
                    convention_version=convention_version, convention_path=conv_path,
                    version_pattern=pattern, person_of=a["person_of"], utc=utc)
