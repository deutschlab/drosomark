"""One clip's marks: hold them, edit them one action at a time, and read and write their file.

Marks are held in samples: a point is `(sample, channel)`, an interval `(start, stop, channel)`.
The file is `name,start_seconds,stop_seconds,channel`, times as `sample / fs`, a point written
with start == stop. `read_marks` resumes a clip and refuses any file this tool could not have
written; `read_annotation` reads for scoring and also accepts other tools' files.
"""
from __future__ import annotations

import hashlib
import io
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from pandas._libs.parsers import STR_NA_VALUES

from drosomark._io import atomic_bytes, csv_bytes, file_lock
from drosomark.protocol.names import check_clip_key
from drosomark.schema import LabelClass, LabelSchema

CHANNEL = "channel"
COLUMNS = ["name", "start_seconds", "stop_seconds", CHANNEL]
ANNOTATION_SUFFIX = "_annotations.csv"
# Every writer of a marks file holds this folder's lock, `<folder>/.marks.lock`, so a sign-off
# holds one lock for all its clips instead of one open file per clip.
FOLDER_LOCK = ".marks"
# Round-trip tolerance for n / fs read back as a sample: the larger of a floor and a few float
# steps at n, since the float error grows with n.
GRID_TOL_SAMPLES = 1e-6
GRID_TOL_ULPS = 8

Point = tuple[int, int]
Interval = tuple[int, int, int]
# An edit is (class name, old, new): `old` is None for an add, `new` None for a delete.
# One edit per user action, so one Undo reverses one action.
Edit = tuple[str, object, object]


class StaleFileError(RuntimeError):
    """The marks file changed since it was read, so writing would overwrite someone's work."""


def _whole(value: object, what: str) -> int:
    """`value` as an int when it is a whole number, else a ValueError naming `what`."""
    if isinstance(value, bool):
        raise ValueError(f"{what} must be a whole number, got {value!r}")
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating) and np.isfinite(value) and value == round(value):
        return int(value)
    raise ValueError(f"{what} must be a whole number, got {value!r}")


def _positive_int(value: object, what: str) -> int:
    n = _whole(value, what)
    if n < 1:
        raise ValueError(f"{what} must be positive, got {value!r}")
    return n


def grid_tolerance(n: float) -> float:
    """How far `n`, a sample index read back from seconds, may sit from a whole number."""
    return max(GRID_TOL_SAMPLES, GRID_TOL_ULPS * float(np.finfo(np.float64).eps) * abs(n))


def seconds_to_sample(seconds: object, fs: int, what: str = "a mark") -> int:
    """The sample index at `seconds`, refused when the time is not finite or not on the grid."""
    t = pd.to_numeric(pd.Series([seconds]), errors="coerce").iloc[0]
    if not np.isfinite(t):
        raise ValueError(f"{what} at {seconds!r} s is not a sample-grid time")
    n = float(t) * fs
    if abs(n - round(n)) > grid_tolerance(n):
        raise ValueError(f"{what} at {seconds} s is not on the sample grid of {fs} Hz")
    return int(round(n))


@dataclass
class Marks:
    """One clip's marks, per class of `schema`, at sample rate `fs` on `n_channels` channels.

    `points[name]` holds `(sample, channel)` for each point class and `intervals[name]` holds
    `(start, stop, channel)` for each interval class, both in samples, both kept sorted.
    """

    fs: int
    schema: LabelSchema
    n_channels: int
    points: dict[str, list[Point]] = field(default_factory=dict)
    intervals: dict[str, list[Interval]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.fs = _positive_int(self.fs, "fs")
        self.n_channels = _positive_int(self.n_channels, "n_channels")
        given_p, given_i = self.points, self.intervals
        extra = (set(given_p) - {c.name for c in self.schema.points}) | \
                (set(given_i) - {c.name for c in self.schema.intervals})
        if extra:
            raise ValueError(f"marks given for {sorted(extra)}, which this schema does not hold "
                             "under that kind")
        self.points = {c.name: [] for c in self.schema.points}
        self.intervals = {c.name: [] for c in self.schema.intervals}
        for name, items in given_p.items():
            for item in items:
                self.add_point(name, *item)
        for name, items in given_i.items():
            for item in items:
                self.add_interval(name, *item)

    # ------------------------------------------------------------------ checks

    def _cls(self, name: str) -> LabelClass:
        try:
            return self.schema.get(name)
        except KeyError:
            raise ValueError(f"unknown mark name {name!r}; this project marks "
                             f"{list(self.schema.names)}") from None

    def _kind(self, name: str, kind: str) -> None:
        cls = self._cls(name)
        if cls.kind != kind:
            raise ValueError(f"{name!r} is a {cls.kind} class, not a {kind} class")

    def _channel(self, channel: object) -> int:
        try:
            ch = _whole(channel, "channel")
        except ValueError:
            raise ValueError(f"channel must be a whole number 0..{self.n_channels - 1}, "
                             f"got {channel!r}") from None
        if not 0 <= ch < self.n_channels:
            raise ValueError(f"channel must be 0..{self.n_channels - 1}, got {channel!r}")
        return ch

    def _sample(self, value: object, what: str) -> int:
        try:
            n = _whole(value, what)
        except ValueError:
            raise ValueError(f"{what} {value!r} is not on the sample grid") from None
        if n < 0:
            raise ValueError(f"{what} at sample {n} lies before the clip's first sample")
        return n

    # ------------------------------------------------------------------ points

    def add_point(self, name: str, sample: object, channel: object) -> None:
        """Add one point mark. A second mark of the class on the same sample, on any channel, is
        refused.
        """
        self._kind(name, "point")
        n = self._sample(sample, f"{name} mark")
        ch = self._channel(channel)
        if any(s == n for s, _ in self.points[name]):
            raise ValueError(f"a {name} mark is already at {n / self.fs:.4f} s (sample {n})")
        self.points[name].append((n, ch))
        self.points[name].sort()

    def delete_point(self, name: str, item: Point) -> None:
        self._kind(name, "point")
        try:
            self.points[name].remove(tuple(item))
        except ValueError:
            raise ValueError(f"no {name} mark {tuple(item)} to delete") from None

    # ------------------------------------------------------------------ intervals

    def add_interval(self, name: str, start: object, stop: object, channel: object) -> None:
        """Add one interval, edges in samples. Refused: stop not after start, or a repeat of an
        existing start and stop.
        """
        self._kind(name, "interval")
        a = self._sample(start, f"{name} edge")
        b = self._sample(stop, f"{name} edge")
        ch = self._channel(channel)
        if not b > a:
            raise ValueError(f"a {name} interval must have stop > start, got "
                             f"[{a / self.fs}, {b / self.fs}] s")
        if any((s, e) == (a, b) for s, e, _ in self.intervals[name]):
            raise ValueError(f"a {name} interval is already marked at "
                             f"{a / self.fs:.4f}-{b / self.fs:.4f} s")
        self.intervals[name].append((a, b, ch))
        self.intervals[name].sort()

    def delete_interval(self, name: str, item: Interval) -> None:
        self._kind(name, "interval")
        try:
            self.intervals[name].remove(tuple(item))
        except ValueError:
            raise ValueError(f"no {name} interval {tuple(item)} to delete") from None

    # ------------------------------------------------------------------ warnings, never edits

    def near_duplicates(self, name: str, tol_ms: float) -> list[tuple[int, int]]:
        """Index pairs of neighbouring `name` points closer than `tol_ms`, on any channels."""
        self._kind(name, "point")
        return close_pairs([p[0] for p in self.points[name]], self.fs, tol_ms)

    def overlapping_intervals(self, name: str) -> list[tuple[int, int]]:
        """Every index pair of `name` intervals that overlap or touch, not only neighbours."""
        self._kind(name, "interval")
        s = self.intervals[name]
        return [(i, j) for i in range(len(s)) for j in range(i + 1, len(s)) if s[j][0] <= s[i][1]]

    # ------------------------------------------------------------------ whole clip

    def is_empty(self) -> bool:
        return not any(self.points.values()) and not any(self.intervals.values())

    def marked_classes(self) -> set[str]:
        """The classes with at least one mark."""
        return {k for k, v in {**self.points, **self.intervals}.items() if v}

    def to_frame(self) -> pd.DataFrame:
        """The file's rows: classes in schema order, each class in time order."""
        rows = []
        for cls in self.schema.classes:
            if cls.kind == "point":
                rows += [{"name": cls.name, "start_seconds": n / self.fs,
                          "stop_seconds": n / self.fs, "channel": c}
                         for n, c in self.points[cls.name]]
            else:
                rows += [{"name": cls.name, "start_seconds": a / self.fs,
                          "stop_seconds": b / self.fs, "channel": c}
                         for a, b, c in self.intervals[cls.name]]
        return pd.DataFrame(rows, columns=COLUMNS)

    def _snapshot(self) -> tuple[dict, dict]:
        return ({k: list(v) for k, v in self.points.items()},
                {k: list(v) for k, v in self.intervals.items()})


def close_pairs(samples: list[int], fs: int, tol_ms: float) -> list[tuple[int, int]]:
    """Index pairs of neighbours in the sorted `samples` closer than `tol_ms` at rate `fs`.

    Counted in whole samples, so the marking warning and the sign-off refusal agree.
    """
    tol = float(tol_ms) / 1000.0 * fs
    s = [int(x) for x in samples]
    if s != sorted(s):
        raise ValueError("close_pairs needs the samples in time order")
    return [(i, i + 1) for i in range(len(s) - 1) if s[i + 1] - s[i] < tol]


# ---------------------------------------------------------------------- edits

def apply_edit(marks: Marks, edit: Edit) -> None:
    """Apply one edit, all or nothing: if the new mark is refused, the old one is restored."""
    kind, old, new = edit
    if kind not in marks.schema.names:
        raise ValueError(f"unknown edit kind {kind!r}; this project marks "
                         f"{list(marks.schema.names)}")
    width = 2 if marks.schema.get(kind).kind == "point" else 3
    for item in (old, new):
        if item is not None and not (isinstance(item, tuple | list) and len(item) == width):
            raise ValueError(f"a {kind} edit takes None or a {width}-tuple, got {item!r}")
    saved = marks._snapshot()
    try:
        _apply(marks, kind, old, new)
    except Exception:
        marks.points, marks.intervals = saved
        raise


def _apply(marks: Marks, kind: str, old, new) -> None:
    if marks.schema.get(kind).kind == "point":
        if old is not None:
            marks.delete_point(kind, old)
        if new is not None:
            marks.add_point(kind, *new)
    else:
        if old is not None:
            marks.delete_interval(kind, old)
        if new is not None:
            marks.add_interval(kind, *new)


def invert_edit(edit: Edit) -> Edit:
    """The edit that undoes `edit`."""
    kind, old, new = edit
    return kind, new, old


# ---------------------------------------------------------------------- files

def annotation_path(annotator_dir: str | Path, clip_key: str,
                    suffix: str = ANNOTATION_SUFFIX) -> Path:
    """The marks file for one clip, `<annotator_dir>/<clip_key><suffix>`, with the key held to
    `check_clip_key`.
    """
    return Path(annotator_dir) / f"{check_clip_key(clip_key)}{suffix}"


def folder_lock(folder: str | Path,
                timeout_s: float | None = None) -> AbstractContextManager[None]:
    """The lock every writer of a marks file in `folder` holds (see `FOLDER_LOCK`)."""
    target = Path(folder) / FOLDER_LOCK
    return file_lock(target) if timeout_s is None else file_lock(target, timeout_s)


def fingerprint(path: str | Path) -> str | None:
    """sha256 of a marks file, or None when there is none."""
    path = Path(path)
    return sha256_of(path.read_bytes()) if path.is_file() else None


def sha256_of(data: bytes) -> str:
    """The sha256 of `data`, as 64 lowercase hex digits."""
    return hashlib.sha256(data).hexdigest()


def marks_bytes(marks: Marks) -> bytes:
    """The bytes `write_marks` writes for `marks`."""
    return csv_bytes(marks.to_frame())


def empty_marks_bytes() -> bytes:
    """The bytes of a marks file with no marks: its header alone."""
    return csv_bytes(pd.DataFrame(columns=COLUMNS))


_UNCHECKED = object()


def _write_held(marks: Marks, path: Path, expected_fingerprint: str | None | object) -> str:
    """`write_marks` for a caller that holds the folder's lock."""
    if expected_fingerprint is not _UNCHECKED and fingerprint(path) != expected_fingerprint:
        raise StaleFileError(f"{path} changed since it was read; reload it before marking again")
    data = marks_bytes(marks)
    atomic_bytes(data, path)
    return sha256_of(data)


def write_marks(marks: Marks, path: str | Path,
                expected_fingerprint: str | None | object = _UNCHECKED) -> str:
    """Write one clip's marks atomically and return the fingerprint of the bytes written.

    The header is always written. Given `expected_fingerprint` (None for no file), raises
    StaleFileError when the file changed since it was read. The check and the write hold the
    folder's lock (`folder_lock`), so two writers cannot both pass the check.
    """
    path = Path(path)
    with folder_lock(path.parent):
        return _write_held(marks, path, expected_fingerprint)


def commit_edit(marks: Marks, edit: Edit, path: str | Path,
                expected_fingerprint: str | None) -> str:
    """Apply one edit and write it, all or nothing; return the fingerprint of the bytes written.

    The check, the edit and the write hold the folder's lock (`folder_lock`). Raises
    StaleFileError or ValueError before any change, and undoes the edit in memory when the write
    fails.
    """
    path = Path(path)
    with folder_lock(path.parent):
        if fingerprint(path) != expected_fingerprint:
            raise StaleFileError(f"{path} changed since it was read; reload it before marking "
                                 "again")
        apply_edit(marks, edit)
        try:
            return _write_held(marks, path, _UNCHECKED)
        except OSError:
            apply_edit(marks, invert_edit(edit))
            raise


# A class may be named `null` or `nan`, so only the time and channel columns read blanks as missing.
_NUMERIC_NA = {c: sorted(STR_NA_VALUES) for c in ("start_seconds", "stop_seconds", CHANNEL)}


def _read_csv(source: Path | bytes, where: str | Path | None = None) -> pd.DataFrame:
    where = source if where is None else where
    buf = io.BytesIO(source) if isinstance(source, bytes) else source
    try:
        return pd.read_csv(buf, dtype={"name": str}, keep_default_na=False,
                           na_values=_NUMERIC_NA)
    except pd.errors.EmptyDataError:
        raise ValueError(f"{where} is empty, not even a header row. An annotation file always "
                         "carries its header, so this is an interrupted save or a truncated "
                         "transfer, not a clip judged empty.") from None


def read_marks(path: str | Path, fs: int, schema: LabelSchema, n_channels: int,
               n_samples: int | None = None) -> Marks:
    """Resume a clip from its file; a missing or header-only file gives no marks.

    Refused: a header without every column (a header-only file may lack `channel`), a placeholder
    row, a channel that is negative, not whole or out of range, an unknown name, a time off the
    sample grid, a point with stop != start, an interval with stop <= start, a repeated mark, and
    a mark outside the clip (the end checked given `n_samples`).
    """
    path = Path(path)
    marks = Marks(fs=fs, schema=schema, n_channels=n_channels)
    if not path.exists():
        return marks
    df = _read_csv(path)
    missing = [c for c in COLUMNS if c not in df.columns]
    # A header-only template without `channel` holds no mark, so it reads as no marks.
    if missing and (missing != [CHANNEL] or not df.empty):
        raise ValueError(f"{path}: its header has no {missing} column(s), so it was not written "
                         f"by this tool. A marks file starts with the line {','.join(COLUMNS)}.")
    if df.empty:
        return marks
    if df["start_seconds"].isna().any():
        raise ValueError(f"{path}: has rows with no start time (placeholder rows), so it was not "
                         "written by this tool")
    for i, row in enumerate(df.itertuples(index=False), start=2):
        where = f"{path}: row {i}"
        ch = pd.to_numeric(pd.Series([row.channel]), errors="coerce").iloc[0]
        if not np.isfinite(ch) or ch != round(ch):
            raise ValueError(f"{where} carries channel {row.channel!r}, not a whole channel number")
        if ch < 0:
            raise ValueError(f"{where} carries channel {int(ch)}, the signature of a "
                             "machine-seeded mark")
        name = str(row.name)
        if name not in schema.names:
            raise ValueError(f"{where}: unknown mark name {row.name!r}; this project marks "
                             f"{list(schema.names)}")
        try:
            if schema.get(name).kind == "point":
                n = seconds_to_sample(row.start_seconds, fs, f"{name} mark")
                if pd.isna(row.stop_seconds) or float(row.stop_seconds) != float(row.start_seconds):
                    raise ValueError(f"{name} at {row.start_seconds} s is not a sample-grid point "
                                     "mark (its stop differs from its start)")
                if n_samples is not None and not 0 <= n < n_samples:
                    raise ValueError(f"{name} mark at {row.start_seconds} s is outside the clip")
                marks.add_point(name, n, int(ch))
            else:
                a = seconds_to_sample(row.start_seconds, fs, f"{name} edge")
                b = seconds_to_sample(row.stop_seconds, fs, f"{name} edge")
                if n_samples is not None and not (0 <= a and b <= n_samples):
                    raise ValueError(f"{name} interval {row.start_seconds}-{row.stop_seconds} s "
                                     "runs outside the clip")
                marks.add_interval(name, a, b, int(ch))
        except ValueError as e:
            raise ValueError(f"{where}: {e}") from None
    return marks


def read_annotation(path: str | Path, schema: LabelSchema,
                    n_channels: int | None = None, *, fs: int | None = None,
                    n_samples: int | None = None, data: bytes | None = None) -> pd.DataFrame:
    """An annotation file for scoring, its names checked against `schema`.

    Also accepts files with no `channel` column, and drops placeholder rows (no start, no real
    channel), counting them in `.attrs["n_placeholder_rows"]`. Refused, naming the row: an empty
    file, a missing column, a negative, non-whole or (given `n_channels`) out-of-range channel, an
    unknown name, a missing start, a missing or early stop, a point with stop != start, and an
    interval with stop == start. Given
    `fs`, a time off the sample grid or before the clip is refused; given `n_samples` too, a point
    at or past `n_samples` and an interval ending past it. `data`, when given, is read in place of
    the file's bytes, so a caller can check and hash the same bytes.
    """
    path = Path(path)
    if n_channels is not None:
        n_channels = _positive_int(n_channels, "n_channels")
    if n_samples is not None and fs is None:
        raise TypeError("read_annotation checks n_samples only together with fs")
    ann = _read_csv(path if data is None else bytes(data), path)
    missing_cols = [c for c in ("start_seconds", "stop_seconds") if c not in ann.columns]
    if missing_cols:
        raise ValueError(f"{path}: no {missing_cols} column(s); a mark cannot be read without "
                         "both bounds")
    has_channel = "channel" in ann.columns
    start = pd.to_numeric(ann["start_seconds"], errors="coerce")
    if has_channel:
        chan = pd.to_numeric(ann["channel"], errors="coerce")
        # `~ge(0)`, not `lt(0)`: a blank channel coerces to NaN, and "no real channel" includes it.
        placeholder = ann["start_seconds"].isna() & ~chan.ge(0)
    else:
        placeholder = pd.Series(False, index=ann.index)
    n_placeholder = int(placeholder.sum())
    ann = ann[~placeholder]
    start = start[~placeholder]
    ann.attrs["n_placeholder_rows"] = n_placeholder
    if has_channel:
        chan = pd.to_numeric(ann["channel"], errors="coerce")
        seeded = ann.index[chan < 0].tolist()
        if seeded:
            raise ValueError(f"{path}: {len(seeded)} row(s) carry channel < 0 (e.g. row "
                             f"{seeded[0] + 2}). A hand mark records the channel it was placed on; "
                             "a negative channel marks a row added automatically, so these marks "
                             "were machine-seeded.")
    if ann.empty:
        return ann
    if "name" not in ann.columns:
        raise ValueError(f"{path}: no `name` column, so the classes cannot be told apart")
    unknown = sorted(set(ann["name"].astype(str)) - set(schema.names))
    if unknown:
        raise ValueError(f"{path}: mark name(s) {unknown} are not in {list(schema.names)}. An "
                         "unknown name is invisible to a filter on the known ones, so the clip "
                         "would read as holding no marks of that class.")
    bad = ann.index[~np.isfinite(start)].tolist()
    if bad:
        why = "" if has_channel else (
            " This file has NO `channel` column, so it was not written by this tool, and a "
            "placeholder row for an unmarked class then looks exactly like a mark whose time did "
            "not save. Re-mark the clip in the marking tool.")
        raise ValueError(f"{path}: row {bad[0] + 2} has a non-finite `start_seconds`; a mark with "
                         "no time cannot be scored." + why)
    stop = pd.to_numeric(ann["stop_seconds"], errors="coerce")
    bad = ann.index[~np.isfinite(stop) | (stop < start)].tolist()
    if bad:
        name = ann.loc[bad[0], "name"]
        raise ValueError(f"{path}: row {bad[0] + 2} is a {name} mark whose `stop_seconds` is "
                         "missing or precedes its start, so it was truncated or hand-edited")
    if has_channel:
        chan = pd.to_numeric(ann["channel"], errors="coerce")
        not_whole = ann.index[~np.isfinite(chan) | (chan != chan.round())].tolist()
        if not_whole:
            r = not_whole[0]
            cell = ann.loc[r, "channel"]
            what = "a blank channel" if pd.isna(cell) else f"channel {cell}"
            raise ValueError(f"{path}: row {r + 2} carries {what}, which is not a whole channel "
                             "number")
        if n_channels is not None:
            over = ann.index[chan >= n_channels].tolist()
            if over:
                r = over[0]
                raise ValueError(f"{path}: row {r + 2} carries channel {int(chan[r])}, but the "
                                 f"clip has {n_channels} channel(s), numbered 0..{n_channels - 1}")
    is_point = ann["name"].astype(str).isin({c.name for c in schema.points})
    bad = ann.index[is_point & (stop != start)].tolist()
    if bad:
        r = bad[0]
        raise ValueError(f"{path}: row {r + 2} is a {ann.loc[r, 'name']} mark, a point class, but "
                         f"its stop ({ann.loc[r, 'stop_seconds']}) differs from its start "
                         f"({ann.loc[r, 'start_seconds']}), so which sample it marks is unclear")
    bad = ann.index[~is_point & (stop == start)].tolist()
    if bad:
        r = bad[0]
        raise ValueError(f"{path}: row {r + 2} is a {ann.loc[r, 'name']} mark, an interval class, "
                         f"whose stop equals its start ({ann.loc[r, 'start_seconds']}), so it "
                         "covers no time and cannot be scored")
    if fs is not None:
        _check_on_clip(ann, start, stop, is_point, path, _positive_int(fs, "fs"),
                       None if n_samples is None else _positive_int(n_samples, "n_samples"))
    return ann


def _check_on_clip(ann: pd.DataFrame, start: pd.Series, stop: pd.Series, is_point: pd.Series,
                   path: Path, fs: int, n_samples: int | None) -> None:
    """Refuse a row off the sample grid of `fs` or outside a clip of `n_samples` samples."""
    for r in ann.index:
        name = str(ann.at[r, "name"])
        where = f"{path}: row {r + 2}"
        try:
            a = seconds_to_sample(start[r], fs, f"{name} mark" if is_point[r] else f"{name} edge")
            b = seconds_to_sample(stop[r], fs, f"{name} edge") if not is_point[r] else a
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from None
        if a < 0:
            raise ValueError(f"{where}: {name} at {start[r]} s lies before the clip's first sample")
        if n_samples is None:
            continue
        if is_point[r] and a >= n_samples:
            raise ValueError(f"{where}: {name} mark at {start[r]} s is outside the clip, which "
                             f"ends at {n_samples / fs:g} s")
        if not is_point[r] and b > n_samples:
            raise ValueError(f"{where}: {name} interval {start[r]}-{stop[r]} s runs outside the "
                             f"clip, which ends at {n_samples / fs:g} s")


def marked_classes(path: str | Path, schema: LabelSchema) -> set[str]:
    """The classes a file carries at least one mark for (placeholders excluded)."""
    ann = read_annotation(path, schema)
    return set() if ann.empty else {str(n) for n in ann["name"].unique()}


# ---------------------------------------------------------------------- notes

def note_line(clip_key: str, text: str) -> str:
    """One notes line: the clip key, two spaces, the text with its whitespace collapsed."""
    clip_key = check_clip_key(clip_key)
    text = " ".join(str(text).split())
    if not text:
        raise ValueError("an empty note is not written")
    return f"{clip_key}  {text}\n"


def append_note(notes_path: str | Path, clip_key: str, text: str) -> None:
    """Append one note line. A note is never rewritten or removed."""
    with Path(notes_path).open("a", encoding="utf-8", newline="\n") as f:
        f.write(note_line(clip_key, text))
