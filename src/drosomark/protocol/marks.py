"""One clip's marks: hold them, edit them one action at a time, and read and write their file.

A mark is a person's judgement on the signal, so nothing here reads the audio to decide where a mark
goes. A click becomes the sample under the cursor, and that is all.

Marks are held on the SAMPLE GRID, never in seconds: a point is `(sample, channel)` and an interval
is `(start_sample, stop_sample, channel)`. Seconds appear only in the file, as `sample / fs`, so a
mark cannot drift through repeated float round trips.

The file is `name,start_seconds,stop_seconds,channel`, one row per mark. A point is written with
start == stop. `channel` is the channel the mark was placed on, always 0 .. n_channels - 1.

Two readers, for two jobs:

* `read_marks` resumes a clip in the marking tool. It accepts only a file this tool could have
  written and refuses anything else, because adopting it would put someone else's (or a machine's)
  marks under this annotator's name, and repairing it on load would be an edit nobody made.
* `read_annotation` reads a file for scoring. It also accepts files written by other annotation
  software (no `channel` column; placeholder rows for classes left unmarked), and still refuses any
  row that would be silently misread.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from drosomark._io import atomic_csv
from drosomark.protocol.names import check_clip_key
from drosomark.schema import LabelClass, LabelSchema

COLUMNS = ["name", "start_seconds", "stop_seconds", "channel"]
ANNOTATION_SUFFIX = "_annotations.csv"
# How far, in samples, a time read from the file may sit from the sample grid and still be that
# sample. This absorbs the float error of writing n / fs and reading it back, which grows with n
# (about 1e-9 samples for a 30-minute clip at 10 kHz, a few 1e-6 after a day at 250 kHz), so the
# tolerance is the larger of a floor and a few float steps at n. It is not a tolerance on where a
# person clicked.
GRID_TOL_SAMPLES = 1e-6
GRID_TOL_ULPS = 8

Point = tuple[int, int]
Interval = tuple[int, int, int]
# An edit is (class name, old, new). `old` is None for an add, `new` is None for a delete, and both
# are set for a change. ONE edit per user action, so one Undo reverses exactly one action.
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
        """Add one point mark. A second mark of the same class on the SAME sample is refused,
        whatever the channel: it is one event marked twice, and a scorer would count two."""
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
        """Add one interval, edges in samples. Refused: stop not after start, and the same
        start and stop twice in one class (one interval counted twice)."""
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
        """Every index pair of `name` intervals that overlap or touch. All pairs, not neighbours:
        [1, 5], [2, 3] and [4, 6] overlap twice through the first."""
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

    Counted in whole samples, so the marking tool's warning and the sign-off's refusal agree at
    exactly the threshold: at 44.1 kHz, 5 ms is 220.5 samples, so 220 apart is a pair and 221 is
    not.
    """
    tol = float(tol_ms) / 1000.0 * fs
    s = [int(x) for x in samples]
    if s != sorted(s):
        raise ValueError("close_pairs needs the samples in time order")
    return [(i, i + 1) for i in range(len(s) - 1) if s[i + 1] - s[i] < tol]


# ---------------------------------------------------------------------- edits

def apply_edit(marks: Marks, edit: Edit) -> None:
    """Apply one edit, all or nothing: if the new mark is refused, the old one is put back, so the
    screen can never lose a mark that the file still holds."""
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
    """The marks file for one clip: `<annotator_dir>/<clip_key><suffix>`.

    The key is held to `check_clip_key`, so a file can never land outside the annotator's folder or
    carry a name some filesystem refuses.
    """
    return Path(annotator_dir) / f"{check_clip_key(clip_key)}{suffix}"


def fingerprint(path: str | Path) -> str | None:
    """sha256 of a marks file, or None when there is none."""
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


_UNCHECKED = object()


def write_marks(marks: Marks, path: str | Path,
                expected_fingerprint: str | None | object = _UNCHECKED) -> str:
    """Write one clip's marks atomically and return the new file's fingerprint.

    The header is always written, so a clip with no marks is a header-only file. Given
    `expected_fingerprint` (the fingerprint when the screen read the file, None for no file), the
    write is refused with `StaleFileError` when the file has changed since, so a second tab or a
    synced copy is never silently overwritten. A failed write leaves no temporary file behind: it
    would travel back with the annotator's folder.
    """
    path = Path(path)
    if expected_fingerprint is not _UNCHECKED and fingerprint(path) != expected_fingerprint:
        raise StaleFileError(f"{path} changed since it was read; reload it before marking again")
    atomic_csv(marks.to_frame(), path)
    return fingerprint(path)


def commit_edit(marks: Marks, edit: Edit, path: str | Path,
                expected_fingerprint: str | None) -> str:
    """Apply one edit and write it, all or nothing; return the new fingerprint.

    Refused before anything changes when the file changed since it was read (`StaleFileError`) or
    the edit is refused (`ValueError`). When the write itself fails (`OSError`), the edit is undone
    in memory before the error is raised, so the marks held always match the file.
    """
    path = Path(path)
    if fingerprint(path) != expected_fingerprint:
        raise StaleFileError(f"{path} changed since it was read; reload it before marking again")
    apply_edit(marks, edit)
    try:
        return write_marks(marks, path)
    except OSError:
        apply_edit(marks, invert_edit(edit))
        raise


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, dtype={"name": str})
    except pd.errors.EmptyDataError:
        raise ValueError(f"{path} is empty, not even a header row. An annotation file always "
                         "carries its header, so this is an interrupted save or a truncated "
                         "transfer, not a clip judged empty.") from None


def read_marks(path: str | Path, fs: int, schema: LabelSchema, n_channels: int,
               n_samples: int | None = None) -> Marks:
    """Resume a clip from its file. A missing file or a header-only file gives no marks.

    A row this tool did not write is refused rather than adopted: a missing column, a row with no
    start time (a placeholder), a channel that is not a whole number from 0 to n_channels - 1 (a
    negative one is the signature of a machine-seeded row), a name the schema does not hold, a time
    off the sample grid, a point whose stop differs from its start, an interval whose stop is not
    after its start, a repeated mark, a mark before the first sample, or (given `n_samples`) a
    mark past the clip's end.
    """
    path = Path(path)
    marks = Marks(fs=fs, schema=schema, n_channels=n_channels)
    if not path.exists():
        return marks
    df = _read_csv(path)
    if df.empty:
        return marks
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: has marks but no {missing} column(s), so it was not written "
                         "by this tool")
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
                    n_channels: int | None = None) -> pd.DataFrame:
    """An annotation file for scoring, its names checked against `schema`.

    Accepted beyond what `read_marks` accepts: no `channel` column, and placeholder rows (no start
    time and no real channel) that some annotation software writes for a class left unmarked.
    Placeholders are dropped, never kept, so a class nobody marked is not reported as marked; their
    count is in `.attrs["n_placeholder_rows"]`. Without a `channel` column a placeholder and a mark
    whose time did not save are the same row, so such a row is refused rather than guessed at.

    Refused, naming the file and the CSV line: an empty file; a missing start or stop column; a
    channel below 0 (a machine-seeded row); a channel that is not a whole number, or (given
    `n_channels`) not below it; a missing `name` column or a name the schema does not hold, which a
    filter on the known names would silently skip; a non-finite start; a stop that is missing or
    before its start; and a point whose stop differs from its start.
    """
    path = Path(path)
    if n_channels is not None:
        n_channels = _positive_int(n_channels, "n_channels")
    ann = _read_csv(path)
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
    return ann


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
