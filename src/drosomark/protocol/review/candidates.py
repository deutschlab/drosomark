"""The clips to review, their order, the keys shown for them, and each clip's proposals.

`candidates.csv` lists one clip per row in a `clip_key` column. An optional `channel` column
names the channel shown first. The settings may name more columns: `audit.group_column` (audited
separately), `audit.cluster_column` (resampled as a block), `audit.bucket_column` (one spot-check
stratum per value) and `review.note_column` (shown under the clip header). Columns listed in
`audit.blind_columns` never reach the screen.

A detector writes `proposals/<clip_key>_proposals.csv` per clip, with columns
`name,start_seconds,stop_seconds[,channel]`, header only when it proposes nothing. A point's stop
is its start or blank. Times are rounded to the nearest sample. An optional
`proposals/detector.json` records the detector: an object with `name` and `version`, and
optionally `parameters_sha256` and `timing` (what a proposed time marks, such as `peak`).
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from drosomark.config import Config
from drosomark.protocol.marks import Marks
from drosomark.protocol.names import case_clash, check_clip_key
from drosomark.schema import LabelSchema

CANDIDATES_FILE = "candidates.csv"
PROPOSALS_DIR = "proposals"
PROPOSALS_SUFFIX = "_proposals.csv"
DETECTOR_FILE = "detector.json"
DETECTOR_REQUIRED = ("name", "version")
DETECTOR_OPTIONAL = ("parameters_sha256", "timing")
CHANNEL_COLUMN = "channel"
PROPOSAL_COLUMNS = ("name", "start_seconds", "stop_seconds")
# Bytes of a blinded on-screen key: 6 hex characters.
KEY_BYTES = 3


@dataclass(frozen=True)
class Candidates:
    """The candidate table, every cell text, indexed by clip key in file order."""

    table: pd.DataFrame
    group_column: str | None
    cluster_column: str | None
    bucket_column: str | None
    note_column: str | None
    blind_columns: tuple[str, ...]

    @property
    def keys(self) -> list[str]:
        return list(self.table.index)

    def group_of(self, key: str) -> str:
        """The clip's audit group, or `all` when no group column is set."""
        return str(self.table.at[key, self.group_column]) if self.group_column else "all"

    def cluster_of(self, key: str) -> str:
        """The clip's bootstrap cluster, or the clip itself when no cluster column is set."""
        return str(self.table.at[key, self.cluster_column]) if self.cluster_column else key

    def bucket_of(self, key: str) -> str | None:
        return str(self.table.at[key, self.bucket_column]) if self.bucket_column else None

    def note_of(self, key: str) -> str:
        return str(self.table.at[key, self.note_column]) if self.note_column else ""

    def channel_of(self, key: str) -> int | None:
        if CHANNEL_COLUMN not in self.table.columns:
            return None
        cell = str(self.table.at[key, CHANNEL_COLUMN]).strip()
        return int(cell) if cell else None

    def is_blind(self, column: str | None) -> bool:
        return column is not None and column in self.blind_columns


def read_candidates(path: str | Path, cfg: Config, clip_set: Iterable[str]) -> Candidates:
    """The candidate table at `path`, checked.

    Refused: a missing file or `clip_key` column, a blank, invalid or repeated key, two keys that
    differ only in case, a key with no clip file in `clip_set`, a configured column that is missing,
    a blank cell in the group, cluster or bucket column, and a `channel` that is not a whole number
    >= 0.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no {CANDIDATES_FILE} at {path}. It lists the clips to review, "
                                "one clip_key per row.")
    t = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "clip_key" not in t.columns:
        raise ValueError(f"{path} has no `clip_key` column")
    a, r = cfg["audit"], cfg["review"]
    named = {"audit.group_column": a["group_column"], "audit.cluster_column": a["cluster_column"],
             "audit.bucket_column": a["bucket_column"], "review.note_column": r["note_column"]}
    for setting, col in named.items():
        if col is not None and col not in t.columns:
            raise ValueError(f"{setting} names the column {col!r}, which {path} does not have "
                             f"(its columns are {list(t.columns)})")
    known = set(clip_set)
    for i, k in enumerate(t["clip_key"], start=2):
        try:
            check_clip_key(k)
        except ValueError:
            # The key itself is not repeated: it may name what the screen keeps hidden.
            raise ValueError(f"{path}: row {i} holds a clip_key that cannot name a file; keys "
                             "hold only ASCII letters, digits, '.', '_' and '-'") from None
        if k not in known:
            raise ValueError(f"{path}: row {i} names a clip with no file in clips/")
    dup = t["clip_key"].duplicated()
    if dup.any():
        raise ValueError(f"{path}: row {int(np.flatnonzero(dup)[0]) + 2} repeats a clip_key, so "
                         "one clip would be reviewed twice")
    clash = case_clash(t["clip_key"])
    if clash:
        rows = [int(np.flatnonzero(t["clip_key"] == k)[0]) + 2 for k in clash]
        # Rows, not keys: a key may name what the screen keeps hidden.
        raise ValueError(f"{path}: rows {rows[0]} and {rows[1]} hold clip keys that differ only "
                         "in case. On macOS and Windows their files are one file, so one clip's "
                         "marks would overwrite the other's. Rename one of the clips.")
    _check_grouping(t, {s: named[s] for s in GROUPING_SETTINGS}, str(path))
    if CHANNEL_COLUMN in t.columns:
        cells = t[CHANNEL_COLUMN].str.strip()
        bad = t.index[(cells != "") & ~cells.str.fullmatch(r"\d+")].tolist()
        if bad:
            raise ValueError(f"{path}: row {bad[0] + 2} has channel "
                             f"{t.loc[bad[0], CHANNEL_COLUMN]!r}, not a whole number >= 0")
    return Candidates(table=t.set_index("clip_key", drop=False), group_column=a["group_column"],
                      cluster_column=a["cluster_column"], bucket_column=a["bucket_column"],
                      note_column=r["note_column"], blind_columns=tuple(a["blind_columns"]))


GROUPING_SETTINGS = ("audit.group_column", "audit.cluster_column", "audit.bucket_column")


def _check_grouping(t: pd.DataFrame, named: Mapping[str, str | None], where: str) -> None:
    for setting, col in named.items():
        if col is None:
            continue
        if col not in t.columns:
            raise ValueError(f"{setting} names the column {col!r}, which {where} does not have "
                             f"(its columns are {list(t.columns)})")
        blank = t.index[t[col].str.strip() == ""].tolist()
        if blank:
            raise ValueError(f"{where}: row {blank[0] + 2} has a blank {col!r} ({setting}); every "
                             "clip needs one")


def regroup(cands: Candidates, audit: Mapping[str, object], where: str) -> Candidates:
    """The candidates grouped by the group, cluster and bucket columns of `audit` (one round's
    stored `audit` settings). Columns blind in either stay blind. Refused as in
    `read_candidates`: a named column that is missing or has a blank cell. `where` names the
    round in messages."""
    cols = {s: audit.get(s.split(".")[1]) for s in GROUPING_SETTINGS}
    cols = {s: None if c is None else str(c) for s, c in cols.items()}
    _check_grouping(cands.table.reset_index(drop=True), cols,
                    f"{CANDIDATES_FILE} (as {where} groups it)")
    blind = tuple(sorted({*cands.blind_columns, *map(str, audit.get("blind_columns") or ())}))
    return replace(cands, group_column=cols["audit.group_column"],
                   cluster_column=cols["audit.cluster_column"],
                   bucket_column=cols["audit.bucket_column"], blind_columns=blind)


# ------------------------------------------------------------------------- order and keys

def screen_key(clip_key: str, seed: int) -> str:
    """The short key shown instead of the clip's name, which may give away a blinded column."""
    return hashlib.blake2b(f"{seed}:{clip_key}".encode(), digest_size=KEY_BYTES).hexdigest()


def keys_matching(typed: str, clip_keys: Iterable[str], seeds: Sequence[int]) -> list[str]:
    """The clips whose on-screen key under any of `seeds` is `typed` (case and spaces ignored).

    More than one is possible, if rare; the caller refuses rather than pick one.
    """
    want = str(typed).strip().lower()
    return sorted({k for k in clip_keys for s in seeds if screen_key(k, s) == want})


def seeded_rank(key: str, seed: int) -> int:
    """A clip's place under `seed`: a 64-bit hash of the seed and the clip key."""
    return int.from_bytes(hashlib.blake2b(f"{seed}:{key}".encode(), digest_size=8).digest(), "big")


def seeded_order(clip_keys: Iterable[str], seed: int) -> list[str]:
    """One seeded permutation, keyed on the clip key, so a clip keeps its place relative to the
    others when clips are added or removed, and any prefix is a random sample of the whole."""
    return sorted(clip_keys, key=lambda k: (seeded_rank(k, seed), k))


# ------------------------------------------------------------------------------ proposals

def read_detector(root: str | Path) -> dict[str, object] | None:
    """The detector record in `proposals/detector.json`, or None when there is none. Refused: a
    file that is not a JSON object, and a required field (`name`, `version`) or a named optional
    one that is not a non-empty string."""
    path = Path(root) / PROPOSALS_DIR / DETECTOR_FILE
    if not path.is_file():
        return None
    try:
        out = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from None
    if not isinstance(out, dict):
        raise ValueError(f"{path} must hold one JSON object, with at least "
                         f"{list(DETECTOR_REQUIRED)}")
    for k in (*DETECTOR_REQUIRED, *(k for k in DETECTOR_OPTIONAL if k in out)):
        if not (isinstance(out.get(k), str) and out[k].strip()):
            raise ValueError(f"{path}: `{k}` must be a non-empty string, got {out.get(k)!r}")
    return out


def proposals_path(root: str | Path, clip_key: str) -> Path:
    return Path(root) / PROPOSALS_DIR / f"{check_clip_key(clip_key)}{PROPOSALS_SUFFIX}"


def read_proposals(path: str | Path, schema: LabelSchema, fs: int, n_samples: int,
                   n_channels: int, default_channel: int = 0, where: str | None = None) -> Marks:
    """One clip's proposals as Marks, in samples.

    `where` names the file in messages (default: its path). A row without a channel takes
    `default_channel`; a point proposed twice at one sample is kept once. Refused: a missing file
    or column, an unknown name, a time that is not finite or lies outside the clip, an interval
    whose stop is not after its start, a point with a stop that differs from its start, and a
    channel that is not a whole number in range.
    """
    path = Path(path)
    where = where or str(path)
    if not path.is_file():
        raise FileNotFoundError(f"{where}: no proposals file. The detector writes one for every "
                                "clip, with just its header when it proposes nothing.")
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        raise ValueError(f"{where}: the proposals file is empty, not even a header row") from None
    missing = [c for c in PROPOSAL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{where}: no {missing} column(s); proposals need "
                         f"{list(PROPOSAL_COLUMNS)}[,channel]")
    marks = Marks(fs=fs, schema=schema, n_channels=n_channels)
    for i, row in enumerate(df.itertuples(index=False), start=2):
        at = f"{where}, row {i}"
        name = str(row.name).strip()
        if name not in schema.names:
            raise ValueError(f"{at}: {name!r} is not a class of this project "
                             f"({list(schema.names)})")
        ch = default_channel
        if CHANNEL_COLUMN in df.columns and str(row.channel).strip():
            cell = str(row.channel).strip()
            if not cell.isdigit() or int(cell) >= n_channels:
                raise ValueError(f"{at}: channel {cell!r} is not one of 0..{n_channels - 1}")
            ch = int(cell)
        start = pd.to_numeric(pd.Series([row.start_seconds]), errors="coerce").iloc[0]
        stop = pd.to_numeric(pd.Series([row.stop_seconds]), errors="coerce").iloc[0]
        if not np.isfinite(start):
            raise ValueError(f"{at}: start_seconds {row.start_seconds!r} is not a time")
        a = int(round(float(start) * fs))
        if schema.get(name).kind == "point":
            if str(row.stop_seconds).strip() and stop != start:
                raise ValueError(f"{at}: a {name} is a point, so its stop must equal its start "
                                 "or be blank")
            if not 0 <= a < n_samples:
                raise ValueError(f"{at}: the {name} at {start} s lies outside the clip")
            if any(s == a for s, _ in marks.points[name]):
                continue
            marks.add_point(name, a, ch)
        else:
            if not np.isfinite(stop):
                raise ValueError(f"{at}: stop_seconds {row.stop_seconds!r} is not a time")
            b = int(round(float(stop) * fs))
            if not b > a:
                raise ValueError(f"{at}: the {name} interval {start}-{stop} s does not end after "
                                 "it starts")
            if a < 0 or b > n_samples:
                raise ValueError(f"{at}: the {name} interval {start}-{stop} s runs outside the "
                                 "clip")
            if any((s, e) == (a, b) for s, e, _ in marks.intervals[name]):
                continue
            marks.add_interval(name, a, b, ch)
    return marks


def stratum_bucket_values(cands: Candidates, keys: Iterable[str]) -> list[str]:
    """The bucket values among `keys`, sorted; empty when no bucket column is set."""
    if not cands.bucket_column:
        return []
    return sorted({cands.bucket_of(k) for k in keys})


def blind_names(values: Iterable[str], word: str = "group") -> Mapping[str, str]:
    """Neutral names (`group 1`, `group 2`, ...) for the values of a blind column."""
    return {v: f"{word} {i}" for i, v in enumerate(sorted(set(values)), start=1)}
