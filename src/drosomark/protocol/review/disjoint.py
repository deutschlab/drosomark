"""Whether a hand-marked test set and a training set share any clip, audio, recording or group.

Each set is a drosomark project or, for a detector trained outside drosomark, a bare `clips.csv`
with an optional folder of its audio. `clips.csv` says where each clip came from: `clip_key`,
`recording`, optionally `start_sample` and `n_samples` (its span in that recording), `sha256` (of
its audio file, when the file is not at hand) and any group columns (such as a fly, or a rig and
day). Every clip of a project must be listed in it. Clip keys and the sha256 of every clip's
audio are always compared, so identical audio under another name is found. A shared recording is
an overlap whether or not the spans meet; overlapping spans are reported as detail.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from drosomark.protocol.provenance import file_sha256

CLIPS_TABLE = "clips.csv"
RECORDING_COLUMN = "recording"
# An older spelling of the recording column, read as `recording`.
RECORDING_ALIAS = "source"
SPAN_COLUMNS = (RECORDING_COLUMN, "start_sample", "n_samples")
SHA_COLUMN = "sha256"
# The named columns of clips.csv; any other column can be compared as a group.
TABLE_COLUMNS = ("clip_key", *SPAN_COLUMNS, SHA_COLUMN)
KEY, RECORDING, GROUP_PREFIX = "key", "recording", "group:"


@dataclass
class ClipSet:
    """One side of the comparison. `files` maps each clip key to its audio file; `table` is its
    `clips.csv` (None when it has none) and `where` that file's path, for messages. With
    `listed`, the clips are the table's rows (a bare `clips.csv`), not the files."""

    label: str
    files: dict[str, Path]
    table: pd.DataFrame | None
    where: str
    listed: bool = False

    @property
    def keys(self) -> set[str]:
        if self.listed and self.table is not None:
            return set(self.table["clip_key"])
        return set(self.files)


@dataclass
class Disjoint:
    """What was compared, what could not be, every overlap found, and notes on the input."""

    compared: list[str] = field(default_factory=list)
    not_compared: list[str] = field(default_factory=list)
    overlaps: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def read_clips_table(path: str | Path, notes: list[str] | None = None) -> pd.DataFrame | None:
    """A `clips.csv` (or the one in a folder), every cell text, or None when there is none.

    A `source` column with no `recording` column is read as `recording`, with a note. Refused: no
    `clip_key` column, a repeated key, both `source` and `recording`, and a span cell that is not
    a whole number >= 0.
    """
    path = Path(path)
    if path.is_dir():
        path = path / CLIPS_TABLE
    if not path.is_file():
        return None
    t = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "clip_key" not in t.columns:
        raise ValueError(f"{path} has no `clip_key` column")
    if t["clip_key"].duplicated().any():
        raise ValueError(f"{path} lists a clip_key twice")
    if RECORDING_ALIAS in t.columns:
        if RECORDING_COLUMN in t.columns:
            raise ValueError(f"{path} has both `{RECORDING_COLUMN}` and `{RECORDING_ALIAS}`; keep "
                             f"`{RECORDING_COLUMN}`")
        t = t.rename(columns={RECORDING_ALIAS: RECORDING_COLUMN})
        if notes is not None:
            notes.append(f"{path}: the column `{RECORDING_ALIAS}` is read as "
                         f"`{RECORDING_COLUMN}`; rename it.")
    for col in SPAN_COLUMNS[1:]:
        if col in t.columns and not t[col].str.fullmatch(r"\d+").all():
            raise ValueError(f"{path}: `{col}` must be a whole number >= 0 in every row")
    return t


def check_by(by: Sequence[str]) -> list[str]:
    """`by` checked: each `key`, `recording` or `group:<column>`."""
    out = []
    for b in by:
        if b in (KEY, RECORDING) or (b.startswith(GROUP_PREFIX) and b[len(GROUP_PREFIX):]):
            out.append(b)
        else:
            raise ValueError(f"--by must be key, recording or group:<column>, got {b!r}")
    return out


def _listed(items: Sequence[str], shown: int) -> str:
    items = list(items)
    head = ", ".join(items[:shown])
    return head + (f" and {len(items) - shown} more" if len(items) > shown else "")


def _hashes(s: ClipSet) -> tuple[dict[str, str], list[str]]:
    """Each clip's sha256, from its file or else the table's `sha256` cell, and the clips with
    neither."""
    cells: Mapping[str, str] = {}
    if s.table is not None and SHA_COLUMN in s.table.columns:
        cells = dict(zip(s.table["clip_key"], s.table[SHA_COLUMN].str.strip().str.lower(),
                         strict=True))
    out, none = {}, []
    for k in sorted(s.keys):
        if k in s.files:
            out[k] = file_sha256(s.files[k])
        elif cells.get(k):
            out[k] = cells[k]
        else:
            none.append(k)
    return out, none


def _spans(a: pd.DataFrame, b: pd.DataFrame, rec: str) -> list[str]:
    hits = []
    for _, x in a[a[RECORDING_COLUMN] == rec].iterrows():
        x0 = int(x["start_sample"])
        x1 = x0 + int(x["n_samples"])
        for _, y in b[b[RECORDING_COLUMN] == rec].iterrows():
            y0 = int(y["start_sample"])
            if x0 < y0 + int(y["n_samples"]) and y0 < x1:
                hits.append(f"{x['clip_key']} and {y['clip_key']}")
    return hits


def check_disjoint(gold: ClipSet, train: ClipSet, by: Sequence[str] = (RECORDING,),
                   shown: int = 5) -> Disjoint:
    """Compare a test set with a training set: clip keys and the sha256 of every clip always,
    then each of `by` (`recording`: any shared recording; `group:<column>`: any shared value of
    that column). `key` alone compares only keys and audio. Whatever was asked for and could not
    be compared is listed in `not_compared`."""
    by = check_by(by)
    out = Disjoint()
    sets = (gold, train)
    shared = sorted(gold.keys & train.keys)
    out.compared.append(f"clip keys: {len(gold.keys)} in {gold.label}, {len(train.keys)} in "
                        f"{train.label}")
    if shared:
        out.overlaps.append(f"{len(shared)} clip key(s) in both: {_listed(shared, shown)}")

    (ha, na), (hb, nb) = _hashes(gold), _hashes(train)
    for s, none in ((gold, na), (train, nb)):
        if none:
            out.not_compared.append(f"audio: {len(none)} clip(s) of {s.label} have no audio file "
                                    f"and no `{SHA_COLUMN}` in {s.where}: {_listed(none, shown)}")
    out.compared.append(f"audio sha256: {len(ha)} clip(s) of {gold.label}, {len(hb)} of "
                        f"{train.label}")
    by_hash: dict[str, list[str]] = {}
    for k, h in hb.items():
        by_hash.setdefault(h, []).append(k)
    same = [f"{k} and {t}" for k, h in sorted(ha.items()) for t in by_hash.get(h, [])]
    if same:
        out.overlaps.append(f"{len(same)} pair(s) of clips hold identical audio: "
                            f"{_listed(same, shown)}")

    wanted = [b for b in by if b != KEY]
    if wanted and RECORDING not in wanted:
        wanted.insert(0, RECORDING)
    if not wanted:
        return out
    tables = []
    for s in sets:
        if s.table is None:
            out.not_compared.append(f"{', '.join(wanted)}: no {s.where}")
            continue
        unlisted = sorted(set(s.files) - set(s.table["clip_key"]))
        if unlisted:
            out.not_compared.append(f"{len(unlisted)} clip(s) of {s.label} are not listed in "
                                    f"{s.where}, so their recording and groups are unknown: "
                                    f"{_listed(unlisted, shown)}")
        tables.append(s.table)
    if len(tables) < 2:
        return out
    a, b = tables
    for want in wanted:
        col = RECORDING_COLUMN if want == RECORDING else want[len(GROUP_PREFIX):]
        missing = [s.where for s, t in zip(sets, tables, strict=True) if col not in t.columns]
        if missing:
            out.not_compared.append(f"{want}: no `{col}` column in {' or '.join(missing)}")
            continue
        for s, t in zip(sets, tables, strict=True):
            blank = sorted(t.loc[t[col].str.strip() == "", "clip_key"])
            if blank:
                out.not_compared.append(f"{want}: {len(blank)} clip(s) of {s.label} have no "
                                        f"`{col}` value: {_listed(blank, shown)}")
        out.compared.append(f"`{col}` values")
        both = sorted(set(a[col]) & set(b[col]) - {""})
        if not both:
            continue
        if want != RECORDING:
            out.overlaps.append(f"{len(both)} `{col}` value(s) in both: {_listed(both, shown)}")
            continue
        detail = []
        if all(c in t.columns for t in tables for c in SPAN_COLUMNS):
            for rec in both:
                hits = _spans(a, b, rec)
                if hits:
                    detail.append(f"{rec}: {len(hits)} overlapping span pair(s), "
                                  f"{_listed(hits, shown)}")
        out.overlaps.append(f"{len(both)} recording(s) in both: {_listed(both, shown)}"
                            + (f" ({'; '.join(detail)})" if detail else ""))
    return out
