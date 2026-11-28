"""The review's records: the decisions ledger, the spot-check log and each decided clip's marks.

Inside the project folder::

    review/decisions.csv                    one row per decision, append-only
    review/audit.csv                        one row per spot-check verdict, append-only
    review/spot_order.csv                   each spot-check round's fixed order, append-only
    review/spot_rounds.csv                  one row per spot-check round, with the settings it
                                            is judged by
    review/accepted/<clip_key>_annotations.csv   the marks a decision wrote
    review/review_tool.log                  the tool-version log

An accept writes the marks on screen, a reject a file with just its header (a negative example),
and uncertain no file. Every write holds the file's lock, reads the whole file, changes it and
replaces it atomically, so two tabs or two people never lose each other's rows. Rows are removed
in three places only: reopening a clip removes every decision row of the clip; undo reopens the
clip of the reviewer's own latest decision, so it too removes every row of that clip, and only
when no other reviewer has a row there; and verdict undo removes the reviewer's own latest
verdict. The spot-check files
(`audit.csv`, `spot_order.csv`, `spot_rounds.csv`) share one lock.

Each row carries stamps of what it was made against: the clip and its proposals for a decision;
the clip, its written marks and the decision judged for a verdict. A row whose stamps differ from
what is there now is stale and is ignored, never deleted. The live row of a clip is its latest
row among those that match: stamps first, then the latest, so a clip returned to byte-identical
content gets its row back.
"""
from __future__ import annotations

import hashlib
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from drosomark._io import atomic_csv, file_lock
from drosomark.protocol import marks as mk
from drosomark.protocol.review.candidates import DETECTOR_FILE, PROPOSALS_DIR, proposals_path
from drosomark.protocol.review.vocabulary import (
    ACCEPT,
    GOOD,
    REJECT,
    UNCERTAIN,
    Decision,
    join,
)
from drosomark.schema import LabelSchema

REVIEW_DIR = "review"
DECISIONS_FILE = "decisions.csv"
AUDIT_FILE = "audit.csv"
ORDER_FILE = "spot_order.csv"
ROUNDS_FILE = "spot_rounds.csv"
ACCEPTED_DIR = "accepted"
TOOL_LOG = "review_tool.log"
MISSING = "missing"
# Files above this size are hashed once per inode, change time, modification time and size;
# smaller ones every time.
STAMP_CACHE_MIN_BYTES = 1 << 20
_STAMP_CACHE: dict[tuple[str, int, int, int, int], str] = {}

STAMP_COLUMNS = ("reviewer", "seed", "config_sha256", "convention_version", "convention_sha256",
                 "tool_version", "tool_sha256", "ui_session")
DECISION_COLUMNS = ("clip_key", "decision", "accepted", "hand", "examined", "proposed", "written",
                    "added", "dropped", "swept", "decided_utc", "decision_id", "clip_stamp",
                    "proposal_stamp", "annotation_stamp", "detector_stamp", *STAMP_COLUMNS)
AUDIT_COLUMNS = ("clip_key", "verdict", "audited_decision", "audited_accepted", "stratum",
                 "first_look", "audited_utc", "verdict_id", "decision_id", "clip_stamp",
                 "annotation_stamp", "round",
                 *STAMP_COLUMNS)
# A log written before rounds existed has no `round` column; its rows are round 1.
ROUND_COLUMN = "round"
FIRST_ROUND = 1
_AUDIT_REQUIRED = tuple(c for c in AUDIT_COLUMNS if c != ROUND_COLUMN)
# `group_seed` is the seed the clip's group was ordered by when its order was fixed; an order
# written without it is read as it stands.
GROUP_SEED_COLUMN = "group_seed"
ORDER_COLUMNS = ("stratum", "round", "position", "clip_key", "decision_id", "frozen_utc",
                 GROUP_SEED_COLUMN)
_ORDER_REQUIRED = ORDER_COLUMNS[:-1]
RULE_COLUMNS = ("conf", "tolerance", "max_slips", "min_audited", "seed", "n_boot", "checkpoints",
                "seed_source")
# `settings` holds the round's whole stored settings as JSON (see `audit.round_settings`).
SETTINGS_COLUMN = "settings"
ROUND_COLUMNS = ("stratum", "round", "started_utc", "reviewer", "opened_by", *RULE_COLUMNS,
                 SETTINGS_COLUMN)
# The columns a rounds file must have; a round with no settings columns is judged by the config.
_ROUND_REQUIRED = ROUND_COLUMNS[:4]
FIRST, NOT_CLEAN_BEFORE, COVERAGE = "first", "not clean", "coverage"


class DecisionConflict(RuntimeError):
    """The clip was decided or reopened elsewhere since the screen read it. Nothing was written."""


@dataclass(frozen=True)
class ReviewPaths:
    """Where one project's review records live."""

    root: Path

    @property
    def folder(self) -> Path:
        return self.root / REVIEW_DIR

    @property
    def decisions(self) -> Path:
        return self.folder / DECISIONS_FILE

    @property
    def audit(self) -> Path:
        return self.folder / AUDIT_FILE

    @property
    def order(self) -> Path:
        return self.folder / ORDER_FILE

    @property
    def rounds(self) -> Path:
        return self.folder / ROUNDS_FILE

    @property
    def accepted(self) -> Path:
        return self.folder / ACCEPTED_DIR

    @property
    def log(self) -> Path:
        return self.folder / TOOL_LOG

    def annotation(self, clip_key: str) -> Path:
        return mk.annotation_path(self.accepted, clip_key)

    def proposals(self, clip_key: str) -> Path:
        return proposals_path(self.root, clip_key)

    @property
    def detector(self) -> Path:
        """The optional record of the detector that wrote the proposals."""
        return self.root / PROPOSALS_DIR / DETECTOR_FILE

    def make(self) -> None:
        self.accepted.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------------- stamps

def bytes_stamp(data: bytes) -> str:
    """The stamp `file_stamp` gives a file holding `data`."""
    return hashlib.blake2b(bytes(data), digest_size=8).hexdigest()


def file_stamp(path: str | Path) -> str:
    """A 16-hex content hash of the file, or `missing` when there is none."""
    p = Path(path)
    try:
        s = p.stat()
    except FileNotFoundError:
        return MISSING
    key = (str(p.resolve()), s.st_ino, s.st_mtime_ns, s.st_ctime_ns, s.st_size)
    if s.st_size >= STAMP_CACHE_MIN_BYTES and key in _STAMP_CACHE:
        return _STAMP_CACHE[key]
    h = hashlib.blake2b(digest_size=8)
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    out = h.hexdigest()
    if s.st_size >= STAMP_CACHE_MIN_BYTES:
        _STAMP_CACHE[key] = out
    return out


def stamp_matches(row: Mapping, current: Mapping[str, str]) -> bool:
    """Whether a row still refers to the files it was made against. A row with a blank stamp
    matches nothing: which content it judged cannot be told."""
    for k, v in current.items():
        recorded = str(row.get(k, "") or "")
        if not recorded or recorded == "nan" or recorded != v:
            return False
    return True


def latest_live(df: pd.DataFrame | None,
                stamp_of: Callable[[str], Mapping[str, str]]) -> tuple[pd.DataFrame, int]:
    """The latest row per clip among rows whose stamps still match, and how many clips with
    rows have no such row."""
    if df is None or not len(df):
        return pd.DataFrame(columns=["clip_key"]), 0
    cache: dict[str, Mapping[str, str]] = {}

    def current(k: str) -> Mapping[str, str]:
        if k not in cache:
            cache[k] = stamp_of(k)
        return cache[k]

    keep = [stamp_matches(r, current(str(r["clip_key"]))) for _, r in df.iterrows()]
    latest = df[keep].drop_duplicates("clip_key", keep="last")
    return latest, len(set(df["clip_key"]) - set(latest["clip_key"]))


def live_rows(df: pd.DataFrame | None,
              stamp_of: Callable[[str], Mapping[str, str]]) -> tuple[dict[str, pd.Series], int]:
    """`latest_live` as `{clip_key: row}`."""
    latest, stale = latest_live(df, stamp_of)
    return {str(r["clip_key"]): r for _, r in latest.iterrows()}, stale


# ------------------------------------------------------------------------------ reading

def read_log(path: str | Path, columns: tuple[str, ...]) -> pd.DataFrame | None:
    """A decisions or spot-check log, every cell text, or None when there is no file or it has no
    bytes. Refused: a missing column."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return None
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{path} has no {missing} column(s), so it was not written by drosomark "
                         "review. Do not edit it by hand.")
    return df


def _with_row(df: pd.DataFrame | None, row: Mapping[str, object],
              columns: tuple[str, ...]) -> pd.DataFrame:
    """`df` with `row` added. Columns the file has beyond `columns` are kept, empty in the new
    row; keys of `row` beyond them go at the end."""
    have = list(df.columns) if df is not None else list(columns)
    order = have + [c for c in columns if c not in have] + [k for k in row if k not in have
                                                            and k not in columns]
    new = pd.DataFrame([{k: "" if v is None else str(v) for k, v in row.items()}])
    out = new if df is None or not len(df) else pd.concat([df, new], ignore_index=True)
    return out.reindex(columns=order).fillna("")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _row_id() -> str:
    return uuid.uuid4().hex[:12]


def last_row_id(df: pd.DataFrame | None, clip_key: str, id_column: str = "decision_id") -> str:
    """The id of the clip's last row, live or not, or "" when it has none."""
    if df is None or not len(df):
        return ""
    rows = df[df["clip_key"] == clip_key]
    return "" if rows.empty else str(rows.iloc[-1][id_column])


# ---------------------------------------------------------------------------- decisions

# The column of an accepted marks file that says where each mark came from (see
# `editing.mark_origins`). Readers of marks files ignore it.
ORIGIN_COLUMN = "origin"


def _write_accepted(marks: mk.Marks, path: Path, proposals: mk.Marks | None, tol: int,
                    point_window: int) -> None:
    if proposals is None:
        mk.write_marks(marks, path)
        return
    from drosomark.protocol.review.editing import mark_origins

    frame = marks.to_frame()
    frame[ORIGIN_COLUMN] = mark_origins(marks, proposals, tol, point_window)
    atomic_csv(frame, path)


def _empty_marks(schema: LabelSchema) -> mk.Marks:
    return mk.Marks(fs=1, schema=schema, n_channels=1)


def check_decision_marks(decision: Decision, marks: mk.Marks | None) -> None:
    """Refuse marks that do not belong to the decision: an accept writes exactly the classes it
    names, and a reject or uncertain writes no marks."""
    if decision.kind == ACCEPT:
        if marks is None:
            raise ValueError("an accept needs the marks it writes")
        have = marks.marked_classes()
        if have != set(decision.accepted):
            raise ValueError(f"the accept names {sorted(decision.accepted)} but the marks carry "
                             f"{sorted(have)}")
    elif marks is not None and not marks.is_empty():
        raise ValueError(f"a {decision.kind} writes no marks, but {sorted(marks.marked_classes())} "
                         "were given")


def record_decision(paths: ReviewPaths, schema: LabelSchema, clip_key: str, decision: Decision,
                    marks: mk.Marks | None, *, seen_id: str | None,
                    stamps: Mapping[str, str], fields: Mapping[str, object],
                    proposals: mk.Marks | None = None, tol: int = 0,
                    point_window: int = 0) -> dict[str, str]:
    """Write a clip's marks and then its decision row, under the ledger's lock.

    `seen_id` is the id of the clip's last row the screen read ("" for none); when the ledger
    holds a different one, DecisionConflict is raised and nothing is written. None skips that
    check. `stamps` holds the clip and proposals stamps, `fields` every other column. With
    `proposals`, an accept's marks file gets an `origin` column saying, per mark, whether it is
    `proposed`, `moved` or `added` (`editing.mark_origins`, with `tol` and `point_window` in
    samples). The row
    records the marks' stamp and the detector record's stamp, so a crash between the two writes
    leaves marks no row vouches for, which the export and the spot-check refuse.
    """
    check_decision_marks(decision, marks)
    paths.make()
    with file_lock(paths.decisions):
        df = read_log(paths.decisions, DECISION_COLUMNS)
        if seen_id is not None and last_row_id(df, clip_key) != seen_id:
            raise DecisionConflict("this clip was decided or reopened in another window since "
                                   "this screen read it, so nothing was saved. The screen now "
                                   "shows where it stands.")
        ann = paths.annotation(clip_key)
        if decision.kind == UNCERTAIN:
            ann.unlink(missing_ok=True)
        elif decision.kind == ACCEPT:
            _write_accepted(marks, ann, proposals, tol, point_window)
        else:
            mk.write_marks(_empty_marks(schema), ann)
        row = {**{c: "" for c in DECISION_COLUMNS}, **{k: v for k, v in fields.items()},
               "clip_key": clip_key, "decision": decision.kind,
               "accepted": join(decision.accepted), "hand": join(decision.hand),
               "examined": join(decision.examined(schema)), "decided_utc": _now(),
               "decision_id": _row_id(), **stamps, "annotation_stamp": file_stamp(ann),
               "detector_stamp": file_stamp(paths.detector)}
        atomic_csv(_with_row(df, row, DECISION_COLUMNS), paths.decisions)
    return {k: "" if v is None else str(v) for k, v in row.items()}


def _remove_clip(paths: ReviewPaths, df: pd.DataFrame | None, clip_key: str) -> bool:
    if df is None or clip_key not in set(df["clip_key"]):
        return False
    atomic_csv(df[df["clip_key"] != clip_key], paths.decisions)
    paths.annotation(clip_key).unlink(missing_ok=True)
    return True


def reopen(paths: ReviewPaths, clip_key: str, seen_id: str | None = None) -> bool:
    """Remove every decision row of a clip and its written marks; whether it had any.

    Every row goes, not only the last, so no earlier decision is left standing without its marks.
    Spot-check verdicts are kept; they go stale once the marks change.
    """
    with file_lock(paths.decisions):
        df = read_log(paths.decisions, DECISION_COLUMNS)
        if seen_id is not None and last_row_id(df, clip_key) != seen_id:
            raise DecisionConflict("this clip was decided again in another window since this "
                                   "screen read it, so it was not reopened.")
        return _remove_clip(paths, df, clip_key)


def _mine(df: pd.DataFrame | None, reviewer: str) -> pd.DataFrame | None:
    return None if df is None or not len(df) else df[df["reviewer"] == reviewer]


def last_own_id(df: pd.DataFrame | None, reviewer: str, id_column: str = "decision_id") -> str:
    """The id of `reviewer`'s last row, or "" when they have none."""
    mine = _mine(df, reviewer)
    return "" if mine is None or not len(mine) else str(mine.iloc[-1][id_column])


def undo_last_decision(paths: ReviewPaths, reviewer: str, seen_id: str | None = None,
                       before: Callable[[str], None] | None = None) -> str | None:
    """Reopen the clip of `reviewer`'s last decision: every decision row of that clip and its
    marks are removed, as `reopen` does. Its key, or None when they have none.

    Refused with DecisionConflict, with nothing removed: `seen_id` given and not the id of the
    reviewer's last row (the screen is stale); the clip decided again since by anyone; and a clip
    that also holds another reviewer's decision, whose rows undo never removes. `before(key)`
    runs under the lock just before the clip's rows and marks are removed.
    """
    with file_lock(paths.decisions):
        df = read_log(paths.decisions, DECISION_COLUMNS)
        mine = _mine(df, reviewer)
        if mine is None or not len(mine):
            return None
        last = mine.iloc[-1]
        key, row_id = str(last["clip_key"]), str(last["decision_id"])
        if seen_id is not None and row_id != seen_id:
            raise DecisionConflict("your decisions changed in another window since this screen "
                                   "read them, so nothing was undone. Look again, then undo.")
        if last_row_id(df, key) != row_id:
            raise DecisionConflict("your last decision's clip was decided again since, so undo "
                                   "would take back a decision that is not yours. Nothing was "
                                   "removed. Open the clip to see where it stands; Change "
                                   "decision there asks before it removes another reviewer's "
                                   "decision.")
        others = df[(df["clip_key"] == key) & (df["reviewer"] != reviewer)]
        if len(others):
            raise DecisionConflict("your last decision's clip also holds another reviewer's "
                                   "decision, which undo never removes. Nothing was removed. "
                                   "Change decision on that clip asks before it removes the "
                                   "other reviewer's decision.")
        if before is not None:
            before(key)
        _remove_clip(paths, df, key)
        return key


def read_decisions(paths: ReviewPaths) -> pd.DataFrame | None:
    return read_log(paths.decisions, DECISION_COLUMNS)


# ----------------------------------------------------------------------------- verdicts

@contextmanager
def spot_lock(paths: ReviewPaths) -> Iterator[None]:
    """Hold the lock the spot-check files share."""
    paths.make()
    with file_lock(paths.audit):
        yield


def record_verdict(paths: ReviewPaths, clip_key: str, verdict: str, *,
                   stamps: Mapping[str, str], fields: Mapping[str, object],
                   before: Callable[[], None] | None = None) -> dict[str, str]:
    """Append one spot-check row under the spot-check lock. `before()` runs under the lock first;
    it may write the round's order, or raise to refuse the verdict."""
    with spot_lock(paths):
        if before is not None:
            before()
        df = read_log(paths.audit, _AUDIT_REQUIRED)
        row = {**{c: "" for c in AUDIT_COLUMNS}, ROUND_COLUMN: FIRST_ROUND,
               **{k: v for k, v in fields.items()},
               "clip_key": clip_key, "verdict": verdict, "audited_utc": _now(),
               "verdict_id": _row_id(), **stamps}
        atomic_csv(_with_row(df, row, AUDIT_COLUMNS), paths.audit)
    return {k: "" if v is None else str(v) for k, v in row.items()}


def undo_last_verdict(paths: ReviewPaths, reviewer: str, seen_id: str | None = None,
                      before: Callable[[Mapping[str, str]], None] | None = None) -> str | None:
    """Remove `reviewer`'s last verdict row; its clip key, or None when they have none.

    Refused with DecisionConflict, with nothing removed: `seen_id` given and not the id of that
    row; a verdict other than Good, since taking back a verdict that counts as wrong could only
    make the result less cautious; the clip decided again or reopened since the decision the
    verdict judged; and a verdict from an earlier spot-check round of its stratum. `before(row)`
    runs under the lock just before the row is removed, and may refuse too. Other reviewers' rows
    are never removed.
    """
    with spot_lock(paths):
        df = read_log(paths.audit, _AUDIT_REQUIRED)
        mine = _mine(df, reviewer)
        if mine is None or not len(mine):
            return None
        last = mine.index[-1]
        row = df.loc[last]
        if seen_id is not None and str(row["verdict_id"]) != seen_id:
            raise DecisionConflict("your verdicts changed in another window since this screen "
                                   "read them, so nothing was undone. Look again, then undo.")
        key = str(row["clip_key"])
        if str(row["verdict"]) != GOOD:
            raise DecisionConflict("only a Good can be undone. A verdict that counts as wrong "
                                   "stays on record: if it was a mistake, it only makes the "
                                   "result more cautious.")
        if last_row_id(read_decisions(paths), key) != str(row["decision_id"]):
            raise DecisionConflict("the clip of your last verdict was decided again since that "
                                   "verdict, so the verdict stays: it records what the check "
                                   "found on the earlier decision.")
        stratum = str(row.get("stratum", ""))
        if round_number(row.get(ROUND_COLUMN)) != read_rounds(paths).get(stratum, FIRST_ROUND):
            raise DecisionConflict("your last verdict belongs to an earlier spot-check round, "
                                   "which stays on record as it was.")
        if before is not None:
            before({k: str(v) for k, v in row.items()})
        atomic_csv(df.drop(index=last), paths.audit)
        return key


def round_number(cell: object) -> int:
    """A `round` cell as a whole number; blank (a log written before rounds) is round 1."""
    text = "" if cell is None else str(cell).strip()
    if not text or text == "nan":
        return FIRST_ROUND
    if not text.isdigit() or int(text) < FIRST_ROUND:
        raise ValueError(f"spot-check round {text!r} is not a whole number from 1; the spot-check "
                         "files are written only by drosomark review. Do not edit them by hand.")
    return int(text)


def read_verdicts(paths: ReviewPaths) -> pd.DataFrame | None:
    """The spot-check log; a log with no `round` column reads as round 1."""
    df = read_log(paths.audit, _AUDIT_REQUIRED)
    if df is not None:
        if ROUND_COLUMN not in df.columns:
            df[ROUND_COLUMN] = str(FIRST_ROUND)
        df[ROUND_COLUMN] = [str(round_number(c)) for c in df[ROUND_COLUMN]]
    return df


def read_rounds(paths: ReviewPaths) -> dict[str, int]:
    """The current spot-check round of each stratum with a row in the rounds file."""
    df = read_log(paths.rounds, _ROUND_REQUIRED)
    out: dict[str, int] = {}
    for _, r in (df.iterrows() if df is not None else ()):
        s = str(r["stratum"])
        out[s] = max(out.get(s, FIRST_ROUND), round_number(r["round"]))
    return out


def read_orders(paths: ReviewPaths) -> dict[tuple[str, int], dict[str, str]]:
    """Per (stratum, round), the fixed order: each clip and the id of the decision it held when it
    entered the order, in order."""
    df = read_log(paths.order, _ORDER_REQUIRED)
    out: dict[tuple[str, int], dict[str, str]] = {}
    if df is None:
        return out
    pos = pd.to_numeric(df["position"], errors="coerce")
    if pos.isna().any():
        raise ValueError(f"{paths.order} has a position that is not a number; it is written only "
                         "by drosomark review. Do not edit it by hand.")
    for _, r in df.assign(_pos=pos).sort_values("_pos", kind="stable").iterrows():
        entry = out.setdefault((str(r["stratum"]), round_number(r["round"])), {})
        entry.setdefault(str(r["clip_key"]), str(r["decision_id"]))
    return out


def read_order_seeds(paths: ReviewPaths) -> dict[tuple[str, int], dict[str, int | None]]:
    """Per (stratum, round), the seed each clip's group was ordered by, or None for a row
    written without one."""
    df = read_log(paths.order, _ORDER_REQUIRED)
    out: dict[tuple[str, int], dict[str, int | None]] = {}
    for _, r in (df.iterrows() if df is not None else ()):
        cell = str(r.get(GROUP_SEED_COLUMN, "") or "").strip()
        if cell and not cell.isdigit():
            raise ValueError(f"{paths.order} has a group seed that is not a whole number; it is "
                             "written only by drosomark review. Do not edit it by hand.")
        entry = out.setdefault((str(r["stratum"]), round_number(r["round"])), {})
        entry.setdefault(str(r["clip_key"]), int(cell) if cell else None)
    return out


def append_order(paths: ReviewPaths, stratum: str, round_no: int,
                 entries: Iterable[tuple[str, str] | tuple[str, str, int]]) -> int:
    """Add (clip key, decision id[, group seed]) entries to the end of a round's order, skipping
    clips already in it; how many were added. The caller holds `spot_lock`."""
    df = read_log(paths.order, _ORDER_REQUIRED)
    have = read_orders(paths).get((stratum, round_no), {})
    new = [(e[0], e[1], e[2] if len(e) > 2 else "") for e in entries if e[0] not in have]
    if not new:
        return 0
    start = len(have)
    now = _now()
    rows = pd.DataFrame([{"stratum": stratum, "round": str(round_no), "position": str(start + i),
                          "clip_key": k, "decision_id": d, "frozen_utc": now,
                          GROUP_SEED_COLUMN: str(seed)}
                         for i, (k, d, seed) in enumerate(new)])
    out = rows if df is None or not len(df) else pd.concat([df, rows], ignore_index=True)
    cols = list(df.columns) if df is not None else []
    cols += [c for c in ORDER_COLUMNS if c not in cols]
    atomic_csv(out.reindex(columns=cols).fillna(""), paths.order)
    return len(new)


def read_round_rows(paths: ReviewPaths) -> dict[tuple[str, int], dict[str, str]]:
    """Per (stratum, round), the first row of the rounds file that holds the round's rule, with
    `settings` taken from the first row of the round that holds them."""
    df = read_log(paths.rounds, _ROUND_REQUIRED)
    out: dict[tuple[str, int], dict[str, str]] = {}
    stored: dict[tuple[str, int], str] = {}
    for _, r in (df.iterrows() if df is not None else ()):
        sr = (str(r["stratum"]), round_number(r["round"]))
        if str(r.get("checkpoints", "") or "").strip():
            out.setdefault(sr, {k: str(v) for k, v in r.items()})
        if str(r.get(SETTINGS_COLUMN, "") or "").strip():
            stored.setdefault(sr, str(r[SETTINGS_COLUMN]))
    for sr, row in out.items():
        row[SETTINGS_COLUMN] = stored.get(sr, "")
    return out


def append_round(paths: ReviewPaths, stratum: str, round_no: int, reviewer: str,
                 rule: Mapping[str, str] | None = None, opened_by: str = "",
                 settings: str = "") -> None:
    """Record a stratum's spot-check round `round_no`, with the rule and the settings it is
    judged by and why it was opened. A row with settings and no rule adds the settings to a
    round that has none. The caller holds `spot_lock`."""
    df = read_log(paths.rounds, _ROUND_REQUIRED)
    row = {**dict.fromkeys(ROUND_COLUMNS, ""), **(rule or {}), "stratum": stratum,
           "round": str(round_no), "started_utc": _now(), "reviewer": reviewer,
           "opened_by": opened_by, SETTINGS_COLUMN: settings}
    atomic_csv(_with_row(df, row, ROUND_COLUMNS), paths.rounds)


def decision_stamps(paths: ReviewPaths, clip_path: str | Path, clip_key: str) -> dict[str, str]:
    """The stamps a decision row is checked against."""
    return {"clip_stamp": file_stamp(clip_path),
            "proposal_stamp": file_stamp(paths.proposals(clip_key))}


def verdict_stamps(paths: ReviewPaths, clip_path: str | Path, clip_key: str,
                   decision_id: str) -> dict[str, str]:
    """The stamps a verdict row is checked against. The decision's id is one of them, so a clip
    decided again the same way does not get its old verdict back."""
    return {"clip_stamp": file_stamp(clip_path),
            "annotation_stamp": file_stamp(paths.annotation(clip_key)), "decision_id": decision_id}


__all__ = ["ACCEPTED_DIR", "AUDIT_COLUMNS", "AUDIT_FILE", "COVERAGE", "DECISIONS_FILE",
           "DECISION_COLUMNS", "DecisionConflict", "FIRST", "FIRST_ROUND", "GROUP_SEED_COLUMN",
           "NOT_CLEAN_BEFORE",
           "RULE_COLUMNS", "MISSING", "ORDER_COLUMNS", "ORDER_FILE", "REJECT",
           "REVIEW_DIR", "ROUNDS_FILE", "ROUND_COLUMN", "ROUND_COLUMNS", "ReviewPaths",
           "ORIGIN_COLUMN", "SETTINGS_COLUMN", "TOOL_LOG",
           "append_order", "append_round", "bytes_stamp", "check_decision_marks",
           "decision_stamps",
           "file_stamp", "last_own_id", "last_row_id", "latest_live", "live_rows",
           "read_decisions", "read_log", "read_order_seeds", "read_orders", "read_round_rows",
           "read_rounds",
           "read_verdicts",
           "record_decision", "record_verdict", "reopen", "round_number", "spot_lock",
           "stamp_matches", "undo_last_decision", "undo_last_verdict", "verdict_stamps"]
