"""The clip queue and who is assigned which part of it.

The queue is a CSV with `order` and `clip_key` columns. Its order is the `order` column and is
never re-sorted, because a prefix of it is an assignment. `assignment.rule` is `all` (everyone
gets the whole queue) or `prefix:N` (the coverage annotator gets it all, everyone else its first
N rows).

`drosomark queue` writes the queue once, and records how it was ordered in `annotation_queue.json`
beside it, with the queue file's sha256. A queue that differs from its record is refused.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd

from drosomark.config import Config
from drosomark.protocol.names import case_clash, check_clip_key
from drosomark.protocol.review.candidates import seeded_order

QUEUE_FILE = "annotation_queue.csv"
QUEUE_COLUMNS = ("order", "clip_key")
QUEUE_RECORD = "annotation_queue.json"
QUEUE_ORDERS = ("random", "name")


def queue_order(clip_keys: Iterable[str], order: str, seed: int | None = None) -> list[str]:
    """`clip_keys` in queue order.

    `name` sorts them as text. `random` is a permutation seeded by `seed` and keyed on each clip
    key, so any prefix of it is a random sample of the clips. Two keys that differ only in case
    are refused.
    """
    keys = sorted({str(k) for k in clip_keys})
    clash = case_clash(keys)
    if clash:
        raise ValueError(f"clip keys {clash[0]} and {clash[1]} differ only in case. On macOS and "
                         "Windows their files are one file, so one clip's marks would overwrite "
                         "the other's. Rename one of the clips.")
    if order == "name":
        if seed is not None:
            raise ValueError("a seed applies only to the random order")
        return keys
    if order == "random":
        if seed is None or isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"the random order needs a whole-number seed >= 0, got {seed!r}")
        return seeded_order(keys, seed)
    raise ValueError(f"the queue order must be one of {list(QUEUE_ORDERS)}, got {order!r}")


def queue_text(keys: Sequence[str]) -> str:
    """The queue file for `keys`, in that order, numbered from 1."""
    rows = [",".join(QUEUE_COLUMNS)] + [f"{i},{check_clip_key(k)}" for i, k in enumerate(keys, 1)]
    return "\n".join(rows) + "\n"


def queue_sha256(path: str | Path) -> str:
    """The sha256 of the queue file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_queue_record(path: str | Path) -> None:
    """Refuse the queue at `path` when `annotation_queue.json` beside it records another sha256.

    A queue with no record beside it was made by hand and is accepted.
    """
    path = Path(path)
    record = path.with_name(QUEUE_RECORD)
    if not record.is_file():
        return
    try:
        want = json.loads(record.read_text(encoding="utf-8"))["queue_sha256"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"{record} cannot be read ({exc}), so the queue cannot be checked against "
                         "it. Restore it from the copy you were given.") from None
    if not path.is_file():
        raise FileNotFoundError(f"no clip queue at {path}, though {record.name} records one. "
                                "Restore the queue from the copy you were given.")
    got = queue_sha256(path)
    if got != want:
        raise ValueError(
            f"{path} was edited after `drosomark queue` wrote it: its sha256 is {got[:12]}, and "
            f"{record.name} records {str(want)[:12]}. The queue is the assignment, so an edit "
            "moves clips between annotators. Restore the queue from the copy you were given. If "
            f"the edit is deliberate, delete {record.name}; the queue is then taken as made by "
            "hand.")


def read_queue(path: str | Path, known_keys: Iterable[str]) -> list[str]:
    """The clip keys of the queue at `path`, in queue order.

    Refused: a queue that differs from its `annotation_queue.json` record, a missing file or
    column, an `order` that is not a whole number or repeats, a blank,
    padded, invalid or repeated key, and a queue that does not name exactly the clips in
    `known_keys`.
    """
    if known_keys is None or isinstance(known_keys, str):
        raise TypeError("read_queue needs the clip set (`known_keys`) the queue was made for")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no clip queue at {path}. The queue is the assignment: without "
                                "it, which clips each annotator was given cannot be established.")
    check_queue_record(path)
    q = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in QUEUE_COLUMNS if c not in q.columns]
    if missing:
        raise ValueError(f"{path} has no {missing} column(s); a queue needs {list(QUEUE_COLUMNS)}. "
                         "Without `order` the queue order is whatever order the rows sit in, so a "
                         "re-saved file could silently change who is assigned what.")
    order = q["order"].str.strip()
    bad = q.index[~order.str.fullmatch(r"[+-]?\d+")].tolist()
    if bad:
        raise ValueError(f"{path}: row {bad[0] + 2} has `order` {q.loc[bad[0], 'order']!r}, "
                         "which is not a whole number")
    order = order.astype(int)
    if order.duplicated().any():
        dup = int(order[order.duplicated()].iloc[0])
        raise ValueError(f"{path}: `order` {dup} appears more than once, so the queue order "
                         "between those rows is not defined")
    keys = q["clip_key"]
    blank = q.index[keys.str.strip() == ""].tolist()
    if blank:
        raise ValueError(f"{path}: row {blank[0] + 2} has a blank clip_key")
    ragged = q.index[keys != keys.str.strip()].tolist()
    if ragged:
        raise ValueError(f"{path}: row {ragged[0] + 2} has whitespace around clip_key "
                         f"{keys.iloc[ragged[0]]!r}")
    for i, k in enumerate(keys):
        try:
            check_clip_key(k)
        except ValueError as exc:
            raise ValueError(f"{path}: row {i + 2}: {exc}") from None
    if keys.duplicated().any():
        dup = keys[keys.duplicated()].iloc[0]
        raise ValueError(f"{path} names clip {dup} more than once. A prefix of rows is then "
                         "shorter than a prefix of clips, so an assignment quietly loses one.")
    out = [str(k) for k in keys.iloc[order.argsort(kind="stable").to_numpy()]]
    known = {str(k) for k in known_keys}
    only_q, only_k = sorted(set(out) - known), sorted(known - set(out))
    if only_q or only_k:
        eg = f" (e.g. {only_q[0]} has no clip)" if only_q else f" (e.g. clip {only_k[0]})"
        raise ValueError(f"{path} and the clip set name different clips: {len(only_q)} only in "
                         f"the queue, {len(only_k)} only in the clip set{eg}. Remake the queue "
                         "rather than reconciling by hand.")
    return out


def prefix_length(rule: str) -> int | None:
    """N for `prefix:N`, None for `all`; ValueError for anything else."""
    if rule == "all":
        return None
    if isinstance(rule, str) and rule.startswith("prefix:") and rule[7:].isdigit():
        n = int(rule[7:])
        if n > 0:
            return n
    raise ValueError(f"assignment rule must be 'all' or 'prefix:N' with N > 0, got {rule!r}")


def assigned_clip_keys(queue_keys: Sequence[str], annotator: str, rule: str = "all",
                       coverage_annotator: str | None = None) -> list[str]:
    """The clips `annotator` is assigned, in queue order.

    Under `prefix:N` the coverage annotator is assigned the whole queue and everyone else its first
    N rows (the whole queue when it is shorter than N).
    """
    annotator = str(annotator)
    if not annotator.strip():
        raise ValueError("the annotator id is blank")
    n = prefix_length(rule)
    keys = [str(k) for k in queue_keys]
    if n is None:
        return keys
    if not coverage_annotator:
        raise ValueError(f"assignment rule {rule!r} needs a coverage annotator: the one annotator "
                         "assigned the whole queue")
    return keys if annotator == str(coverage_annotator) else keys[:n]


def assigned_from_config(cfg: Config, queue_path: str | Path, annotator: str,
                         known_keys: Iterable[str]) -> list[str]:
    """`assigned_clip_keys` for the queue at `queue_path` under the configured rule."""
    a = cfg["assignment"]
    return assigned_clip_keys(read_queue(queue_path, known_keys), annotator, a["rule"],
                              a["coverage_annotator"])
