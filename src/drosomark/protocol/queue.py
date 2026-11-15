"""The clip queue and who is assigned which part of it.

The queue is a CSV with two required columns: `order` (whole numbers, one per row) and `clip_key`.
The queue order is the `order` column. It is fixed when the queue is made, and nothing here re-sorts
it by key, by name or by anything else: a prefix of it is an assignment, so a different order would
quietly assign different clips.

Assignment rules (`assignment.rule` in the configuration):

- `all`: every annotator is assigned the whole queue.
- `prefix:N`: the coverage annotator (`assignment.coverage_annotator`) is assigned the whole queue,
  everyone else its first N rows. A prefix rather than a selection, so the overlap two annotators
  share is not chosen by anyone.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd

from drosomark.config import Config
from drosomark.protocol.names import check_clip_key

QUEUE_FILE = "annotation_queue.csv"
QUEUE_COLUMNS = ("order", "clip_key")


def read_queue(path: str | Path, known_keys: Iterable[str]) -> list[str]:
    """The clip keys of the queue at `path`, in queue order.

    `known_keys` is the clip set the queue was made for, and the queue must name exactly those
    clips: a queue key with no clip assigns something nobody can open, and a clip missing from the
    queue is assigned to nobody.

    Refused: a missing file, a missing `order` or `clip_key` column, an `order` value that is not a
    whole number or is repeated (a tie leaves the order to the file's row order), a blank key, a key
    with surrounding whitespace, a key `check_clip_key` refuses, a key listed twice (a prefix of
    rows would then hold fewer clips than it says), and a queue that names other clips than
    `known_keys`.
    """
    if known_keys is None or isinstance(known_keys, str):
        raise TypeError("read_queue needs the clip set (`known_keys`) the queue was made for")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no clip queue at {path}. The queue is the assignment: without "
                                "it, which clips each annotator was given cannot be established.")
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
