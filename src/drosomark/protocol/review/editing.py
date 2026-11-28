"""Editing a clip's proposals before a decision: what a click does, what a decision may write,
and who placed each mark.

The working marks start as the proposals (or as the marks a reopened clip was saved with) and
change one edit at a time, as `protocol.marks` edits, so one undo reverses one click. Distances
are in samples.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from drosomark.protocol.marks import Edit, Marks
from drosomark.schema import LabelSchema

Snap = Callable[[int], int]


@dataclass(frozen=True)
class Outcome:
    """What one click did: the edit to apply (None for none) and a sentence saying so."""

    edit: Edit | None
    message: str
    pending: dict | None = None


def _near(samples: list[int], n: int, tol: int) -> int | None:
    """Index of the sample nearest `n` within `tol`, or None."""
    if not samples:
        return None
    d = np.abs(np.asarray(samples) - n)
    i = int(np.argmin(d))
    return i if d[i] <= tol else None


def point_click(work: Marks, proposals: Marks, cls: str, n: int, channel: int, tol: int,
                snap: Snap | None = None) -> Outcome:
    """A click at sample `n` while editing point class `cls`.

    On a mark within `tol`: remove it. On a removed proposal within `tol`: put it back as it was
    proposed. Elsewhere: add one on `channel`, at `snap(n)` when a snapper is given. An add that
    lands within `tol` of a mark is refused, since two marks that close are one event.
    """
    fs = work.fs
    have = [s for s, _ in work.points[cls]]
    i = _near(have, n, tol)
    if i is not None:
        item = work.points[cls][i]
        return Outcome((cls, item, None), f"Removed the {cls} at {item[0] / fs:.4f} s.")
    removed = [p for p in proposals.points.get(cls, []) if p not in work.points[cls]]
    j = _near([s for s, _ in removed], n, tol)
    if j is not None:
        item = removed[j]
        return Outcome((cls, None, item), f"Put back the proposed {cls} at {item[0] / fs:.4f} s.")
    at = snap(n) if snap is not None else n
    if _near(have, at, tol) is not None:
        return Outcome(None, f"The {cls} would land on one already marked "
                             f"({at / fs:.4f} s), so nothing was added.")
    return Outcome((cls, None, (at, channel)), f"Added a {cls} at {at / fs:.4f} s.")


def interval_click(work: Marks, cls: str, n: int, channel: int, grab: int,
                   pending: dict | None) -> Outcome:
    """A click at sample `n` while editing interval class `cls`.

    With nothing pending: a click within `grab` of an edge picks that edge up, and anywhere else
    starts a new interval. With an edge picked up: the click puts it down (refused when the
    interval would end before it starts). With a start pending: the click ends the interval.
    `pending` is `{"start": n, "channel": c}` or `{"item": (a, b, c), "side": 0 or 1}`.
    """
    fs = work.fs
    if pending is None:
        near = [(abs(n - e), item, side) for item in work.intervals[cls]
                for side, e in enumerate(item[:2]) if abs(n - e) <= grab]
        if near:
            _, item, side = min(near)
            return Outcome(None, f"Picked up the {('start', 'end')[side]} of the {cls} at "
                                 f"{item[0] / fs:.3f}-{item[1] / fs:.3f} s. Click where it goes.",
                           {"item": item, "side": side})
        return Outcome(None, f"{cls} started at {n / fs:.4f} s. Click where it ends.",
                       {"start": n, "channel": channel})
    if "item" in pending:
        a, b, ch = pending["item"]
        new = (n, b, ch) if pending["side"] == 0 else (a, n, ch)
        if not new[1] > new[0]:
            return Outcome(None, f"The {cls} would end before it starts, so the edge did not "
                                 "move. Click again where it goes, or cancel.", pending)
        return Outcome((cls, (a, b, ch), new),
                       f"Moved the {cls} to {new[0] / fs:.4f}-{new[1] / fs:.4f} s.")
    a, b = sorted((int(pending["start"]), n))
    if a == b:
        return Outcome(None, f"Both clicks landed on the same sample, so no {cls} was made. "
                             f"Click where the {cls} ends.", pending)
    return Outcome((cls, None, (a, b, int(pending["channel"]))),
                   f"Added a {cls} at {a / fs:.4f}-{b / fs:.4f} s.")


def drop_class(work: Marks, cls: str) -> list[Edit]:
    """The edits that remove every mark of `cls`, one per mark."""
    if work.schema.get(cls).kind == "point":
        return [(cls, p, None) for p in list(work.points[cls])]
    return [(cls, s, None) for s in list(work.intervals[cls])]


def restore_class(work: Marks, proposals: Marks, cls: str) -> list[Edit]:
    """The edits that put back every proposal of `cls` that is not marked."""
    if work.schema.get(cls).kind == "point":
        have = {s for s, _ in work.points[cls]}
        return [(cls, None, p) for p in proposals.points[cls] if p[0] not in have]
    return [(cls, None, s) for s in proposals.intervals[cls] if s not in work.intervals[cls]]


def snap_to_peak(envelope: np.ndarray, n: int, half: int) -> int:
    """The tallest interior local maximum of `envelope` within `half` samples of `n`, or `n`
    itself when that window holds none (a flat stretch, an edge or no envelope)."""
    if envelope.size == 0 or half < 1:
        return n
    lo, hi = max(0, n - half), min(envelope.size, n + half + 1)
    if hi - lo < 3:
        return n
    w = envelope[lo:hi]
    peaks, _ = find_peaks(w)
    if peaks.size == 0:
        return n
    return lo + int(peaks[np.argmax(w[peaks])])


# --------------------------------------------------------------------- before a decision

def problems(work: Marks, exclusive: bool, tol: int) -> list[str]:
    """Why the marks cannot be written as they stand, as sentences; empty when they can.

    Intervals of one class must not overlap or come within 2 * `tol`: a point between them would
    pass both edge allowances while sitting in one sustained event. With `exclusive`, a point
    may not sit inside another class's interval (more than `tol` from its edges), and intervals
    of two classes may not overlap.
    """
    fs = work.fs
    out = []
    schema = work.schema
    for c in schema.intervals:
        s = work.intervals[c.name]
        for x, y in zip(s, s[1:], strict=False):
            if y[0] < x[1] + 2 * tol:
                out.append(f"two {c.name} intervals overlap or nearly touch at "
                           f"{x[1] / fs:.3f} s: merge them, or leave a gap of at least "
                           f"{2 * tol / fs * 1000:.1f} ms")
                break
    if not exclusive:
        return out
    for iv in schema.intervals:
        spans = work.intervals[iv.name]
        for p in schema.points:
            inside = [q for q, _ in work.points[p.name]
                      if any(a + tol < q < b - tol for a, b, _ in spans)]
            if inside:
                first = ", ".join(f"{q / fs:.3f}" for q in inside[:3])
                out.append(f"{len(inside)} {p.name} mark(s) ({first} s) sit inside a {iv.name} "
                           f"interval: remove them, or move the {iv.name} edge")
        for other in schema.intervals:
            if other.name <= iv.name:
                continue
            if any(a < d and c < b for a, b, _ in spans for c, d, _ in work.intervals[other.name]):
                out.append(f"a {iv.name} interval overlaps a {other.name} interval: one stretch "
                           "of sound is one class")
    return out


def hand_classes(work: Marks, proposals: Marks, tol: int) -> tuple[str, ...]:
    """The classes recorded as `hand`, in schema order.

    A point class is `hand` when at least one of its marks is not at a proposed sample. An
    interval class is `hand` only when none of its intervals lies within `tol` of both edges of
    a proposal. So `hand` says the detector did not author the whole class (points) or any of it
    (intervals); `mark_origins` says it per mark.
    """
    out = []
    for c in work.schema.classes:
        if c.kind == "point":
            prop = {s for s, _ in proposals.points[c.name]}
            if any(s not in prop for s, _ in work.points[c.name]):
                out.append(c.name)
            continue
        mine = work.intervals[c.name]
        if mine and not any(abs(a - pa) <= tol and abs(b - pb) <= tol
                            for a, b, _ in mine for pa, pb, _ in proposals.intervals[c.name]):
            out.append(c.name)
    return tuple(out)


PROPOSED, MOVED, ADDED = "proposed", "moved", "added"
ORIGINS = (PROPOSED, MOVED, ADDED)


def _claim(pairs: list[tuple[int, int, int]], used_w: set[int], used_p: set[int]) -> list[int]:
    """Match written marks to proposals one to one, nearest first: `pairs` holds (distance,
    written index, proposal index); the written indices matched, in the order matched."""
    out = []
    for _, i, j in sorted(pairs):
        if i not in used_w and j not in used_p:
            used_w.add(i)
            used_p.add(j)
            out.append(i)
    return out


def mark_origins(work: Marks, proposals: Marks, tol: int, point_window: int = 0) -> list[str]:
    """Where each written mark came from, in the row order of `work.to_frame()`. Each proposal
    accounts for at most one written mark, nearest first.

    `proposed`: a point at a proposed sample, or an interval within `tol` of both edges of a
    proposal. `moved`: a point within `point_window` samples of a proposal not kept (the same
    event, placed again), or an interval that overlaps a proposal of its class not matched
    already. `added`: any other mark.
    """
    out = []
    for c in work.schema.classes:
        if c.kind == "point":
            mine = [s for s, _ in work.points[c.name]]
            props = [s for s, _ in proposals.points[c.name]]
            exact = [(0, i, j) for i, s in enumerate(mine) for j, p in enumerate(props) if s == p]
            near = [(abs(s - p), i, j) for i, s in enumerate(mine) for j, p in enumerate(props)
                    if abs(s - p) <= point_window]
        else:
            mine = [(a, b) for a, b, _ in work.intervals[c.name]]
            props = [(pa, pb) for pa, pb, _ in proposals.intervals[c.name]]
            exact = [(max(abs(a - pa), abs(b - pb)), i, j) for i, (a, b) in enumerate(mine)
                     for j, (pa, pb) in enumerate(props)
                     if abs(a - pa) <= tol and abs(b - pb) <= tol]
            near = [(abs(a - pa) + abs(b - pb), i, j) for i, (a, b) in enumerate(mine)
                    for j, (pa, pb) in enumerate(props) if a < pb and pa < b]
        used_w: set[int] = set()
        used_p: set[int] = set()
        same = set(_claim(exact, used_w, used_p))
        moved = set(_claim(near, used_w, used_p))
        out += [PROPOSED if i in same else MOVED if i in moved else ADDED
                for i in range(len(mine))]
    return out


def _count(marks: Marks, name: str) -> int:
    return len(marks.points[name]) if name in marks.points else len(marks.intervals[name])


def counts(work: Marks, proposals: Marks) -> dict[str, dict[str, int]]:
    """Per class: proposed, written, added (not a proposal) and dropped (a proposal not kept)."""
    out: dict[str, dict[str, int]] = {"proposed": {}, "written": {}, "added": {}, "dropped": {}}
    for c in work.schema.classes:
        if c.kind == "point":
            w = {s for s, _ in work.points[c.name]}
            p = {s for s, _ in proposals.points[c.name]}
        else:
            w = {(a, b) for a, b, _ in work.intervals[c.name]}
            p = {(a, b) for a, b, _ in proposals.intervals[c.name]}
        out["proposed"][c.name] = len(p)
        out["written"][c.name] = len(w)
        out["added"][c.name] = len(w - p)
        out["dropped"][c.name] = len(p - w)
    return out


def count_cell(per_class: dict[str, int]) -> str:
    """`pulse=4|sine=1`, as the ledger stores counts."""
    return "|".join(f"{k}={v}" for k, v in per_class.items())


def signature(marks: Marks) -> str:
    """A short hash of the marks, to tell whether they changed between drawing and a press."""
    return hashlib.blake2b(marks.to_frame().to_csv(index=False, lineterminator="\n").encode(),
                           digest_size=8).hexdigest()


def copy_marks(marks: Marks) -> Marks:
    """An independent copy."""
    p, i = marks._snapshot()
    return Marks(fs=marks.fs, schema=marks.schema, n_channels=marks.n_channels, points=p,
                 intervals=i)


def empty_like(schema: LabelSchema, fs: int, n_channels: int) -> Marks:
    return Marks(fs=fs, schema=schema, n_channels=n_channels)
