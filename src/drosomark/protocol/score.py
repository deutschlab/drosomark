"""Event scores between two sets of marks: annotator against annotator, or a model against gold.

Times are compared in seconds and channels are ignored: an event is where it is in time, whichever
channel it was marked on.

- A point class is scored by one-to-one matching: a pair matches when the two times are within
  `tol_s` of each other (inclusive), each mark matches at most once, and the matching is optimal:
  it has the most pairs possible and, among those, the least total distance (an assignment
  solved per cluster of nearby marks). Recall is matched / reference marks, precision is
  matched / other marks.
- An interval class is scored two ways. Frame level: the seconds covered by both sides' bouts
  (each side's bouts merged first) over the seconds each side covers. Bout level: one-to-one
  matching of bouts whose intersection over union is at least `min_iou`, again with the most
  pairs and then the largest total overlap. An interval needs stop > start; a zero-length one is
  refused, since its IoU with anything is 0 or undefined.

A tolerance or threshold met to within float round-off (a relative `_ROUNDOFF_REL`) counts as met.
Small clusters are solved densely; a cluster with more than `DENSE_LIMIT` candidate cells is
solved on its sparse graph of allowed pairs, with the same result.

Every score comes with the counts it is made of. A ratio whose denominator is 0 is None.
`cluster_bootstrap` resamples whole recordings or groups of clips to give each ratio of summed
counts a percentile interval.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from drosomark.schema import LabelSchema
from drosomark.stats.bootstrap import cluster_block_bootstrap_indices

POINT_COLUMNS = ("clip_key", "class", "kind", "n_ref", "n_other", "matched",
                 "recall", "precision", "f1")
INTERVAL_COLUMNS = ("clip_key", "class", "kind", "ref_s", "other_s", "overlap_s",
                    "frame_recall", "frame_precision", "frame_f1",
                    "n_ref", "n_other", "matched", "recall", "precision", "f1")
COLUMNS = tuple(dict.fromkeys(POINT_COLUMNS + INTERVAL_COLUMNS))
# Two times read from text that differ by exactly the tolerance can differ by a float step more;
# a distance within this relative round-off of the tolerance counts as within it.
_ROUNDOFF_REL = 1e-9
# Above this many cells (rows x columns) a cluster's assignment is solved on its sparse graph.
DENSE_LIMIT = 250_000


def _ratio(num: float, den: float) -> float | None:
    return None if den == 0 else float(num) / float(den)


def _f1(recall: float | None, precision: float | None) -> float | None:
    if recall is None or precision is None:
        return None
    return 0.0 if recall + precision == 0 else 2 * recall * precision / (recall + precision)


@dataclass(frozen=True)
class PointScore:
    """Matched point marks between a reference and another set."""

    n_ref: int
    n_other: int
    matched: int
    pairs: tuple[tuple[int, int], ...]   # (reference index, other index), times sorted

    @property
    def recall(self) -> float | None:
        return _ratio(self.matched, self.n_ref)

    @property
    def precision(self) -> float | None:
        return _ratio(self.matched, self.n_other)

    @property
    def f1(self) -> float | None:
        return _f1(self.recall, self.precision)


def _clusters(a: np.ndarray, b: np.ndarray, reach: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Index groups of sorted `a` and `b` such that no pair across groups is within `reach`."""
    t = np.concatenate([a, b])
    side = np.concatenate([np.zeros(len(a), int), np.ones(len(b), int)])
    idx = np.concatenate([np.arange(len(a)), np.arange(len(b))])
    order = np.argsort(t, kind="stable")
    t, side, idx = t[order], side[order], idx[order]
    cuts = np.flatnonzero(np.diff(t) > reach) + 1
    out = []
    for s, i in zip(np.split(side, cuts), np.split(idx, cuts), strict=True):
        ia, ib = i[s == 0], i[s == 1]
        if len(ia) and len(ib):
            out.append((ia, ib))
    return out


def _assign(gain: np.ndarray, ok: np.ndarray) -> list[tuple[int, int]]:
    """The pairs of an assignment with the most allowed pairs, then the largest total `gain`
    (each gain in [0, 1])."""
    if ok.size > DENSE_LIMIT:
        r, c = np.nonzero(ok)
        return _assign_sparse(ok.shape, r, c, gain[r, c])
    big = float(ok.size + 1)          # one more pair is worth more than any gain
    cost = np.where(ok, -(big + gain), 0.0)
    rows, cols = linear_sum_assignment(cost)
    return [(int(r), int(c)) for r, c in zip(rows, cols, strict=True) if ok[r, c]]


def _assign_sparse(shape: tuple[int, int], r: np.ndarray, c: np.ndarray,
                   gain: np.ndarray) -> list[tuple[int, int]]:
    """`_assign` on the allowed pairs `(r, c)` alone.

    Each side gets one stand-in per mark, so a full matching always exists. A mark left unpaired is
    matched to its own stand-in at a cost above any sum of gains. The stand-ins of paired marks are
    matched to each other along the mirror of a real pair at no cost.
    """
    n, m = shape
    if len(r) == 0:
        return []
    big = float(len(r) + 2)
    eps = 1.0 / (4.0 * (len(r) + 1))      # keeps every stored weight above zero
    # Rows: the n marks, then m stand-ins; columns: the m marks, then n stand-ins.
    rows = np.concatenate([r, np.arange(n), n + c])
    cols = np.concatenate([c, m + np.arange(n), m + r])
    w = np.concatenate([eps + (1.0 - gain) / 2.0, np.full(n, big), np.full(len(r), eps)])
    rows = np.concatenate([rows, n + np.arange(m)])
    cols = np.concatenate([cols, np.arange(m)])
    w = np.concatenate([w, np.full(m, big)])
    graph = csr_matrix((w, (rows, cols)), shape=(n + m, m + n))
    match_rows, match_cols = min_weight_full_bipartite_matching(graph)
    return sorted((int(a), int(b)) for a, b in zip(match_rows, match_cols, strict=True)
                  if a < n and b < m)


def match_points(ref_s: Iterable[float], other_s: Iterable[float], tol_s: float) -> PointScore:
    """Match two sets of point times one to one within `tol_s` (see the module docstring)."""
    tol = float(tol_s)
    if not np.isfinite(tol) or tol < 0:
        raise ValueError(f"the point tolerance must be a number >= 0, got {tol_s!r}")
    a = np.sort(np.asarray(list(ref_s), dtype=float))
    b = np.sort(np.asarray(list(other_s), dtype=float))
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("a point time is not finite")
    pairs: list[tuple[int, int]] = []
    reach = tol * (1 + _ROUNDOFF_REL)
    for ia, ib in _clusters(a, b, reach):
        d = np.abs(a[ia][:, None] - b[ib][None, :])
        ok = d <= reach
        gain = 1.0 - d / (tol if tol > 0 else 1.0)
        pairs += [(int(ia[r]), int(ib[c])) for r, c in _assign(np.clip(gain, 0, 1), ok)]
    return PointScore(n_ref=len(a), n_other=len(b), matched=len(pairs),
                      pairs=tuple(sorted(pairs)))


def merge_intervals(intervals: Iterable[Sequence[float]]) -> list[tuple[float, float]]:
    """`(start, stop)` pairs merged where they overlap or touch, in time order."""
    out: list[list[float]] = []
    for s, e in sorted((float(s), float(e)) for s, e in intervals):
        if not (np.isfinite(s) and np.isfinite(e)) or e <= s:
            raise ValueError(f"an interval needs finite times with stop > start, got {s}-{e}")
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def _covered(merged: Sequence[tuple[float, float]]) -> float:
    return float(sum(e - s for s, e in merged))


def _overlap(a: Sequence[tuple[float, float]], b: Sequence[tuple[float, float]]) -> float:
    """Seconds covered by both of two merged, sorted lists."""
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            total += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


@dataclass(frozen=True)
class IntervalScore:
    """Frame-level coverage and bout-level matches between two sets of intervals."""

    ref_s: float
    other_s: float
    overlap_s: float
    n_ref: int
    n_other: int
    matched: int

    @property
    def frame_recall(self) -> float | None:
        return _ratio(self.overlap_s, self.ref_s)

    @property
    def frame_precision(self) -> float | None:
        return _ratio(self.overlap_s, self.other_s)

    @property
    def frame_f1(self) -> float | None:
        return _f1(self.frame_recall, self.frame_precision)

    @property
    def recall(self) -> float | None:
        return _ratio(self.matched, self.n_ref)

    @property
    def precision(self) -> float | None:
        return _ratio(self.matched, self.n_other)

    @property
    def f1(self) -> float | None:
        return _f1(self.recall, self.precision)


def match_intervals(ref: Iterable[Sequence[float]], other: Iterable[Sequence[float]],
                    min_iou: float) -> IntervalScore:
    """Score two sets of `(start, stop)` intervals (see the module docstring)."""
    thr = float(min_iou)
    if not 0 < thr <= 1:
        raise ValueError(f"the bout IoU threshold must lie in (0, 1], got {min_iou!r}")
    a, b = list(ref), list(other)
    ma, mb = merge_intervals(a), merge_intervals(b)
    matched = 0
    if a and b:
        sa = np.array([[float(s), float(e)] for s, e in a])
        sb = np.array([[float(s), float(e)] for s, e in b])
        inter = np.clip(np.minimum(sa[:, None, 1], sb[None, :, 1])
                        - np.maximum(sa[:, None, 0], sb[None, :, 0]), 0, None)
        union = (sa[:, None, 1] - sa[:, None, 0]) + (sb[None, :, 1] - sb[None, :, 0]) - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        matched = len(_assign(iou, iou >= thr * (1 - _ROUNDOFF_REL)))
    return IntervalScore(ref_s=_covered(ma), other_s=_covered(mb), overlap_s=_overlap(ma, mb),
                         n_ref=len(a), n_other=len(b), matched=matched)


def _events(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    if frame.empty:
        return frame
    return frame[frame["name"].astype(str) == name]


def score_clip(clip_key: str, ref: pd.DataFrame, other: pd.DataFrame, schema: LabelSchema,
               classes: Iterable[str], tol_s: float, min_iou: float) -> list[dict]:
    """One row per class in `classes` (schema order) for one clip; `ref` and `other` are marks
    frames as `read_annotation` returns them."""
    wanted = set(classes)
    rows = []
    for cls in schema.classes:
        if cls.name not in wanted:
            continue
        ra, ob = _events(ref, cls.name), _events(other, cls.name)
        if cls.kind == "point":
            s = match_points(ra["start_seconds"].astype(float) if len(ra) else [],
                             ob["start_seconds"].astype(float) if len(ob) else [], tol_s)
            rows.append({"clip_key": clip_key, "class": cls.name, "kind": "point",
                         "n_ref": s.n_ref, "n_other": s.n_other, "matched": s.matched,
                         "recall": s.recall, "precision": s.precision, "f1": s.f1})
        else:
            def spans(f: pd.DataFrame) -> list[tuple[float, float]]:
                return [] if f.empty else list(zip(f["start_seconds"].astype(float),
                                                   f["stop_seconds"].astype(float), strict=True))
            try:
                s = match_intervals(spans(ra), spans(ob), min_iou)
            except ValueError as exc:
                raise ValueError(f"clip {clip_key}, class {cls.name}: {exc}") from exc
            rows.append({"clip_key": clip_key, "class": cls.name, "kind": "interval",
                         **{k: v for k, v in asdict(s).items()},
                         "frame_recall": s.frame_recall, "frame_precision": s.frame_precision,
                         "frame_f1": s.frame_f1, "recall": s.recall, "precision": s.precision,
                         "f1": s.f1})
    return rows


def score_pairs(pairs: Mapping[str, tuple[pd.DataFrame, pd.DataFrame, Iterable[str]]],
                schema: LabelSchema, tol_s: float, min_iou: float) -> pd.DataFrame:
    """Per-clip, per-class rows for `{clip_key: (ref, other, classes examined by both)}`."""
    rows = []
    for key in sorted(pairs):
        ref, other, classes = pairs[key]
        rows += score_clip(key, ref, other, schema, classes, tol_s, min_iou)
    return pd.DataFrame(rows, columns=list(COLUMNS))


def totals(per_clip: pd.DataFrame) -> pd.DataFrame:
    """One row per class: the counts summed over clips, and the scores of those sums."""
    out = []
    for (name, kind), g in per_clip.groupby(["class", "kind"], sort=False):
        r = {"class": name, "kind": kind, "clips": len(g)}
        for c in ("n_ref", "n_other", "matched"):
            r[c] = int(g[c].sum())
        r["recall"], r["precision"] = _ratio(r["matched"], r["n_ref"]), \
            _ratio(r["matched"], r["n_other"])
        r["f1"] = _f1(r["recall"], r["precision"])
        if kind == "interval":
            for c in ("ref_s", "other_s", "overlap_s"):
                r[c] = float(g[c].sum())
            r["frame_recall"] = _ratio(r["overlap_s"], r["ref_s"])
            r["frame_precision"] = _ratio(r["overlap_s"], r["other_s"])
            r["frame_f1"] = _f1(r["frame_recall"], r["frame_precision"])
        out.append(r)
    return pd.DataFrame(out)


def point_offsets(pairs: Mapping[str, tuple[pd.DataFrame, pd.DataFrame, Iterable[str]]],
                  schema: LabelSchema, tol_s: float) -> dict[str, np.ndarray]:
    """Per point class, the signed offsets (other minus reference, in seconds) of every matched
    pair over the clips of `pairs`, as `score_pairs` matches them."""
    out: dict[str, list[float]] = {c.name: [] for c in schema.points}
    for key in sorted(pairs):
        ref, other, classes = pairs[key]
        for cls in schema.points:
            if cls.name not in set(classes):
                continue
            ra, ob = _events(ref, cls.name), _events(other, cls.name)
            a = np.sort(ra["start_seconds"].astype(float).to_numpy()) if len(ra) else np.array([])
            b = np.sort(ob["start_seconds"].astype(float).to_numpy()) if len(ob) else np.array([])
            s = match_points(a, b, tol_s)
            out[cls.name] += [float(b[j] - a[i]) for i, j in s.pairs]
    return {k: np.asarray(v) for k, v in out.items()}


_SUMS = {"recall": ("matched", "n_ref"), "precision": ("matched", "n_other"),
         "frame_recall": ("overlap_s", "ref_s"), "frame_precision": ("overlap_s", "other_s")}


def _sum_ratios(g: pd.DataFrame, kind: str) -> dict[str, float]:
    out = {}
    names = ["recall", "precision"] + (["frame_recall", "frame_precision"]
                                       if kind == "interval" else [])
    for m in names:
        num, den = _SUMS[m]
        d = float(g[den].sum())
        out[m] = np.nan if d == 0 else float(g[num].sum()) / d
    for f1, (r, p) in {"f1": ("recall", "precision"),
                       "frame_f1": ("frame_recall", "frame_precision")}.items():
        if r in out:
            rr, pp = out[r], out[p]
            out[f1] = np.nan if np.isnan(rr) or np.isnan(pp) else (
                0.0 if rr + pp == 0 else 2 * rr * pp / (rr + pp))
    return out


def cluster_bootstrap(per_clip: pd.DataFrame, by: str, n_boot: int, seed: int,
                      conf: float) -> pd.DataFrame:
    """Percentile intervals for each class's ratios of summed counts, resampling whole clusters.

    `by` names the column of `per_clip` holding each clip's cluster (its recording or group); a
    blank cluster is refused. Each replicate draws as many clusters as there are, with replacement,
    sums the counts of their clips and takes the ratios, as `totals` does. A replicate whose
    denominator is 0 is left out of that ratio's interval. Returns one row per class and score: the
    value, `lo` and `hi`, `n_clusters` and `n_boot` (the replicates used).

    Descriptive only with few clusters: a percentile interval undercovers below about ten.
    """
    if by not in per_clip.columns:
        raise ValueError(f"the per-clip scores have no {by!r} column to resample by")
    labels = per_clip[by].astype(str)
    if (labels.str.strip() == "").any():
        k = per_clip.loc[labels.str.strip() == "", "clip_key"].iloc[0]
        raise ValueError(f"clip {k} has no {by}, so which cluster it belongs to is unknown. List "
                         f"every clip's {by} in clips.csv.")
    if int(n_boot) < 1 or not 0 < float(conf) < 1:
        raise ValueError(f"n_boot must be at least 1 and conf in (0, 1), got {n_boot}, {conf}")
    rng = np.random.default_rng(int(seed))
    lo_q, hi_q = (1 - float(conf)) / 2, 1 - (1 - float(conf)) / 2
    out = []
    for (name, kind), g in per_clip.groupby(["class", "kind"], sort=False):
        g = g.reset_index(drop=True)
        point = _sum_ratios(g, kind)
        reps = cluster_block_bootstrap_indices(g[by].astype(str).to_numpy(), int(n_boot), rng)
        draws = {m: [] for m in point}
        for rep in reps:
            r = _sum_ratios(g.iloc[np.concatenate(rep)], kind)
            for m, v in r.items():
                draws[m].append(v)
        n_clusters = int(g[by].nunique())
        for m, v in point.items():
            d = np.asarray(draws[m], dtype=float)
            d = d[~np.isnan(d)]
            out.append({"class": name, "kind": kind, "score": m,
                        "value": None if np.isnan(v) else v,
                        "lo": float(np.quantile(d, lo_q)) if len(d) else None,
                        "hi": float(np.quantile(d, hi_q)) if len(d) else None,
                        "n_clusters": n_clusters, "n_boot": int(len(d))})
    return pd.DataFrame(out, columns=["class", "kind", "score", "value", "lo", "hi",
                                      "n_clusters", "n_boot"])
