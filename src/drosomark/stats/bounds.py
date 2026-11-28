"""Exact one-sided bounds on an audited error rate, and the checkpoints a spot-check reads them at.

A group is judged only at fixed checkpoints: with at most k wrong among its first n_k checked
clips it is clean at checkpoint k, otherwise it goes on to the next. The guarantee rests on the
design, not on a model of the clips. The clips checked are the start of a seeded uniform shuffle
of a fixed set of N clips. If at least `tol` of those N clips are wrong, the rule calls the
group clean with probability at most alpha over the shuffle. `false_clean_probability` computes
that chance for independent draws at rate `tol`. Drawing without replacement from N clips lowers
it, so the binomial value bounds it for every N, and a census of all N is exact
(`finite_clean_probability` gives the exact chance for one N). `checkpoints` places the
checkpoints for a chosen alpha, each also at least the size at which its exact (Clopper-Pearson)
bound falls below `tol`.

Requiring every group to pass needs no correction for their number; calling one group clean
alone is one of G tests. Each stratum is its own test, so S strata may spend up to S times the
error between them. A spot-check repeated in rounds spends the error across them
(`round_alpha`).
"""
from __future__ import annotations

import functools
import operator

import numpy as np
from scipy.stats import beta, binom, hypergeom

__all__ = [
    "audit_ladder",
    "checkpoints",
    "clopper_pearson_upper",
    "false_clean_probability",
    "finite_clean_probability",
    "round_alpha",
]

DEFAULT_MAX_AUDIT_SIZE = 10_000_000


def _check_open_unit(name: str, value: float) -> float:
    value = float(value)
    if not 0.0 < value < 1.0:
        raise ValueError(f"{name} must lie in (0, 1); got {value}")
    return value


def clopper_pearson_upper(k: int, n: int, conf: float) -> float:
    """Exact one-sided upper limit for a binomial rate ``k / n`` at level ``conf``.

    Returns ``beta.ppf(conf, k + 1, n - k)``, or 1.0 when ``n = 0`` or ``k = n``. ``k`` and ``n``
    must be whole with ``0 <= k <= n`` (else ValueError; a float raises TypeError), and ``conf``
    must lie in (0, 1).
    """
    k, n = operator.index(k), operator.index(n)
    conf = _check_open_unit("conf", conf)
    if not 0 <= k <= n:
        raise ValueError(f"counts must satisfy 0 <= k <= n; got k={k}, n={n}")
    if n == 0 or k == n:
        return 1.0
    return float(beta.ppf(conf, k + 1, n - k))


def audit_ladder(
    tol: float, conf: float, max_k: int = 2, max_n: int = DEFAULT_MAX_AUDIT_SIZE
) -> list[int]:
    """Smallest audit sizes whose exact bound falls below ``tol`` with 0, 1, ... ``max_k`` events.

    At ``tol = 0.05`` and ``conf = 0.95`` the ladder is ``[59, 93, 124]``. Each rung's bound is
    below ``tol``, but reading all of them breaks the ``conf`` promise; `checkpoints` places the
    rungs so it holds. Raises ValueError when a rung needs more than ``max_n``.
    """
    tol = _check_open_unit("tol", tol)
    conf = _check_open_unit("conf", conf)
    max_k, max_n = operator.index(max_k), operator.index(max_n)
    if max_k < 0:
        raise ValueError(f"max_k must be at least 0; got {max_k}")
    out = []
    for k in range(max_k + 1):
        lo, hi = k + 1, max_n
        if hi < lo or clopper_pearson_upper(k, hi, conf) >= tol:
            raise ValueError(
                f"no audit size up to {max_n} bounds the rate below {tol} at {conf} with {k} events"
            )
        while lo < hi:
            mid = (lo + hi) // 2
            if clopper_pearson_upper(k, mid, conf) < tol:
                hi = mid
            else:
                lo = mid + 1
        out.append(lo)
    return out


def false_clean_probability(rungs: list[int], p: float) -> float:
    """The exact chance that the checkpoint rule calls a group clean when each checked clip is
    wrong with probability `p`, independently. For a shuffled set of clips of which at least `p`
    are wrong, it bounds the chance the rule calls the set clean.

    `rungs[k]` is the audit size of checkpoint k, which allows k wrong clips. The rule stops at
    the first checkpoint it passes. Computed by binomial recursion over the checkpoints. A count
    above the last checkpoint's allowance can never pass, so only counts up to it are kept.
    """
    if not rungs or any(b <= a for a, b in zip(rungs, rungs[1:], strict=False)) or rungs[0] < 1:
        raise ValueError(f"checkpoints must be rising whole numbers from 1, got {rungs}")
    p = float(p)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must lie in [0, 1]; got {p}")
    top = len(rungs)
    dist = np.zeros(top)
    dist[0] = 1.0          # chance of each wrong count so far, among paths not yet clean
    total, prev = 0.0, 0
    for k, n in enumerate(rungs):
        step = binom.pmf(np.arange(top), n - prev, p)
        dist = np.convolve(dist, step)[:top]
        prev = n
        total += float(dist[:k + 1].sum())
        dist[:k + 1] = 0.0
    return total


def finite_clean_probability(rungs: list[int], n_clips: int, n_wrong: int,
                             census_tol: float | None = None) -> float:
    """The exact chance that the checkpoint rule calls a group clean when `n_wrong` of its
    `n_clips` clips are wrong and its order is a uniform shuffle (drawn without replacement).

    Checkpoints past `n_clips` are never reached. With `census_tol`, a group not clean at a
    checkpoint is checked in full, and the census calls it clean when `n_wrong / n_clips` is
    below `census_tol`. `false_clean_probability` is the limit for a large group; for a group
    smaller than the last checkpoint the two differ.
    """
    if not rungs or any(b <= a for a, b in zip(rungs, rungs[1:], strict=False)) or rungs[0] < 1:
        raise ValueError(f"checkpoints must be rising whole numbers from 1, got {rungs}")
    n_clips, n_wrong = operator.index(n_clips), operator.index(n_wrong)
    if n_clips < 1 or not 0 <= n_wrong <= n_clips:
        raise ValueError(f"need 0 <= n_wrong <= n_clips and n_clips >= 1; got n_wrong={n_wrong}, "
                         f"n_clips={n_clips}")
    top = len(rungs)
    dist = np.zeros(top)
    dist[0] = 1.0          # chance of each wrong count so far, among paths not yet clean
    total, prev = 0.0, 0
    for k, n in enumerate(rungs):
        if n > n_clips:
            break
        nxt = np.zeros(top)
        for w in np.flatnonzero(dist):
            j = np.arange(top - w)
            nxt[w:] += dist[w] * hypergeom.pmf(j, n_clips - prev, n_wrong - w, n - prev)
        dist, prev = nxt, n
        total += float(dist[:k + 1].sum())
        dist[:k + 1] = 0.0
    if census_tol is not None and n_wrong / n_clips < float(census_tol):
        return 1.0
    return total


def round_alpha(conf: float, round_no: int) -> float:
    """The false-clean chance round `round_no` may spend: (1 - conf) / 2**round_no. Round 1 gets
    half of 1 - conf and each later round half of the one before, so all rounds together stay
    within 1 - conf."""
    conf = _check_open_unit("conf", conf)
    round_no = operator.index(round_no)
    if round_no < 1:
        raise ValueError(f"round_no must be at least 1; got {round_no}")
    return (1.0 - conf) * 2.0 ** -round_no


def checkpoints(tol: float, conf: float, max_slips: int = 2, min_first: int = 1,
                max_n: int = DEFAULT_MAX_AUDIT_SIZE) -> list[int]:
    """The audit sizes at which a group is judged: checkpoint k allows k wrong clips.

    The chance of a false clean (true rate equal to `tol`) is spent evenly. By checkpoint k the
    rule has called such a group clean with probability at most (k + 1) / (max_slips + 1) of
    1 - conf. Each checkpoint is also at least the `audit_ladder` size for its count, so its
    exact bound is below `tol`, and the first is at least `min_first`. A higher true rate is
    called clean less often, so 1 - conf bounds every rate at or above `tol`. Raises ValueError
    when `min_first` is below 1 or no checkpoint up to `max_n` can meet the settings.
    """
    return list(_checkpoints(float(tol), float(conf), operator.index(max_slips),
                             operator.index(min_first), operator.index(max_n)))


@functools.lru_cache(maxsize=256)
def _checkpoints(tol: float, conf: float, max_slips: int, min_first: int,
                 max_n: int) -> tuple[int, ...]:
    tol = _check_open_unit("tol", tol)
    conf = _check_open_unit("conf", conf)
    max_slips, min_first = operator.index(max_slips), operator.index(min_first)
    if min_first < 1:
        raise ValueError(f"min_first must be at least 1; got {min_first}")
    floor = audit_ladder(tol, conf, max_slips, max_n)
    alpha = 1.0 - conf
    rungs: list[int] = []
    for k in range(max_slips + 1):
        lo = max(floor[k], min_first, rungs[-1] + 1 if rungs else 1)
        budget = alpha * (k + 1) / (max_slips + 1)
        if false_clean_probability(rungs + [lo], tol) > budget:
            hi = lo
            while false_clean_probability(rungs + [hi], tol) > budget:
                if hi >= max_n:
                    raise ValueError(f"no checkpoint up to {max_n} keeps the false-clean chance "
                                     f"at {tol} below {alpha:g}")
                lo, hi = hi + 1, min(hi * 2, max_n)
            while lo < hi:
                mid = (lo + hi) // 2
                if false_clean_probability(rungs + [mid], tol) > budget:
                    lo = mid + 1
                else:
                    hi = mid
        rungs.append(lo)
    return tuple(rungs)
