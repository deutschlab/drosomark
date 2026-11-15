"""Exact one-sided bounds on an audited error rate, and the audit sizes they imply.

An audit draws accepted clips at random and records whether each one is wrong. The rate of wrong
clips is bounded with the exact (Clopper-Pearson) one-sided upper limit, and a group of labels is
called clean when that limit falls below a pre-registered tolerance once the group has reached a
pre-registered number of audited clips.

What the confidence level buys. Read once, at one fixed audit size, the limit lies above the true
rate with probability at least `conf`. The spot-check reads it again after every audited clip and
stops at the first pass, and every extra look is another chance to pass a set that is not clean.
The default `conf = 0.99` is chosen for that use: with the bound re-checked after every clip from
90 to 800, a group whose true error rate equals the 5% tolerance is called clean with probability
0.054, summed exactly over every sequence of right and wrong clips. So the guarantee is a
false-clean rate near 5% under repeated looks, not 99% coverage.

Many groups. Each group (for example a genotype or a recording condition) is audited and called
separately, because a pooled bound can pass while one group's labels are dirtier. Requiring every
group to pass is an intersection-union test: the whole set is called clean only when each group
is, and that needs no correction for the number of groups. Calling one group clean on its own is
one of G tests, and the chance that some group passes by luck grows with G.

The exact limit is the one to use with a size chosen from :func:`audit_ladder`: a Wilson limit at
z = 1.96 is a 97.5% one-sided limit and reads 6.1% at 0 wrong of 59, so a flawless audit of the 95%
size would never pass a 5% tolerance.
"""
from __future__ import annotations

import operator
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from scipy.stats import beta

if TYPE_CHECKING:
    from drosomark.config import Config

__all__ = [
    "GroupBound",
    "audit_closed",
    "audit_ladder",
    "clopper_pearson_upper",
    "group_bounds",
    "group_bounds_from_config",
]

DEFAULT_MAX_AUDIT_SIZE = 10_000_000


def _check_open_unit(name: str, value: float) -> float:
    value = float(value)
    if not 0.0 < value < 1.0:
        raise ValueError(f"{name} must lie in (0, 1); got {value}")
    return value


def clopper_pearson_upper(k: int, n: int, conf: float) -> float:
    """Exact one-sided upper confidence limit for a binomial rate ``k / n`` at level ``conf``.

    The limit is the rate ``p`` at which observing ``k`` or fewer events in ``n`` trials has
    probability ``1 - conf``, which is ``beta.ppf(conf, k + 1, n - k)``. At ``k = 0`` it equals
    ``1 - (1 - conf) ** (1 / n)``. With no trials (``n = 0``) or every trial an event (``k = n``)
    nothing bounds the rate below 1, and the limit is 1.0.

    ``k`` and ``n`` are whole numbers with ``0 <= k <= n``; anything else raises ``ValueError``
    (a float such as ``3.0`` raises ``TypeError``). ``conf`` lies in (0, 1).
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

    Element ``k`` of the result is the smallest ``n`` with ``clopper_pearson_upper(k, n, conf) <
    tol``. At ``tol = 0.05`` and ``conf = 0.95`` the ladder is ``[59, 93, 124]``. The first rung is
    the pre-registered audit size; the later rungs show how many more clips each wrong one costs.

    The bound falls monotonically in ``n``, so each rung is found by bisection. ``max_n`` is a
    backstop: a setting that needs a larger audit raises ``ValueError`` instead of searching on.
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


@dataclass(frozen=True)
class GroupBound:
    """One group's audit result.

    ``reached_min`` says whether ``n_audited`` reached the pre-registered size, and ``clean``
    whether the exact upper bound lies below the tolerance. ``passed`` needs both: a bound read
    before the audit reaches its size is a sequential peek, and its real coverage is below
    ``conf``.
    """

    n_audited: int
    n_flagged: int
    upper: float
    reached_min: bool
    clean: bool

    @property
    def passed(self) -> bool:
        """Whether the group reached its audit size with a bound below the tolerance."""
        return self.reached_min and self.clean


def group_bounds(
    audited: Mapping[Hashable, int],
    flagged: Mapping[Hashable, int],
    *,
    conf: float,
    tol: float,
    min_audited: int,
) -> dict[Hashable, GroupBound]:
    """Exact bound and verdict for each group of an audit.

    ``audited`` maps every group to its number of audited clips, and lists the groups: include a
    group with nothing audited yet (count 0), so it reads as short rather than going missing.
    ``flagged`` maps groups to their number of clips found wrong; a group absent from it has 0.
    A flagged count for a group not in ``audited``, or above that group's audited count, raises
    ``ValueError``.

    The result keeps the order of ``audited``. See the module notes for what ``conf`` buys when
    the bound is re-checked after every clip, and for calling one group clean on its own.
    """
    conf = _check_open_unit("conf", conf)
    tol = _check_open_unit("tol", tol)
    min_audited = operator.index(min_audited)
    if min_audited < 1:
        raise ValueError(f"min_audited must be at least 1; got {min_audited}")
    unknown = [g for g in flagged if g not in audited]
    if unknown:
        raise ValueError(f"flagged counts for groups with no audited count: {unknown!r}")
    out: dict[Hashable, GroupBound] = {}
    for group, n in audited.items():
        n = operator.index(n)
        k = operator.index(flagged.get(group, 0))
        upper = clopper_pearson_upper(k, n, conf)
        out[group] = GroupBound(
            n_audited=n,
            n_flagged=k,
            upper=upper,
            reached_min=n >= min_audited,
            clean=upper < tol,
        )
    return out


def audit_closed(bounds: Mapping[Hashable, GroupBound]) -> bool:
    """Whether every group reached its audit size, so per-group results may be shown.

    An empty mapping is not closed: an audit with no groups has measured nothing.
    """
    return bool(bounds) and all(b.reached_min for b in bounds.values())


def group_bounds_from_config(
    cfg: Config,
    audited: Mapping[Hashable, int],
    flagged: Mapping[Hashable, int],
) -> dict[Hashable, GroupBound]:
    """`group_bounds` at the configured ``audit.conf``, ``audit.tolerance`` and
    ``audit.min_audited``, so the verdict uses the settings that were pre-registered."""
    a = cfg["audit"]
    return group_bounds(audited, flagged, conf=float(a["conf"]), tol=float(a["tolerance"]),
                        min_audited=a["min_audited"])
