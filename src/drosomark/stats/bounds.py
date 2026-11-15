"""Exact one-sided bounds on an audited error rate, and the audit sizes they imply.

A group is clean when its exact (Clopper-Pearson) upper limit falls below the tolerance once it
reaches its pre-registered audit size. With the bound re-checked after every clip, the default
conf 0.99 gives a false-clean rate of about 5%, not 99% coverage. Requiring every group to pass
needs no correction for their number; calling one group clean alone is one of G tests.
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

    At ``tol = 0.05`` and ``conf = 0.95`` the ladder is ``[59, 93, 124]``. The first rung is the
    audit size; later rungs show what each wrong clip costs. Raises ValueError when a rung needs
    more than ``max_n``.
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

    ``passed`` needs both ``reached_min`` (the audit reached its size) and ``clean`` (the bound is
    below the tolerance). A bound read before the audit reaches its size covers less than ``conf``.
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
    """Exact bound and verdict for each group, in the order of ``audited``.

    ``audited`` maps every group to its audited count; list a group with 0 so it reads as short.
    ``flagged`` maps groups to their wrong count, 0 when absent. A flagged group missing from
    ``audited``, or above its audited count, raises ValueError.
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
    ``audit.min_audited``.
    """
    a = cfg["audit"]
    return group_bounds(audited, flagged, conf=float(a["conf"]), tol=float(a["tolerance"]),
                        min_audited=a["min_audited"])
