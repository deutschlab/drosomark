"""Cluster block bootstrap: resample whole clusters of rows with replacement.

Audited clips are not independent trials. Clips from one recording share its noise floor, its
mains level and its microphones, so one fault spoils a run of them at once, and an exact binomial
bound over clips is then too narrow. Resampling whole clusters, the independent units, prices that
dependence in. The cluster is whatever unit is independent in the experiment (a recording, or a
rig and day); resampling a finer unit understates the interval. With every clip its own cluster
(no cluster column configured), the resampling is an ordinary iid bootstrap over clips and prices
in no dependence at all.

A percentile bootstrap with few clusters undercovers: with fewer than about ten clusters the
quantile it returns sits below the true upper limit more often than its level says. It is an
approximate interval for reading the dependence, not a bound to call a set clean with; that is
the exact limit in :mod:`drosomark.stats.bounds`.
"""
from __future__ import annotations

import numbers
import warnings

import numpy as np
import pandas as pd

__all__ = ["MIN_CLUSTERS", "MixedClusterLabels", "cluster_block_bootstrap_indices",
           "cluster_bootstrap_quantile"]

# Below this many clusters the percentile quantile undercovers noticeably, and a warning says so.
MIN_CLUSTERS = 10


class MixedClusterLabels(TypeError):
    """Cluster labels of more than one type, such as the number 3 and the string "3"."""


def _kind(v: object) -> str:
    if isinstance(v, str | np.str_):
        return "text"
    if isinstance(v, bool | np.bool_):
        return "bool"
    if isinstance(v, numbers.Real):
        return "number"
    return type(v).__name__


def _labels(cluster_ids: object) -> np.ndarray:
    """The labels as an array, refusing a mix of types. Checked on the values as given, before
    NumPy would quietly turn `[3, "3"]` into two equal strings."""
    if isinstance(cluster_ids, np.ndarray) and cluster_ids.dtype != object:
        return cluster_ids
    values = list(cluster_ids.tolist() if isinstance(cluster_ids, np.ndarray) else cluster_ids)
    kinds = {_kind(v) for v in values if pd.notna(v)}
    if len(kinds) > 1:
        raise MixedClusterLabels(
            f"cluster labels mix {sorted(kinds)} values, so 3 and '3' would be different clusters "
            "or the same one depending on how they were loaded. Cast the column to one type (str "
            "is safest) before resampling.")
    return np.asarray(cluster_ids)


def cluster_block_bootstrap_indices(
    cluster_ids: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw ``n_boot`` cluster bootstrap replicates, as row-index blocks.

    ``cluster_ids`` holds one label per row. Each replicate draws as many clusters as there are,
    with replacement, and takes all the rows of each drawn cluster.

    Returns an object array of length ``n_boot``. Each element is a list of 1-D int arrays, one per
    drawn cluster instance, so a cluster drawn twice appears as two separate blocks. For a pooled
    statistic, flatten a replicate with ``np.concatenate``. For a statistic aggregated within each
    cluster, iterate the blocks: re-grouping the flattened indices by cluster id would merge the
    duplicate draws and understate the interval.

    Rows with no label (``None`` or NaN) are not resampled, and a warning says how many were left
    out. A single cluster gives identical replicates and a zero-width interval, which is the
    absence of between-cluster variance, not precision; that also warns. No labelled rows at all
    raises ``ValueError``.
    """
    cluster_ids = _labels(cluster_ids)
    labelled = pd.notna(cluster_ids)
    n_dropped = int((~labelled).sum())
    if n_dropped:
        warnings.warn(
            f"cluster_block_bootstrap_indices: dropped {n_dropped} row(s) with no cluster id "
            f"({np.count_nonzero(labelled)} labelled rows kept) before resampling.",
            stacklevel=2,
        )
    unique_clusters = np.unique(cluster_ids[labelled])
    cluster_to_rows = {c: np.where(cluster_ids == c)[0] for c in unique_clusters}
    out = np.empty(n_boot, dtype=object)
    n_clusters = len(unique_clusters)
    if n_clusters == 0:
        raise ValueError("cluster_block_bootstrap_indices: no labelled clusters to resample")
    if n_clusters == 1:
        warnings.warn(
            "cluster_block_bootstrap_indices: only 1 cluster, so every replicate is identical and "
            "the resulting interval has zero width (no between-cluster variance is estimable). "
            "Report the point value without a bootstrap interval.",
            stacklevel=2,
        )

    for b in range(n_boot):
        sampled = rng.choice(unique_clusters, size=n_clusters, replace=True)
        out[b] = [cluster_to_rows[c] for c in sampled]
    return out


def cluster_bootstrap_quantile(
    flags: np.ndarray,
    clusters: np.ndarray,
    n_boot: int,
    seed: int,
    conf: float,
) -> float:
    """The ``conf`` percentile quantile of the cluster-bootstrapped rate ``flags.mean()``.

    ``flags`` marks each audited clip as wrong (true) or not, and ``clusters`` gives each clip's
    cluster label; pass each clip's own key to get an iid bootstrap. The result is the ``conf``
    quantile of the rate over ``n_boot`` replicates from :func:`cluster_block_bootstrap_indices`,
    seeded with ``seed``.

    It is an approximate percentile quantile, not a confidence bound: it undercovers with few
    clusters (a warning fires below ``MIN_CLUSTERS``), and with no flagged clip every replicate is
    zero, so it is 0.0, which is the absence of variance, not precision. Call a set clean with the
    exact limit (:func:`drosomark.stats.bounds.clopper_pearson_upper`), and use this to see how much
    wider clustering makes the interval.
    """
    flags = np.asarray(flags)
    clusters = _labels(clusters)
    if flags.shape != clusters.shape or flags.ndim != 1:
        raise ValueError(
            f"flags and clusters must be 1-D and the same length; got {flags.shape} and "
            f"{clusters.shape}"
        )
    if not 0.0 < float(conf) < 1.0:
        raise ValueError(f"conf must lie in (0, 1); got {conf}")
    if int(n_boot) < 1:
        raise ValueError(f"n_boot must be at least 1; got {n_boot}")
    n_clusters = len(np.unique(clusters[pd.notna(clusters)]))
    if 1 < n_clusters < MIN_CLUSTERS:
        warnings.warn(
            f"cluster_bootstrap_quantile: only {n_clusters} clusters; a percentile quantile from "
            f"fewer than {MIN_CLUSTERS} undercovers, so read it as approximate.",
            stacklevel=2,
        )
    rng = np.random.default_rng(seed)
    reps = cluster_block_bootstrap_indices(clusters, n_boot, rng)
    rates = np.array([float(np.mean(flags[np.concatenate(r)])) for r in reps])
    return float(np.quantile(rates, conf))
