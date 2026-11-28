"""Cluster block bootstrap: resample whole clusters of rows with replacement.

Clips from one recording share faults, so an exact bound over clips is too narrow. Resampling the
independent unit (a recording, or a rig and day) accounts for that. With no cluster column each clip
is its own cluster and the bootstrap is iid. The percentile quantile is approximate, not a bound,
and undercovers with fewer than about ten clusters. In the spot-check it is an extra gate that can
only block a clean result; it lies outside the checkpoint rule's guarantee and adds nothing to it.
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
    """The labels as an array, refusing mixed types before NumPy turns `[3, "3"]` into two
    equal strings.
    """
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

    Returns an object array of ``n_boot`` replicates, each a list of int row arrays, one per drawn
    cluster, so a cluster drawn twice is two blocks. Unlabelled rows are dropped with a warning, a
    single cluster warns (zero-width interval), and no labelled rows raises ValueError.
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

    An approximate quantile, not a confidence bound: it undercovers with few clusters (a warning
    fires below ``MIN_CLUSTERS``) and is 0.0 when nothing is flagged. Pass each clip's own key as
    its cluster for an iid bootstrap. Call a set clean with ``clopper_pearson_upper``.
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
