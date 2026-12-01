from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scirpy.ir_dist.metrics import TCRdistDistanceCalculator

from . import config, embedding


MASS_RADII = (12, 18, 24, 30, 36, 42, 48)


KNN_FRACTION = 0.10


def paired_tcrdist(alpha: np.ndarray, beta: np.ndarray, max_radius: int = 500,
                   n_jobs: int = 4) -> np.ndarray:
    calc = TCRdistDistanceCalculator(cutoff=max_radius, n_jobs=n_jobs)
    out = []
    for seqs in (alpha, beta):
        m = calc.calc_dist_mat(np.asarray(seqs, dtype=object),
                               np.asarray(seqs, dtype=object)).toarray().astype(float)
        m = np.where(m > 0, m - 1.0, np.inf)
        np.fill_diagonal(m, 0.0)
        out.append(m)
    d = out[0] + out[1]
    return 0.5 * (d + d.T)


def edge_counts(d_ref: np.ndarray, radii: tuple[int, ...] = MASS_RADII) -> list[int]:
    off = d_ref[~np.eye(len(d_ref), dtype=bool)]
    return [int(np.sum(off <= r)) for r in radii]


def median_scale(d: np.ndarray, d_ref: np.ndarray) -> float:
    a = d[~np.eye(len(d), dtype=bool)]
    b = d_ref[~np.eye(len(d_ref), dtype=bool)]
    a, b = np.median(a[np.isfinite(a)]), np.median(b[np.isfinite(b)])
    return float(b / a) if a > 0 else 1.0


def cluster_mass(d: np.ndarray, counts: list[int]) -> np.ndarray:
    off = np.sort(d[~np.eye(len(d), dtype=bool)])
    mass = np.zeros(len(d))
    for m in counts:
        if m <= 0:
            continue
        adj = d <= off[m - 1]
        np.fill_diagonal(adj, False)
        ncomp, comp = connected_components(adj, directed=False)
        mass += np.log2(np.bincount(comp, minlength=ncomp)[comp])
    return mass


def knn_score(d: np.ndarray, scale: float = 1.0, rows: np.ndarray | None = None,
              fraction: float = KNN_FRACTION) -> np.ndarray:
    n = len(d)
    rows = np.arange(n) if rows is None else np.asarray(rows)
    dd = d.astype(float)[rows] * scale
    dd[np.arange(len(rows)), rows] = np.inf
    k = max(1, int(round(fraction * (len(rows) - 1))))
    nearest = np.sort(dd, axis=1)[:, :k]
    out = np.full(len(rows), np.nan)
    for i in range(len(rows)):
        v = nearest[i][np.isfinite(nearest[i])]
        if v.size:
            w = 1.0 / (v + 1.0)
            out[i] = -float((w * v).sum() / w.sum())

    return np.where(np.isnan(out), np.nanmin(out) - 1.0, out) if np.isnan(out).any() else out


def combo(mass: np.ndarray, knn: np.ndarray) -> np.ndarray:
    return pd.Series(mass).rank().to_numpy() + pd.Series(knn).rank().to_numpy()


CAP_MULTIPLE = 1.0
SEED = config.RANDOM_SEED


def _study_key(pmids) -> tuple:
    return tuple(sorted(pmids)) if len(pmids) else ("__unattributed__",)


def cap_by_study(records: pd.DataFrame, cap: int, seed: int = SEED) -> pd.DataFrame:
    if not len(records):
        return records
    rng = np.random.default_rng(seed)
    keep = []
    for _, idx in records.groupby(records["pmid"].map(_study_key), sort=False).groups.items():
        idx = np.asarray(idx)
        keep.append(idx if len(idx) <= cap else rng.choice(idx, cap, replace=False))
    return records.loc[np.sort(np.concatenate(keep))]


def gated_nodes(nodes: pd.DataFrame, cap_multiple: float = CAP_MULTIPLE,
                seed: int = SEED) -> pd.DataFrame:
    targets = nodes[nodes["kind"] == "target"]
    records = nodes[nodes["kind"] != "target"]
    if not len(records):
        return targets
    cap = max(1, int(round(cap_multiple * len(targets))))
    return pd.concat([targets, cap_by_study(records, cap, seed)])


def combined(nodes: pd.DataFrame, n_jobs: int = 4) -> pd.DataFrame:
    is_target = (nodes["kind"] == "target").to_numpy()
    ti = np.flatnonzero(is_target)

    d_ref = paired_tcrdist(nodes["a"].to_numpy(), nodes["b"].to_numpy(), n_jobs=n_jobs)
    from .distance import sceptr_distances
    d = sceptr_distances(embedding.vectors_for(nodes, embedding.NODE_COLUMNS))

    counts = edge_counts(d_ref)
    mass = cluster_mass(d, counts)[ti]
    knn = knn_score(d, scale=median_scale(d, d_ref), rows=ti)
    return pd.DataFrame({"cluster_mass": mass, "knn_score": knn,
                         "cluster_combo": combo(mass, knn)})
