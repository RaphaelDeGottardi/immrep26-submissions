from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scirpy.ir_dist.metrics import TCRdistDistanceCalculator

from . import config
from .distance import blosum_similarity, tcrdist_distances, tcrdist_matrix

def epitope_features(sub: pd.DataFrame, n_jobs: int = 4) -> pd.DataFrame:
    alpha = sub["cdr3_alpha_aa"].to_numpy()
    beta = sub["cdr3_beta_aa"].to_numpy()
    n = len(sub)
    out = pd.DataFrame(index=sub.index)

    for r in config.TCRDIST_RADII:
        adj = tcrdist_matrix(alpha, beta, r, n_jobs=n_jobs)
        deg = adj.sum(1)
        out[f"tcrdist_degree_r{r}"] = deg
        out[f"tcrdist_clustered_r{r}"] = (deg > 0).astype(float)

        ncomp, comp = connected_components(adj, directed=False)
        sizes = np.bincount(comp, minlength=ncomp)
        out[f"tcrdist_compsize_r{r}"] = sizes[comp]

    dist = tcrdist_distances(alpha, beta, n_jobs=n_jobs)
    srt = np.sort(dist, axis=1)
    for k in config.TCRDIST_KNN:
        col = srt[:, k - 1] if k - 1 < srt.shape[1] else np.full(n, np.inf)


        finite = col[np.isfinite(col)]
        out[f"tcrdist_knn{k}"] = np.where(np.isfinite(col), col,
                                          finite.max() * 2 if len(finite) else 1.0)

    sim = blosum_similarity(alpha, beta)
    out["tcrbase_max_sim"] = np.nanmax(sim, axis=1)
    out["tcrbase_mean_top5"] = np.sort(np.nan_to_num(sim, nan=-np.inf),
                                       axis=1)[:, -5:].mean(axis=1)
    return out


def build(df: pd.DataFrame, n_jobs: int = 4) -> pd.DataFrame:
    parts = [epitope_features(sub, n_jobs=n_jobs)
             for _, sub in df.groupby("epitope_aa", sort=False)]
    feats = pd.concat(parts).reindex(df.index)
    assert feats.notna().all().all(), "cluster features contain NaN"
    return feats
