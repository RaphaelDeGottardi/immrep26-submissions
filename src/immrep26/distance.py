from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scirpy.ir_dist.metrics import TCRdistDistanceCalculator


_B62_ORDER = "ARNDCQEGHILKMFPSTWYV"
_B62 = np.array([
    [4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0],
    [-1,5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3],
    [-2,0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3],
    [-2,-2,1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3],
    [0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1],
    [-1,1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2],
    [-1,0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2],
    [0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3],
    [-2,0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3],
    [-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3],
    [-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1],
    [-1,2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2],
    [-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1],
    [-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1],
    [-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2],
    [1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2],
    [0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0],
    [-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3],
    [-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1],
    [0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4],
], dtype=float)
_B62_INDEX = {a: i for i, a in enumerate(_B62_ORDER)}


def _blosum_self_normalised(a: str, b: str) -> float:
    def raw(x: str, y: str) -> float:
        n = min(len(x), len(y))
        half = n // 2
        idx_x = [_B62_INDEX.get(c, -1) for c in x]
        idx_y = [_B62_INDEX.get(c, -1) for c in y]
        s = 0.0
        for i in range(half):
            if idx_x[i] >= 0 and idx_y[i] >= 0:
                s += _B62[idx_x[i], idx_y[i]]
        for i in range(1, n - half + 1):
            if idx_x[-i] >= 0 and idx_y[-i] >= 0:
                s += _B62[idx_x[-i], idx_y[-i]]
        return s

    denom = np.sqrt(raw(a, a) * raw(b, b))
    return float(raw(a, b) / denom) if denom > 0 else 0.0


def tcrdist_matrix(alpha: np.ndarray, beta: np.ndarray, radius: int,
                   n_jobs: int = 4) -> np.ndarray:
    calc = TCRdistDistanceCalculator(cutoff=radius, n_jobs=n_jobs)
    da = calc.calc_dist_mat(alpha, alpha).toarray() > 0
    db = calc.calc_dist_mat(beta, beta).toarray() > 0
    adj = da & db
    np.fill_diagonal(adj, False)
    return adj


def tcrdist_distances(alpha: np.ndarray, beta: np.ndarray,
                      max_radius: int = 200, n_jobs: int = 4) -> np.ndarray:
    calc = TCRdistDistanceCalculator(cutoff=max_radius, n_jobs=n_jobs)
    da = calc.calc_dist_mat(alpha, alpha).toarray()
    db = calc.calc_dist_mat(beta, beta).toarray()
    both = (da > 0) & (db > 0)
    dist = np.where(both, (da - 1) + (db - 1), np.inf).astype(float)
    np.fill_diagonal(dist, np.inf)
    return dist


def blosum_similarity(alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    n = len(alpha)
    sim = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            s = 0.5 * (_blosum_self_normalised(alpha[i], alpha[j])
                       + _blosum_self_normalised(beta[i], beta[j]))
            sim[i, j] = sim[j, i] = s
    np.fill_diagonal(sim, np.nan)
    return sim

def sceptr_distances(vectors: np.ndarray) -> np.ndarray:
    gram = vectors @ vectors.T
    sq = np.diag(gram)
    d = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * gram, 0.0))
    np.fill_diagonal(d, 0.0)
    return 0.5 * (d + d.T)


