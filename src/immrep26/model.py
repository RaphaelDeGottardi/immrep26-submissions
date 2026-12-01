from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config, evidence

C_REGULARISATION = 0.05


MIN_MARGIN = 0.03


def _within_auc(y: np.ndarray, x: np.ndarray) -> float:
    ok = ~np.isnan(x)
    y, x = y[ok], x[ok]
    if len(np.unique(y)) < 2 or len(np.unique(x)) < 2:
        return 0.5
    r = pd.Series(x).rank().to_numpy()
    n1 = float((y == 1).sum()); n0 = float((y == 0).sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def transferable(df: pd.DataFrame, cols: list[str], train_epitopes: list[str],
                 margin: float = MIN_MARGIN) -> list[str]:
    if not cols:
        return []
    blocks = []
    for ep in train_epitopes:
        s = df[(df["epitope_aa"] == ep) & df["label"].isin([0, 1])]
        y = s["label"].to_numpy(float)
        blocks.append({c: _within_auc(y, s[c].to_numpy(float)) for c in cols})
    tab = pd.DataFrame(blocks)[cols] - 0.5
    keep = (tab.abs().min() >= margin) & ((tab > 0).all() | (tab < 0).all())
    return [c for c in cols if bool(keep.get(c, False))]


def normalise(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    g = df.groupby("epitope_aa")[cols]
    med = g.transform("median")
    q1 = g.transform(lambda s: s.quantile(0.25))
    q3 = g.transform(lambda s: s.quantile(0.75))
    return (df[cols] - med) / (q3 - q1).replace(0, np.nan)


PAPER_EVIDENCE_PREFIX = ("study_rate", "n_studies", "pool_")


def fit_predict(work: pd.DataFrame, cols: list[str], train_epitopes: list[str],
                target: str) -> np.ndarray:
    normed = normalise(work, cols)
    w = work.assign(**{c: normed[c] for c in cols})
    tr = w[w["epitope_aa"].isin(train_epitopes) & w["label"].isin([0, 1])]
    te = w[w["epitope_aa"] == target]
    use = [c for c in cols if tr[c].notna().any()]
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        LogisticRegression(max_iter=4000, C=C_REGULARISATION,
                           class_weight="balanced", random_state=config.RANDOM_SEED))
    model.fit(tr[use], tr["label"].astype(int))
    return model.predict_proba(te[use])[:, 1]


