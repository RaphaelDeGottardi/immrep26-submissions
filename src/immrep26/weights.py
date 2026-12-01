from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, evidence, model

LAB = config.LABELLED_EPITOPES
WITHHELD = config.WITHHELD_EPITOPES


PAPER = (pd.read_csv(config.EPITOPE_AUC_CSV)
         .rename(columns={"auc_clustering": "C", "auc_af3": "S"})
         .set_index("epitope")[["S", "C"]])


GAMMA, FLOOR = 1.0, 0.02


def family_columns(df: pd.DataFrame, family: str, target: str,
                   train_epitopes: list[str],
                   include_paper: bool = True) -> tuple[pd.DataFrame, list[str]]:
    train_mask = df["epitope_aa"].isin(train_epitopes)
    pool_cols = [c for c in df.columns if c.startswith("pool_")]
    enc = evidence.encode_per_epitope(df, pool_cols, train_mask)
    work = pd.concat([df, enc], axis=1)

    if family == "C":
        candidates = [c for c in df.columns
                      if c.startswith(("tcrdist_", "tcrbase_", "sceptr_"))]
    elif family == "S":
        candidates = [c for c in df.columns if c.endswith(("__mean", "__std", "__range"))]
    elif family == "E":
        candidates = ([c for c in df.columns
                       if c.startswith(("ig_", "study_rate", "n_studies"))]
                      + list(enc.columns))
    else:
        raise ValueError(family)

    if not include_paper:
        candidates = [c for c in candidates
                      if not c.startswith(model.PAPER_EVIDENCE_PREFIX)]
    candidates = [c for c in candidates if work[c].notna().sum() > 0.5 * len(work)]
    usable = evidence.usable_per_epitope(work, candidates, target)
    usable = [c for c in usable if work.loc[train_mask, c].nunique(dropna=True) > 1]
    kept = model.transferable(work, usable, train_epitopes)
    return work, (kept or usable)


def train_epitopes_for(target: str) -> list[str]:
    return [e for e in config.LABELLED_EPITOPES if e != target]


def base_scores(work: pd.DataFrame, include_paper: bool = True) -> pd.DataFrame:
    out = []
    for ep in config.ALL_EPITOPES:
        train = train_epitopes_for(ep)
        block, n_feat = None, {}
        for family in ("C", "S", "E"):
            w, cols = family_columns(work, family, ep, train, include_paper)
            s = model.fit_predict(w, cols, train, ep)
            n_feat[family] = len(cols)
            part = w[w["epitope_aa"] == ep][["tcr_id", "epitope_aa", "label"]].copy()
            part[family] = pd.Series(s, index=part.index).rank(pct=True)
            block = part if block is None else block.merge(part[["tcr_id", family]],
                                                           on="tcr_id")
        protocol = ("leave-one-epitope-out" if ep in config.LABELLED_EPITOPES
                    else "trained on all five labelled")
        print(f"  {ep:11s} {len(block):4d} rows   features C={n_feat['C']:2d} "
              f"S={n_feat['S']:2d} E={n_feat['E']:2d}   {protocol}", flush=True)
        out.append(block)
    return pd.concat(out, ignore_index=True)


def within_auc(y: np.ndarray, x: np.ndarray) -> float:
    ok = ~np.isnan(x)
    y, x = y[ok], x[ok]
    if len(np.unique(y)) < 2 or len(np.unique(x)) < 2:
        return 0.5
    r = pd.Series(x).rank().to_numpy()
    n1, n0 = float((y == 1).sum()), float((y == 0).sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def family_auc_table(scored: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ep, s in scored.groupby("epitope_aa"):
        d = s[s["label"].isin([0, 1])]
        y = d["label"].to_numpy(float)
        rows.append({"epitope": ep,
                     **{f: within_auc(y, d[f].to_numpy(float)) for f in ("C", "S", "E")}})
    return pd.DataFrame(rows).set_index("epitope").loc[LAB]


def from_auc(auc: dict[str, float], gamma: float = GAMMA,
             floor: float = FLOOR) -> dict[str, float]:
    e = {k: max(v - 0.5, 0.0) + floor for k, v in auc.items()}
    w = {k: v ** gamma for k, v in e.items()}
    tot = sum(w.values())
    return {k: v / tot for k, v in w.items()} if tot > 0 else {k: 1 / len(w) for k in w}


def weights(scheme: str, target: str, train_epitopes: list[str],
            fam_auc: pd.DataFrame, *, gamma: float = GAMMA, floor: float = FLOOR,
            w_e: float | None = None) -> dict[str, float]:
    if scheme == "equal":
        return {"C": 1 / 3, "S": 1 / 3, "E": 1 / 3}

    e_auc = float(fam_auc.loc[train_epitopes, "E"].mean())
    if scheme == "paper":
        auc = {"C": float(PAPER.loc[target, "C"]), "S": float(PAPER.loc[target, "S"]),
               "E": e_auc}
    elif scheme == "calibrated":
        off = {f: float(fam_auc.loc[train_epitopes, f].mean()
                        - PAPER.loc[train_epitopes, f].mean()) for f in ("C", "S")}
        auc = {f: float(PAPER.loc[target, f]) + off[f] for f in ("C", "S")}
        auc["E"] = e_auc
    elif scheme == "train_mean":
        auc = {"C": float(fam_auc.loc[train_epitopes, "C"].mean()),
               "S": float(fam_auc.loc[train_epitopes, "S"].mean()), "E": e_auc}
    elif scheme == "oracle":
        auc = {f: float(fam_auc.loc[target, f]) for f in ("C", "S", "E")}
    else:
        raise ValueError(scheme)

    w = from_auc(auc, gamma, floor)
    if w_e is not None:
        cs = w["C"] + w["S"]
        w = {"C": (1 - w_e) * w["C"] / cs, "S": (1 - w_e) * w["S"] / cs, "E": w_e}
    return w



