from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

POOL_KEY = ["cdr3_alpha_aa", "cdr3_beta_aa", "epitope_aa"]

POOL_COLS = ["cd4_or_cd8", "single_cell", "sequence_method"]


def study_rates() -> pd.Series:
    d = pd.read_csv(config.STUDY_RATES_CSV, dtype={"pmid": str})
    return d.set_index("pmid")["fraction_validating"].astype(float)


def iggytop_evidence(df: pd.DataFrame) -> pd.DataFrame:
    from . import iggytop as eda_module
    _, cells = eda_module.load_iggytop("merged")
    out = []
    for ep, sub in df.groupby("epitope_aa", sort=False):
        ig = eda_module.epitope_slice(cells, ep)
        targets = sub.rename(columns={
            "tcr_id": "name", "TRAV_vdjdb": "TRAV", "TRAJ_vdjdb": "TRAJ",
            "TRBV_vdjdb": "TRBV", "TRBJ_vdjdb": "TRBJ"})
        targets["vdjdb_score"] = 0
        cov = eda_module.exact_coverage(targets, ig)
        out.append(pd.DataFrame({
            "tcr_id": cov["name"].to_numpy(),
            "ig_observations": cov["observations"].to_numpy(),
            "ig_records": cov["records"].to_numpy(),
            "ig_n_databases": cov["n_databases"].to_numpy(),
            "ig_n_independent": cov["independent_databases"].map(
                lambda v: len([x for x in str(v).split("|") if x])).to_numpy(),
            "ig_n_references": cov["n_references"].to_numpy(),
            "ig_n_pmids": cov["n_pmids"].to_numpy(),
            "ig_covered": cov["covered"].astype(float).to_numpy(),
            "ig_functional_assay": cov["assay_categories"].map(
                lambda v: float("functional_activation" in str(v))).to_numpy(),
            "ig_hts_assay": cov["assay_categories"].map(
                lambda v: float("high_throughput_screen" in str(v))).to_numpy(),
            "studies": cov["pmids"].to_numpy(),
        }))
    return pd.concat(out, ignore_index=True)


def study_features(df: pd.DataFrame, studies: pd.DataFrame,
                   rates: pd.Series) -> pd.DataFrame:
    joined = df[["tcr_id"]].merge(studies, on="tcr_id", how="left")
    vals = []
    for s in joined["studies"].fillna(""):
        hits = [rates.get(x, np.nan) for x in str(s).split("|") if x]
        hits = [h for h in hits if np.isfinite(h)]
        vals.append((min(hits), float(np.mean(hits)), max(hits), len(hits))
                    if hits else (np.nan, np.nan, np.nan, 0))
    out = pd.DataFrame(vals, index=df.index,
                       columns=["study_rate_min", "study_rate_mean",
                                "study_rate_max", "n_studies_matched"])
    overall = float(rates.mean())
    for c in ["study_rate_min", "study_rate_mean", "study_rate_max"]:
        out[c] = out[c].fillna(overall)
    return out


def pool_metadata(df: pd.DataFrame) -> pd.DataFrame:
    pool = pd.read_csv(config.POOL_METADATA_CSV).set_index("tcr_id")
    cols = [f"pool_{c}" for c in POOL_COLS]
    out = pool.reindex(df["tcr_id"])[cols]
    out.index = df.index
    return out.fillna("")


def encode_per_epitope(df: pd.DataFrame, cols: list[str], train_mask: pd.Series,
                       label_col: str = "label") -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    tr = df[train_mask & df[label_col].isin([0, 1])]
    base = float(tr[label_col].mean()) if len(tr) else 0.5
    for c in cols:
        g = tr.groupby(tr[c].astype(str))[label_col]
        rate, n = g.mean(), g.size()
        rate = rate[n >= 10]
        out[f"{c}_enc"] = df[c].astype(str).map(rate).fillna(base)
    return out


def usable_per_epitope(df: pd.DataFrame, cols: list[str], epitope: str,
                       min_count: int = 5) -> list[str]:
    s = df[df["epitope_aa"] == epitope]
    return [c for c in cols
            if s[c].notna().sum() >= min_count and s[c].nunique(dropna=True) >= 2]


