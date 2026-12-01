from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, iggytop as eda

GENES = config.GENES


def load_targets(csv=None) -> pd.DataFrame:
    df = pd.read_csv(csv or config.COMPETITION_CSV)
    labelled = {"pos", "neg"} <= set(df.columns)
    out = pd.DataFrame({
        "tcr_id": df["tcr_id"], "epitope": df["epitope_aa"],
        "a": df["cdr3_alpha_aa"], "b": df["cdr3_beta_aa"],
        **{g: df[f"{g}_vdjdb"] for g in GENES},
        "label": (np.where(df["pos"].eq(1), 1.0, np.where(df["neg"].eq(1), 0.0, np.nan))
                  if labelled else np.nan),
    })


    extra = pd.read_csv(csv or config.COMPETITION_CSV,
                        usecols=["tcr_id", "vdjdb_score", "TRAV_IMGT", "TRBV_IMGT"])
    return out.merge(extra, on="tcr_id", how="left")


RECORD_META = {
    "source": ("database", False),
    "assay_category": ("assay", True),
    "tissue": ("tissue", True),
    "MHC_gene_1": ("mhc", True),
}


def _sets(series: pd.Series, split: bool) -> pd.Series:
    def one(v):
        if eda._missing(v):
            return frozenset()
        parts = eda._tokens(v) if split else [str(v).strip()]
        return frozenset(p for p in parts if not eda._missing(p))

    return series.astype(object).map(one)


def _union(col: pd.Series) -> frozenset:
    return frozenset().union(*col) if len(col) else frozenset()


def record_nodes(cells: pd.DataFrame, epitope: str, target_pairs: set) -> pd.DataFrame:
    ig = eda.epitope_slice(cells, epitope, column="epitope_sequence")
    d = pd.DataFrame({
        c: ig[col].astype(object).where(~eda.is_missing(ig[col]))
        for c, col in [("a", eda.JUNCTION_ALPHA), ("b", eda.JUNCTION_BETA)]})
    for g, col in eda.GENE_COLUMNS.items():
        d[g] = (ig[col].astype(object).where(~eda.is_missing(ig[col]))
                .map(eda.normalise_gene, na_action="ignore"))
    d = d[d["a"].notna() | d["b"].notna()]
    ig = ig.loc[d.index]

    d["pmid"] = ig["PMID"].map(eda.publication_ids).map(frozenset)
    d["_ref"] = ig["PMID"].map(eda.reference_ids).map(frozenset)
    for col, (attr, split) in RECORD_META.items():
        d[attr] = _sets(ig[col], split)
    d["_obs"] = [frozenset({(s, r)}) for s, r in zip(ig["source"].astype(str), d["_ref"])]


    key = d[["a", "b", *GENES]].fillna(eda.MISSING)
    agg = {a: _union for a, _ in RECORD_META.values()} | {"pmid": _union, "_obs": _union}
    out = (d.assign(**key).groupby(list(key.columns), sort=False)
           .agg(n_records=("a", "size"), **{k: (k, v) for k, v in agg.items()})
           .reset_index().replace(eda.MISSING, np.nan))
    out["n_obs"] = out["_obs"].map(len)
    keep = [(x, y) not in target_pairs for x, y in zip(out["a"], out["b"])]
    return out.drop(columns="_obs")[keep].reset_index(drop=True)


def node_table(cells: pd.DataFrame, targets: pd.DataFrame, epitope: str) -> pd.DataFrame:
    tg = targets[targets["epitope"] == epitope].reset_index(drop=True)
    rec = record_nodes(cells, epitope, set(zip(tg["a"], tg["b"])))
    paired = rec[rec["a"].notna() & rec["b"].notna()].reset_index(drop=True)

    tg = tg.assign(
        kind="target",
        label_class=np.where(tg["label"].eq(1), "positive",
                             np.where(tg["label"].eq(0), "negative", "")),
        vdjdb=tg["vdjdb_score"].map(lambda v: "" if pd.isna(v) else f"VDJdb {int(v)}"),
    )
    nodes = pd.concat([tg, paired.assign(kind="IggyTop record")], ignore_index=True)
    for col in ["pmid", *[a for a, _ in RECORD_META.values()]]:
        nodes[col] = nodes[col].map(lambda v: v if isinstance(v, frozenset) else frozenset())
    for col in ["label_class", "vdjdb"]:
        nodes[col] = nodes[col].fillna("").map(lambda v: frozenset({v}) if v else frozenset())
    nodes["kind_set"] = nodes["kind"].map(lambda v: frozenset({v}))


    for g in ("TRAV", "TRBV"):
        src = nodes[f"{g}_IMGT"] if f"{g}_IMGT" in nodes else pd.Series(index=nodes.index, dtype=object)
        nodes[f"{g}_embed"] = src.where(src.notna(), nodes[g])
    for g in GENES:
        nodes[f"{g}_set"] = nodes[g].map(
            lambda v: frozenset() if eda._missing(v) else frozenset({eda.normalise_gene(v)}))
    return nodes


