from __future__ import annotations

import re
from collections.abc import Sequence

import anndata as ad
import pandas as pd
import scirpy as ir

from . import config


PRIMARY_CHAINS = ("VJ_1", "VDJ_1")


AGGREGATOR_SOURCES = {"VDJDB", "TRAIT"}

MISSING_TOKENS = {"", "nan", "NaN", "none", "None", "<NA>", "NA", "null", "None|None"}
_MISSING_LOWER = {t.lower() for t in MISSING_TOKENS}


MISSING = "<missing>"

JUNCTION_ALPHA, JUNCTION_BETA = "VJ_1_junction_aa", "VDJ_1_junction_aa"

GENE_COLUMNS = {
    "TRAV": "VJ_1_v_call",
    "TRAJ": "VJ_1_j_call",
    "TRBV": "VDJ_1_v_call",
    "TRBJ": "VDJ_1_j_call",
}


PMID_RE = re.compile(r"(?<!\d)\d{7,8}(?!\d)")


def airr_fields(adata: ad.AnnData, airr_key: str = "airr") -> list[str]:
    import awkward as ak

    return sorted(ak.fields(adata.obsm[airr_key]))


def load_iggytop(which: str = "merged") -> tuple[ad.AnnData, pd.DataFrame]:
    if which not in {"merged", "deduplicated"}:
        raise ValueError(f"which must be 'merged' or 'deduplicated', got {which!r}")
    path = config.IGGYTOP_H5AD
    if which != "merged":
        path = path.with_name(f"{which}_anndata.h5ad")
    if not path.exists():
        raise SystemExit(
            f"{path} missing -- run `uv run python 00_fetch_inputs.py`, which "
            f"downloads IggyTop release {config.IGGYTOP_RELEASE} and checks its "
            "SHA256.")

    adata = ad.read_h5ad(path)
    ir.tl.chain_qc(adata)

    fields = airr_fields(adata)
    with ir.get.airr_context(adata, fields, chain=PRIMARY_CHAINS):
        cells = adata.obs.copy()

    for col in cells.columns:
        if isinstance(cells[col].dtype, pd.CategoricalDtype):
            cells[col] = cells[col].astype(object)
    return adata, cells


def epitope_slice(df: pd.DataFrame, epitope: str, column: str | None = None) -> pd.DataFrame:
    if column is None:
        for cand in ("epitope_aa", "epitope_sequence"):
            if cand in df.columns:
                column = cand
                break
        else:
            raise KeyError("no epitope column found (tried epitope_aa, epitope_sequence)")
    return df[df[column] == epitope].copy()


def is_missing(series: pd.Series) -> pd.Series:
    s = pd.Series(series)
    blank = s.astype(object).map(
        lambda v: isinstance(v, str) and v.strip() in MISSING_TOKENS
    )
    return s.isna() | blank.fillna(False)


def _missing(value: object) -> bool:
    if isinstance(value, str):
        return value.strip() in MISSING_TOKENS
    return bool(pd.isna(value))


def _tokens(value: object, sep: str = "|") -> list[str]:
    if not isinstance(value, str):
        return []
    return [t for t in (p.strip() for p in value.split(sep)) if t]


def _join(values: Iterable[str]) -> str:
    return "|".join(sorted({v for v in values if v}))


def reference_kind(value: object) -> str:
    s = str(value).strip()
    low = s.lower()
    if not s or low in _MISSING_LOWER:
        return "missing"
    if low.startswith("no_pmid"):
        return "submission without publication"


    if "rcsb.org/structure" in low or "10.2210/pdb" in low:
        return "PDB entry"
    if "vdjdb-db/issues" in low:
        return "VDJdb curation issue"
    if "10xgenomics.com" in low:
        return "10x application note"
    if low.startswith("http") or low.startswith("doi"):
        return "DOI / preprint"
    return "PMID" if PMID_RE.search(s) else "other"


def reference_ids(value: object) -> set[str]:
    out: set[str] = set()
    for token in _tokens(value):
        kind = reference_kind(token)
        if kind == "missing":
            continue
        if kind == "PMID":
            out |= set(PMID_RE.findall(token))
        else:
            out.add(token.lower().removeprefix("doi:").strip())
    return out


def publication_ids(value: object) -> set[str]:
    out: set[str] = set()
    for token in _tokens(value):
        kind = reference_kind(token)
        if kind == "PMID":
            out |= set(PMID_RE.findall(token))
        elif kind == "DOI / preprint":
            out.add(token.lower().removeprefix("doi:").strip())
    return out


def normalise_gene(value: object) -> object:
    if not isinstance(value, str) or not value.strip():
        return value
    return value.strip().upper().split("*")[0].split("/")[0]


def gene_alternatives(value: object) -> set[str]:
    if not isinstance(value, str) or not value.strip():
        return set()
    return {g for g in (normalise_gene(p) for p in value.split(",")) if g}


EQUAL = "equal"
TARGET_SUBGROUP = "target subgroup-level"
IGGYTOP_SUBGROUP = "IggyTop subgroup-level"


def gene_relation(ig_call: str, target_value: object) -> str:
    alts = gene_alternatives(target_value)
    if ig_call in alts:
        return EQUAL
    for alt in alts:
        if ig_call.startswith(alt + "-"):
            return TARGET_SUBGROUP
        if alt.startswith(ig_call + "-"):
            return IGGYTOP_SUBGROUP
    return ""


def genes_compatible(ig_call: str, target_value: object) -> bool:
    return bool(gene_relation(ig_call, target_value))


def observation_key(row) -> tuple[str, tuple[str, ...]]:
    return (str(row.source).strip(), tuple(sorted(reference_ids(row.PMID))))


def _record_is_exact(row, target) -> bool:
    return all(
        not _missing(getattr(row, col))
        and genes_compatible(normalise_gene(getattr(row, col)), getattr(target, gene))
        for gene, col in GENE_COLUMNS.items()
    )


def _junction_index(ig_slice: pd.DataFrame) -> tuple[dict[tuple, list[int]], list]:
    a = ig_slice[JUNCTION_ALPHA].astype(object).where(~is_missing(ig_slice[JUNCTION_ALPHA]))
    b = ig_slice[JUNCTION_BETA].astype(object).where(~is_missing(ig_slice[JUNCTION_BETA]))
    by_pair: dict[tuple, list[int]] = {}
    for pos, (ja, jb) in enumerate(zip(a, b)):
        if isinstance(ja, str) and isinstance(jb, str):
            by_pair.setdefault((ja, jb), []).append(pos)
    return by_pair, list(ig_slice.itertuples(index=False))


def exact_coverage(targets: pd.DataFrame, ig_slice: pd.DataFrame) -> pd.DataFrame:
    by_pair, records = _junction_index(ig_slice)

    rows = []
    for t in targets.itertuples(index=False):
        hits = [
            r
            for r in (records[p] for p in by_pair.get((t.cdr3_alpha_aa, t.cdr3_beta_aa), []))
            if _record_is_exact(r, t)
        ]
        obs = {observation_key(h) for h in hits}
        dbs = sorted({str(h.source).strip() for h in hits if not _missing(h.source)})
        refs = _join(r for h in hits for r in reference_ids(h.PMID))
        calls = {
            gene: sorted({normalise_gene(getattr(h, col)) for h in hits})
            for gene, col in GENE_COLUMNS.items()
        }
        row = {
            "name": t.name,
            "cdr3_alpha_aa": t.cdr3_alpha_aa,
            "cdr3_beta_aa": t.cdr3_beta_aa,
            "TRAV": t.TRAV, "TRAJ": t.TRAJ, "TRBV": t.TRBV, "TRBJ": t.TRBJ,
        }
        row |= {f"{gene}_matched": _join(calls[gene]) for gene in GENE_COLUMNS}
        row |= {
            "gene_ambiguity": _join(
                gene for gene in GENE_COLUMNS if len(gene_alternatives(getattr(t, gene))) > 1
            ),
            "gene_precision": _join(
                f"{gene}: {rel}"
                for gene in GENE_COLUMNS
                for rel in {gene_relation(c, getattr(t, gene)) for c in calls[gene]}
                if rel and rel != EQUAL
            ),
            "vdjdb_score": t.vdjdb_score,
            "covered": bool(hits),
            "observations": len(obs),
            "records": len(hits),
            "multi_study_databases": _join(
                db for db in dbs if sum(1 for o in obs if o[0] == db) > 1
            ),
            "n_databases": len(dbs),
            "databases": _join(dbs),
            "vdjdb_backed": "VDJDB" in dbs,
            "independent_databases": _join(set(dbs) - AGGREGATOR_SOURCES),
            "n_references": len(_tokens(refs)),
            "references": refs,
            "n_pmids": len(publication_ids(refs)),
            "pmids": _join(publication_ids(refs)),
            "assay_categories": _join(
                tok
                for h in hits
                if not _missing(h.assay_category)
                for tok in _tokens(h.assay_category)
            ),
        }
        rows.append(row)
    return pd.DataFrame(rows)



