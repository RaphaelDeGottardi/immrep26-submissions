from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config


SCEPTR_NPZ = config.SCEPTR_NPZ

SCEPTR_TODO_CSV = config.SCEPTR_TODO_CSV


SCEPTR_COLUMNS = ["TRAV", "CDR3A", "TRBV", "CDR3B"]


TARGET_COLUMNS = {"TRAV": "TRAV_IMGT", "CDR3A": "cdr3_alpha_aa",
                  "TRBV": "TRBV_IMGT", "CDR3B": "cdr3_beta_aa"}
NODE_COLUMNS = {"TRAV": "TRAV_embed", "CDR3A": "a", "TRBV": "TRBV_embed", "CDR3B": "b"}


def _standardise_gene(series: pd.Series) -> pd.Series:
    import tidytcells as tt

    def one(g):
        if pd.isna(g) or not str(g).strip():
            return ""


        g = str(g).strip().replace("_DV", "/DV").replace("_OR", "/OR")
        out = tt.tr.standardize(g, precision="allele", enforce_functional=True,
                                on_fail=None, log_failures=False)
        if not out:
            return ""


        return out if "*" in out else f"{out}*01"

    return series.map(one)


def sceptr_frame(df: pd.DataFrame, columns: dict[str, str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for field in SCEPTR_COLUMNS:
        col = df[columns[field]]
        out[field] = _standardise_gene(col) if field in ("TRAV", "TRBV") else col.fillna("")
    return out


def keys(frame: pd.DataFrame) -> np.ndarray:
    return (frame["TRAV"] + "|" + frame["CDR3A"] + "|"
            + frame["TRBV"] + "|" + frame["CDR3B"]).to_numpy(dtype=str)


def load() -> tuple[np.ndarray, np.ndarray]:
    if not SCEPTR_NPZ.exists():
        raise SystemExit(
            f"{SCEPTR_NPZ} not found.\n\n"
            "Build it with:\n  uv run python 02_build_features.py --plan\n"
            "  uv run 01_sceptr_embed.py")
    z = np.load(SCEPTR_NPZ)
    return z["keys"], z["vectors"]


def vectors_for(df: pd.DataFrame, columns: dict[str, str]) -> np.ndarray:
    cached_keys, vectors = load()
    index = {k: i for i, k in enumerate(cached_keys)}
    wanted = keys(sceptr_frame(df, columns))
    missing = [k for k in wanted if k not in index]
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(wanted)} receptors are not in {SCEPTR_NPZ.name} "
            f"(e.g. {str(missing[0])!r}).\n"
            "Re-run the two embedding steps -- the plan only embeds what is new:\n"
            "  uv run python 02_build_features.py --plan\n"
            "  uv run 01_sceptr_embed.py")
    return vectors[[index[k] for k in wanted]].astype(float)


def plan_missing(frames: list[pd.DataFrame]) -> int:
    frame = pd.concat(frames, ignore_index=True)
    frame["key"] = keys(frame)
    frame = frame.drop_duplicates("key").reset_index(drop=True)
    if SCEPTR_NPZ.exists():
        cached, _ = load()
        frame = frame[~frame["key"].isin(set(cached))].reset_index(drop=True)
    SCEPTR_TODO_CSV.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(SCEPTR_TODO_CSV, index=False)
    return len(frame)


def write(new_keys: np.ndarray, new_vectors: np.ndarray) -> Path:
    if SCEPTR_NPZ.exists():
        old_keys, old_vectors = load()
        fresh = ~np.isin(new_keys, old_keys)
        new_keys, new_vectors = new_keys[fresh], new_vectors[fresh]
        new_keys = np.concatenate([old_keys, new_keys])
        new_vectors = np.concatenate([old_vectors, new_vectors])
    SCEPTR_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SCEPTR_NPZ, keys=new_keys.astype(str),
                        vectors=new_vectors.astype(np.float32))
    return SCEPTR_NPZ
