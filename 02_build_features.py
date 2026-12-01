from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from immrep26 import (cluster_features, config, embedding, evidence,
                      network, score)
from immrep26.distance import sceptr_distances

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)


STRUCT_COLS = [f"af_confidence__{a}" for a in ("mean", "std", "range")]


_CPUS = os.cpu_count() or 1
N_JOBS_FEATURES = max(1, min(4, _CPUS))
N_JOBS_SCORE = max(1, min(8, _CPUS))


def load_competition() -> pd.DataFrame:
    for path in (config.COMPETITION_CSV, config.LABELS_CSV):
        if not path.exists():
            raise SystemExit(f"{path} not found -- run `uv run python 00_fetch_inputs.py`")
    df = pd.read_csv(config.COMPETITION_CSV)
    lab = pd.read_csv(config.LABELS_CSV,
                      usecols=["tcr_id", "pos", "neg"]).set_index("tcr_id")
    pos, neg = df["tcr_id"].map(lab["pos"]), df["tcr_id"].map(lab["neg"])
    df["label"] = np.where(pos.eq(1), 1.0, np.where(neg.eq(1), 0.0, np.nan))
    print(f"competition sheet: {len(df)} rows, "
          f"{int(df['label'].isin([0, 1]).sum())} labelled")
    return df


def plan() -> int:
    print("loading IggyTop and the targets ...", flush=True)
    from immrep26 import iggytop as eda
    _, cells = eda.load_iggytop("merged")
    targets = network.load_targets()

    frames = []
    for ep in config.ALL_EPITOPES:


        nodes = network.node_table(cells, targets, ep)
        frames.append(embedding.sceptr_frame(nodes, embedding.NODE_COLUMNS))
        print(f"  {ep:11s} {len(nodes):6d} nodes", flush=True)
    comp = pd.read_csv(config.COMPETITION_CSV)
    frames.append(embedding.sceptr_frame(comp, embedding.TARGET_COLUMNS))
    print(f"  {'(targets)':11s} {len(comp):6d} rows", flush=True)

    total = sum(len(f) for f in frames)
    n_new = embedding.plan_missing(frames)
    print(f"\n{total} receptor rows seen, {n_new} not yet embedded")
    print(f"wrote {config.SCEPTR_TODO_CSV}")
    if n_new:
        print("\nnow:  uv run 01_sceptr_embed.py")
    return 0


def gated_cluster_score(df: pd.DataFrame) -> pd.Series:
    print("\nC -- gated SCEPTR score, on the competition candidate sets ...", flush=True)
    from immrep26 import iggytop as eda
    _, cells = eda.load_iggytop("merged")
    targets = network.load_targets()
    out = []
    for ep in config.ALL_EPITOPES:
        gated = score.gated_nodes(network.node_table(cells, targets, ep)).reset_index(drop=True)
        sc = score.combined(gated, n_jobs=N_JOBS_SCORE)
        sc.insert(0, "tcr_id", gated.loc[gated["kind"] == "target", "tcr_id"].to_numpy())
        out.append(sc[["tcr_id", "cluster_combo"]])
        n_t = int((gated["kind"] == "target").sum())
        print(f"  {ep:11s} {n_t:4d} targets + {len(gated) - n_t:5d} records", flush=True)
    s = pd.concat(out).set_index("tcr_id")["cluster_combo"]
    return df["tcr_id"].map(s).rename("sceptr_combo_gated")


def structure_family(df: pd.DataFrame) -> pd.DataFrame:
    print("\nS -- AlphaFold3 confidence ...", flush=True)
    raw = pd.read_csv(config.AF_CONFIDENCE_CSV)
    # excluded on purpose: these three take a nearest-neighbour stand-in below
    raw = raw[~raw["tcr_id"].isin(config.KNOWN_STITCH_FAILURES)]
    g = raw.groupby("tcr_id")["af_confidence"]
    agg = pd.concat([g.mean().rename("af_confidence__mean"),
                     g.std().rename("af_confidence__std"),
                     (g.max() - g.min()).rename("af_confidence__range")], axis=1)
    agg["n_seeds"] = raw.groupby("tcr_id").size()
    struct = agg.reindex(df["tcr_id"]).set_index(df.index)

    missing = struct[STRUCT_COLS].isna().all(axis=1)
    print(f"  {int((~missing).sum())}/{len(df)} complexes folded, "
          f"{int(missing.sum())} to fill from a relative")
    vectors = embedding.vectors_for(df, embedding.TARGET_COLUMNS)
    for i in np.flatnonzero(missing.to_numpy()):
        ep = df["epitope_aa"].iloc[i]
        pool = np.flatnonzero(((df["epitope_aa"] == ep) & ~missing).to_numpy())
        if not len(pool):
            raise SystemExit(f"no folded relative for {df['tcr_id'].iloc[i]}")
        d = sceptr_distances(vectors[np.r_[i, pool]])[0, 1:]
        j = pool[int(np.argmin(d))]
        struct.loc[struct.index[i], STRUCT_COLS] = struct[STRUCT_COLS].iloc[j].to_numpy()
        print(f"    {df['tcr_id'].iloc[i]} <- {df['tcr_id'].iloc[j]} "
              f"(SCEPTR {d.min():.4f})")
    return struct


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    print(f"\nC -- neighbourhood features (per epitope, unsupervised, {N_JOBS_FEATURES} threads) ...",
          flush=True)
    clus = cluster_features.build(df, n_jobs=N_JOBS_FEATURES)
    clus["sceptr_combo_gated"] = gated_cluster_score(df).to_numpy()
    print(f"  {clus.shape[1]} columns")

    print("\nE -- curation evidence ...", flush=True)
    cached = (pd.read_csv(config.IGGYTOP_EVIDENCE_CSV, dtype={"studies": str})
              .fillna({"studies": ""}) if config.IGGYTOP_EVIDENCE_CSV.exists()
              else pd.DataFrame(columns=["tcr_id"]))
    absent = df[~df["tcr_id"].isin(cached["tcr_id"])]
    if len(absent):
        print(f"  matching {len(absent)} row(s) against the IggyTop release", flush=True)
        cached = pd.concat([cached, evidence.iggytop_evidence(absent)], ignore_index=True)
        config.WORK_DIR.mkdir(parents=True, exist_ok=True)
        cached.to_csv(config.IGGYTOP_EVIDENCE_CSV, index=False)
    igg = df[["tcr_id"]].merge(cached, on="tcr_id", how="left")
    igg.index = df.index
    ig_cols = [c for c in cached.columns if c.startswith("ig_")]
    evid = pd.concat([igg[ig_cols],
                      evidence.study_features(df, igg[["tcr_id", "studies"]].fillna(""),
                                              evidence.study_rates()),
                      evidence.pool_metadata(df)], axis=1)
    print(f"  {evid.shape[1]} columns")

    struct = structure_family(df)
    return pd.concat([df, clus, evid, struct], axis=1)


def main() -> int:
    if "--plan" in sys.argv:
        return plan()
    df = load_competition()
    work = build_features(df)
    config.WORK_DIR.mkdir(parents=True, exist_ok=True)
    # 03 and 04 read this back from disk on purpose: "" becomes NaN on the
    # round trip and the target encoder treats the two differently
    work.to_csv(config.FEATURES_CSV, index=False)
    print(f"\nwrote {config.FEATURES_CSV}  ({work.shape[0]} rows x {work.shape[1]} cols)")
    print("  03 and 04 read it back from disk, which is deliberate: "
          "pool_metadata emits\n  \"\" and pandas reads that back as NaN, and the "
          "target encoder treats the two\n  differently -- worth up to 0.02 AUC.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
