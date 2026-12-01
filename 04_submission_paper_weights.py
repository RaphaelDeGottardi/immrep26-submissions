from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from immrep26 import config, weights as W

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)

SUBMISSION_CSV = config.OUT_DIR / "immrep26_submission_paper_weights.csv"
WEIGHTS_CSV = config.OUT_DIR / "weights_used.csv"


def main() -> int:
    if not config.FEATURES_CSV.exists():
        raise SystemExit(f"{config.FEATURES_CSV} not found -- run\n"
                         "  uv run python 02_build_features.py")

    work = pd.read_csv(config.FEATURES_CSV)
    test_ids = set(pd.read_csv(config.COMPETITION_CSV)["tcr_id"])
    assert set(work["tcr_id"]) == test_ids, \
        "competition_features.csv does not match test.csv -- rerun 02_build_features.py"
    counts = work["epitope_aa"].value_counts()
    print(f"{config.FEATURES_CSV.name}: {len(work)} rows\n  candidate sets: "
          + ", ".join(f"{e[:4]} {counts[e]}" for e in config.ALL_EPITOPES) + "\n")

    print("per-family base scores ...", flush=True)
    scored = W.base_scores(work, include_paper=True)

    lab = scored[scored["epitope_aa"].isin(config.LABELLED_EPITOPES)]
    fam = W.family_auc_table(lab)
    print("\nper-family leave-one-epitope-out AUC on the five labelled "
          "(the E weight is read from this):\n")
    print(fam.round(3).to_string())

    rows, parts = [], []
    for ep in config.ALL_EPITOPES:
        w = W.weights("paper", ep, W.train_epitopes_for(ep), fam)
        s = scored[scored["epitope_aa"] == ep]
        parts.append(pd.Series(sum(w[f] * s[f] for f in ("C", "S", "E")), index=s.index))
        rows.append({"epitope": ep, "withheld": ep in config.WITHHELD_EPITOPES,
                     "paper_C": float(W.PAPER.loc[ep, "C"]),
                     "paper_S": float(W.PAPER.loc[ep, "S"]), **w,
                     "C_share_of_CS": w["C"] / (w["C"] + w["S"])})
    used = pd.DataFrame(rows).set_index("epitope")
    scored["prediction"] = pd.concat(parts).sort_index()
    print("\nweights applied (C / S / E):\n")
    print(used.round(3).to_string())

    print("\nwithin-epitope AUC, the five labelled (leave-one-epitope-out):\n")
    chk = []
    for ep in config.LABELLED_EPITOPES:
        s = scored[(scored["epitope_aa"] == ep) & scored["label"].isin([0, 1])]
        chk.append({"epitope": ep, "n": len(s),
                    "auc": W.within_auc(s["label"].to_numpy(float),
                                        s["prediction"].to_numpy(float))})
    chk = pd.DataFrame(chk).set_index("epitope")
    print(chk.round(3).to_string())
    print(f"\n  mean {chk['auc'].mean():.3f}   worst {chk['auc'].min():.3f}")
    print("  the three withheld epitopes have no labels and are not checkable here.")

    out = scored.merge(work[["tcr_id", "hla_long"]], on="tcr_id", how="left")
    out["score_rank"] = out.groupby("epitope_aa")["prediction"].rank(pct=True)
    out = out.sort_values(["epitope_aa", "score_rank"], ascending=[True, False])
    assert len(out) == len(work) and out["tcr_id"].is_unique

    sub = out[["tcr_id", "epitope_aa", "hla_long", "prediction"]].copy()
    assert np.isfinite(sub["prediction"]).all(), "a non-finite prediction"
    assert set(sub["tcr_id"]) == test_ids, "submission row set != test.csv row set"

    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    used.round(4).to_csv(WEIGHTS_CSV)
    sub.to_csv(SUBMISSION_CSV, index=False)
    print(f"\nwrote {WEIGHTS_CSV}")
    print(f"\nSUBMISSION: {SUBMISSION_CSV}")
    print(f"  {len(sub)} rows, {sub['epitope_aa'].nunique()} epitopes, "
          f"prediction {sub['prediction'].min():.4f} .. {sub['prediction'].max():.4f}")
    print("  `prediction` = weighted rank score in (0, 1], higher = more likely "
          "to validate.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
