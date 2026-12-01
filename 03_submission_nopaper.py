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

SUBMISSION_CSV = config.OUT_DIR / "immrep26_submission_nopaper.csv"

FAMILY_WEIGHTS = {"C": 1 / 3, "S": 1 / 3, "E": 1 / 3}


def main() -> int:
    if not config.FEATURES_CSV.exists():
        raise SystemExit(f"{config.FEATURES_CSV} not found -- run\n"
                         "  uv run python 02_build_features.py")

    work = pd.read_csv(config.FEATURES_CSV)
    assert set(work["tcr_id"]) == set(pd.read_csv(config.COMPETITION_CSV)["tcr_id"]), \
        "competition_features.csv does not match test.csv -- rerun 02_build_features.py"
    print(f"{config.FEATURES_CSV.name}: {len(work)} rows, no paper input\n")

    scored = W.base_scores(work, include_paper=False)
    scored["prediction"] = sum(FAMILY_WEIGHTS[f] * scored[f] for f in ("C", "S", "E"))

    print("\nwithin-epitope AUC, the five labelled (leave-one-epitope-out):\n")
    chk = []
    for ep in config.LABELLED_EPITOPES:
        s = scored[(scored["epitope_aa"] == ep) & scored["label"].isin([0, 1])]
        chk.append({"epitope": ep, "n": len(s),
                    "auc": W.within_auc(s["label"].to_numpy(float),
                                        s["prediction"].to_numpy(float))})
    chk = pd.DataFrame(chk).set_index("epitope")
    print(chk.round(3).to_string())
    print(f"\n  mean {chk['auc'].mean():.4f}   worst {chk['auc'].min():.4f}")
    print("  the three withheld epitopes have no labels and are not checkable here.")

    out = scored.merge(work[["tcr_id", "hla_long"]], on="tcr_id", how="left")
    out["score_rank"] = out.groupby("epitope_aa")["prediction"].rank(pct=True)
    out = out.sort_values(["epitope_aa", "score_rank"], ascending=[True, False])
    assert len(out) == len(work) and out["tcr_id"].is_unique

    sub = out[["tcr_id", "epitope_aa", "hla_long", "prediction"]].copy()
    assert np.isfinite(sub["prediction"]).all(), "a non-finite prediction"

    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    sub.to_csv(SUBMISSION_CSV, index=False)
    print(f"\nSUBMISSION: {SUBMISSION_CSV}")
    print(f"  {len(sub)} rows, {sub['epitope_aa'].nunique()} epitopes, "
          f"prediction {sub['prediction'].min():.4f} .. {sub['prediction'].max():.4f}")
    print("  grouped by epitope, best first -- the organisers' four-column layout.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
