from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

INPUTS_DIR = REPO_ROOT / "inputs"
DATA_DIR = REPO_ROOT / "data"
PAPER_DIR = DATA_DIR / "paper_derived"
WORK_DIR = REPO_ROOT / "work"
OUT_DIR = REPO_ROOT / "out"

COMPETITION_CSV = INPUTS_DIR / "test.csv"
LABELS_CSV = INPUTS_DIR / "ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv"
IGGYTOP_H5AD = INPUTS_DIR / "merged_anndata.h5ad"

KAGGLE_COMPETITION = "immrep26"
KAGGLE_DATA_URL = f"https://www.kaggle.com/competitions/{KAGGLE_COMPETITION}/data"

IGGYTOP_RELEASE = "data-2026.09.28.152145"
IGGYTOP_URL = (f"https://github.com/biocypher/iggytop/releases/download/"
               f"{IGGYTOP_RELEASE}/merged_anndata.h5ad")
IGGYTOP_SHA256 = "f638b3948a7fccfc4384c2a36ff9cfc6e50788fe400de4b6a2f29f10ea7383df"

AF_CONFIDENCE_CSV = DATA_DIR / "af_confidence_per_seed.csv"
STUDY_RATES_CSV = PAPER_DIR / "study_validating_rates.csv"
POOL_METADATA_CSV = PAPER_DIR / "pool_metadata.csv"
EPITOPE_AUC_CSV = PAPER_DIR / "epitope_family_auc.csv"

SCEPTR_NPZ = WORK_DIR / "sceptr_vectors.npz"
SCEPTR_TODO_CSV = WORK_DIR / "sceptr_todo.csv"
FEATURES_CSV = WORK_DIR / "competition_features.csv"
IGGYTOP_EVIDENCE_CSV = WORK_DIR / "iggytop_evidence.csv"

LABELLED_EPITOPES = ["GILGFVFTL", "YLQPRTFLL", "TTDPSFLGRY", "NLVPMVATV", "GLCTLVAML"]
WITHHELD_EPITOPES = ["CINGVCWTV", "LLWNGPMAV", "LTDEMIAQY"]
ALL_EPITOPES = LABELLED_EPITOPES + WITHHELD_EPITOPES
GENES = ["TRAV", "TRAJ", "TRBV", "TRBJ"]

KNOWN_STITCH_FAILURES = frozenset({
    "2_15_B7_18_LLWNGPMAV", "2_14_H18_185_LLWNGPMAV", "2_14_G14_169_LLWNGPMAV",
})

TCRDIST_RADII = (24, 48)
TCRDIST_KNN = (1, 3, 5)
RANDOM_SEED = 0
