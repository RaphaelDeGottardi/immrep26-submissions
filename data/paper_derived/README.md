# Tables derived from the publication

Source: doi:10.1016/j.immuni.2026.09.007

Used by `04_submission_paper_weights.py` only.

| file | columns | rows |
|---|---|---|
| `study_validating_rates.csv` | `pmid`, `fraction_validating` | 21 |
| `pool_metadata.csv` | `tcr_id`, `pool_cd4_or_cd8`, `pool_single_cell`, `pool_sequence_method` | 2,636 |
| `epitope_family_auc.csv` | `epitope`, `auc_clustering`, `auc_af3` | 8 |

In `pool_metadata.csv` an empty string means the pre-screen pool does not cover
that target; it is distinct from a missing value.

The values in `epitope_family_auc.csv` were read off the publication's figures
by hand and are accurate to about ±0.02.
