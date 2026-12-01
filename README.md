# IMMREP26 — prediction sheets

Generates two prediction sheets over the organisers' 2,636 rows:

| output | script | weights |
|---|---|---|
| `out/immrep26_submission_nopaper.csv` | `03_submission_nopaper.py` | equal thirds |
| `out/immrep26_submission_paper_weights.csv` | `04_submission_paper_weights.py` | from the publication's per-epitope AUCs |

Both fit one L2 logistic regression per feature family — C (clustering),
S (structure), E (evidence) — convert each to a percentile rank within the
target epitope, and aggregate:

    prediction = w_C · rank(C) + w_S · rank(S) + w_E · rank(E)

The three withheld epitopes are scored by a model trained on all five labelled
epitopes; the five labelled epitopes are scored leave-one-epitope-out on the
other four. `prediction` is in (0, 1], higher = more likely to validate, and is
comparable within an epitope only.

`03_submission_nopaper.py` uses no input derived from the publication: its E
family is IggyTop corroboration alone.

## Inputs

Put these two files in `inputs/`. They come from
<https://www.kaggle.com/competitions/immrep26/data> and need a Kaggle account
with the competition rules accepted.

- `test.csv`
- `ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv`

`00_fetch_inputs.py` downloads the IggyTop release (pinned to
`data-2026.09.28.152145`, SHA256-checked) and reports whether the two files
above are present. With a Kaggle API token at `~/.kaggle/kaggle.json` it can
fetch them too:

```bash
uv run --with kaggle python 00_fetch_inputs.py
```

Committed under `data/`: `af_confidence_per_seed.csv` (AlphaFold3 confidence,
2,645 complexes × 3 seeds, from a NetTCRfold-1.0 run) and `paper_derived/`
(see that folder's README). Neither can be regenerated from this repository.

## Running it

```bash
uv sync
uv run python 00_fetch_inputs.py
uv run python 02_build_features.py --plan
uv run 01_sceptr_embed.py
uv run python 02_build_features.py
uv run python 03_submission_nopaper.py
uv run python 04_submission_paper_weights.py
```

`01_sceptr_embed.py` carries PEP 723 inline metadata, so `uv run` builds it an
isolated environment; `sceptr` pins pandas 2 and the rest of this repository is
on pandas 3.

`02_build_features.py` takes about five minutes and writes
`work/competition_features.csv`, which both scoring scripts read.

Results depend on the exact dependency versions in `pyproject.toml`, on
`random_state=0`, and on the CPU: OpenBLAS dispatches different kernels per
microarchitecture, so predictions differ in the last digits between an AVX2 and
an AVX-512 host. Within-epitope rankings are unaffected on the three withheld
epitopes.

## Layout

```
00_fetch_inputs.py              IggyTop download, input check
01_sceptr_embed.py              SCEPTR embedding cache
02_build_features.py            feature matrix
03_submission_nopaper.py        sheet with equal weights
04_submission_paper_weights.py  sheet with published-AUC weights
src/immrep26/                   library
data/                           committed tables
inputs/ work/ out/              gitignored needs regeneration
```

## Licence

MIT