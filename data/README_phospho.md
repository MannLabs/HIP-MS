# Phosphoproteomics (Supplementary Figure 6c, d — rapamycin; Supplementary Figure 5b, c — TNF)

Two µPhos experiments are packaged here: the rapamycin time course (below) and the
TNF stimulation (last section).

Panels c and d of Supplementary Figure 6 do **not** come from the pulldown
datasets in this repository. They are a separate experiment, included because
they establish that rapamycin engaged the mTOR/autophagy network at the pathway
level in the same treatment regime.

## What the experiment is

Time-resolved phosphoproteomics of **HEK293T** cells under rapamycin treatment,
with a matched whole-proteome measurement.

| | |
|---|---|
| cell line | HEK293T (the pulldowns in Figure 5 are HEK293F) |
| conditions | Control, 30 min, 1 h, 2 h, 4 h rapamycin, plus 4 h DMSO |
| replicates | up to 12 per condition |
| phospho method | µPhos, 120 SPD (Eno12 column) |
| whole proteome | 100 SPD (Evo1 column), acquired but not used for these panels |
| search | Spectronaut, precursor-level export |

**The cell line differs from the pulldown experiment.** Describe these panels as
pathway-level confirmation in a parallel experiment, not as the same samples and
not as "the same cell system".

Timepoints also differ: the phosphoproteomics covers 30 min to 4 h and has no
15 min point, while Figure 5 uses 15 min, 30 min, 2 h and 4 h and excludes the
1 h pulldown plate.

## Panels

| panel | file | what |
|---|---|---|
| c | `figures/suppfig6/suppfig6c_phospho_heatmap.pdf` | curated phosphosites over the time course, grouped into mTORC1 direct substrates, S6K substrates, and autophagy regulators/feedback. `*` marks FDR < 0.05 and abs(log2FC) > 0.5 |
| d | `figures/suppfig6/suppfig6d_phospho_volcano.pdf` | 4 h rapamycin vs control, with the same curated sites highlighted |

The curated site list is drawn from Hsu et al. 2011 *Cell*, Yu et al. 2011
*Science*, Robitaille et al. 2013 *Mol Cell*, and PhosphoSitePlus.

## Code

`nbs/phospho/` holds the four notebooks, copied from the µPhos project and then
made portable: the hardcoded `W:/User/LouisaLisa/...` project path was replaced
by one resolved from the repository root, so notebooks 03 and 04 run from a
checkout and write panels c and d straight into `figures/suppfig6/`.

They use the **same** `scripts/bm_utils/style.py` as every other figure in this
repository. A copy of the style module travelled with the notebooks; it was
byte-different but value-identical (same `apply()`, same 23 shared constants,
differing only in two colour names these notebooks never reference), so it was
deleted in favour of the shared module. Switching was verified to change
nothing: both panels re-rendered pixel-for-pixel identical.

The helper modules the notebooks import (`PeptideCollapse.py`,
`phospho_*.py`, `whole_proteome_qc_analysis.py`) are vendored beside them,
since they are upstream lab modules with no package on PyPI.

| notebook | role |
|---|---|
| `01_QC.ipynb` | enrichment QC, Class I rate, S/T/Y distribution |
| `02_anndata_collapse_normalization_DA.ipynb` | builds the AnnData, normalises, runs differential analysis |
| `03_suppfig6c_curated_heatmap.ipynb` | produces panel c |
| `04_suppfig6d_volcano.ipynb` | produces panel d |

## Data

Nothing from this experiment is tracked in git.

| what | size | where |
|---|---|---|
| `uphos_rapamycin.h5ad` (AnnData, 4 layers + DA in `.uns`) | 186 MB | source project; goes to PRIDE |
| µPhos Spectronaut report | 8.3 GB | PRIDE |
| whole-proteome Spectronaut report | 9.2 GB | PRIDE |
| µPhos raw files | 142 GB | PRIDE |
| whole-proteome raw files | 724 GB | PRIDE |

The notebooks read `uphos_rapamycin.h5ad` from an `ANALYSIS_DIR` defined at the
top of each one. To re-run them, point `ANALYSIS_DIR` at a copy of that file.

Source for all of the above, as of 2026-10-15:
`/Volumes/pool-mann-pub/User/LouisaLisa/Rapamycin_pulldowns/uPhos_whole_proteome/`

## Source data

Exported alongside the panels:

- `figures/suppfig6/source_data/suppfig6CD_curated_sites_alltimepoints.csv`
- `figures/suppfig6/source_data/suppfig6C_module_summary.csv`
- `figures/suppfig6/source_data/suppfig6C_sites_plotted.csv`


---

# TNF phosphoproteomics (Supplementary Figure 5b, c)

Orthogonal pathway-level validation of the TNFR1 pulldowns: µPhos of **A549** cells
±15 min TNFα (100 ng/ml), the same cells, ligand and stimulation used for the
pulldowns in Figure 5.

| | |
|---|---|
| cell line | A549 |
| conditions | TNF− (untreated), TNF+ (15 min, 100 ng/ml TNFα) |
| replicates | 8 each; `Rep6` of both conditions dropped (> 50 % missing) → 7 vs 7 |
| phospho method | µPhos, 120 SPD (Eno12 column) |
| whole proteome | none acquired (15 min stimulation; protein abundance not expected to change) |
| search | Spectronaut, precursor-level export |

## Panels

| panel | file | what |
|---|---|---|
| b | `figures/suppfig5/suppfig5b_tnf_phospho_volcano.pdf` | TNF+ vs TNF− phosphosite volcano (one row per site at the lowest-FDR multiplicity), twelve curated TNF pathway sites highlighted; FDR < 0.05, abs(log2FC) > 0.5 |
| c | `figures/suppfig5/suppfig5c_tnf_phospho_forest.pdf` | curated TNF pathway sites by signalling branch, log2FC with significance stars |

The curated site list follows Tanzer et al. 2021 *Nat Commun* and PhosphoSitePlus.

## Code

`nbs/phospho_tnf/` holds the four notebooks of the TNF project, made portable the
same way as the rapamycin set: paths resolve from the repository root, the helper
modules are the copies in `nbs/phospho/` (byte-identical to the TNF project's), and
the style is the shared `scripts/bm_utils/style.py` (two colour names the shared
module lacks, `COLOR_TP` and `COLOR_SENS`, are defined in the notebook).

| notebook | role |
|---|---|
| `01_QC_analysis.ipynb` | missing values, identifications, CV, Gaussian-imputation check, correlation and PCA; replicate filter |
| `02_AnnData_enrichment_differential.ipynb` | Class I site collapse, enrichment QC, Gaussian imputation, `tnf_phospho.h5ad`, differential analysis (7 vs 7, canonical) |
| `03_suppfig5b_volcano.ipynb` | panel b |
| `04_suppfig5c_forest.ipynb` | panel c |

## Data

Nothing from this experiment is tracked in git; `results/tnf_phospho/` holds:

| what | size | where |
|---|---|---|
| `tnf_phospho.h5ad` (14 samples × 20,905 sites) | 6 MB | PRIDE |
| `differential_analysis_TNF_vs_ctrl{,_filtered}.csv`, `da_results/` | 4 MB each | PRIDE |
| `spectronaut_report/20260223_140508_20260221_TNF_uPhos_Report.tsv` | 312 MB | PRIDE |
| µPhos raw files (16) | — | PRIDE |

Source for all of the above, as of 2026-10-21: `/Volumes/pool-mann-pub/User/LouisaLisa/TNFR_pulldowns/phospo/`.
Notebooks 03 and 04 need only the DA CSV; 01 and 02 need the Spectronaut report.
