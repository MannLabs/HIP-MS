"""
Generate one build+DE notebook per dataset.

Each generated notebook reads a DIA-NN `report.parquet`, computes the
quantification layers (maxLFQ + directLFQ, with Gaussian and bottom-10
imputation), runs the empirical-Bayes differential enrichment, and writes a
single consolidated AnnData per dataset:
    results/{cond}/adata_{cond}.h5ad
containing the full proteome + all 8 quant layers + DE results in `varm`
(reindexed to the full proteome, NaN for proteins not tested) + a harmonized
`obs` schema.

This template covers the 4 standard benchmark datasets (293F/293T × 500/100
SPD), whose DE design is "each bait vs union of all non-control samples". The
titration and rapamycin datasets use bespoke DE designs and are handled
separately (see `build_consolidated_titration.py`).
"""
import nbformat as nbf
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPE = HERE / 'pipeline'
PIPE.mkdir(exist_ok=True)

STANDARD = ['293F_500spd', '293F_100spd', '293T_500spd', '293T_100spd']


def params_cell(cond):
    return f'''
# ── Parameters ───────────────────────────────────────────────────────────
CONDITION = '{cond}'

# Perseus Gaussian imputation
GAUSS_WIDTH = 0.3
GAUSS_DOWNSHIFT = 1.8
GAUSS_SEED = 42

# directLFQ
Q_VALUE_CUTOFF = 0.01
DIRECTLFQ_CORES = 10
DIRECTLFQ_MIN_NONAN = 1

# DE
LAYER_FOR_DE = 'directLFQ_gaussian'
FDR_THRESHOLD = 0.05
LOG2FC_THRESHOLD = 1.5
CONTROL_NAMES = ['none', 'GFP']
DEFAULT_LAYER = 'maxLFQ_gaussian'

from pathlib import Path
# robust root detection (works whether run from repo root or the notebook dir)
p = Path.cwd().resolve()
while p != p.parent and not (p / 'scripts' / 'bm_utils').exists():
    p = p.parent
ROOT = p
PARQUET_PATH   = ROOT / 'data' / 'parquet' / f'{{CONDITION}}_report.parquet'
SAMPLE_MAP_CSV = ROOT / 'data' / 'sample_maps' / f'sample_map_{{CONDITION}}.csv'
RESULTS  = ROOT / 'results' / CONDITION
RESULTS.mkdir(parents=True, exist_ok=True)
print('ROOT          =', ROOT)
print('RESULTS =', RESULTS)
'''.strip()


IMPORTS = r'''
import sys
_SCRIPTS = str(ROOT / 'scripts')
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)
import warnings; warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import anndata as ad
import bm_utils
'''.strip()

BUILD = r'''
# ── Build the full quantification object (was notebook 02) ──
sample_map = bm_utils.load_sample_map(SAMPLE_MAP_CSV)
mapped_runs = set(sample_map['run'].unique())
print(f'{CONDITION}: {len(sample_map)} samples, {len(mapped_runs)} mapped runs')

maxlfq_log2 = bm_utils.load_maxlfq_matrix(PARQUET_PATH, mapped_runs)
print(f'maxLFQ log2: {maxlfq_log2.shape}, missing {maxlfq_log2.isna().mean().mean():.1%}')

precursors = bm_utils.load_precursors_for_directlfq(PARQUET_PATH, mapped_runs, q_value_cutoff=Q_VALUE_CUTOFF)
dlfq_input = RESULTS / 'directlfq_input.tsv'
precursors.to_csv(dlfq_input, sep='\t', index=False)
print(f'Proteotypic precursors (Q<{Q_VALUE_CUTOFF}): {len(precursors):,}  -> {dlfq_input}')

dlfq_output_path = bm_utils.run_directlfq(dlfq_input, num_cores=DIRECTLFQ_CORES, min_nonan=DIRECTLFQ_MIN_NONAN)
dlfq_log2 = bm_utils.load_directlfq_output(dlfq_output_path)
print(f'directLFQ log2: {dlfq_log2.shape}, missing {dlfq_log2.isna().mean().mean():.1%}')

gene_to_protein, protein_to_gene = bm_utils.load_gene_protein_map(PARQUET_PATH)

adata = bm_utils.build_adata(
    maxlfq_log2=maxlfq_log2, dlfq_log2=dlfq_log2, sample_map=sample_map,
    protein_to_gene=protein_to_gene, gauss_width=GAUSS_WIDTH,
    gauss_downshift=GAUSS_DOWNSHIFT, gauss_seed=GAUSS_SEED, default_layer=DEFAULT_LAYER,
)
print(adata)
print(f'in_directlfq: {int(adata.var["in_directlfq"].sum())} / {adata.n_vars}')
'''.strip()

DE = r'''
# ── Differential enrichment, written back into the SAME object (was notebook 03) ──
# DE runs on the in_directlfq subset, but varm is reindexed to the FULL proteome
# (NaN for proteins not tested) so the consolidated object keeps every protein.
sub = adata[:, adata.var['in_directlfq']].copy()
sub.X = sub.layers[LAYER_FOR_DE].astype(np.float32)
target_genes = sorted(adata.obs[~adata.obs['is_control']]['gene'].unique())
print(f'DE on {sub.shape[1]} in_directlfq proteins; {len(target_genes)} target genes')

ebayes = bm_utils.run_ebayes_de(sub, target_genes, fdr_threshold=FDR_THRESHOLD, log2fc_threshold=LOG2FC_THRESHOLD)
ttest  = bm_utils.run_ttest_de(sub, target_genes, fdr_threshold=FDR_THRESHOLD, log2fc_threshold=LOG2FC_THRESHOLD)

full_index = adata.var_names   # <-- reindex DE onto the FULL proteome
gene_ids, lfc, pval, fdr, sig = bm_utils.build_de_varm(ebayes, full_index)
adata.varm['DE_log2FC']      = pd.DataFrame(lfc,  index=full_index, columns=gene_ids)
adata.varm['DE_pvalue']      = pd.DataFrame(pval, index=full_index, columns=gene_ids)
adata.varm['DE_FDR']         = pd.DataFrame(fdr,  index=full_index, columns=gene_ids)
adata.varm['DE_significant'] = pd.DataFrame(sig,  index=full_index, columns=gene_ids)

gene_ids_t, lfc_t, pval_t, fdr_t, sig_t = bm_utils.build_de_varm(ttest, full_index)
adata.varm['DE_ttest_log2FC']      = pd.DataFrame(lfc_t,  index=full_index, columns=gene_ids_t)
adata.varm['DE_ttest_pvalue']      = pd.DataFrame(pval_t, index=full_index, columns=gene_ids_t)
adata.varm['DE_ttest_FDR']         = pd.DataFrame(fdr_t,  index=full_index, columns=gene_ids_t)
adata.varm['DE_ttest_significant'] = pd.DataFrame(sig_t,  index=full_index, columns=gene_ids_t)

adata.uns['DE_gene_ids']   = gene_ids
adata.uns['DE_thresholds'] = {'FDR': FDR_THRESHOLD, 'log2FC': LOG2FC_THRESHOLD}
adata.uns['DE_layer']      = LAYER_FOR_DE
adata.uns['DE_design']     = 'each bait vs union of all non-control samples'
print(f'eBayes varm: {len(full_index)} proteins x {len(gene_ids)} genes; total significant: {int(sig.sum()):,}')
print(f't-test  varm: total significant: {int(sig_t.sum()):,}')
'''.strip()

HARMONIZE = r'''
# ── Harmonize obs schema (non-breaking: only adds/normalizes columns) ──
# Ensures every dataset exposes: well, replicate, group, is_control.
o = adata.obs
if 'well' not in o.columns and 'position' in o.columns:
    o['well'] = o['position'].astype(str)
if 'replicate' not in o.columns:
    # number replicates 1..n within each (gene) group, ordered by sample name
    o['replicate'] = (o.sort_index().groupby('gene').cumcount() + 1).reindex(o.index)
# explicit comparison-unit column (the bait); controls keep their gene label
o['group'] = o['gene'].astype(str)
adata.obs = o
print('obs columns:', list(adata.obs.columns))
'''.strip()

SAVE = r'''
# ── Save the single consolidated object ──
out = RESULTS / f'adata_{CONDITION}.h5ad'
adata.write(out)
print(f'Saved {out}  ({out.stat().st_size/1024/1024:.1f} MB)')
print('  layers   :', list(adata.layers.keys()))
print('  varm     :', list(adata.varm.keys()))
print('  shape    :', adata.shape, '| in_directlfq:', int(adata.var["in_directlfq"].sum()))
'''.strip()


def build(cond):
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell(f'# Build (clean, single object) — {cond}\n\n'
                          'Consolidated build + DE pipeline. '
                          'Produces ONE AnnData per dataset with full proteome + all quant layers + '
                          'DE results in `varm` (reindexed to the full proteome) + harmonized `obs`. '
                          f'Output: `results/{cond}/adata_{cond}.h5ad`.'),
        new_markdown_cell('## Parameters'),
        new_code_cell(params_cell(cond)),
        new_code_cell(IMPORTS),
        new_markdown_cell('## Build quantification layers (full proteome)'),
        new_code_cell(BUILD),
        new_markdown_cell('## Differential enrichment → varm (full-proteome aligned)'),
        new_code_cell(DE),
        new_markdown_cell('## Harmonize obs schema'),
        new_code_cell(HARMONIZE),
        new_markdown_cell('## Save consolidated object'),
        new_code_cell(SAVE),
    ]
    nb.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}}
    path = PIPE / f'build_{cond}.ipynb'
    nbf.write(nb, str(path))
    print('wrote', path.relative_to(HERE.parent.parent))


if __name__ == '__main__':
    import sys
    conds = sys.argv[1:] or STANDARD
    for c in conds:
        build(c)
