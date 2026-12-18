"""
Consolidated single-object build+DE for the input-titration datasets.

    python3 nbs/build_consolidated_titration.py                 # both datasets
    python3 nbs/build_consolidated_titration.py 293T_titration_500spd

Standard build (build_adata) + the BESPOKE per-concentration DE design
(each bait vs GFP at each input level, per-slab bottom-10% imputation). DE varm
is reindexed onto the full proteome, one column per bait x input named
`<bait>@<conc>ugmL`. Datasets:

    293T_titration_500spd       EMC2 only, 8 wells per input (main Figure 4a)
    293T_titration_it4_500spd   EMC2, PSMA3 and INTS14, 6 wells per input; the
                                (Supplementary Figure 4)
    293T_stable_vs_transient_500spd
                                EXOSC4, EMC2, TOMM20, OST4, PSMA3 as stable lentiviral
                                lines (control: empty-vector line) and as transient
                                transfections (control: ALFA-GFP), 6 inputs x 4 wells;
                                tested within each arm (Supplementary Figure 8)
    TNF_timecourse_100spd       TNFR1 time course, A549 + ALFA-IZ-TNF 1/2/5/10 min vs
                                untreated, 12 wells each (Figure 5a-c): contrast design

Output: results/{dataset}/adata_{dataset}.h5ad
"""
import nbformat as nbf
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPE = HERE / 'pipeline'; PIPE.mkdir(exist_ok=True)
TITRATIONS = {'293T_titration_500spd': ['EMC2'],
              '293T_titration_it4_500spd': ['EMC2', 'PSMA3', 'INTS14'],
              '293T_stable_vs_transient_500spd': ['EXOSC4', 'EMC2', 'TOMM20', 'OST4', 'PSMA3']}
# Datasets whose obs carries an `arm` column are tested WITHIN each arm (the arms
# have different controls); DE columns are then named `<bait>|<arm>@<conc>ugmL`.
ARMED = {'293T_stable_vs_transient_500spd'}
# Contrast datasets: no input series; obs carries `contrast_group` and each non-control group is
# tested against the control group on its own slab (per-slab bottom-10% imputation, eBayes), the
# titration design with slab = {group, control}. DE columns `<group>_vs_control`.
CONTRASTS = {'TNF_timecourse_100spd': ['TNF_1min', 'TNF_2min', 'TNF_5min', 'TNF_10min']}
TITRATIONS.update({k: v for k, v in CONTRASTS.items()})
# The TNF dataset uses a log2 FC call threshold of 1.0 (the Figure 5 convention);
# FC and FDR are threshold-independent, only the `significant` flag changes.
LFC_BY_DATASET = {'TNF_timecourse_100spd': 1.0}
# Imputation floor per slab, as a percentile of that slab's finite directLFQ values (10, the
# titration convention, sits at the detection limit of the pulldown slabs).
FLOOR_PCT_BY_DATASET = {}


def params_cell(cond, baits):
    return f'''
# ── Parameters ───────────────────────────────────────────────────────────
CONDITION = '{cond}'
GAUSS_WIDTH, GAUSS_DOWNSHIFT, GAUSS_SEED = 0.3, 1.8, 42
Q_VALUE_CUTOFF = 0.01
DIRECTLFQ_CORES = 10
DIRECTLFQ_MIN_NONAN = 1
DEFAULT_LAYER = 'maxLFQ_gaussian'
# DE (bespoke titration design)
FDR_THRESHOLD = 0.05
LOG2FC_THRESHOLD = {LFC_BY_DATASET.get(cond, 1.5)}
FLOOR_PERCENTILE = {FLOOR_PCT_BY_DATASET.get(cond, 10)}   # imputation floor, percentile of the slab's finite values
BAITS = {baits!r}          # each compared vs GFP at each concentration
LAYER_FOR_DE = 'directLFQ_log2'   # raw; per-conc bottom-10 imputation in the loop

from pathlib import Path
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
# ── Build full quantification object (standard) ──
sample_map = bm_utils.load_sample_map(SAMPLE_MAP_CSV)
mapped_runs = set(sample_map['run'].unique())
print(f'{CONDITION}: {len(sample_map)} samples, {len(mapped_runs)} mapped runs')

maxlfq_log2 = bm_utils.load_maxlfq_matrix(PARQUET_PATH, mapped_runs)
precursors = bm_utils.load_precursors_for_directlfq(PARQUET_PATH, mapped_runs, q_value_cutoff=Q_VALUE_CUTOFF)
dlfq_input = RESULTS / 'directlfq_input.tsv'
precursors.to_csv(dlfq_input, sep='\t', index=False)
dlfq_output_path = bm_utils.run_directlfq(dlfq_input, num_cores=DIRECTLFQ_CORES, min_nonan=DIRECTLFQ_MIN_NONAN)
dlfq_log2 = bm_utils.load_directlfq_output(dlfq_output_path)
gene_to_protein, protein_to_gene = bm_utils.load_gene_protein_map(PARQUET_PATH)
adata = bm_utils.build_adata(
    maxlfq_log2=maxlfq_log2, dlfq_log2=dlfq_log2, sample_map=sample_map,
    protein_to_gene=protein_to_gene, gauss_width=GAUSS_WIDTH,
    gauss_downshift=GAUSS_DOWNSHIFT, gauss_seed=GAUSS_SEED, default_layer=DEFAULT_LAYER,
)
print(adata)
if 'input_conc_ugmL' in adata.obs.columns: print('input concentrations:', sorted(adata.obs['input_conc_ugmL'].unique()))
print(f'in_directlfq: {int(adata.var["in_directlfq"].sum())} / {adata.n_vars}')
'''.strip()

DE = r'''
# ── Per-concentration DE: each bait vs GFP at each input level ──
# At each concentration, subset to its samples, impute NaNs with the 10th
# percentile of THAT slab's finite directLFQ_log2 values, then eBayes + t-test.
# varm reindexed onto the FULL proteome (NaN for proteins not tested).
sub = adata[:, adata.var['in_directlfq']].copy()
CONTRAST_DESIGN = 'contrast_group' in sub.obs.columns
if CONTRAST_DESIGN:
    # one slab per contrast: the group's wells + the control wells; the group is the target
    # and the control wells are "all other wells" of the slab
    slabs = [(g, (sub.obs['contrast_group'].isin([g, 'control'])).values) for g in BAITS]
else:
    concentrations = sorted(sub.obs['input_conc_ugmL'].unique())
    print('Concentrations:', concentrations)
    slabs = [(c, (sub.obs['input_conc_ugmL'] == c).values) for c in concentrations]

ebayes_all, ttest_all = {}, {}
for conc, mask in slabs:
    s = sub[mask].copy()
    n_ctrl = int(s.obs['is_control'].sum())
    if n_ctrl < 2:
        print(f'  {conc} skipped (ctrl={n_ctrl})'); continue
    X_raw = np.asarray(s.layers['directLFQ_log2'])
    finite = X_raw[np.isfinite(X_raw)]
    if finite.size == 0:
        print(f'  {conc} skipped (no finite)'); continue
    p10 = float(np.percentile(finite, FLOOR_PERCENTILE))
    s.X = np.where(np.isnan(X_raw), p10, X_raw).astype(np.float32)
    # ARMS: one group (all wells of the slab) unless obs has `arm`, in which case
    # each arm is tested on its own (bait vs all other wells of the SAME arm)
    arms = [(None, s)] if 'arm' not in s.obs.columns else [(a, s[(s.obs['arm'] == a).values].copy()) for a in sorted(s.obs['arm'].unique())]
    for arm, sa in arms:
        baits_here = [conc] if CONTRAST_DESIGN else [b for b in BAITS if int((sa.obs['gene'] == b).sum()) >= 2]
        eb = bm_utils.run_ebayes_de(sa, baits_here, fdr_threshold=FDR_THRESHOLD, log2fc_threshold=LOG2FC_THRESHOLD)
        tt = bm_utils.run_ttest_de(sa, baits_here, fdr_threshold=FDR_THRESHOLD, log2fc_threshold=LOG2FC_THRESHOLD)
        for bait in baits_here:
            tag = (f'{bait}_vs_control' if CONTRAST_DESIGN else
                   f'{bait}@{conc:g}ugmL' if arm is None else f'{bait}|{arm}@{conc:g}ugmL')
            if bait in eb: ebayes_all[tag] = eb[bait]
            if bait in tt: ttest_all[tag] = tt[bait]
            n_target = int((sa.obs['gene'] == bait).sum()); n_other = sa.n_obs - n_target
            print(f'  {str(conc):>10s} {tag:>28s}: p10={p10:.2f} target={n_target} other={n_other} sig={int(eb[bait]["significant"].sum()) if bait in eb else 0}')

full_index = adata.var_names
gene_ids, lfc, pval, fdr, sig = bm_utils.build_de_varm(ebayes_all, full_index)
adata.varm['DE_log2FC']      = pd.DataFrame(lfc,  index=full_index, columns=gene_ids)
adata.varm['DE_pvalue']      = pd.DataFrame(pval, index=full_index, columns=gene_ids)
adata.varm['DE_FDR']         = pd.DataFrame(fdr,  index=full_index, columns=gene_ids)
adata.varm['DE_significant'] = pd.DataFrame(sig,  index=full_index, columns=gene_ids)
gene_ids_t, lfc_t, pval_t, fdr_t, sig_t = bm_utils.build_de_varm(ttest_all, full_index)
adata.varm['DE_ttest_log2FC']      = pd.DataFrame(lfc_t,  index=full_index, columns=gene_ids_t)
adata.varm['DE_ttest_pvalue']      = pd.DataFrame(pval_t, index=full_index, columns=gene_ids_t)
adata.varm['DE_ttest_FDR']         = pd.DataFrame(fdr_t,  index=full_index, columns=gene_ids_t)
adata.varm['DE_ttest_significant'] = pd.DataFrame(sig_t,  index=full_index, columns=gene_ids_t)
adata.uns['DE_gene_ids']   = gene_ids
adata.uns['DE_thresholds'] = {'FDR': FDR_THRESHOLD, 'log2FC': LOG2FC_THRESHOLD}
adata.uns['DE_layer']      = LAYER_FOR_DE
adata.uns['DE_design']     = (f'contrasts: {", ".join(BAITS)} each vs the control wells (per-contrast bottom-{FLOOR_PERCENTILE}% imputation)' if CONTRAST_DESIGN else
                              f'titration: {", ".join(BAITS)} vs all other wells of the slab per concentration'
                              + (' and arm' if 'arm' in adata.obs.columns else '') + ' (per-slab bottom-10% imputation)')
print(f'\neBayes varm: {len(full_index)} proteins x {len(gene_ids)} concentrations; total significant: {int(sig.sum()):,}')
'''.strip()

HARMONIZE = r'''
# ── Harmonize obs (non-breaking) ──
o = adata.obs
if 'well' not in o.columns and 'position' in o.columns:
    o['well'] = o['position'].astype(str)
if 'input_conc_ugmL' in o.columns:
    if 'replicate' not in o.columns:
        o['replicate'] = (o.sort_index().groupby(['gene','input_conc_ugmL']).cumcount() + 1).reindex(o.index)
    o['group'] = o['gene'].astype(str) + '@' + o['input_conc_ugmL'].astype(str)
else:
    o['group'] = o['contrast_group'].astype(str)
adata.obs = o
print('obs columns:', list(adata.obs.columns))
'''.strip()

SAVE = r'''
out = RESULTS / f'adata_{CONDITION}.h5ad'
adata.write(out)
print(f'Saved {out}  ({out.stat().st_size/1024/1024:.1f} MB)')
print('  layers:', list(adata.layers.keys()))
print('  varm  :', list(adata.varm.keys()))
print('  shape :', adata.shape, '| in_directlfq:', int(adata.var["in_directlfq"].sum()))
'''.strip()


def build(cond):
    baits = TITRATIONS[cond]
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell(f'# Build (clean, single object) — {cond}\n\n' + (
                          f'Standard build + **contrast DE** ({", ".join(baits)} each vs the control wells, '
                          'per-contrast bottom-10% imputation). One consolidated object with full proteome + all layers + '
                          f'DE varm + harmonized obs. Output: `results/{cond}/adata_{cond}.h5ad`.' if cond in CONTRASTS else
                          f'Standard build + **bespoke per-concentration DE** ({", ".join(baits)} vs GFP at each input '
                          'level). One consolidated object with full proteome + all layers + per-concentration '
                          f'DE varm + harmonized obs. Output: `results/{cond}/adata_{cond}.h5ad`.')),
        new_markdown_cell('## Parameters'), new_code_cell(params_cell(cond, baits)),
        new_code_cell(IMPORTS),
        new_markdown_cell('## Build quantification layers'), new_code_cell(BUILD),
        new_markdown_cell('## Per-concentration DE → varm (full-proteome aligned)'), new_code_cell(DE),
        new_markdown_cell('## Harmonize obs'), new_code_cell(HARMONIZE),
        new_markdown_cell('## Save consolidated object'), new_code_cell(SAVE),
    ]
    nb.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}}
    path = PIPE / f'build_{cond}.ipynb'
    nbf.write(nb, str(path))
    print('wrote', path)


if __name__ == '__main__':
    import sys
    for c in (sys.argv[1:] or list(TITRATIONS)):
        build(c)
