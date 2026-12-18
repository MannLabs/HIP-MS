"""
Generate the build notebooks for the quantification-only datasets.

    python3 nbs/build_consolidated_quant.py            # both datasets
    python3 nbs/build_consolidated_quant.py edge_effects_500spd

These datasets go through exactly the same quantification pipeline as the
benchmarking datasets (`build_consolidated_pipeline.py`: MaxLFQ and directLFQ
from the DIA-NN report, two-regime Gaussian and bottom-10 imputation, the same
obs harmonisation) but carry no bait-vs-background differential enrichment,
because the figures that read them compare wells, not baits:

    293F_whole_proteome_100spd   whole-proteome lysates of the 293F benchmarking
                                 plates -> bait abundance and overexpression
                                 (Supplementary Fig. 3c-e)
    edge_effects_500spd          whole-plate transfections, edge vs interior
                                 wells (Supplementary Fig. 1d-e)
    rapamycin_it7_500spd         rapamycin / autophagy time course (Figure 5d-e,
                                 Supplementary Figs 6-7); its matched eBayes
                                 contrasts run inside the figure notebooks

The parameter, import, build, harmonise and save cells are imported from
`build_consolidated_pipeline.py`, so the two pipelines cannot drift apart.
Output: results/{dataset}/adata_{dataset}.h5ad
"""
import sys
from pathlib import Path

import nbformat as nbf
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_consolidated_pipeline import params_cell, IMPORTS, BUILD, HARMONIZE, SAVE  # noqa: E402

PIPE = HERE / 'pipeline'
PIPE.mkdir(exist_ok=True)

QUANT_ONLY = {
    '293F_whole_proteome_100spd':
        'Whole-proteome lysates (100 SPD) of the same three 96-well plates used for the '
        '293F pulldowns; 287 of 288 wells acquired. Read by Supplementary Fig. 3c-e for '
        'bait abundance and overexpression. No differential enrichment: the figures '
        'compare each bait\'s own wells with the untransfected wells directly.',
    'edge_effects_500spd':
        'Three whole-plate transfections (plate 1 EMC2 / HEK293F, plate 2 GFP / HEK293T, '
        'plate 3 EMC2 / HEK293T), 500 SPD, one construct per plate. Read by Supplementary '
        'Fig. 1d-e for edge vs interior wells. No differential enrichment.',
    '293T_titration_it4_whole_proteome_100spd':
        'Whole-proteome lysates (100 SPD) of the titration it4 transfections, four replicate '
        'dishes each for GFP, EMC2, PSMA3 and INTS14 (HEK293T). Read with the it4 pulldown '
        'object for the bait overexpression of the titration baits. '
        'No differential enrichment.',
    'rapamycin_it7_500spd':
        'Rapamycin / autophagy time course: the 22-construct autophagy panel in HEK293F '
        'suspension, 10 plates (rapamycin or DMSO x 0.25, 0.5, 1, 2, 4 h), 958 of 960 wells, '
        '500 SPD. Read by Figure 5d-e and Supplementary Figures 6-7. The bait-vs-control '
        'eBayes contrasts are run inside the figure notebooks (matched per plate / '
        'timepoint), so the object carries no `varm`; two extra floor-only imputed layers '
        'are added below.',
}

RAPA_EXTRA = r'''
# ── Rapamycin-specific additions ──
# 1. obs columns the Figure 5 / Supp Fig 6-7 notebooks read: plate = the
#    treatment x timepoint label, plate_no = the physical plate number.
o = adata.obs
o['plate_no'] = o['plate'].astype(int)
o['plate'] = o['plate_label'].astype(str)
o['Gene'] = o['bait_gene'].astype(str)
o['well_row'] = o['row'].astype(str); o['well_col'] = o['col'].astype(int)
adata.obs = o

# 2. Per-plate, floor-only imputed layers (maxLFQ_floor, directLFQ_floor).
#    The standard two-regime scheme fills a protein seen in >=5% of samples from
#    its OWN downshifted distribution. Here each of the 12 bait genes is
#    overexpressed 20-28 log2 in its own 40 wells, which drags that protein's
#    mean so far up that its "downshifted" fill lands 2-7 log2 above the real
#    detection floor, suppressing its enrichment wherever it appears as a PREY in
#    another pulldown (e.g. MLST8 in the FKBP1A pulldown: log2FC 3.8 / FDR 0.089
#    -> 6.5 / FDR 0.0065 once the circularity is removed). These layers therefore
#    draw EVERY missing value from the plate's global low-abundance distribution
#    (sparse_frac=1.0), computed within each plate. A constant half-minimum fill
#    was tested and rejected: an all-imputed group has zero variance and the
#    moderated t-test explodes (421 false calls in a 2-v-2 null split vs 0 here).
from bm_utils.impute import gaussian_impute
plates = adata.obs['plate'].astype(str)
floors = {}
for src_layer, dst_layer in (('maxLFQ_log2', 'maxLFQ_floor'), ('directLFQ_log2', 'directLFQ_floor')):
    mat = pd.DataFrame(np.asarray(adata.layers[src_layer], dtype=float), index=adata.obs_names, columns=adata.var_names)
    out = mat.copy()
    for plate in sorted(plates.unique()):
        idx = plates[plates == plate].index
        out.loc[idx] = gaussian_impute(mat.loc[idx], GAUSS_WIDTH, GAUSS_DOWNSHIFT, GAUSS_SEED, sparse_frac=1.0).values
        v = mat.loc[idx].to_numpy(dtype=float); v = v[np.isfinite(v)]
        floors.setdefault(src_layer, {})[plate] = float(v.mean() - GAUSS_DOWNSHIFT * v.std(ddof=1))
    adata.layers[dst_layer] = out.to_numpy(dtype=np.float32)
    print(f'  added {dst_layer} (per-plate, sparse_frac=1.0)')
adata.uns['impute_floor_per_plate'] = floors['maxLFQ_log2']
adata.uns['impute_floor_per_plate_by_layer'] = floors

# 3. The Rapa_1h plate carries a uniform, bait-independent lift (DYNC1H1 +1.06
#    log2 in Rapa vs DMSO across every bait, MTOR +0.77) while the global median
#    is unchanged. Flagged rather than dropped; the figure code decides.
SUSPECT_PLATES = ['Rapa_1h']
adata.obs['is_suspect_plate'] = plates.isin(SUSPECT_PLATES).values
adata.uns['pipeline'] = {
    'dataset': CONDITION, 'cells': 'HEK293F suspension', 'gradient': '500 SPD',
    'input_ug_per_pulldown': 1000,
    'quantification': 'DIA-NN MaxLFQ + directLFQ (Proteotypic, Q.Value<0.01)',
    'standard_imputation': 'two-regime gaussian (sparse_frac=0.05), as Figures 2-4',
    'figure_imputation': 'maxLFQ_floor / directLFQ_floor: per-plate, sparse_frac=1.0',
    'suspect_plates': SUSPECT_PLATES,
}
for layer, d in floors.items():
    print(f'    per-plate floors, {layer:<16} {min(d.values()):6.2f} .. {max(d.values()):6.2f}')
'''.strip()

# Rapamycin: the MaxLFQ layer comes from DIA-NN's own protein-group matrix
# (report.pg_matrix.tsv, 1% protein-group FDR) instead of the unfiltered parquet
# pivot used for the other datasets. The Figure 5 analysis was developed and the
# manuscript numbers were derived on that protein-group universe (4,540 groups,
# 4,415 with directLFQ), and the per-plate floor imputation is sensitive to the
# sparse groups the parquet pivot adds (709 groups, median detection 4% of wells):
# they lower every plate's floor by ~0.15 log2 and move borderline calls. Keeping
# DIA-NN's matrix for this dataset keeps the published analysis exactly
# reproducible. directLFQ is computed from the precursors as everywhere else.
RAPA_BUILD = BUILD.replace(
    "maxlfq_log2 = bm_utils.load_maxlfq_matrix(PARQUET_PATH, mapped_runs)",
    "PG_MATRIX_PATH = ROOT / 'data' / 'parquet' / f'{CONDITION}_report.pg_matrix.tsv'\n"
    "maxlfq_log2 = bm_utils.load_pg_matrix(PG_MATRIX_PATH, mapped_runs)   # DIA-NN pg_matrix, 1% PG FDR (see generator)")
assert RAPA_BUILD != BUILD

NOTE = r'''
# ── Quantification-only dataset ──
# No bait-vs-background DE is run for this dataset (see the notebook header);
# the object carries the same 8 quantification layers and obs schema as the
# benchmarking datasets, minus the NbALFA-normalised layers where the anchor is
# absent (whole-proteome lysates contain no nanobody).
adata.uns['DE_design'] = 'none: quantification-only dataset'
'''.strip()


def build(cond):
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell(f'# Build (clean, single object) — {cond}\n\n{QUANT_ONLY[cond]}\n\n'
                          'Same quantification pipeline as the benchmarking datasets '
                          '(`build_consolidated_pipeline.py`). '
                          f'Output: `results/{cond}/adata_{cond}.h5ad`.'),
        new_markdown_cell('## Parameters'),
        new_code_cell(params_cell(cond)),
        new_code_cell(IMPORTS),
        new_markdown_cell('## Build quantification layers (full proteome)' + (' — MaxLFQ from DIA-NN\'s report.pg_matrix.tsv (1% protein-group FDR)' if cond == 'rapamycin_it7_500spd' else '')),
        new_code_cell(RAPA_BUILD if cond == 'rapamycin_it7_500spd' else BUILD),
        new_markdown_cell('## No differential enrichment for this dataset'),
        new_code_cell(NOTE),
        new_markdown_cell('## Harmonize obs schema'),
        new_code_cell(HARMONIZE),
        *([new_markdown_cell('## Rapamycin: figure-facing obs columns, floor-only layers, suspect plate'),
           new_code_cell(RAPA_EXTRA)] if cond == 'rapamycin_it7_500spd' else []),
        new_markdown_cell('## Save consolidated object'),
        new_code_cell(SAVE),
    ]
    nb.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}}
    path = PIPE / f'build_{cond}.ipynb'
    nbf.write(nb, str(path))
    print('wrote', path.relative_to(HERE.parent))


if __name__ == '__main__':
    for c in (sys.argv[1:] or list(QUANT_ONLY)):
        build(c)
