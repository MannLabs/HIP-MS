#!/usr/bin/env python3
"""Apply the bait-well quantification rule to the stored DE results.

    python3 scripts/apply_quantification_rule.py [dataset ...]

The pipeline notebooks (nbs/pipeline/build_*.ipynb) apply the rule at DE time through
bm_utils.de (MIN_QUANTIFIED_FRACTION). The objects in results/ were built before the
rule existed; this script brings them to the same state without re-running directLFQ:
for every DE contrast it blanks pvalue/FDR (and the `significant` flag) of proteins that
were quantified in fewer than half of the contrast's target wells in the raw directLFQ_log2
layer. log2FC is left untouched. The result is identical to a rebuild with the current
pipeline. Records the rule in adata.uns['DE_quantification_rule'].

Target wells per contrast column follow the builders' designs:
  benchmark (293F/293T x gradient)   column = bait            -> obs.gene == bait
  titrations                        column = bait@<conc>ugmL -> gene & input_conc_ugmL
  stable vs transient               column = bait|arm@<conc>ugmL
  TNF time course                   column = TNF_<t>min_vs_control -> stimulation_min & !is_control
  TNF plate vs bead (it9)           column = TNF_old|<format>  -> format & !is_control
"""
import re
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from bm_utils.de import MIN_QUANTIFIED_FRACTION, QUANT_LAYER, quantified_fraction  # noqa: E402

DATASETS = ['293F_500spd', '293F_100spd', '293T_500spd', '293T_100spd',
            '293T_titration_500spd', '293T_titration_it4_500spd', '293T_stable_vs_transient_500spd',
            'TNF_timecourse_100spd', 'TNF_plate_vs_bead_it9_noMBR_500spd']


def target_mask(a: ad.AnnData, col: str, ds: str) -> np.ndarray:
    o = a.obs
    if ds.startswith('TNF_timecourse'):
        t = int(re.search(r'TNF_(\d+)min', col).group(1))
        return ((o['stimulation_min'].astype(int) == t) & (~o['is_control'].astype(bool))).values
    if 'plate_vs_bead' in ds:
        fmt = col.split('|')[1]
        return ((o['format'].astype(str) == fmt) & (~o['is_control'].astype(bool))).values
    if 'stable_vs_transient' in ds:
        bait, rest = col.split('|'); arm, conc = rest.split('@')
        return ((o['gene'].astype(str) == bait) & (o['arm'].astype(str) == arm)
                & np.isclose(o['input_conc_ugmL'].astype(float), float(conc[:-4]))).values
    if 'titration' in ds:
        bait, conc = col.split('@')
        return ((o['gene'].astype(str) == bait) & np.isclose(o['input_conc_ugmL'].astype(float), float(conc[:-4]))).values
    return (o['gene'].astype(str) == col).values


def apply(ds: str) -> None:
    path = ROOT / 'results' / ds / f'adata_{ds}.h5ad'
    a = ad.read_h5ad(path)
    if a.uns.get('DE_quantification_rule', {}).get('min_fraction') == MIN_QUANTIFIED_FRACTION:
        print(f'{ds}: already applied'); return
    n_blank = {}
    for prefix in ('DE', 'DE_ttest'):
        if f'{prefix}_FDR' not in a.varm:
            continue
        fdr = a.varm[f'{prefix}_FDR'].copy(); pv = a.varm.get(f'{prefix}_pvalue'); pv = pv.copy() if pv is not None else None
        sig = a.varm.get(f'{prefix}_significant'); sig = sig.copy() if sig is not None else None
        for col in fdr.columns:
            m = target_mask(a, col, ds)
            assert m.sum() >= 2, f'{ds} {col}: no target wells'
            frac = quantified_fraction(a, m, QUANT_LAYER)
            fail = frac < MIN_QUANTIFIED_FRACTION
            was = np.isfinite(fdr[col].to_numpy(dtype=float))
            n_blank[(prefix, col)] = int((fail & was).sum())
            fdr.loc[fail, col] = np.nan
            if pv is not None: pv.loc[fail, col] = np.nan
            if sig is not None: sig.loc[fail, col] = False
        a.varm[f'{prefix}_FDR'] = fdr
        if pv is not None: a.varm[f'{prefix}_pvalue'] = pv
        if sig is not None: a.varm[f'{prefix}_significant'] = sig
    a.uns['DE_quantification_rule'] = {'min_fraction': MIN_QUANTIFIED_FRACTION, 'layer': QUANT_LAYER,
                                       'applied': '2026-10-30 scripts/apply_quantification_rule.py'}
    a.write_h5ad(path)
    tot = sum(v for (p, _), v in n_blank.items() if p == 'DE')
    print(f'{ds}: {len([c for (p, c) in n_blank if p == "DE"])} contrasts, {tot} eBayes results blanked')


if __name__ == '__main__':
    for ds in (sys.argv[1:] or DATASETS):
        apply(ds)
