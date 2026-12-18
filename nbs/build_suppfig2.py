"""
Supplementary Figure 2 — cross-gradient reproducibility on the full
bait-prey set (supports main Fig 2 gradient comparison).
  a  all-pairs 500-vs-100 FC scatter (known interactors overlaid)
  b  Fisher z-test: Pearson R known vs all, 95% CI
293F 500 + 100 SPD consolidated objects. Output -> figures/suppfig2/
(panels + source_data/).
"""
import nbformat as nbf
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell
from pathlib import Path

HERE = Path(__file__).resolve().parent

SETUP = r'''
import sys
from pathlib import Path
import warnings; warnings.filterwarnings('ignore')
p = Path.cwd().resolve()
while p != p.parent and not (p / 'scripts' / 'bm_utils').exists():
    p = p.parent
PAPER = p; FIGURES = PAPER / 'figures'; RESULTS = PAPER / 'results'
_SCRIPTS = str(PAPER / 'scripts')
if _SCRIPTS not in sys.path: sys.path.insert(0, _SCRIPTS)
import bm_utils.style as S
from bm_utils.style import *
S.apply()
TEST_OUT = FIGURES   # figures live directly under PAPER/figures/
OUT = TEST_OUT / 'suppfig2'; SRC = OUT / 'source_data'
OUT.mkdir(parents=True, exist_ok=True); SRC.mkdir(parents=True, exist_ok=True)
print(f'OUT = {OUT}  | style FDR={FDR} LFC={LFC}')
'''.strip()

LOAD = r'''
import json
import anndata as ad
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, norm

COLOR_NS = '#D0D0D0'; COLOR_INTERACTOR = '#8B0000'

# Consolidated objects, subset to in_directlfq
a500 = ad.read_h5ad(RESULTS / '293F_500spd/adata_293F_500spd.h5ad')
a100 = ad.read_h5ad(RESULTS / '293F_100spd/adata_293F_100spd.h5ad')
a500 = a500[:, a500.var['in_directlfq']].copy()
a100 = a100[:, a100.var['in_directlfq']].copy()
ptg500 = dict(zip(a500.var.index, a500.var['gene']))
ptg100 = dict(zip(a100.var.index, a100.var['gene']))
from bm_utils import primary_groups
gtp500 = primary_groups(a500)
gtp100 = primary_groups(a100)
STRING_PHYS_MIN = 0.40   # STRING physical subnetwork
string = {k: {g for g, sc in v.items() if sc['score'] >= STRING_PHYS_MIN}
          for k, v in json.loads((PAPER / 'data/ref/string_physical_cache_293F.json').read_text()).items()}
cp     = json.loads((PAPER / 'data/ref/complex_portal_cache_293F.json').read_text())

def known_set(bait):
    return set(string.get(bait, [])) | set(cp.get(bait, []))

def per_bait_table(bait):
    if bait not in a500.varm['DE_log2FC'].columns or bait not in a100.varm['DE_log2FC'].columns:
        return pd.DataFrame()
    fc5 = a500.varm['DE_log2FC'][bait]; fc1 = a100.varm['DE_log2FC'][bait]
    known = known_set(bait); rows = []; seen = set()
    for pr, fc in fc5.items():
        g = ptg500.get(pr, '')
        if not g or g == bait or g in seen: continue
        seen.add(g); prot_100 = gtp100.get(g)
        rows.append(dict(gene=g, fc_500=float(fc) if np.isfinite(fc) else np.nan,
                         fc_100=float(fc1.get(prot_100, np.nan)) if prot_100 and np.isfinite(fc1.get(prot_100, np.nan)) else np.nan,
                         known=(g in known)))
    df = pd.DataFrame(rows); df['bait'] = bait
    return df

big = pd.concat([per_bait_table(b) for b in CURATED if not per_bait_table(b).empty], ignore_index=True)
all_pairs = big[big['fc_500'].notna() & big['fc_100'].notna()]
known_pairs = all_pairs[all_pairs['known']]
other_pairs = all_pairs[~all_pairs['known']]
print(f'all pairs={len(all_pairs):,}  known={len(known_pairs)}  other={len(other_pairs):,}')
'''.strip()

PANEL_A = r'''
# Panel a — all-pairs cross-gradient scatter (known interactors overlaid)
FIGSIZE = (4.14, 3.12)
fig_a, ax_a = plt.subplots(figsize=FIGSIZE)
fig_a.subplots_adjust(left=0.15, right=0.95, top=0.95, bottom=0.18)
ax_a.scatter(other_pairs['fc_500'], other_pairs['fc_100'], s=8, color=COLOR_NS, alpha=0.25,
             edgecolors='none', rasterized=True, zorder=1, label=f'other pairs (n = {len(other_pairs):,})')
ax_a.scatter(known_pairs['fc_500'], known_pairs['fc_100'], s=26, color=COLOR_INTERACTOR, alpha=0.7,
             edgecolors='none', rasterized=True, zorder=3, label=f'known interactors (n = {len(known_pairs)})')
lims = [min(all_pairs['fc_500'].min(), all_pairs['fc_100'].min()) - 0.5,
        max(all_pairs['fc_500'].max(), all_pairs['fc_100'].max()) + 0.5]
ax_a.plot(lims, lims, '--', color='#bbb', lw=0.8, zorder=0)
z = np.polyfit(known_pairs['fc_500'], known_pairs['fc_100'], 1)
xs = np.linspace(lims[0], lims[1], 100)
ax_a.plot(xs, np.poly1d(z)(xs), '-', color=COLOR_INTERACTOR, lw=2.0, alpha=0.85, zorder=2)
r_known, _ = pearsonr(known_pairs['fc_500'], known_pairs['fc_100'])
r_all, _ = pearsonr(all_pairs['fc_500'], all_pairs['fc_100'])
ax_a.text(0.04, 0.96, f'R$_{{\\mathrm{{known}}}}$ = {r_known:.2f}\nR$_{{\\mathrm{{all}}}}$    = {r_all:.2f}\nslope$_{{\\mathrm{{known}}}}$ = {z[0]:.2f}',
          transform=ax_a.transAxes, va='top', bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#ccc', alpha=0.9))
ax_a.set_xlabel('log$_2$ FC (500 SPD)'); ax_a.set_ylabel('log$_2$ FC (100 SPD)')
ax_a.legend(loc='lower right', frameon=False)
for ext in ('pdf', 'png', 'svg'):
    fig_a.savefig(OUT / f'suppfig2a_scatter.{ext}', dpi=600 if ext == 'png' else None, bbox_inches='tight', pad_inches=0.1)
plt.show()
print(f'Panel a: R_known={r_known:.2f} (n={len(known_pairs)}), R_all={r_all:.2f} (n={len(all_pairs):,})')
'''.strip()

PANEL_B = r'''
# Panel b — Fisher z-test (R known vs all) with 95% CI
FIGSIZE = (3.0, 2.8)
ANNOT_SIZE = 9
n_known, n_all = len(known_pairs), len(all_pairs)
def fisher_ci(r, n, alpha=0.05):
    zz = np.arctanh(r); se = 1/np.sqrt(n-3); zc = norm.ppf(1-alpha/2)
    return np.tanh(zz-zc*se), np.tanh(zz+zc*se)
ci_known = fisher_ci(r_known, n_known); ci_all = fisher_ci(r_all, n_all)
z_diff = (np.arctanh(r_known) - np.arctanh(r_all)) / np.sqrt(1/(n_known-3) + 1/(n_all-3))
log10_p = (np.log(2) + norm.logsf(abs(z_diff))) / np.log(10)
p_value = float(np.exp(log10_p * np.log(10)))
fig, ax = plt.subplots(figsize=FIGSIZE)
fig.subplots_adjust(left=0.20, right=0.95, top=0.88, bottom=0.22)
groups = ['Known\ninteractors', 'All pairs']; r_vals = [r_known, r_all]
cis = [ci_known, ci_all]; colors = [COLOR_INTERACTOR, COLOR_NS]; ns = [n_known, n_all]
x = np.arange(len(groups))
err_lo = [r-ci[0] for r, ci in zip(r_vals, cis)]; err_hi = [ci[1]-r for r, ci in zip(r_vals, cis)]
ax.bar(x, r_vals, yerr=[err_lo, err_hi], color=colors, edgecolor='#2C2C2A', linewidth=0.6, width=0.6,
       capsize=4, error_kw=dict(lw=1.0, color='#2C2C2A'))
for xi, r, n in zip(x, r_vals, ns):
    ax.text(xi, r+0.025, f'n = {n:,}', ha='center', va='bottom', fontsize=ANNOT_SIZE)
y_br = max(r_vals) + 0.13
ax.plot([0,0,1,1], [y_br-0.015, y_br, y_br, y_br-0.015], color='#2C2C2A', lw=0.8)
if log10_p < -300:
    p_label = f'p < 10$^{{{int(np.floor(log10_p))}}}$'
elif log10_p < -3:
    exp = int(np.floor(log10_p)); mant = 10 ** (log10_p - exp); p_label = f'p = {mant:.1f}×10$^{{{exp}}}$'
else:
    p_label = f'p = {p_value:.3g}'
ax.text(0.5, y_br+0.01, p_label, ha='center', va='bottom', fontsize=ANNOT_SIZE)
ax.set_xticks(x); ax.set_xticklabels(groups)
ax.set_ylabel('Pearson R\n(500 SPD vs 100 SPD)'); ax.set_ylim(0, 1.10); ax.set_yticks([0,0.25,0.5,0.75,1.0])
for ext in ('pdf', 'png', 'svg'):
    fig.savefig(OUT / f'suppfig2b_fisherz.{ext}', dpi=600 if ext == 'png' else None, bbox_inches='tight', pad_inches=0.1)
plt.show()
print(f'Panel b: R_known={r_known:.3f} {ci_known}, R_all={r_all:.3f} {ci_all}, z={z_diff:.2f}, log10p={log10_p:.1f}')
'''.strip()

BACKGROUND = r"""
# ── Shared computation for panels c-e ────────────────────────────────────────
# CRAPome / CompPASS / SAINT were built for spectral-count data from a few
# purifications, where most bait-prey cells are zero and a prey's absence has to
# be inferred. Here the background is MEASURED in every well, so a protein present
# throughout shows no enrichment in any single contrast and is removed by the test
# itself rather than by a post-hoc filter. Panel c shows how complete the matrix
# is; panel d is the CRAPome-style frequency view: with how many baits is each
# protein group called enriched.
CONTAM = {'keratin': r'^KRT\d', 'tubulin': r'^TUB[AB]', 'actin': r'^ACT[BG]',
          'ribosomal': r'^RP[LS]\d', 'HSP70/90': r'^HSP(A|90)',
          'EF1/EF2': r'^EEF\d', '14-3-3': r'^YWHA'}
C_500G, C_100G = '#5B5D8E', '#E8806A'
FREQ_CUTOFF = 0.10      # CompPASS-style "frequent flyer" cutoff: enriched with >10% of baits


def background_stats(ad, ptg):
    # per protein: % of wells quantified, number of baits enriched with (all baits
    # and curated baits only), plus the full hit matrix
    R = np.asarray(ad.layers['directLFQ_log2'], dtype=float)
    det = np.isfinite(R)
    pct = 100 * det.sum(axis=0) / R.shape[0]
    # the 100 SPD object also carries DE columns for the two control constructs (GFP,
    # untransfected); they are not baits and are excluded, so both gradients have 50 baits
    baits = [b for b in ad.varm['DE_log2FC'].columns if b not in ('GFP', 'none')]
    fc, fd = ad.varm['DE_log2FC'], ad.varm['DE_FDR']
    # Hits are the UNION of the moderated t-test and the Fisher detection test,
    # matching Figures 2-4, so "baits enriched with" means the same thing here.
    from bm_utils import fisher_detection_test
    fish = fisher_detection_test(ad, baits)
    sig = pd.DataFrame(
        {b: (((fd[b].to_numpy(dtype=np.float64) < FDR) & (fc[b].to_numpy() > LFC))
             | (fish[b]['significant'].reindex(ad.var_names).fillna(False).to_numpy()
                if b in fish else False))
         for b in baits}, index=ad.var_names)
    cur = [b for b in CURATED if b in baits]
    genes = pd.Series({p: ptg.get(p, '') for p in ad.var_names})
    return dict(pct=pct, n_baits=sig.sum(axis=1).to_numpy(), n_baits_cur=sig[cur].sum(axis=1).to_numpy(),
                baits=baits, curated=cur, genes=genes, sig=sig, completeness=100 * det.sum() / det.size)


BG = {'500 SPD': background_stats(a500, ptg500), '100 SPD': background_stats(a100, ptg100)}
det_pct, n_baits_enriched, BAITS_500, gene_s = (BG['500 SPD'][k] for k in ('pct', 'n_baits', 'baits', 'genes'))
det_pct_100, n_baits_100, BAITS_100, gene_s_100 = (BG['100 SPD'][k] for k in ('pct', 'n_baits', 'baits', 'genes'))
for _lab, _b in BG.items():
    _p, _n, _nc = _b['pct'], _b['n_baits'], _b['n_baits_cur']
    _cut = FREQ_CUTOFF * len(_b['baits'])
    print(f"{_lab}: {len(_p):,} protein groups | matrix {_b['completeness']:.1f}% complete | median completeness {np.median(_p):.0f}% | "
          f"{int((_p > 90).sum()):,} ({100 * (_p > 90).mean():.0f}%) in >90% of wells")
    print(f"   enriched with 0 baits: {int((_n == 0).sum()):,} | max baits per protein {int(_n.max())} of {len(_b['baits'])} | "
          f"above {FREQ_CUTOFF:.0%} of baits (> {_cut:.0f}): {int((_n > _cut).sum())} "
          f"({_b['genes'][_n > _cut].tolist()}) | curated {len(_b['curated'])} baits only: max {int(_nc.max())}")

# Contaminant families, all baits vs curated baits (500 SPD)
_rows = []
for _nm, _pat in CONTAM.items():
    _m = gene_s.str.match(_pat, na=False).to_numpy()
    if _m.any():
        _rows.append(dict(family=_nm, n_proteins=int(_m.sum()), median_completeness_pct=float(np.median(det_pct[_m])),
                          n_enriched_any_bait_all50=int((n_baits_enriched[_m] >= 1).sum()), max_baits_all50=int(n_baits_enriched[_m].max()),
                          n_enriched_any_bait_curated25=int((BG['500 SPD']['n_baits_cur'][_m] >= 1).sum()),
                          max_baits_curated25=int(BG['500 SPD']['n_baits_cur'][_m].max())))
contam_tbl = pd.DataFrame(_rows)
print('\nContaminant families, 500 SPD:'); print(contam_tbl.round(0).to_string(index=False))
# ── Per-hit table: what a CRAPome- or CompPASS-style filter would remove ──────
# How many hits would SAINT / CompPASS / CRAPome remove? Two
# filter logics are emulated on our own calls (bait self-hits excluded):
#   CRAPome-style  : drop a hit if its prey is DETECTED in more than t% of the
#                    background wells (all wells that are not this bait's).
#   CompPASS-style : drop a hit if its prey is called ENRICHED with more than
#                    FREQ_CUTOFF of all baits (cross-bait specificity).
# Known = STRING physical (>=0.40) or Complex Portal partner of the bait, as in panel a.
def hit_table(ad, bg, ptg):
    R = np.asarray(ad.layers['directLFQ_log2'], dtype=float); det = np.isfinite(R)
    well_bait = ad.obs['gene'].astype(str).values
    rows = []
    for b in bg['baits']:
        known = known_set(b)
        bgm = well_bait != b
        bg_pct = 100 * det[bgm].mean(axis=0)
        for i in np.where(bg['sig'][b].values)[0]:
            g = bg['genes'].iloc[i]
            if g == b:
                continue
            rows.append(dict(bait=b, prey=g, known=g in known, curated_bait=b in CURATED,
                             background_detection_pct=bg_pct[i], n_baits_enriched=int(bg['n_baits'][i])))
    return pd.DataFrame(rows)

HITS = {'500 SPD': hit_table(a500, BG['500 SPD'], ptg500), '100 SPD': hit_table(a100, BG['100 SPD'], ptg100)}
# One row per (bait, prey GENE), as Figures 2e / 3c count hits; protein-group
# duplicates of the same gene collapse to one.
for _lab in HITS:
    HITS[_lab] = (HITS[_lab].sort_values('background_detection_pct')
                  .drop_duplicates(['bait', 'prey']).reset_index(drop=True))
THRESH = np.arange(0, 101)


def per_bait_median_fraction(H):
    # Annotated fraction as in Fig 2e / 3c: per bait, share of its hits that are
    # annotated; then the median across baits. NaN if fewer than 5 baits have hits.
    f = H.groupby('bait')['known'].mean()
    return 100 * f.median() if len(f) >= 5 else np.nan


removal = []
for _lab, H_all in HITS.items():
    _nb = len(BG[_lab]['baits'])
    for _set, H in (('all baits', H_all), ('curated baits', H_all[H_all['curated_bait']])):
        base = per_bait_median_fraction(H)
        for t in THRESH:
            rm = H['background_detection_pct'] > t
            removal.append(dict(gradient=_lab, bait_set=_set, n_baits=H['bait'].nunique(),
                                filter='CRAPome-style: prey detected in >t% of control wells', threshold=t,
                                hits_total=len(H), hits_removed=int(rm.sum()), pct_hits_removed=100 * rm.mean(),
                                known_total=int(H['known'].sum()), known_removed=int(H.loc[rm, 'known'].sum()),
                                pct_known_removed=100 * H.loc[rm, 'known'].sum() / max(H['known'].sum(), 1),
                                annotated_fraction_unfiltered=base,
                                annotated_fraction_retained=per_bait_median_fraction(H[~rm])))
        for frac in (0.05, 0.10, 0.20):
            rm = H['n_baits_enriched'] > frac * _nb
            removal.append(dict(gradient=_lab, bait_set=_set, n_baits=H['bait'].nunique(),
                                filter='CompPASS-style: prey enriched with >t% of baits', threshold=100 * frac,
                                hits_total=len(H), hits_removed=int(rm.sum()), pct_hits_removed=100 * rm.mean(),
                                known_total=int(H['known'].sum()), known_removed=int(H.loc[rm, 'known'].sum()),
                                pct_known_removed=100 * H.loc[rm, 'known'].sum() / max(H['known'].sum(), 1),
                                annotated_fraction_unfiltered=base,
                                annotated_fraction_retained=per_bait_median_fraction(H[~rm])))
removal = pd.DataFrame(removal)


def _row(lab, bait_set, flt, t):
    r = removal[(removal.gradient == lab) & (removal.bait_set == bait_set)
                & removal['filter'].str.startswith(flt) & (removal.threshold == t)]
    return r.iloc[0]


for _set in ('all baits', 'curated baits'):
    for _lab in HITS:
        r0 = _row(_lab, _set, 'CRAPome', 0)
        print(f"\n{_lab}, {_set} ({int(r0.n_baits)}): {int(r0.hits_total):,} hits, {int(r0.known_total)} annotated; "
              f"median per-bait annotated fraction {r0.annotated_fraction_unfiltered:.0f}%")
        for t in (50, 90):
            r = _row(_lab, _set, 'CRAPome', t)
            print(f"   CRAPome-style >{t}%: removes {int(r.hits_removed):,} hits ({r.pct_hits_removed:.0f}%), "
                  f"{int(r.known_removed)} annotated ({r.pct_known_removed:.0f}%); annotated fraction after: {r.annotated_fraction_retained:.0f}%")
        r = _row(_lab, _set, 'CompPASS', 10)
        print(f"   CompPASS-style >10% of baits: removes {int(r.hits_removed)} hits ({r.pct_hits_removed:.1f}%), {int(r.known_removed)} annotated")

# which baits drive the ribosomal calls
_rib = gene_s.str.match(CONTAM['ribosomal'], na=False).to_numpy()
print('\nbaits enriching ribosomal proteins:', BG['500 SPD']['sig'][_rib].sum().sort_values(ascending=False).head(5).to_dict())
""".strip()

PANEL_C = r"""
# Panel d — completeness of the quantification matrix, cumulative, both gradients
FIGSIZE = (3.0, 2.8)
fig_c, ax_c = plt.subplots(figsize=FIGSIZE)
fig_c.subplots_adjust(left=0.20, right=0.97, top=0.97, bottom=0.18)
for _lab, _col in (('500 SPD', C_500G), ('100 SPD', C_100G)):
    _v = np.sort(BG[_lab]['pct']); _y = np.arange(1, len(_v) + 1) / len(_v)
    ax_c.step(_v, _y, where='post', color=_col, lw=1.8,
              label=f"{_lab}: {100 * (_v > 90).mean():.0f}% in >90% of wells")
ax_c.axvline(90, color='#999999', ls=(0, (4, 2)), lw=1.0, zorder=0)
ax_c.set_xlabel('Data completeness (% of wells)')
ax_c.set_ylabel('Fraction of protein groups')
ax_c.set_xlim(0, 100); ax_c.set_ylim(0, 1.0)
ax_c.legend(loc='upper left', frameon=False, fontsize=ANNOT_SIZE, handlelength=1.2)
for ext in ('pdf', 'png', 'svg'):
    fig_c.savefig(OUT / f'suppfig2d_completeness.{ext}', dpi=600 if ext == 'png' else None,
                  bbox_inches='tight', pad_inches=0.05)
plt.show()
print(f"Panel c: median completeness 500 SPD {np.median(det_pct):.0f}%, 100 SPD {np.median(det_pct_100):.0f}%; "
      f">90% of wells: {100 * (det_pct > 90).mean():.0f}% vs {100 * (det_pct_100 > 90).mean():.0f}%")
""".strip()

PANEL_D = r"""
from matplotlib.patches import Patch
# Panel e — hits removed by a CRAPome-style filter at three cutoffs, both
# gradients, each bar split into annotated interactors (dark) and other hits (light).
FIGSIZE = (3.0, 2.8)
CUTS = (50, 75, 90)
fig_d, ax_d = plt.subplots(figsize=FIGSIZE)
fig_d.subplots_adjust(left=0.20, right=0.97, top=0.97, bottom=0.18)
_x = np.arange(len(CUTS)); _w = 0.38
BAIT_SET = 'curated baits'   # the 25 CURATED baits, as in Figures 2-3; all-bait numbers are in the source data
for _i, (_lab, _col) in enumerate((('500 SPD', C_500G), ('100 SPD', C_100G))):
    H = HITS[_lab]; H = H[H['curated_bait']]; n = len(H)
    known = np.array([100 * ((H.background_detection_pct > c) & H.known).sum() / n for c in CUTS])
    other = np.array([100 * ((H.background_detection_pct > c) & ~H.known).sum() / n for c in CUTS])
    xs = _x + (_i - 0.5) * _w
    ax_d.bar(xs, other, _w, color=_col, alpha=0.45, lw=0)
    ax_d.bar(xs, known, _w, bottom=other, color=_col, lw=0)
    for xi, tot in zip(xs, other + known):
        ax_d.text(xi, tot + 1.5, f'{tot:.0f}%', ha='center', va='bottom', fontsize=ANNOT_SIZE, color=_col)
ax_d.set_xticks(_x); ax_d.set_xticklabels([f'>{c}%' for c in CUTS])
ax_d.set_xlabel('Prey detected in\n>x% of control wells')
ax_d.set_ylabel('Hits removed\n(CRAPome-style filter, %)')
ax_d.set_ylim(0, 100)
# colours = gradient, as in panel c; shade = which hits
ax_d.legend(handles=[Patch(facecolor='#555555', label='annotated interactors'),
                     Patch(facecolor='#555555', alpha=0.4, label='other hits')],
            frameon=False, fontsize=ANNOT_SIZE, loc='upper right', handlelength=1.2, labelspacing=0.3)
for ext in ('pdf', 'png', 'svg'):
    fig_d.savefig(OUT / f'suppfig2e_hits_removed_crapome.{ext}', dpi=600 if ext == 'png' else None,
                  bbox_inches='tight', pad_inches=0.05)
plt.show()
for _lab in HITS:
    r = removal[(removal.gradient == _lab) & (removal.bait_set == BAIT_SET)
                & removal['filter'].str.startswith('CRAPome') & removal.threshold.isin(CUTS)]
    print(_lab, BAIT_SET, '|', ' | '.join(f">{int(t)}%: {int(h):,} hits ({pc:.0f}%), {int(k)} annotated ({pk:.0f}%)"
                           for t, h, pc, k, pk in zip(r.threshold, r.hits_removed, r.pct_hits_removed, r.known_removed, r.pct_known_removed)))
""".strip()

PANEL_E = r"""
# Panel f — does the CRAPome-style filter improve the list? Annotated fraction
# of the RETAINED hits as a function of the cutoff; dashed = unfiltered value.
FIGSIZE = (3.0, 2.8)
fig_e, ax_e = plt.subplots(figsize=FIGSIZE)
fig_e.subplots_adjust(left=0.20, right=0.97, top=0.97, bottom=0.18)
# Same definition as Figures 2e / 3c: per-bait annotated fraction, median over the
# 25 curated baits; here computed on the hits that survive the filter in d.
for _lab, _col in (('500 SPD', C_500G), ('100 SPD', C_100G)):
    r = removal[(removal.gradient == _lab) & (removal.bait_set == BAIT_SET)
                & removal['filter'].str.startswith('CRAPome')
                & (removal.threshold >= 10) & (removal.threshold < 100)].sort_values('threshold')
    # below a 10% cutoff almost no hits survive and the per-bait medians are noise
    ax_e.plot(r.threshold, r.annotated_fraction_retained, color=_col, lw=1.8, label=_lab)
    ax_e.axhline(r.annotated_fraction_unfiltered.iloc[0], color=_col, ls=(0, (3, 1.5)), lw=1.2)
ax_e.set_xlabel('Prey detected in\n>x% of control wells')
ax_e.set_ylabel('Annotated fraction\nafter filtering (%)')
ax_e.set_xlim(10, 100); ax_e.set_ylim(0, 100)
ax_e.legend(frameon=False, fontsize=ANNOT_SIZE, loc='upper right', handlelength=1.6)
ax_e.text(0.98, 0.04, 'dashed: no filter', transform=ax_e.transAxes, ha='right', va='bottom',
          fontsize=ANNOT_SIZE - 1, color='#555555')
for ext in ('pdf', 'png', 'svg'):
    fig_e.savefig(OUT / f'suppfig2f_annotated_fraction_vs_filter.{ext}', dpi=600 if ext == 'png' else None,
                  bbox_inches='tight', pad_inches=0.05)
plt.show()
for _lab in HITS:
    f = lambda t: float(_row(_lab, BAIT_SET, 'CRAPome', t).annotated_fraction_retained)
    base = float(_row(_lab, BAIT_SET, 'CRAPome', 50).annotated_fraction_unfiltered)
    print(f"{_lab}, {BAIT_SET}: median annotated fraction unfiltered {base:.0f}% | after >90% {f(90):.0f}% | >50% {f(50):.0f}% | >20% {f(20):.0f}%")
""".strip()


PANEL_F = r"""
# Panel c — CompPASS-style view. Top: with how many baits is each quantified protein group
# called enriched (0 = never; hits = eBayes OR detection test as in panels d-f), both gradients.
# Dashed lines: the 10% "frequent flyer" cut-off (FREQ_CUTOFF x number of baits). Bottom: where
# the classic contaminant families fall on the same axis (500 SPD): one row per family, the
# number of protein groups at each count (cell shade = share of the family).
FIGSIZE = (3.0, 3.6)
freq_rows = []
fig_f, (ax_f, ax_g) = plt.subplots(2, 1, figsize=FIGSIZE, sharex=True, gridspec_kw={'height_ratios': [3, 2.2], 'hspace': 0.08})
fig_f.subplots_adjust(left=0.27, right=0.97, top=0.96, bottom=0.17)
xmax = int(max(BG[g]['n_baits'].max() for g in BG))
xs = np.arange(0, xmax + 1); w = 0.38
for k, (lab, col) in enumerate((('500 SPD', C_500G), ('100 SPD', C_100G))):
    n = BG[lab]['n_baits']; counts = np.array([int((n == x).sum()) for x in xs])
    ax_f.bar(xs + (k - 0.5) * w, counts, width=w, color=col, lw=0, label=lab)
    for x, c in zip(xs, counts):
        freq_rows.append(dict(gradient=lab, n_baits_total=len(BG[lab]['baits']), n_baits_enriched=int(x), n_protein_groups=int(c)))
    cut = FREQ_CUTOFF * len(BG[lab]['baits'])
    ax_f.axvline(cut, color=col, ls='--', lw=0.8)
    ax_g.axvline(cut, color=col, ls='--', lw=0.8)
ax_f.set_yscale('log'); ax_f.set_ylim(0.7, None)
ax_f.set_ylabel('Protein groups')
ax_f.legend(frameon=False, fontsize=ANNOT_SIZE - 1, loc='upper right', handlelength=1.0, bbox_to_anchor=(0.72, 1.0))
ax_f.spines['top'].set_visible(False); ax_f.spines['right'].set_visible(False)
# contaminant families at 500 SPD
FAMS = ['14-3-3', 'EF1/EF2', 'actin', 'tubulin', 'HSP70/90', 'keratin', 'ribosomal']
fam_rows = []
for yi, fam in enumerate(FAMS):
    m = gene_s.str.match(CONTAM[fam], na=False).to_numpy()
    if not m.any(): continue
    vals = n_baits_enriched[m]; tot = int(m.sum())
    for x in xs:
        c = int((vals == x).sum())
        if c:
            shade = 0.15 + 0.75 * c / tot            # cell darkness = share of the family at this count
            ax_g.add_patch(plt.Rectangle((x - 0.42, yi - 0.4), 0.84, 0.8, facecolor=str(1 - shade), edgecolor='white', lw=0.5))
            ax_g.text(x, yi, str(c), ha='center', va='center', fontsize=ANNOT_SIZE - 2, color='white' if shade > 0.5 else '#222222')
            fam_rows.append(dict(family=fam, n_baits_enriched=int(x), n_protein_groups=c, family_size=tot))
    ax_g.text(-0.55, yi, f'{fam} ({tot})', ha='right', va='center', fontsize=ANNOT_SIZE - 1.5)
ax_g.set_yticks([]); ax_g.set_ylim(-0.7, len(FAMS) - 0.3)
ax_g.set_xticks(xs); ax_g.set_xlim(-0.6, xmax + 0.6)
ax_g.set_xlabel('Baits a protein group\nis enriched with')
for sp in ('top', 'right', 'left'): ax_g.spines[sp].set_visible(False)
for ext in ('pdf', 'png', 'svg'):
    fig_f.savefig(OUT / f'suppfig2c_enrichment_frequency.{ext}', dpi=600 if ext == 'png' else None,
                  bbox_inches='tight', pad_inches=0.05)
plt.show()
freq_tbl = pd.DataFrame(freq_rows); fam_tbl = pd.DataFrame(fam_rows)
for lab in BG:
    n = BG[lab]['n_baits']; cut = FREQ_CUTOFF * len(BG[lab]['baits'])
    print(f"{lab}: {int((n == 0).sum()):,} never enriched, {int((n >= 1).sum()):,} enriched with >= 1 bait; max {int(n.max())} of {len(BG[lab]['baits'])}; "
          f"above 10% of baits (> {cut:.1f}): {int((n > cut).sum())} -> {BG[lab]['genes'][n > cut].tolist()}")
print(fam_tbl.pivot(index='family', columns='n_baits_enriched', values='n_protein_groups').fillna(0).astype(int).to_string())
""".strip()

SRCDATA = r'''
# ── Source data → figures/suppfig2/source_data/ ──
all_pairs[['bait', 'gene', 'fc_500', 'fc_100', 'known']].sort_values(['bait', 'gene']).to_csv(
    SRC / 'suppfig2A_all_pairs.csv', index=False)
suppB = pd.DataFrame([
    {'group': 'known interactors', 'n': n_known, 'pearson_R': r_known, 'ci95_lo': ci_known[0], 'ci95_hi': ci_known[1]},
    {'group': 'all detected pairs', 'n': n_all, 'pearson_R': r_all, 'ci95_lo': ci_all[0], 'ci95_hi': ci_all[1]},
    {'group': "two-sample Fisher z-test (known vs all)", 'n': np.nan, 'pearson_R': np.nan,
     'ci95_lo': np.nan, 'ci95_hi': np.nan, 'z_statistic': z_diff, 'log10_p': log10_p, 'p_value': p_value},
])
suppB.to_csv(SRC / 'suppfig2B_correlation_test.csv', index=False)
_fam = {}
for _nm, _pat in CONTAM.items():
    for _p in gene_s[gene_s.str.match(_pat, na=False)].index:
        _fam[_p] = _nm
pd.concat([
    pd.DataFrame({'gradient': '500 SPD', 'protein': a500.var_names,
                  'gene': [ptg500.get(p, '') for p in a500.var_names],
                  'pct_wells_quantified': det_pct, 'n_baits_enriched': n_baits_enriched,
                  'n_baits_enriched_curated': BG['500 SPD']['n_baits_cur'],
                  'contaminant_family': [_fam.get(p, '') for p in a500.var_names]}),
    pd.DataFrame({'gradient': '100 SPD', 'protein': a100.var_names,
                  'gene': [ptg100.get(p, '') for p in a100.var_names],
                  'pct_wells_quantified': det_pct_100, 'n_baits_enriched': n_baits_100,
                  'n_baits_enriched_curated': BG['100 SPD']['n_baits_cur'],
                  'contaminant_family': ''}),
]).to_csv(SRC / 'suppfig2CD_background.csv', index=False)
removal.to_csv(SRC / 'suppfig2EF_hits_removed_by_filters.csv', index=False)
_pb = []
for _lab, H in HITS.items():
    H = H[H['curated_bait']]
    for b, g in H.groupby('bait'):
        row = dict(gradient=_lab, bait=b, n_hits=len(g), annotated_fraction_unfiltered=100 * g['known'].mean())
        for c in (50, 75, 90):
            k = g[g['background_detection_pct'] <= c]
            row[f'n_hits_retained_gt{c}'] = len(k); row[f'annotated_fraction_retained_gt{c}'] = 100 * k['known'].mean() if len(k) else np.nan
        _pb.append(row)
pd.DataFrame(_pb).to_csv(SRC / 'suppfig2F_per_bait_annotated_fraction.csv', index=False)
pd.concat([H.assign(gradient=lab) for lab, H in HITS.items()]).to_csv(SRC / 'suppfig2E_hits_background_detection.csv', index=False)
contam_tbl.to_csv(SRC / 'suppfig2CD_contaminant_families_500spd.csv', index=False)
freq_tbl.to_csv(SRC / 'suppfig2C_enrichment_frequency.csv', index=False)
fam_tbl.to_csv(SRC / 'suppfig2C_contaminant_families_by_frequency.csv', index=False)
print('Source data written:')
for f in sorted(SRC.glob('*.csv')): print('  ', f.name)
'''.strip()


def build():
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell('# Supplementary Figure 2 — cross-gradient reproducibility on the full bait-prey set\n\n'
                          'Supports main Fig 2 (gradient comparison). **a** all-pairs 500-vs-100 FC scatter with known '
                          'interactors overlaid; **b** Fisher z-test of Pearson R (known vs all); **c** cumulative '
                          'data completeness per gradient; **d** how many hits a CRAPome-style detection-frequency '
                          'filter would remove at three cutoffs, split into annotated interactors and other hits; '
                          '**e** annotated fraction of the hits that survive such a filter, against the cutoff. '
                          'CompPASS-style cross-bait numbers and the contaminant-family table are in the source data. '
                          '293F 500+100 SPD consolidated objects. Output -> `figures/suppfig2/`.'),
        new_code_cell(SETUP),
        new_markdown_cell('## Load 293F 500 + 100 SPD, build per-pair table'), new_code_cell(LOAD),
        new_markdown_cell('## Panel a — all-pairs cross-gradient scatter'), new_code_cell(PANEL_A),
        new_markdown_cell('## Panel b — Fisher z-test'), new_code_cell(PANEL_B),
        new_markdown_cell('## Background-control panels (c-f) — shared computation'),
        new_code_cell(BACKGROUND),
        new_markdown_cell('## Panel c — enrichment frequency across baits (CompPASS-style view) and contaminant families'), new_code_cell(PANEL_F),
        new_markdown_cell('## Panel d — completeness of the quantification matrix (cumulative)'), new_code_cell(PANEL_C),
        new_markdown_cell('## Panel e — hits removed by a CRAPome-style filter'), new_code_cell(PANEL_D),
        new_markdown_cell('## Panel f — annotated fraction of the retained hits'), new_code_cell(PANEL_E),
        new_markdown_cell('## Source data'), new_code_cell(SRCDATA),
    ]
    nb.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}}
    nbf.write(nb, str(HERE / 'suppfig2.ipynb'))
    print('wrote suppfig2.ipynb')


if __name__ == '__main__':
    build()
