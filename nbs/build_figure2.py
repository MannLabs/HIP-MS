"""
Generate figure2.ipynb -- Figure 2, gradient comparison (HEK293F, 500 vs 100 SPD).

Panels: a cell schematic (static, figures/figure2/figure2A.pdf, not generated),
b fold-change scatter of the annotated bait-prey pairs at 500 vs 100 SPD with the
hit-overlap venn as inset, c abundance rank of every enriched pair by gradient
agreement, d hit composition (shared / 500-only / 100-only x annotated or not),
e per-bait annotated fraction at the two gradients (paired), f POLR2H volcanos at
both gradients. Hits are the union of the eBayes call (FDR, LFC) and the Fisher
detection test; the reference annotation is STRING (physical) + Complex Portal.
Reads results/293F_500spd/ and results/293F_100spd/.

Output -> figures/figure2/ (panels + source_data/).
"""
import nbformat as nbf
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell
from pathlib import Path

HERE = Path(__file__).resolve().parent

SETUP = r'''
# ── Setup ──
import sys
from pathlib import Path
import warnings; warnings.filterwarnings('ignore')
p = Path.cwd().resolve()
while p != p.parent and not (p / 'scripts' / 'bm_utils').exists():
    p = p.parent
PAPER   = p
FIGURES = PAPER / 'figures'
RESULTS = PAPER / 'results'
_SCRIPTS = str(PAPER / 'scripts')
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)
import bm_utils.style as S
from bm_utils.style import *
S.apply()
OUT = FIGURES / 'figure2'                 # per-figure folder: panels
SRC = OUT / 'source_data'
OUT.mkdir(parents=True, exist_ok=True); SRC.mkdir(parents=True, exist_ok=True)
print(f'PAPER={PAPER}\nOUT={OUT}\nstyle: FDR={FDR}, LFC={LFC}')
'''.strip()

LOAD = r'''
import json
import anndata as ad
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib_venn import venn2
from scipy.stats import pearsonr

C500 = '#5B5D8E'      # purple  (500 SPD)
C100 = '#E8806A'      # salmon  (100 SPD)
C500_LIGHT = '#A8B0CE'
C100_LIGHT = '#F0BFAB'
COLOR_SOL = '#5B5D8E'
COLOR_MEM = '#C48BB0'
COLOR_LIGHT = '#E8E0ED'

# Single consolidated objects (full proteome + all layers + DE varm in one file).
# Subset to in_directlfq, the protein universe of the differential enrichment.
a500 = ad.read_h5ad(RESULTS / '293F_500spd/adata_293F_500spd.h5ad')
a100 = ad.read_h5ad(RESULTS / '293F_100spd/adata_293F_100spd.h5ad')
a500 = a500[:, a500.var['in_directlfq']].copy()
a100 = a100[:, a100.var['in_directlfq']].copy()
ptg500 = dict(zip(a500.var.index, a500.var['gene']))
ptg100 = dict(zip(a100.var.index, a100.var['gene']))


from bm_utils import primary_groups, fisher_detection_test

gtp500 = primary_groups(a500)
gtp100 = primary_groups(a100)
PRIMARY_500 = set(gtp500.values())
PRIMARY_100 = set(gtp100.values())
_dup5 = len(ptg500) - len(gtp500); _dup1 = len(ptg100) - len(gtp100)
print(f'duplicate gene symbols resolved: {_dup5} extra groups at 500 SPD, {_dup1} at 100 SPD')

# STRING PHYSICAL subnetwork rather than the combined score, which reads as
# functional association rather than physical interaction.
STRING_PHYS_MIN = 0.40
string_phys = json.loads((PAPER / 'data/ref/string_physical_cache_293F.json').read_text())
cp     = json.loads((PAPER / 'data/ref/complex_portal_cache_293F.json').read_text())
membrane_acc = set(json.loads((PAPER / 'data/ref/uniprot_membrane_cache.json').read_text())['membrane_accessions'])


# ── Second test: detection ────────────────────────────────────────────────────
# eBayes asks "is this protein more abundant in the bait wells?". For a protein
# never seen in any control well that can only be answered by inventing the
# control values, so the fold change reflects the imputation constant rather than
# the enrichment. The Fisher detection test asks "is it detected more often in the
# bait wells?", which the observed data answers directly. Hits are the UNION.
FISHER_500 = fisher_detection_test(a500, list(a500.varm['DE_log2FC'].columns))
FISHER_100 = fisher_detection_test(a100, list(a100.varm['DE_log2FC'].columns))
print(f'Fisher detection test: {len(FISHER_500)} baits at 500 SPD, '
      f'{len(FISHER_100)} at 100 SPD')


def known_set(bait):
    """STRING physical-interaction partners (score >= 0.40) plus Complex Portal."""
    return ({g for g, sc in string_phys.get(bait, {}).items() if sc['score'] >= STRING_PHYS_MIN}
            | set(cp.get(bait, [])))


def per_bait_table(bait):
    if bait not in a500.varm['DE_log2FC'].columns or bait not in a100.varm['DE_log2FC'].columns:
        return pd.DataFrame()
    fc5 = a500.varm['DE_log2FC'][bait]; fd5 = a500.varm['DE_FDR'][bait]; p5 = a500.varm['DE_pvalue'][bait]
    fc1 = a100.varm['DE_log2FC'][bait]; fd1 = a100.varm['DE_FDR'][bait]; p1 = a100.varm['DE_pvalue'][bait]
    known = known_set(bait)
    # Number of bait wells in which each protein was actually quantified. The
    # stored DE results already blank the test for proteins quantified in fewer
    # than half of the bait wells (bm_utils.de.MIN_QUANTIFIED_FRACTION); the
    # counts are kept here so that the pair table can report it.
    _m5 = (a500.obs['gene'] == bait).values; _m1 = (a100.obs['gene'] == bait).values
    nobs5 = dict(zip(a500.var_names, np.isfinite(a500.layers['directLFQ_log2'][_m5, :]).sum(axis=0)))
    nobs1 = dict(zip(a100.var_names, np.isfinite(a100.layers['directLFQ_log2'][_m1, :]).sum(axis=0)))
    fs5 = FISHER_500.get(bait); fs1 = FISHER_100.get(bait)
    sig5 = fs5['significant'] if fs5 is not None else None
    sig1 = fs1['significant'] if fs1 is not None else None
    rows = []; seen = set()
    for pr, fc in fc5.items():
        g = ptg500.get(pr, '')
        if not g or g == bait or g in seen or pr not in PRIMARY_500:
            continue
        seen.add(g)
        prot_100 = gtp100.get(g)
        rows.append(dict(gene=g,
            fc_500=float(fc) if np.isfinite(fc) else np.nan,
            fdr_500=float(fd5.get(pr, np.nan)) if np.isfinite(fd5.get(pr, np.nan)) else np.nan,
            pvalue_500=float(p5.get(pr, np.nan)) if np.isfinite(p5.get(pr, np.nan)) else np.nan,
            fc_100=float(fc1.get(prot_100, np.nan)) if prot_100 and np.isfinite(fc1.get(prot_100, np.nan)) else np.nan,
            fdr_100=float(fd1.get(prot_100, np.nan)) if prot_100 and np.isfinite(fd1.get(prot_100, np.nan)) else np.nan,
            pvalue_100=float(p1.get(prot_100, np.nan)) if prot_100 and np.isfinite(p1.get(prot_100, np.nan)) else np.nan,
            fisher_500=bool(sig5.get(pr, False)) if sig5 is not None else False,
            fisher_100=bool(sig1.get(prot_100, False)) if (sig1 is not None and prot_100) else False,
            nobs_500=int(nobs5.get(pr, 0)), nobs_100=int(nobs1.get(prot_100, 0)) if prot_100 else 0,
            known=(g in known)))
    for pr, fc in fc1.items():
        g = ptg100.get(pr, '')
        if not g or g == bait or g in seen or pr not in PRIMARY_100:
            continue
        seen.add(g)
        rows.append(dict(gene=g, fc_500=np.nan, fdr_500=np.nan, pvalue_500=np.nan,
            fc_100=float(fc) if np.isfinite(fc) else np.nan,
            fdr_100=float(fd1.get(pr, np.nan)) if np.isfinite(fd1.get(pr, np.nan)) else np.nan,
            pvalue_100=float(p1.get(pr, np.nan)) if np.isfinite(p1.get(pr, np.nan)) else np.nan,
            fisher_500=False,
            fisher_100=bool(sig1.get(pr, False)) if sig1 is not None else False,
            nobs_500=0, nobs_100=int(nobs1.get(pr, 0)),
            known=(g in known)))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df['ebayes_500'] = (df['fc_500'] > LFC) & (df['fdr_500'] < FDR)
    df['ebayes_100'] = (df['fc_100'] > LFC) & (df['fdr_100'] < FDR)
    # union of the two tests: quantitative enrichment OR a detection pattern
    # ... and the protein must have been quantified in at least one bait well
    # (redundant with the pipeline rule above; kept as a guard).
    df['in_500'] = (df['ebayes_500'] | df['fisher_500']) & (df['nobs_500'] >= 1)
    df['in_100'] = (df['ebayes_100'] | df['fisher_100']) & (df['nobs_100'] >= 1)
    df['pi_500'] = np.where(df['in_500'], np.abs(df['fc_500']) * -np.log10(df['pvalue_500'].clip(lower=1e-300)), np.nan)
    df['pi_100'] = np.where(df['in_100'], np.abs(df['fc_100']) * -np.log10(df['pvalue_100'].clip(lower=1e-300)), np.nan)
    return df


all_rows = []
for bait in CURATED:
    df = per_bait_table(bait)
    if df.empty:
        continue
    df['bait'] = bait
    all_rows.append(df)
big = pd.concat(all_rows, ignore_index=True)
n_shared   = int((big['in_500'] & big['in_100']).sum())
n_500_only = int((big['in_500'] & ~big['in_100']).sum())
n_100_only = int((big['in_100'] & ~big['in_500']).sum())
print(f'Curated baits: {len(CURATED)}  |  shared={n_shared}  500only={n_500_only}  100only={n_100_only}')
_imp5 = int(((big['ebayes_500'] | big['fisher_500']) & (big['nobs_500'] == 0)).sum())
_imp1 = int(((big['ebayes_100'] | big['fisher_100']) & (big['nobs_100'] == 0)).sum())
print(f'calls dropped for lack of any quantified bait well: {_imp5} at 500 SPD, {_imp1} at 100 SPD')
'''.strip()

PANEL_B = r'''
# Panel b — FC scatter 500 vs 100 SPD (known interactor pairs)
FIGSIZE = (4.6, 4.2)
fig_a, ax_a = plt.subplots(figsize=FIGSIZE)
fig_a.subplots_adjust(left=0.16, right=0.95, top=0.93, bottom=0.14)
kp = big[(big['known']) & big['fc_500'].notna() & big['fc_100'].notna()]
ax_a.scatter(kp['fc_500'], kp['fc_100'], s=26, color=C500, alpha=0.45, edgecolors='none', rasterized=True)
lims = [min(kp['fc_500'].min(), kp['fc_100'].min()) - 0.5,
        max(kp['fc_500'].max(), kp['fc_100'].max()) + 0.5]
ax_a.plot(lims, lims, '--', color='#bbb', lw=0.8, zorder=0)
z = np.polyfit(kp['fc_500'], kp['fc_100'], 1)
xs = np.linspace(lims[0], lims[1], 100)
ax_a.plot(xs, np.poly1d(z)(xs), '-', color=C100, lw=2.0, alpha=0.85, zorder=1)
r_val, _ = pearsonr(kp['fc_500'], kp['fc_100'])
ax_a.text(0.04, 0.96, f'R = {r_val:.2f}\nn = {len(kp)} known pairs\nslope = {z[0]:.2f}',
          transform=ax_a.transAxes, va='top',
          bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#ccc', alpha=0.9))
ax_a.set_xlabel('log$_2$ FC (500 SPD)'); ax_a.set_ylabel('log$_2$ FC (100 SPD)')
for ext in ('pdf', 'png', 'svg'):
    fig_a.savefig(OUT / f'f2_b_scatter.{ext}', dpi=600, bbox_inches='tight', pad_inches=0.1)
plt.show()
print(f'Panel b: R={r_val:.2f}, n={len(kp)}')
'''.strip()

PANEL_B_INSET = r'''
# Panel b inset — DE bait-prey overlap venn (500 vs 100 SPD)
FIGSIZE = (1.5, 1.5)
fig_v, ax_v = plt.subplots(figsize=FIGSIZE)
v = venn2(subsets=(n_500_only, n_100_only, n_shared), set_labels=('500 SPD', '100 SPD'),
          set_colors=(C500, C100), alpha=0.55, ax=ax_v)
for rid in ['10', '01', '11']:
    pch = v.get_patch_by_id(rid)
    if pch: pch.set_edgecolor('white'); pch.set_linewidth(1.4)
if v.get_label_by_id('11'): v.get_label_by_id('11').set_color('white')
for sid, c in [('A', C500), ('B', C100)]:
    lbl = v.get_label_by_id(sid)
    if lbl: lbl.set_color(c)
for ext in ('pdf', 'png', 'svg'):
    fig_v.savefig(OUT / f'f2_b_inset_venn.{ext}', dpi=600, bbox_inches='tight', pad_inches=0.1)
plt.show()
print(f'Panel c venn: 500only={n_500_only}, 100only={n_100_only}, shared={n_shared}')
'''.strip()

PANEL_C_DATA = r'''
# Panel c (data) — abundance rank of every enriched pair, by gradient agreement
# x annotation. The histogram itself is drawn in the next cell.
COLOR_SHARED_K = '#3E4075'; COLOR_SHARED_U = '#7173A6'
COLOR_ONLY100_K = '#A8452F'; COLOR_ONLY100_U = '#E0907A'   # deepened so the 100-SPD-only series reads clearly under alpha
# Panel c is built from the same pair table `big` as panels b, d and e, so the
# four categories sum to exactly the Venn/composition counts. Abundance rank:
# mean directLFQ intensity in the bait's 100 SPD wells (the DE input layer);
# every hit has >= 1 quantified bait well, so every pair receives a rank.
X100 = a100.layers['directLFQ_log2']
rows = []
for gene in CURATED:
    sub = big[(big['bait'] == gene) & big['in_100']]
    if sub.empty:
        continue
    mask = (a100.obs['gene'] == gene).values
    if mask.sum() < 2:
        continue
    mean_int = np.nanmean(X100[mask, :], axis=0)
    obs = np.where(~np.isnan(mean_int))[0]
    order = np.argsort(-mean_int[obs]); rank = np.empty_like(obs); rank[order] = np.arange(len(obs))
    rank_pct = 100 * rank / max(len(obs) - 1, 1)
    p2r = dict(zip(a100.var_names[obs], rank_pct))
    # absolute rank as well: the percentile normalises away the fact that baits
    # differ in how many proteins were detected, which is exactly the depth
    # difference this panel is about.
    p2abs = dict(zip(a100.var_names[obs], rank + 1))
    for r in sub.itertuples():
        prot = gtp100.get(r.gene)
        rows.append({'bait': gene, 'gene': r.gene,
                     'rank_pct': p2r.get(prot, np.nan),
                     'rank_abs': int(p2abs.get(prot, 0)),
                     'shared': bool(r.in_500), 'known': bool(r.known)})
df_b = pd.DataFrame(rows)
def _cat(r):
    if r['shared'] and r['known']: return 'shared_known'
    if r['shared'] and not r['known']: return 'shared_unknown'
    if not r['shared'] and r['known']: return 'only100_known'
    return 'only100_unknown'
df_b['cat'] = df_b.apply(_cat, axis=1)

# `_hi` is the deepest rank seen; the histogram cell below uses it for the bins.
_hi = float(df_b['rank_abs'].max())
print('Panel c categories:'); print(df_b['cat'].value_counts().to_string())
assert df_b['rank_abs'].gt(0).all(), 'a hit without an abundance rank'
assert len(df_b) == int(big['in_100'].sum()), 'panel c must contain every 100 SPD hit'
'''.strip()

PANEL_C = r'''
from matplotlib.lines import Line2D
# Panel c — histogram of the categories built in the cell above, on a linear
# rank axis with fixed bins, showing the actual bait-prey pair counts.
FIGSIZE = (3.8, 3.8)
fig_ch, ax_ch = plt.subplots(figsize=FIGSIZE)
fig_ch.subplots_adjust(left=0.14, right=0.97, top=0.90, bottom=0.16)
# fixed-width bins of 300 ranks on a linear axis
BIN_W = 300
bins_c = np.arange(0, _hi + BIN_W, BIN_W)
# Shared drawn first, 100-SPD-only last so it sits on top and stays visible
# where the categories overlap; the legend order is set explicitly below.
_series = [('shared_known', COLOR_SHARED_K, 'shared annotated'),
           ('shared_unknown', COLOR_SHARED_U, 'shared not annotated'),
           ('only100_known', COLOR_ONLY100_K, '100 SPD only annotated'),
           ('only100_unknown', COLOR_ONLY100_U, '100 SPD only not annotated')]
_handles = {}
for cat, color, lbl in _series:
    vals = df_b.loc[df_b['cat'] == cat, 'rank_abs'].values
    vals = vals[vals > 0]
    if len(vals) < 5:
        continue
    _n, _b, _patches = ax_ch.hist(vals, bins=bins_c, color=color, alpha=0.5,
                                  edgecolor='none', zorder=1,
                                  label=f'{lbl}  (n={len(vals)})')
    # legend key as a point, matching the volcano panels
    _handles[cat] = Line2D([], [], marker='o', ls='', mfc=color,
                           mec='none', ms=6, alpha=0.85)
ax_ch.set_xlim(0, _hi * 1.02)
ax_ch.set_xlabel(f'Protein abundance rank')
ax_ch.set_ylabel('Bait–prey pairs')
# legend order: shared first, then 100-SPD-only (independent of draw order)
_order = ['shared_known', 'shared_unknown', 'only100_known', 'only100_unknown']
_lbl = {c: l for c, _, l in _series}
ax_ch.legend([_handles[c] for c in _order if c in _handles],
             [f'{_lbl[c]}  (n={int((df_b["cat"] == c).sum())})'
              for c in _order if c in _handles],
             fontsize=ANNOT_SIZE, frameon=False, loc='upper right',
             bbox_to_anchor=(1.02, 1.02), handlelength=1.4, borderaxespad=0.2)
ax_ch.spines['top'].set_visible(False); ax_ch.spines['right'].set_visible(False)
for ext in ('pdf', 'png', 'svg'):
    fig_ch.savefig(OUT / f'f2_c_hist.{ext}', dpi=600, bbox_inches='tight', pad_inches=0.1)
plt.show()
print('Panel c histogram counts per category:')
print(df_b['cat'].value_counts().to_string())
'''.strip()

PANEL_D = r'''
# Panel d — hit composition (shared / 500-only / 100-only x annotated/not)
C_NEUTRAL = '#888780'; C_NEUTRAL_LIGHT = '#C8C7BF'
FIGSIZE = (3.8, 3.8)
shared = big[big['in_500'] & big['in_100']]
only_500 = big[big['in_500'] & ~big['in_100']]
only_100 = big[~big['in_500'] & big['in_100']]
def _split(sub):
    nk = int(sub['known'].sum()); return nk, len(sub) - nk
k_sh, u_sh = _split(shared); k_o5, u_o5 = _split(only_500); k_o1, u_o1 = _split(only_100)
categories = ['Shared\n(both gradients)', '500 SPD only', '100 SPD only']
known_counts = [k_sh, k_o5, k_o1]; unknown_counts = [u_sh, u_o5, u_o1]
totals = [a + b for a, b in zip(known_counts, unknown_counts)]
known_colors = [C_NEUTRAL, C500, C100]; unknown_colors = [C_NEUTRAL_LIGHT, C500_LIGHT, C100_LIGHT]
fig_c, ax_c = plt.subplots(figsize=FIGSIZE)
fig_c.subplots_adjust(left=0.14, right=0.97, top=0.90, bottom=0.22)
x = np.arange(len(categories)); bar_w = 0.65
ax_c.bar(x, known_counts, bar_w, color=known_colors, edgecolor='#2C2C2A', linewidth=0.6)
ax_c.bar(x, unknown_counts, bar_w, bottom=known_counts, color=unknown_colors, edgecolor='#2C2C2A', linewidth=0.6)
y_top = max(totals)
for i, (k, u, tot) in enumerate(zip(known_counts, unknown_counts, totals)):
    if u > 0:
        ax_c.text(i, k + u / 2, f'{u}\n({100*u/tot:.0f}%)', ha='center', va='center', color='#2C2C2A')
    ax_c.text(i, tot + y_top * 0.03, f'n = {tot}', ha='center', va='bottom', fontweight='bold')
ax_c.set_xticks(x); ax_c.set_xticklabels(categories); ax_c.set_ylabel('Bait–prey pairs')
ax_c.set_ylim(0, max(totals) * 1.15)
leg = [mpatches.Patch(facecolor='#444', edgecolor='#2C2C2A', linewidth=0.5, label='annotated interactor'),
       mpatches.Patch(facecolor='#CCC', edgecolor='#2C2C2A', linewidth=0.5, label='not annotated')]
ax_c.legend(handles=leg, loc='upper right', frameon=False, handlelength=1.2, handletextpad=0.4)
for ext in ('pdf', 'png', 'svg'):
    fig_c.savefig(OUT / f'f2_d_composition.{ext}', dpi=600, bbox_inches='tight', pad_inches=0.1)
plt.show()
print(f'Panel e: shared n={totals[0]}, 500only n={totals[1]}, 100only n={totals[2]}')
'''.strip()

PANEL_E = r'''
# Panel e — per-bait annotated fraction, 500 vs 100 SPD (293F). Paired: one line per bait.
# Annotated fraction = fraction of a bait's enriched proteins that are STRING physical / CP
# interactors of the bait (bait excluded). Same definition as Fig 4b; here paired across gradients.
from scipy.stats import wilcoxon
FIGSIZE = (3.8, 3.8)   # square — matches panels c (histogram) and d (composition)
prows = []
for bait, sub in big.groupby('bait'):
    s5 = sub[sub['in_500']]; s1 = sub[sub['in_100']]
    prows.append(dict(bait=bait,
        annotated_fraction_500=100 * s5['known'].mean() if len(s5) else np.nan,
        annotated_fraction_100=100 * s1['known'].mean() if len(s1) else np.nan,
        n_sig_500=len(s5), n_sig_100=len(s1)))
prec_df = pd.DataFrame(prows)
paired = prec_df.dropna(subset=['annotated_fraction_500', 'annotated_fraction_100']).reset_index(drop=True)
a = paired['annotated_fraction_500'].values; b = paired['annotated_fraction_100'].values
mean5, mean1 = a.mean(), b.mean()
med5, med1 = np.median(a), np.median(b)
n_pair = len(paired); n_down = int((a > b).sum())
p_w = wilcoxon(a, b).pvalue
# stats reported here for the caption (only the mean value is drawn, below the x-axis)
print(f'Panel e annotated fraction (293F): n={n_pair}  mean 500={mean5:.0f}% 100={mean1:.0f}%  '
      f'median 500={med5:.0f}% 100={med1:.0f}%  down {n_down}/{n_pair}  p={p_w:.3f}')

fig_d, ax_d = plt.subplots(figsize=FIGSIZE)
fig_d.subplots_adjust(left=0.18, right=0.96, top=0.96, bottom=0.14)
for ai, bi in zip(a, b):                                   # one line per bait; colour by direction
    c = C500 if ai > bi else (C100 if bi > ai else '#9a9a9a')
    ax_d.plot([0, 1], [ai, bi], color=c, lw=1.2, alpha=0.40, zorder=2, solid_capstyle='round')
    ax_d.plot([0, 1], [ai, bi], 'o', color=c, ms=5.5, alpha=0.75, mew=0, zorder=3)
ax_d.plot([0, 1], [med5, med1], color='black', lw=2.4, zorder=5, solid_capstyle='round')   # median
ax_d.plot([0, 1], [med5, med1], 'o', color='black', ms=8, zorder=6)
ax_d.set_xticks([0, 1]); ax_d.set_xticklabels(['500\nSPD', '100\nSPD'])
ax_d.set_xlim(-0.4, 1.4); ax_d.set_ylim(0, 105)
ax_d.set_yticks([0, 25, 50, 75, 100])
ax_d.set_ylabel('Annotated fraction (%)')
ax_d.spines['top'].set_visible(False); ax_d.spines['right'].set_visible(False)
# median/mean values are NOT drawn (kept out of the panel); they print above for the caption
for ext in ('pdf', 'png', 'svg'):
    fig_d.savefig(OUT / f'f2_e_annotated_fraction.{ext}', dpi=600, bbox_inches='tight', pad_inches=0.1)
plt.show()
'''.strip()

PANEL_F = r'''
# Panel f — POLR2H paired volcanos, 500 vs 100 SPD
# The core polymerase is recovered at BOTH gradients (purple); depth additionally
# resolves peripheral and Pol III-specific subunits (red). Direct partners are
# Annotated interactors: STRING physical >= 0.40 + Complex Portal (see load cell).
from matplotlib.lines import Line2D

BAIT_F = 'POLR2H'
known_f = known_set(BAIT_F)   # same reference set as every other panel

jf = big[big.bait == BAIT_F].copy()
jf['known'] = [g in known_f for g in jf.gene]
hits_f = jf[jf.in_500 | jf.in_100]
SHARED_F = set(hits_f[(hits_f.in_500 & hits_f.in_100) & hits_f.known].gene)
# everything called enriched only at 100 SPD, whatever the reason it missed at
# 500 SPD (not detected, or detected but under the fold-change cutoff)
ONLY100_F = set(hits_f[(~hits_f.in_500 & hits_f.in_100) & hits_f.known].gene)
ALLK_F = SHARED_F | ONLY100_F

C_SH_F, C_ON_F, C_ENR_F = C500, COLOR_INTERACTOR, COLOR_UP
PT_F = 26
# DE_FDR is float32: some values underflow to exactly 0 and would plot at inf.
_nz = np.concatenate([jf[c].dropna().to_numpy(dtype=np.float64) for c in ('fdr_500', 'fdr_100')])
FDR_FLOOR_F = _nz[_nz > 0].min()


def _label_col_f(ax, annots, x_max, y_max, max_labels=26):
    """Right-hand label column with leader lines (matches figure 3a)."""
    if not annots:
        return
    labels = sorted(annots, key=lambda a: -a['y'])[:max_labels]
    anchor_x = x_max * 1.02
    y_spacing = y_max * (0.085 if len(labels) <= 10 else 0.95 / max(len(labels), 1))
    for k, a in enumerate(labels):
        ax.annotate(a['text'], xy=(a['x'], a['y']),
                    xytext=(anchor_x, y_max * 0.97 - k * y_spacing),
                    fontsize=7.5, color=a['color'], ha='left', va='center',
                    arrowprops=dict(arrowstyle='-', color=a['color'], lw=0.4,
                                    shrinkA=1, shrinkB=2), zorder=5,
                    bbox=dict(boxstyle='round,pad=0.06', fc='white', ec='none', alpha=0.8))


# Proteins called by the DETECTION test alone have no interpretable fold change
# (their control wells are all imputed), so they are NOT plotted — a volcano
# position would be meaningless. They are counted here and named in the figure
# legend instead, and the marker counts below exclude them so that every n in
# the key matches the number of points actually drawn.
def _fisher_only_f(bait, gtp, fisher, ebayes_col):
    fh = fisher.get(bait)
    if fh is None:
        return []
    out = []
    for _, r in jf.iterrows():
        p = gtp.get(r.gene)
        if p is None or p not in fh.index or r[ebayes_col]:
            continue
        if bool(fh.loc[p, 'significant']):
            out.append({'gene': r.gene, 'q': float(fh.loc[p, 'FDR']),
                        'known': r.gene in known_f})
    return out


FISHONLY_500 = _fisher_only_f(BAIT_F, gtp500, FISHER_500, 'ebayes_500')
FISHONLY_100 = _fisher_only_f(BAIT_F, gtp100, FISHER_100, 'ebayes_100')

# A gene called by the detection test alone in either gradient has no point in
# that panel, so it is held out of the marker counts and reported for the legend.
FISHONLY_ALL_F = {a['gene'] for a in FISHONLY_500} | {a['gene'] for a in FISHONLY_100}
SHARED_DRAWN_F = SHARED_F - FISHONLY_ALL_F
ONLY100_DRAWN_F = ONLY100_F - FISHONLY_ALL_F

_handles = [
    Line2D([], [], marker='o', ls='', mfc=C_SH_F, mec='white', ms=6,
           label=f'Annotated interactor, both gradients (n={len(SHARED_DRAWN_F)})'),
    Line2D([], [], marker='o', ls='', mfc=C_ON_F, mec='white', ms=6,
           label=f'Annotated interactor, 100 SPD only (n={len(ONLY100_DRAWN_F)})'),
]

FIGSIZE_F = (7.6, 3.9)
XMAX_F, YMAX_F = 8.2, 48
fig_f, axes_f = plt.subplots(1, 2, figsize=FIGSIZE_F, sharey=True)
for ax_f, grad_f, fcc, fdc, labset in (
        (axes_f[0], '500 SPD', 'fc_500', 'fdr_500', SHARED_F),
        (axes_f[1], '100 SPD', 'fc_100', 'fdr_100', ALLK_F)):
    d = jf.dropna(subset=[fcc, fdc]).copy()
    d['nl'] = -np.log10(d[fdc].to_numpy(dtype=np.float64).clip(min=FDR_FLOOR_F))
    d = d[d[fcc] >= -0.5]
    up = (d[fdc] < FDR) & (d[fcc] > LFC)
    inter = up & d.gene.isin(ALLK_F)
    ax_f.scatter(d.loc[~up, fcc], d.loc[~up, 'nl'], s=PT_F, c=COLOR_NS,
                 alpha=0.5, zorder=1, rasterized=True, linewidths=0)
    ax_f.scatter(d.loc[up & ~inter, fcc], d.loc[up & ~inter, 'nl'], s=PT_F, c=C_ENR_F,
                 alpha=0.9, zorder=2, rasterized=True, linewidths=0)
    for grp, col in ((SHARED_F, C_SH_F), (ONLY100_F, C_ON_F)):
        m = up & d.gene.isin(grp)
        if m.any():
            ax_f.scatter(d.loc[m, fcc], d.loc[m, 'nl'], s=PT_F * 1.8, c=col,
                         alpha=0.95, zorder=3, edgecolors='white', linewidths=0.6)
    ax_f.axhline(-np.log10(FDR), color='#999', ls='--', lw=0.5, zorder=0)
    ax_f.axvline(LFC, color='#999', ls='--', lw=0.5, zorder=0)
    sub = d[up & d.gene.isin(labset)]
    _label_col_f(ax_f, [{'x': r[fcc], 'y': r['nl'], 'text': r.gene,
                         'color': (C_ON_F if r.gene in ONLY100_F else C_SH_F)}
                        for _, r in sub.iterrows()], XMAX_F, YMAX_F)
    ax_f.set_title(grad_f, fontsize=11, fontweight='bold')
    ax_f.set_xlabel('log$_2$ FC')
    ax_f.set_xlim(-1, XMAX_F * 1.38)
    ax_f.spines['top'].set_visible(False); ax_f.spines['right'].set_visible(False)
axes_f[0].set_ylabel('$-$log$_{10}$(FDR)')
axes_f[0].set_ylim(-2, YMAX_F)
# The key is written to a SEPARATE file (f2_f_legend.*) so it can be placed
# freely in the composite — same pattern as f3_a_legend.
fig_f.subplots_adjust(left=0.08, right=0.99, top=0.90, bottom=0.135, wspace=0.10)
for ext in ('pdf', 'png', 'svg'):
    fig_f.savefig(OUT / f'f2_f_{BAIT_F.lower()}_volcanos.{ext}', dpi=600,
                  bbox_inches='tight', pad_inches=0.1)
plt.show()

# ── Standalone legend for panel f ──────────────────────────────────────
fig_fl = plt.figure(figsize=(2.9, 1.2))
ax_fl = fig_fl.add_axes([0, 0, 1, 1]); ax_fl.axis('off')
ax_fl.legend(handles=_handles, loc='center left', frameon=False,
             handlelength=1.0, handletextpad=0.5, labelspacing=0.5, borderpad=0.2)
for ext in ('pdf', 'png', 'svg'):
    fig_fl.savefig(OUT / f'f2_f_legend.{ext}', dpi=600 if ext == 'png' else None,
                   bbox_inches='tight', pad_inches=0.05)
plt.show()
print('Saved f2_f_legend.[pdf|png|svg]')
print(f'Panel f ({BAIT_F}): annotated interactors — both gradients {len(SHARED_F)}, '
      f'100 SPD only {len(ONLY100_F)}')
print(f'   drawn as points: both gradients {len(SHARED_DRAWN_F)}, '
      f'100 SPD only {len(ONLY100_DRAWN_F)}')
_fo_k = sorted(g for g in FISHONLY_ALL_F if g in known_f)
print(f'   FOR THE FIGURE LEGEND — called by the detection test, not plotted: '
      f'{len(FISHONLY_500)} at 500 SPD, {len(FISHONLY_100)} at 100 SPD; '
      f'annotated interactors among them: {_fo_k if _fo_k else "none"}')
'''.strip()

SRCDATA = r'''
# ── Source data → figures/figure2/source_data/ ──
kp[['bait', 'gene', 'fc_500', 'fc_100']].to_csv(SRC / 'figure2B_scatter.csv', index=False)
pd.DataFrame([{'set': '500_SPD_only', 'n': n_500_only},
              {'set': 'shared',       'n': n_shared},
              {'set': '100_SPD_only', 'n': n_100_only}]).to_csv(SRC / 'figure2B_venn.csv', index=False)
df_b[['bait', 'gene', 'rank_pct', 'rank_abs', 'shared', 'known', 'cat']].to_csv(SRC / 'figure2C_abundance_rank.csv', index=False)
pd.DataFrame({'category': [c.replace('\n', ' ') for c in categories],
              'known_interactor': known_counts, 'not_annotated': unknown_counts,
              'total': totals}).to_csv(SRC / 'figure2D_composition.csv', index=False)
prec_df.to_csv(SRC / 'figure2E_annotated_fraction.csv', index=False)
# Panel f — POLR2H paired volcanos
_cat = lambda g: ('both_gradients' if g in SHARED_F else
                  '100_SPD_only' if g in ONLY100_F else 'not_annotated')
_f = jf[jf.in_500 | jf.in_100][['bait', 'gene', 'fc_500', 'fdr_500', 'fc_100', 'fdr_100']].copy()
_f['category'] = [_cat(g) for g in _f.gene]
_f.to_csv(SRC / 'figure2F_polr2h_volcanos.csv', index=False)


print('Source data written:')
for f in sorted(SRC.glob('*.csv')): print('  ', f.name)
'''.strip()


def build():
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell('# Figure 2 — Gradient comparison (HEK293F, 500 vs 100 SPD)\n\nPanels: **a** cell schematic (static, `figure2A.pdf`, not generated here), **b** 500-vs-100 SPD fold-change scatter (venn inset), **c** abundance-rank histogram, **d** hit composition, **e** per-bait annotated fraction (500 vs 100 SPD), **f** POLR2H volcanos at both gradients. Output -> `figures/figure2/`.'),
        new_code_cell(SETUP),
        new_markdown_cell('## Load 293F 500 + 100 SPD DE results, build per-pair table `big`'), new_code_cell(LOAD),
        new_markdown_cell('## Panel b — FC scatter (500 vs 100 SPD)'), new_code_cell(PANEL_B),
        new_markdown_cell('## Panel b inset — DE overlap venn (saved as a separate file but composited as an inset of B)'), new_code_cell(PANEL_B_INSET),
        new_markdown_cell('## Panel c — data: abundance rank of every enriched bait–prey pair'), new_code_cell(PANEL_C_DATA),
        new_markdown_cell('## Panel c — histogram'), new_code_cell(PANEL_C),
        new_markdown_cell('## Panel d — hit composition'), new_code_cell(PANEL_D),
        new_markdown_cell('## Panel e — per-bait annotated fraction (500 vs 100 SPD, paired)'), new_code_cell(PANEL_E),
        new_markdown_cell('## Panel f — POLR2H paired volcanos (500 vs 100 SPD)'), new_code_cell(PANEL_F),
        new_markdown_cell('## Source data'), new_code_cell(SRCDATA),
    ]
    nb.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}}
    nbf.write(nb, str(HERE / 'figure2.ipynb'))
    print('wrote figure2.ipynb')


if __name__ == '__main__':
    build()
