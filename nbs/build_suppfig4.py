"""
Supplementary Figure 4 — sensitivity / cross-cell-line support for main Fig 4.
  a  protein groups per sample: 293F vs 293T at 500 and 100 SPD (violins)
  b  cross-cell-line FC scatter (293F vs 293T, 500 SPD), all bait-prey pairs with
     known interactors overlaid — analogous to Supp Fig 2a
  c  Fisher z-test: Pearson R known vs all (corrected baseline)
  d  EMC2 titration depth: input amount vs protein groups per sample (backs Fig 4a)
  e-h  multi-bait input titration (EMC2, PSMA3, INTS14 vs GFP,
     processed exactly as the Fig 4a titration): e complex members per input, f bait
     capture, g bait-derived peptides per input, h bait overexpression in the lysate
  i  bait peptides in the 500 SPD pulldown vs the 100 SPD whole-proteome lysate, 25
     curated baits, HEK293F (benchmarking plates)
  j  HIP-MS vs BioPlex 3.0 per-bait Venns (summary + per-bait grid; sub-labels added in Illustrator)
Reads consolidated objects from results/. Output -> figures/suppfig4/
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
TEST_OUT = FIGURES
OUT = TEST_OUT / 'suppfig4'; SRC = OUT / 'source_data'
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

# Cell-line colours (match main Fig 4)
C_293F = '#4A5D7C'; C_293F_LIGHT = '#B0BCD0'
C_293T = '#A6705C'; C_293T_LIGHT = '#DBC5B8'
COLOR_NS = '#D0D0D0'; COLOR_INTERACTOR = '#8B0000'

def _full(ds):
    return ad.read_h5ad(RESULTS / ds / f'adata_{ds}.h5ad')

# Panel a — protein groups / sample = non-NaN MaxLFQ on the FULL proteome (not in_directlfq)
DEPTH_ARMS = ['293F_500spd', '293F_100spd', '293T_500spd', '293T_100spd']
depth = {}
for ds in DEPTH_ARMS:
    X = np.asarray(_full(ds).layers['maxLFQ_log2']); depth[ds] = np.isfinite(X).sum(1)
for ds in DEPTH_ARMS:
    print(f'depth {ds}: median={int(np.median(depth[ds]))} (n={len(depth[ds])})')

# Panel b/c — cross-cell-line per-pair table (293F vs 293T, 500 SPD), gene-deduplicated
# (identical construction to Supp Fig 2, so n/R are directly comparable)
af = _full('293F_500spd'); af = af[:, af.var['in_directlfq']].copy()
at = _full('293T_500spd'); at = at[:, at.var['in_directlfq']].copy()
ptgf = dict(zip(af.var.index, af.var['gene']))
from bm_utils import primary_groups
gtpt = primary_groups(at)
sf = {k: {g for g, sc in v.items() if sc['score'] >= 0.40}
      for k, v in json.loads((PAPER / 'data/ref/string_physical_cache_293F.json').read_text()).items()}
cf = json.loads((PAPER / 'data/ref/complex_portal_cache_293F.json').read_text())
st = {k: {g for g, sc in v.items() if sc['score'] >= 0.40}
      for k, v in json.loads((PAPER / 'data/ref/string_physical_cache_293T.json').read_text()).items()}
ct = json.loads((PAPER / 'data/ref/complex_portal_cache_293T.json').read_text())

def known_set(bait):
    return set(sf.get(bait, [])) | set(cf.get(bait, [])) | set(st.get(bait, [])) | set(ct.get(bait, []))

def per_bait_table(bait):
    if bait not in af.varm['DE_log2FC'].columns or bait not in at.varm['DE_log2FC'].columns:
        return pd.DataFrame()
    known = known_set(bait)
    fcf = af.varm['DE_log2FC'][bait]; fct = at.varm['DE_log2FC'][bait]; rows = []; seen = set()
    for pr, f in fcf.items():
        g = ptgf.get(pr, '')
        if not g or g == bait or g in seen: continue
        seen.add(g); pt = gtpt.get(g)
        rows.append(dict(bait=bait, gene=g,
                         fc_293F=float(f) if np.isfinite(f) else np.nan,
                         fc_293T=float(fct.get(pt, np.nan)) if pt and np.isfinite(fct.get(pt, np.nan)) else np.nan,
                         known=(g in known)))
    return pd.DataFrame(rows)

big = pd.concat([per_bait_table(b) for b in CURATED if not per_bait_table(b).empty], ignore_index=True)
all_pairs = big[big['fc_293F'].notna() & big['fc_293T'].notna()]
known_pairs = all_pairs[all_pairs['known']]; other_pairs = all_pairs[~all_pairs['known']]
r_known, _ = pearsonr(known_pairs['fc_293F'], known_pairs['fc_293T'])
r_all, _ = pearsonr(all_pairs['fc_293F'], all_pairs['fc_293T'])
slope_known = np.polyfit(known_pairs['fc_293F'], known_pairs['fc_293T'], 1)[0]
print(f'cross-line pairs: all={len(all_pairs):,} (R={r_all:.2f})  known={len(known_pairs)} (R={r_known:.2f}, slope={slope_known:.2f})')

# Panel d — EMC2 titration depth (median protein groups / sample vs input µg)
titf = _full('293T_titration_500spd')
Xt = np.asarray(titf.layers['maxLFQ_log2'])
tit = pd.DataFrame({'ug': titf.obs['input_conc_ugmL'].values * 0.05, 'n': np.isfinite(Xt).sum(1)})
tit_med = tit[tit['ug'] > 0].groupby('ug')['n'].median().sort_index()   # drop the 0-µg blank (log axis)
print('titration depth medians:', {round(k, 4): int(v) for k, v in tit_med.items()})
'''.strip()

PANEL_A = r'''
# Panel a — protein groups / sample across cell lines and gradients
FIGSIZE = (2.85, 2.7)
positions = [1, 2, 3.5, 4.5]
arm_colors = [C_293F, C_293F_LIGHT, C_293T, C_293T_LIGHT]
data = [depth[a] for a in DEPTH_ARMS]
fig_a, ax_a = plt.subplots(figsize=FIGSIZE)
fig_a.subplots_adjust(left=0.29, right=0.97, top=0.86, bottom=0.31)
vp = ax_a.violinplot(data, positions=positions, widths=0.85, showextrema=False, showmedians=False)
for body, c in zip(vp['bodies'], arm_colors):
    body.set_facecolor(c); body.set_alpha(0.7); body.set_edgecolor('#2C2C2A'); body.set_linewidth(0.8)
ymax = max(np.max(d) for d in data)
for pos, vals in zip(positions, data):
    med = np.median(vals)
    ax_a.plot([pos - 0.2, pos + 0.2], [med, med], color='black', lw=1.4, zorder=4)
    ax_a.text(pos, np.max(vals) + ymax * 0.02, f'{int(med):,}', ha='center', va='bottom',
              color='#2C2C2A', fontsize=8, bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.85))
ax_a.set_xticks(positions); ax_a.set_xticklabels(['500\nSPD', '100\nSPD', '500\nSPD', '100\nSPD'])
ax_a.set_xlim(0.4, 5.1); ax_a.set_ylim(0, ymax * 1.12)
ax_a.set_ylabel('Protein groups / sample')
ax_a.spines['top'].set_visible(False); ax_a.spines['right'].set_visible(False)
tb = ax_a.get_xaxis_transform()
ax_a.plot([1, 2], [1.06, 1.06], transform=tb, color=C_293F, lw=1.2, clip_on=False)
ax_a.plot([3.5, 4.5], [1.06, 1.06], transform=tb, color=C_293T, lw=1.2, clip_on=False)
ax_a.text(1.5, 1.10, '293F', transform=tb, ha='center', va='bottom', color=C_293F, clip_on=False)
ax_a.text(4.0, 1.10, '293T', transform=tb, ha='center', va='bottom', color=C_293T, clip_on=False)
for ext in ('pdf', 'png', 'svg'):
    fig_a.savefig(OUT / f'suppfig4a_depth.{ext}', dpi=600 if ext == 'png' else None)
plt.show()
'''.strip()

PANEL_B = r'''
# Panel b — cross-cell-line all-pairs FC scatter (293F vs 293T, 500 SPD), known overlaid
FIGSIZE = (2.85, 2.7)
fig_b, ax_b = plt.subplots(figsize=FIGSIZE)
fig_b.subplots_adjust(left=0.29, right=0.97, top=0.86, bottom=0.31)
ax_b.scatter(other_pairs['fc_293F'], other_pairs['fc_293T'], s=8, color=COLOR_NS, alpha=0.25,
             edgecolors='none', rasterized=True, zorder=1, label=f'other pairs (n = {len(other_pairs):,})')
ax_b.scatter(known_pairs['fc_293F'], known_pairs['fc_293T'], s=26, color=COLOR_INTERACTOR, alpha=0.7,
             edgecolors='none', rasterized=True, zorder=3, label=f'known interactors (n = {len(known_pairs)})')
lims = [min(all_pairs['fc_293F'].min(), all_pairs['fc_293T'].min()) - 0.5,
        max(all_pairs['fc_293F'].max(), all_pairs['fc_293T'].max()) + 0.5]
ax_b.plot(lims, lims, '--', color='#bbb', lw=0.8, zorder=0)
xs = np.linspace(lims[0], lims[1], 100)
z = np.polyfit(known_pairs['fc_293F'], known_pairs['fc_293T'], 1)
ax_b.plot(xs, np.poly1d(z)(xs), '-', color=COLOR_INTERACTOR, lw=2.0, alpha=0.85, zorder=2)
ax_b.text(0.04, 0.96, f'R$_{{\\mathrm{{known}}}}$ = {r_known:.2f}\nR$_{{\\mathrm{{all}}}}$    = {r_all:.2f}\nslope$_{{\\mathrm{{known}}}}$ = {z[0]:.2f}',
          transform=ax_b.transAxes, va='top', bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#ccc', alpha=0.9))
ax_b.set_xlabel('log$_2$ FC (293F)'); ax_b.set_ylabel('log$_2$ FC (293T)')
ax_b.legend(loc='lower right', frameon=False, fontsize=ANNOT_SIZE - 1, handletextpad=0.3, borderaxespad=0.2)
for ext in ('pdf', 'png', 'svg'):
    fig_b.savefig(OUT / f'suppfig4b_scatter.{ext}', dpi=600 if ext == 'png' else None)
plt.show()
'''.strip()

PANEL_C = r'''
# Panel c — Fisher z-test (R known vs all) with 95% CI (corrected cross-line baseline)
FIGSIZE = (2.85, 2.7); ANNOT_SIZE = 9
n_known, n_all = len(known_pairs), len(all_pairs)
def fisher_ci(r, n, alpha=0.05):
    zz = np.arctanh(r); se = 1/np.sqrt(n-3); zc = norm.ppf(1-alpha/2)
    return np.tanh(zz-zc*se), np.tanh(zz+zc*se)
ci_known = fisher_ci(r_known, n_known); ci_all = fisher_ci(r_all, n_all)
z_diff = (np.arctanh(r_known) - np.arctanh(r_all)) / np.sqrt(1/(n_known-3) + 1/(n_all-3))
log10_p = (np.log(2) + norm.logsf(abs(z_diff))) / np.log(10)
p_value = float(np.exp(log10_p * np.log(10)))
fig_c, ax = plt.subplots(figsize=FIGSIZE)
fig_c.subplots_adjust(left=0.29, right=0.97, top=0.86, bottom=0.31)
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
ax.set_ylabel('Pearson R\n(293F vs 293T)'); ax.set_ylim(0, 1.10); ax.set_yticks([0,0.25,0.5,0.75,1.0])
for ext in ('pdf', 'png', 'svg'):
    fig_c.savefig(OUT / f'suppfig4c_fisherz.{ext}', dpi=600 if ext == 'png' else None)
plt.show()
print(f'Panel c: R_known={r_known:.3f} {ci_known}, R_all={r_all:.3f} {ci_all}, z={z_diff:.2f}, log10p={log10_p:.1f}')
'''.strip()

PANEL_D = r'''
# Panel d — EMC2 titration: protein groups / sample at each input amount (violins; backs main Fig 4a)
FIGSIZE = (2.85, 2.7)
levels = [u for u in sorted(tit['ug'].unique()) if u > 0]            # drop the 0-µg blank
data_d = [tit.loc[tit['ug'] == u, 'n'].values for u in levels]
positions = np.arange(1, len(levels) + 1)
fig_d, ax_d = plt.subplots(figsize=FIGSIZE)
fig_d.subplots_adjust(left=0.29, right=0.97, top=0.86, bottom=0.31)
vp = ax_d.violinplot(data_d, positions=positions, widths=0.8, showextrema=False, showmedians=False)
for body in vp['bodies']:
    body.set_facecolor(C_293T); body.set_alpha(0.6); body.set_edgecolor('#2C2C2A'); body.set_linewidth(0.7)
ymax = max(np.max(d) for d in data_d)
for pos, vals in zip(positions, data_d):
    med = np.median(vals)
    ax_d.plot([pos - 0.28, pos + 0.28], [med, med], color='black', lw=1.3, zorder=4)
# anchor the two endpoint medians quoted in the text (99 and 4,411)
for pos, vals in [(positions[0], data_d[0]), (positions[-1], data_d[-1])]:
    ax_d.text(pos, np.median(vals) + ymax * 0.02, f'{int(np.median(vals)):,}', ha='center', va='bottom', fontsize=8, color='#2C2C2A')
ax_d.set_xticks(positions); ax_d.set_xticklabels([f'{u:g}' for u in levels], rotation=45, ha='right')
ax_d.set_xlim(0.3, len(levels) + 0.7); ax_d.set_ylim(0, ymax * 1.10)
ax_d.set_xlabel('Input (µg)'); ax_d.set_ylabel('Protein groups / sample')
ax_d.spines['top'].set_visible(False); ax_d.spines['right'].set_visible(False)
for ext in ('pdf', 'png', 'svg'):
    fig_d.savefig(OUT / f'suppfig4d_titration_depth.{ext}', dpi=600 if ext == 'png' else None)
plt.show()
'''.strip()

TIT_LOAD = r'''
import json
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from bm_utils import primary_groups

DS = '293T_titration_it4_500spd'
WP_DS = '293T_titration_it4_whole_proteome_100spd'
BAITS = ['EMC2', 'PSMA3', 'INTS14']
BAIT_COLORS = {'EMC2': '#4A5D7C', 'PSMA3': '#A6705C', 'INTS14': '#5B9279'}

tit4 = ad.read_h5ad(RESULTS / DS / f'adata_{DS}.h5ad')
tit4 = tit4[:, tit4.var['in_directlfq']].copy()
gtp = primary_groups(tit4)
FC, FD = tit4.varm['DE_log2FC'], tit4.varm['DE_FDR']
def _conc(col): return float(col.split('@')[1].replace('ugmL', ''))
CONCS = sorted({_conc(c) for c in FC.columns}, reverse=True)
UG = [c * 0.05 for c in CONCS]                    # 50 uL of lysate at conc ug/mL
print(f'{DS}: {tit4.shape}, {len(CONCS)} inputs: {[f"{u:g}" for u in UG]} ug')
print(tit4.obs.groupby(['gene', 'input_ug']).size().unstack().fillna(0).astype(int).loc[BAITS + ['GFP']].to_string())

# Complexes as in Figure 3b (Complex Portal), bait excluded from the member list;
# EMC8 added to the EMC9 variant as in main Figure 4a.
cpx = {c['ac']: c for c in json.loads((PAPER / 'data/ref/complex_portal_per_complex.json').read_text())}
COMPLEX = {'EMC2': ('CPX-5881', 'EMC'), 'PSMA3': ('CPX-9063', '20S proteasome'), 'INTS14': ('CPX-6441', 'Integrator core')}
MEMBERS = {}
for b, (ac, _) in COMPLEX.items():
    m = sorted(set(cpx[ac]['members']) - {b})
    if b == 'EMC2' and 'EMC8' not in m: m.append('EMC8')
    MEMBERS[b] = m
for b in BAITS:
    print(f"{b}: {COMPLEX[b][1]} ({COMPLEX[b][0]}), {len(MEMBERS[b])} members, "
          f"{sum(g in gtp for g in MEMBERS[b])} quantified")

def curve(bait, gene):
    """log2 FC and significance of one gene across the inputs of one bait."""
    pg = gtp.get(gene)
    rows = []
    for c in CONCS:
        col = f'{bait}@{c:g}ugmL'
        if pg is None or col not in FC.columns:
            rows.append((c, np.nan, np.nan, False)); continue
        fc = float(FC.loc[pg, col]); fdr = float(FD.loc[pg, col])
        # filled = the paper's call (FDR < 0.05 AND log2 FC > 1.5); with six replicates and fully
        # imputed slabs at the lowest inputs, FDR alone marks near-zero fold changes
        rows.append((c, fc, fdr, bool(np.isfinite(fc) and fc > LFC and np.isfinite(fdr) and fdr < FDR)))
    return pd.DataFrame(rows, columns=['conc', 'log2FC', 'FDR', 'sig'])
'''.strip()

PANEL_E_TIT = r'''
# Panel e -- complex members per input, one panel per bait, main Figure 4a style
FIGSIZE = (3.7, 2.8)
PALETTE = ['#5B6E92', '#8B6B82', '#7D9682', '#95906A', '#5E848B', '#B59B6A', '#8E7CA8', '#A6614F', '#7C6B92',
           '#6B8E8E', '#A08A5C', '#7F6F9E', '#8E9B6B', '#9B6B7F']
curves = {}
for bait in BAITS:
    members = [g for g in MEMBERS[bait] if g in gtp]
    colors = {g: PALETTE[i % len(PALETTE)] for i, g in enumerate(members)}
    colors[bait] = COLOR_INTERACTOR
    fig, ax = plt.subplots(figsize=FIGSIZE)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.95, bottom=0.26)
    rows = []
    for g in members + [bait]:
        d = curve(bait, g); d.insert(0, 'gene', g); d.insert(0, 'bait', bait); rows.append(d)
        if d['log2FC'].isna().all(): continue
        is_bait = g == bait
        x = np.arange(len(CONCS)); y = d['log2FC'].values; ok = np.isfinite(y)
        ax.plot(x[ok], y[ok], '-', color=colors[g], lw=2.2 if is_bait else 1.4, zorder=4 if is_bait else 2)
        s = d['sig'].values & ok
        ax.plot(x[s], y[s], 'o', color=colors[g], ms=8 if is_bait else 6, mec='none', zorder=5 if is_bait else 4)
        ax.plot(x[ok & ~s], y[ok & ~s], 'o', color='white', mec=colors[g], mew=1.2, ms=4.5, zorder=3)
    curves[bait] = pd.concat(rows, ignore_index=True)
    ax.axhline(LFC, color='#aaa', ls='--', lw=0.6, zorder=1)
    ax.set_xticks(np.arange(len(UG))); ax.set_xticklabels([f'{u:g}' for u in UG], rotation=45, ha='right', fontsize=TICK_SIZE - 1)
    ax.set_xlabel('Input (µg)'); ax.set_ylabel('log$_2$ FC')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    savefig_all(fig, OUT, f'suppfig4e_{bait}', dpi_png=600, bbox_inches='tight', pad_inches=0.05)
    plt.show()
    # legend for this complex
    handles = [Line2D([0], [0], marker='o', color=colors[g], lw=2.2 if g == bait else 1.4, ms=6,
                      mfc=colors[g], mec='white', mew=0.8, label=g) for g in [bait] + members]
    fig_lg = plt.figure(figsize=(1.6, 0.22 * (len(members) + 2)))
    ax_lg = fig_lg.add_axes([0, 0, 1, 1]); ax_lg.axis('off')
    ax_lg.legend(handles=handles, frameon=False, loc='upper left', handlelength=1.5, handletextpad=0.5,
                 labelspacing=0.3, borderpad=0.2, fontsize=ANNOT_SIZE, title=COMPLEX[bait][1], title_fontsize=ANNOT_SIZE + 1)
    savefig_all(fig_lg, OUT, f'suppfig4e_legend_{bait}', dpi_png=600, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig_lg)
    n_sig = curves[bait][curves[bait].gene != bait].groupby('conc').sig.sum().reindex(CONCS)
    print(f'{bait}: members significant per input: ' + ', '.join(f'{u:g} ug {int(n)}/{len(members)}' for u, n in zip(UG, n_sig)))
'''.strip()

PANEL_F = r'''
# Panel f -- bait enrichment per input, three baits on one axis
FIGSIZE = (3.3, 2.8)
fig, ax = plt.subplots(figsize=FIGSIZE)
fig.subplots_adjust(left=0.15, right=0.97, top=0.95, bottom=0.26)
bait_rows = []
for bait in BAITS:
    d = curve(bait, bait); d.insert(0, 'bait', bait); bait_rows.append(d)
    x = np.arange(len(CONCS)); y = d['log2FC'].values; ok = np.isfinite(y); s = d['sig'].values & ok
    ax.plot(x[ok], y[ok], '-', color=BAIT_COLORS[bait], lw=2.0, label=bait, zorder=2)
    ax.plot(x[s], y[s], 'o', color=BAIT_COLORS[bait], ms=7, mec='none', zorder=4)
    ax.plot(x[ok & ~s], y[ok & ~s], 'o', color='white', mec=BAIT_COLORS[bait], mew=1.2, ms=4.5, zorder=3)
ax.axhline(LFC, color='#aaa', ls='--', lw=0.6, zorder=1)
ax.set_xticks(np.arange(len(UG))); ax.set_xticklabels([f'{u:g}' for u in UG], rotation=45, ha='right', fontsize=TICK_SIZE - 1)
ax.set_xlabel('Input (µg)'); ax.set_ylabel('Bait log$_2$ FC vs GFP')
ax.legend(frameon=False, fontsize=LEGEND_SIZE - 1, loc='lower left')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
savefig_all(fig, OUT, 'suppfig4f_bait_capture', dpi_png=600, bbox_inches='tight', pad_inches=0.05)
plt.show()
bait_fc = pd.concat(bait_rows, ignore_index=True)
for bait in BAITS:
    d = bait_fc[bait_fc.bait == bait]
    # capture limit: lowest input at which the bait is significant at that and the next-higher input
    sig = d['sig'].values; lim = None
    for i in range(len(sig) - 1, 0, -1):
        if sig[i] and sig[i - 1]: lim = UG[i]; break
    print(f'{bait}: bait capture limit {lim:g} ug' if lim else f'{bait}: no capture limit')
'''.strip()

PANEL_G = r'''
# Panel g -- bait-derived peptides per input. Unique stripped sequences per run from
# the DIA-NN report (precursor Q.Value <= 0.01 and PG.Q.Value <= 0.01), median and
# min-max over the six replicates; the bait gene in the GFP pulldowns dashed.
FIGSIZE = (3.3, 2.8)
import pyarrow.dataset as pds
PARQUET = PAPER / 'data' / 'parquet' / f'{DS}_report.parquet'
cols = ['Run', 'Genes', 'Stripped.Sequence', 'Q.Value', 'PG.Q.Value']
pep = pds.dataset(PARQUET).to_table(columns=cols, filter=pds.field('Genes').isin(BAITS)).to_pandas()
pep = pep[(pep['Q.Value'] <= 0.01) & (pep['PG.Q.Value'] <= 0.01)]
counts = pep.groupby(['Run', 'Genes'])['Stripped.Sequence'].nunique().rename('n_peptides').reset_index()
tobs = tit4.obs.reset_index().rename(columns={'index': 'Run'})[['Run', 'gene', 'input_conc_ugmL', 'replicate']]
tobs['input_ug'] = tobs['input_conc_ugmL'] * 0.05      # exact, matches CONCS / UG
grid = pd.MultiIndex.from_product([tobs['Run'], BAITS], names=['Run', 'Genes']).to_frame(index=False)
counts = grid.merge(counts, how='left').fillna({'n_peptides': 0}).merge(tobs, on='Run')
counts = counts[counts['gene'].isin(BAITS + ['GFP'])]
counts['pulldown'] = np.where(counts['gene'] == counts['Genes'], 'own', np.where(counts['gene'] == 'GFP', 'GFP', 'other'))
pep_tbl = counts[counts['pulldown'].isin(['own', 'GFP'])]

fig, ax = plt.subplots(figsize=FIGSIZE)
fig.subplots_adjust(left=0.15, right=0.97, top=0.95, bottom=0.26)
x = np.arange(len(UG))
for bait in BAITS:
    for kind, ls in (('own', '-'), ('GFP', '--')):
        g = pep_tbl[(pep_tbl.Genes == bait) & (pep_tbl.pulldown == kind)].groupby('input_conc_ugmL')['n_peptides']
        med = g.median().reindex(CONCS).values; lo = g.min().reindex(CONCS).values; hi = g.max().reindex(CONCS).values
        ax.plot(x, med, ls, color=BAIT_COLORS[bait], lw=2.0 if kind == 'own' else 1.2, marker='o' if kind == 'own' else None,
                ms=4, label=bait if kind == 'own' else None, zorder=3 if kind == 'own' else 2)
        if kind == 'own':
            ax.fill_between(x, lo, hi, color=BAIT_COLORS[bait], alpha=0.12, lw=0)
ax.set_xticks(x); ax.set_xticklabels([f'{u:g}' for u in UG], rotation=45, ha='right', fontsize=TICK_SIZE - 1)
ax.set_xlabel('Input (µg)'); ax.set_ylabel('Bait-derived peptides')
ax.legend(frameon=False, fontsize=LEGEND_SIZE - 1, loc='upper right')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
savefig_all(fig, OUT, 'suppfig4g_bait_peptides', dpi_png=600, bbox_inches='tight', pad_inches=0.05)
plt.show()
summary_pep = pep_tbl.groupby(['Genes', 'pulldown', 'input_conc_ugmL'])['n_peptides'].median().unstack('input_conc_ugmL')[CONCS]
summary_pep.columns = [f'{c * 0.05:g} ug' for c in CONCS]
print(summary_pep.to_string())
'''.strip()

PANEL_H = r'''
# Panel h -- overexpression of each bait in the whole-proteome lysate of its own
# dish relative to the GFP dish (directLFQ, raw layer; four replicate dishes each).
FIGSIZE = (2.6, 2.8)
WP = ad.read_h5ad(RESULTS / WP_DS / f'adata_{WP_DS}.h5ad')
WP = WP[:, WP.var['in_directlfq']].copy()
gtp_wp = primary_groups(WP, layer='directLFQ_log2')
X = pd.DataFrame(np.asarray(WP.layers['directLFQ_log2'], dtype=float), index=WP.obs_names, columns=WP.var_names)
ctrl = (WP.obs['gene'] == 'GFP').values
oe_rows = []
for bait in BAITS:
    pg = gtp_wp[bait]; own = (WP.obs['gene'] == bait).values
    v_own, v_ctrl = X.loc[own, pg], X.loc[ctrl, pg]
    oe_rows.append(dict(bait=bait, protein_group=pg, n_own=int(own.sum()), n_gfp=int(ctrl.sum()),
                        own_median_log2=v_own.median(), gfp_median_log2=v_ctrl.median(),
                        gfp_detected_frac=float(v_ctrl.notna().mean()),
                        overexpression_log2=v_own.median() - v_ctrl.median(),
                        fold=2 ** (v_own.median() - v_ctrl.median())))
oe = pd.DataFrame(oe_rows)
fig, ax = plt.subplots(figsize=FIGSIZE)
fig.subplots_adjust(left=0.28, right=0.97, top=0.95, bottom=0.26)
xs = np.arange(len(BAITS))
ax.bar(xs, oe['overexpression_log2'], width=0.65, color=[BAIT_COLORS[b] for b in BAITS], lw=0)
for xi, (_, r) in zip(xs, oe.iterrows()):
    ax.text(xi, r['overexpression_log2'] + 0.1, f"{r['fold']:.1f}×", ha='center', va='bottom', fontsize=ANNOT_SIZE)
ax.axhline(0, color='#2C2C2A', lw=0.8); ax.axhline(1, color='#999999', lw=0.8, ls=(0, (4, 2)))
ax.set_xticks(xs); ax.set_xticklabels(BAITS, rotation=45, ha='right')
ax.set_ylabel('Bait overexpression\n(log$_2$, lysate vs GFP dish)')
ax.set_ylim(min(0, oe['overexpression_log2'].min() - 0.3), oe['overexpression_log2'].max() + 0.8)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
savefig_all(fig, OUT, 'suppfig4h_overexpression', dpi_png=600, bbox_inches='tight', pad_inches=0.05)
plt.show()
print(oe[['bait', 'overexpression_log2', 'fold', 'gfp_detected_frac']].round(2).to_string(index=False))
'''.strip()

PANEL_I = r"""
# Panel i -- bait coverage in the pulldown vs in the whole-proteome lysate, 25 curated
# baits, HEK293F. Distinct stripped peptide sequences of the bait gene per run
# (precursor Q.Value <= 0.01 and PG.Q.Value <= 0.01, the panel g rule), median over
# the bait's own wells in the 500 SPD pulldown (y) and in the 100 SPD whole-proteome
# lysate of the same plates (x). Peptide count follows the bait's share of the ion
# current, not gradient length: after capture the bait is the dominant protein, in
# the lysate it is one of ~11,000. Control-well medians go to the source data.
FIGSIZE = (2.9, 2.8)
# OST4 (37 aa) has no tryptic peptide inside the library's length range and is never
# identified, in the pulldown or in the lysate; it is left out rather than drawn at 0/0.
NO_PEPTIDE = {'OST4'}
BAITS_I = [b for b in CURATED if b not in NO_PEPTIDE]
LABEL_I = {'PSMB5', 'POLR2H', 'EXOSC4', 'EMC2', 'COX5B', 'RBX1', 'MICU1', 'INTS14', 'BECN1', 'RAN'}
WPF = ad.read_h5ad(RESULTS / '293F_whole_proteome_100spd' / 'adata_293F_whole_proteome_100spd.h5ad', backed='r')

def bait_peptides(parquet, obs):
    t = pds.dataset(parquet).to_table(columns=['Run', 'Genes', 'Stripped.Sequence', 'Q.Value', 'PG.Q.Value'],
                                      filter=pds.field('Genes').isin(BAITS_I)).to_pandas()
    t = t[(t['Q.Value'] <= 0.01) & (t['PG.Q.Value'] <= 0.01)]
    c = t.groupby(['Run', 'Genes'])['Stripped.Sequence'].nunique().rename('n_peptides').reset_index()
    o = pd.DataFrame({'Run': obs.index.astype(str), 'well_gene': obs['gene'].astype(str).values,
                      'is_control': obs['is_control'].astype(bool).values})
    g = pd.MultiIndex.from_product([o['Run'], BAITS_I], names=['Run', 'Genes']).to_frame(index=False)
    c = g.merge(c, how='left').fillna({'n_peptides': 0}).merge(o, on='Run')
    c['kind'] = np.where(c['well_gene'] == c['Genes'], 'own',
                         np.where(c['is_control'], 'control', 'other'))
    return c[c['kind'] != 'other']

pep_pd = bait_peptides(PAPER / 'data' / 'parquet' / '293F_500spd_report.parquet', af.obs)
pep_wp = bait_peptides(PAPER / 'data' / 'parquet' / '293F_whole_proteome_100spd_report.parquet', WPF.obs)
def _med(c, kind): return c[c['kind'] == kind].groupby('Genes')['n_peptides'].median()
cov = pd.DataFrame({'bait': BAITS_I}).set_index('bait')
cov['pulldown_500spd_bait_wells'] = _med(pep_pd, 'own'); cov['pulldown_500spd_control_wells'] = _med(pep_pd, 'control')
cov['lysate_100spd_bait_wells'] = _med(pep_wp, 'own'); cov['lysate_100spd_control_wells'] = _med(pep_wp, 'control')
cov['n_bait_wells_pulldown'] = pep_pd[pep_pd.kind == 'own'].groupby('Genes').size()
cov['n_bait_wells_lysate'] = pep_wp[pep_wp.kind == 'own'].groupby('Genes').size()
cov = cov.reset_index()
d_i = cov['pulldown_500spd_bait_wells'] - cov['lysate_100spd_bait_wells']
print(f"pulldown > lysate: {(d_i > 0.5).sum()}, within 0.5: {(d_i.abs() <= 0.5).sum()}, lysate > pulldown: {(d_i < -0.5).sum()} of {len(cov)}")

from adjustText import adjust_text
fig, ax = plt.subplots(figsize=FIGSIZE)
fig.subplots_adjust(left=0.22, right=0.97, top=0.95, bottom=0.26)
lim = max(cov['pulldown_500spd_bait_wells'].max(), cov['lysate_100spd_bait_wells'].max()) * 1.12
ax.plot([0, lim], [0, lim], ls=(0, (4, 2)), color='#999999', lw=0.8, zorder=1)
ax.scatter(cov['lysate_100spd_bait_wells'], cov['pulldown_500spd_bait_wells'], s=22, color=COLOR_TARGET,
           edgecolors='white', lw=0.5, zorder=3)
texts = [ax.text(r.lysate_100spd_bait_wells, r.pulldown_500spd_bait_wells, r.bait, fontsize=ANNOT_SIZE - 1.5, color='#333333')
         for r in cov.itertuples() if r.bait in LABEL_I]
adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle='-', color='#AAAAAA', lw=0.4), expand=(1.3, 1.5))
ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect('equal')
ax.set_xlabel('Bait peptides, lysate\n(100 SPD)'); ax.set_ylabel('Bait peptides, pulldown\n(500 SPD)')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
savefig_all(fig, OUT, 'suppfig4i_bait_coverage', dpi_png=600, bbox_inches='tight', pad_inches=0.05)
plt.show()
print(cov.round(1).to_string(index=False))
""".strip()

PANEL_E = r"""
# Panel e — HIP-MS vs BioPlex 3.0 hit lists, per bait (HEK293T, the cell line BioPlex used).
# Comparison restricted to proteins observed in the corresponding BioPlex pulldown AND
# quantified by HIP-MS, so neither method is penalised for proteins the other could not
# measure. No annotation database is involved.
from matplotlib_venn import venn2, venn2_circles
from matplotlib.patches import Patch
from bm_utils import fisher_detection_test

# brighter, more separated versions of the Fig 4 cell-line pair, so the two
# methods stay distinguishable at low fill opacity
C_HIP_E, C_BP_E = '#3E6D9C', '#D0714A'
bpx = pd.read_csv(PAPER / 'data/ref/bioplex_293t_nofilter_ourbaits.tsv', sep='\t')
ptg_e = dict(zip(at.var_names, at.var['gene'].astype(str)))
F_E = fisher_detection_test(at, list(at.varm['DE_log2FC'].columns))
OURS_E = {g for g in ptg_e.values() if g}

rows_e = []
for b in at.varm['DE_log2FC'].columns:
    g = bpx[bpx.bait_symbol == b]
    if not len(g):
        continue
    uni = (set(g.symbol) & OURS_E) - {b}
    if len(uni) < 30:
        continue
    theirs = set(g[g.pInt >= 0.75].symbol) & uni
    fc = at.varm['DE_log2FC'][b]; fdr = at.varm['DE_FDR'][b].astype(np.float64)
    sig = (fdr < FDR) & (fc > LFC)
    fh = F_E.get(b)
    if fh is not None:
        sig = sig | fh['significant'].reindex(at.var_names).fillna(False)
    ours = {ptg_e.get(p, '') for p, f in zip(at.var_names, sig) if f} & uni
    if not (ours | theirs):
        continue
    rows_e.append(dict(bait=b, hip_only=len(ours - theirs), both=len(ours & theirs),
                       bioplex_only=len(theirs - ours), union=len(ours | theirs),
                       comparable=len(uni)))
e_df = pd.DataFrame(rows_e)
e_df['pct_shared'] = 100 * e_df.both / e_df.union
e_df = e_df.sort_values('pct_shared', ascending=False).reset_index(drop=True)

fo = (100 * e_df.hip_only / e_df.union).mean()
fs = (100 * e_df.both / e_df.union).mean()
ft = (100 * e_df.bioplex_only / e_df.union).mean()
kk = 100 / (fo + fs + ft); fo, fs, ft = fo*kk, fs*kk, ft*kk

# sized to sit inside a 9-inch supplementary page rather than overflow it
ncol = 7; cell = 1.25; nrow = int(np.ceil(len(e_df) / ncol))
summary_h = 1.9
fig_e = plt.figure(figsize=(cell*ncol, cell*nrow + summary_h))
gs = fig_e.add_gridspec(2, 1, height_ratios=[summary_h, cell*nrow], hspace=0.10,
                        left=0.015, right=0.985, top=0.975, bottom=0.012)
gi = gs[0].subgridspec(1, 3, width_ratios=[1, 1.15, 1])
ax = fig_e.add_subplot(gi[1])
vv = venn2(subsets=(fo, ft, fs), set_labels=('HIP-MS', 'BioPlex 3.0'), ax=ax,
           set_colors=(C_HIP_E, C_BP_E), alpha=0.55)
venn2_circles(subsets=(fo, ft, fs), ax=ax, lw=0.9, color='#444')
for key, val in (('10', fo), ('01', ft), ('11', fs)):
    lab = vv.get_label_by_id(key)
    if lab:
        lab.set_text(f'{val:.0f}%'); lab.set_fontsize(9)
for lab in (vv.set_labels or []):
    if lab:
        lab.set_fontsize(9); lab.set_fontweight('bold')
gii = gs[1].subgridspec(nrow, ncol, wspace=0.05, hspace=0.22)
for k, r in e_df.iterrows():
    axx = fig_e.add_subplot(gii[k // ncol, k % ncol])
    venn2(subsets=(r.hip_only, r.bioplex_only, r.both), set_labels=('', ''), ax=axx,
          set_colors=(C_HIP_E, C_BP_E), alpha=0.55)
    venn2_circles(subsets=(r.hip_only, r.bioplex_only, r.both), ax=axx, lw=0.7, color='#555')
    for x in axx.texts:
        x.set_fontsize(5.5)
    axx.set_title(r.bait, fontsize=6.5, fontweight='bold', pad=1.5)
for ext in ('pdf', 'png', 'svg'):
    fig_e.savefig(OUT / f'suppfig4j_bioplex_venn.{ext}', dpi=300 if ext == 'png' else None,
                  bbox_inches='tight', pad_inches=0.12)
plt.show()
print(f'Panel e: {len(e_df)} baits | mean per-bait {fo:.0f}% HIP-MS only / {fs:.0f}% shared / '
      f'{ft:.0f}% BioPlex only')
print(f'   {int((e_df.pct_shared > 50).sum())} baits share >50% of hits, '
      f'{int((e_df.both == 0).sum())} share none')
""".strip()

SRCDATA = r'''
e_df.to_csv(SRC / 'suppfig4J_bioplex_venn.csv', index=False)

# ── Source data → figures/suppfig4/source_data/ ──
pd.concat([pd.DataFrame({'arm': ds, 'protein_groups': depth[ds]}) for ds in DEPTH_ARMS],
          ignore_index=True).to_csv(SRC / 'suppfig4A_depth.csv', index=False)
all_pairs[['bait', 'gene', 'fc_293F', 'fc_293T', 'known']].sort_values(['bait', 'gene']).to_csv(
    SRC / 'suppfig4B_all_pairs.csv', index=False)
pd.DataFrame([
    {'group': 'known interactors', 'n': n_known, 'pearson_R': r_known, 'ci95_lo': ci_known[0], 'ci95_hi': ci_known[1]},
    {'group': 'all detected pairs', 'n': n_all, 'pearson_R': r_all, 'ci95_lo': ci_all[0], 'ci95_hi': ci_all[1]},
    {'group': 'two-sample Fisher z-test (known vs all)', 'n': float('nan'), 'pearson_R': float('nan'),
     'ci95_lo': float('nan'), 'ci95_hi': float('nan'), 'z_statistic': z_diff, 'log10_p': log10_p, 'p_value': p_value},
]).to_csv(SRC / 'suppfig4C_correlation_test.csv', index=False)
tit[tit['ug'] > 0].rename(columns={'ug': 'input_ug', 'n': 'protein_groups'}).sort_values('input_ug').to_csv(
    SRC / 'suppfig4D_titration_depth.csv', index=False)
allc = pd.concat(curves.values(), ignore_index=True); allc['input_ug'] = allc['conc'] * 0.05
allc['complex'] = allc['bait'].map(lambda b: COMPLEX[b][0])
allc[['bait', 'complex', 'gene', 'conc', 'input_ug', 'log2FC', 'FDR', 'sig']].to_csv(SRC / 'suppfig4E_complex_members_per_input.csv', index=False)
bf = bait_fc.copy(); bf['input_ug'] = bf['conc'] * 0.05
bf[['bait', 'conc', 'input_ug', 'log2FC', 'FDR', 'sig']].to_csv(SRC / 'suppfig4F_bait_capture.csv', index=False)
pep_tbl.rename(columns={'Genes': 'bait_gene', 'gene': 'pulldown_construct'}).to_csv(SRC / 'suppfig4G_bait_peptides_per_run.csv', index=False)
oe.to_csv(SRC / 'suppfig4H_bait_overexpression.csv', index=False)
cov.to_csv(SRC / 'suppfig4I_bait_coverage_pulldown_vs_lysate.csv', index=False)
pd.concat([pep_pd.assign(dataset='293F_500spd_pulldown'), pep_wp.assign(dataset='293F_whole_proteome_100spd')], ignore_index=True)\
  .rename(columns={'Genes': 'bait_gene'}).to_csv(SRC / 'suppfig4I_bait_peptides_per_run.csv', index=False)
print('Source data written:')
for f in sorted(SRC.glob('*.csv')): print('  ', f.name)
'''.strip()


def build():
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell('# Supplementary Figure 4 — sensitivity / cross-cell-line support for main Fig 4\n\n'
                          '**a** protein groups per sample (293F/293T × 500/100 SPD); **b** cross-cell-line FC scatter '
                          '(293F vs 293T, 500 SPD) with known interactors overlaid; **c** Fisher z-test of Pearson R '
                          '(known vs all, corrected baseline); **d** EMC2 titration depth (input vs protein groups, '
                          'backs Fig 4a). Output -> `figures/suppfig4/`.'),
        new_code_cell(SETUP),
        new_markdown_cell('## Load datasets; build depth, cross-line pair table, titration depth'), new_code_cell(LOAD),
        new_markdown_cell('## Panel a — protein groups per sample'), new_code_cell(PANEL_A),
        new_markdown_cell('## Panel b — cross-cell-line all-pairs FC scatter'), new_code_cell(PANEL_B),
        new_markdown_cell('## Panel c — Fisher z-test (corrected baseline)'), new_code_cell(PANEL_C),
        new_markdown_cell('## Panel d — titration depth'), new_code_cell(PANEL_D),
        new_markdown_cell('## Multi-bait input titration (it4): load objects and complex definitions'), new_code_cell(TIT_LOAD),
        new_markdown_cell('## Panel e — complex members per input, one panel per bait (Fig 4a style)'), new_code_cell(PANEL_E_TIT),
        new_markdown_cell('## Panel f — bait capture per input'), new_code_cell(PANEL_F),
        new_markdown_cell('## Panel g — bait-derived peptides per input'), new_code_cell(PANEL_G),
        new_markdown_cell('## Panel h — bait overexpression in the whole-proteome lysate'), new_code_cell(PANEL_H),
        new_markdown_cell('## Panel i — bait peptides: 500 SPD pulldown vs 100 SPD lysate (HEK293F, 25 curated baits)'), new_code_cell(PANEL_I),
        new_markdown_cell('## Panel j — HIP-MS vs BioPlex 3.0 per-bait Venns'), new_code_cell(PANEL_E),
        new_markdown_cell('## Source data'), new_code_cell(SRCDATA),
    ]
    nb.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}}
    nbf.write(nb, str(HERE / 'suppfig4.ipynb'))
    print('wrote suppfig4.ipynb')


if __name__ == '__main__':
    build()
