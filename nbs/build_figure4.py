"""
Generate figure4.ipynb.

Panels: A EMC2 titration (293T 500), B precision + recall across the four arms
(293F/293T x 500/100 SPD), C cross-cell-line FC scatter, D complex completeness
293F vs 293T. Reads the consolidated single objects from results/ (subset to
in_directlfq). Precision is per-bait with the CORRECTED bait-excluded STRING+CP
denominator (median 60% for 293F 500, matching Fig 2/3). Recall is the per-complex
Complex-Portal subunit-recovery metric (the SAME 21 complexes as Fig 3 panel b), so
the two figures report the same number (293F 500 median = 60%); a STRING-denominator
recall would read far lower (~16%) and contradict Fig 3. All output -> figures/.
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
TEST_OUT = FIGURES   # figures live directly under PAPER/figures/
OUT = TEST_OUT / 'figure4'                 # per-figure folder: panels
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
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.stats import pearsonr

# Figure-4 cell-line colours
C_293F       = '#4A5D7C'   # dusky blue  (293F 500 SPD)
C_293F_LIGHT = '#B0BCD0'   # pale blue   (293F 100 SPD)
C_293T       = '#A6705C'   # dusty rose  (293T 500 SPD)
C_293T_LIGHT = '#DBC5B8'   # pale rose   (293T 100 SPD)
C_BAIT_EDGE  = '#6B1F18'
COLOR_LIGHT  = '#E8E0ED'

def _load_clean(ds):
    a = ad.read_h5ad(RESULTS / ds / f'adata_{ds}.h5ad')
    return a[:, a.var['in_directlfq']].copy()

de_f500 = _load_clean('293F_500spd')
de_f100 = _load_clean('293F_100spd')
de_t500 = _load_clean('293T_500spd')
de_t100 = _load_clean('293T_100spd')
de_tit  = _load_clean('293T_titration_500spd')

ptg_f    = dict(zip(de_f500.var.index, de_f500.var['gene']))
ptg_f100 = dict(zip(de_f100.var.index, de_f100.var['gene']))
ptg_t    = dict(zip(de_t500.var.index, de_t500.var['gene']))
ptg_t100 = dict(zip(de_t100.var.index, de_t100.var['gene']))
from bm_utils import primary_groups
gtp_f = primary_groups(de_f500)
gtp_t = primary_groups(de_t500)
ptg_tit = dict(zip(de_tit.var.index, de_tit.var['gene']))
gtp_tit = primary_groups(de_tit)

string_f = {k: {g for g, sc in v.items() if sc['score'] >= 0.40}
            for k, v in json.loads((PAPER / 'data/ref/string_physical_cache_293F.json').read_text()).items()}
string_t = {k: {g for g, sc in v.items() if sc['score'] >= 0.40}
            for k, v in json.loads((PAPER / 'data/ref/string_physical_cache_293T.json').read_text()).items()}
cp_f = json.loads((PAPER / 'data/ref/complex_portal_cache_293F.json').read_text())
cp_t = json.loads((PAPER / 'data/ref/complex_portal_cache_293T.json').read_text())

BAITS_F = list(CURATED)
BAITS_T = list(CURATED)   # the same gene symbols label the baits in both cell lines
print(f'Loaded 4 arms: 293F500 {de_f500.shape} | 293F100 {de_f100.shape} | 293T500 {de_t500.shape} | 293T100 {de_t100.shape} | titration {de_tit.shape}')
'''.strip()

PANEL_B = r'''
# Panel b — precision (per bait) + recall (per complex) across FOUR arms (293F/293T x 500/100 SPD).
# Precision: per bait, bait excluded from numerator AND denominator, known = STRING ∪ CP (Methods 2.7).
# Recall: per Complex Portal complex — the SAME 21 complexes as Fig 3 panel b — taking the union of
#   recovered subunits across the baits that target the complex / complex size. This reproduces Fig 3's
#   recovery metric exactly (293F 500 SPD median = 60%). A STRING-denominator per-bait recall would
#   instead read ~16% and appear to contradict Fig 3, so we report the matched metric here.
FIGSIZE = (5.04, 3.5)

# Hits are the UNION of the moderated t-test and a Fisher test on detection
# pattern, matching Figures 2 and 3. A protein never observed in a control well
# has no measurable background, so its fold change reflects the imputation
# constant rather than its enrichment; the detection test reads that evidence
# directly. Applied identically to all four arms.
from bm_utils import fisher_detection_test

_FISHER_CACHE = {}


def _fisher_for(adata_de):
    key = id(adata_de)
    if key not in _FISHER_CACHE:
        _FISHER_CACHE[key] = fisher_detection_test(
            adata_de, list(adata_de.varm['DE_log2FC'].columns))
    return _FISHER_CACHE[key]


def enriched_mask(adata_de, bait):
    """eBayes OR detection test, as a boolean Series indexed like var_names."""
    _fc = adata_de.varm['DE_log2FC'][bait]; _fdr = adata_de.varm['DE_FDR'][bait]
    sig = (_fc > LFC) & (_fdr < FDR)
    fh = _fisher_for(adata_de).get(bait)
    if fh is not None:
        sig = sig | fh['significant'].reindex(sig.index).fillna(False)
    return sig


def precision(adata_de, baits_arm, ptg_map, string_dict, cp_dict):
    out = []
    for b in baits_arm:
        if b not in adata_de.varm['DE_log2FC'].columns:
            continue
        known = set(string_dict.get(b, [])) | set(cp_dict.get(b, []))
        if not known:
            continue
        sig = enriched_mask(adata_de, b)
        sig_genes = {ptg_map.get(p, '') for p in sig.index[sig] if ptg_map.get(p, '')} - {b}
        if len(sig_genes) > 0:
            out.append(100.0 * len(sig_genes & known) / len(sig_genes))
    return np.array(out)

# Recall = Complex-Portal subunit recovery per complex (identical to Fig 3 panel b), read from its source data.
_recov_cdf = pd.read_csv(PAPER / 'figures/figure3/source_data/figure3B_recovery.csv')
def complex_recall(adata_de, ptg_map):
    out = []
    for _, r in _recov_cdf.iterrows():
        members = set(m.strip() for m in r['all_subunits'].split(','))
        baits = [b.strip() for b in r['baits'].split(',')]
        union = set()
        for b in baits:
            if b not in adata_de.varm['DE_log2FC'].columns:
                continue
            sig = enriched_mask(adata_de, b)
            sig_genes = {ptg_map.get(p, '') for p in sig.index[sig] if ptg_map.get(p, '')}
            union |= (members & sig_genes)
        out.append(100.0 * len(union) / len(members))
    return np.array(out)

prec_f500 = precision(de_f500, BAITS_F, ptg_f,    string_f, cp_f)
prec_f100 = precision(de_f100, BAITS_F, ptg_f100, string_f, cp_f)
prec_t500 = precision(de_t500, BAITS_T, ptg_t,    string_t, cp_t)
prec_t100 = precision(de_t100, BAITS_T, ptg_t100, string_t, cp_t)
rec_f500 = complex_recall(de_f500, ptg_f)
rec_f100 = complex_recall(de_f100, ptg_f100)
rec_t500 = complex_recall(de_t500, ptg_t)
rec_t100 = complex_recall(de_t100, ptg_t100)
for tag, p, r in [('293F 500 SPD', prec_f500, rec_f500), ('293F 100 SPD', prec_f100, rec_f100),
                  ('293T 500 SPD', prec_t500, rec_t500), ('293T 100 SPD', prec_t100, rec_t100)]:
    print(f'{tag}: n_bait={len(p):2d} median precision={np.median(p):5.1f}%  |  '
          f'n_cplx={len(r):2d} median recall={np.median(r):5.1f}%')

positions = [1, 2, 3.5, 4.5]
arm_colors = [C_293F, C_293F_LIGHT, C_293T, C_293T_LIGHT]
xlabels = ['500\nSPD', '100\nSPD', '500\nSPD', '100\nSPD']

def _violin(ax, data, ylabel):
    YMAX = 100   # both metrics are percentages with the same 0–100 scale
    vp = ax.violinplot(data, positions=positions, widths=0.85, showextrema=False, showmedians=False)
    for body, c in zip(vp['bodies'], arm_colors):
        body.set_facecolor(c); body.set_alpha(0.65); body.set_edgecolor('#2C2C2A'); body.set_linewidth(0.8)
    rng = np.random.RandomState(7)
    for pos, vals in zip(positions, data):
        med = np.median(vals)
        ax.plot([pos-0.18, pos+0.18], [med, med], color='black', lw=1.4, zorder=4)
        ax.scatter(rng.normal(pos, 0.06, size=len(vals)), vals, s=14, color='#2C2C2A', alpha=0.55, lw=0, zorder=3)
        ax.text(pos, min(np.max(vals) + 2.5, YMAX + 2.5), f'{med:.0f}%', ha='center', va='bottom',
                color='#2C2C2A', bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))
    ax.set_ylim(0, YMAX + 8); ax.set_xlim(0.4, 5.1)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks(positions); ax.set_xticklabels(xlabels)
    ax.set_ylabel(ylabel)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    # Cell-line brackets floated ABOVE the axes (x = data coords, y = axes fraction) so they never
    # overlap the violins or the per-arm median labels.
    tb = ax.get_xaxis_transform()
    ax.plot([1, 2],     [1.06, 1.06], transform=tb, color=C_293F, lw=1.2, clip_on=False)
    ax.plot([3.5, 4.5], [1.06, 1.06], transform=tb, color=C_293T, lw=1.2, clip_on=False)
    ax.text(1.5, 1.10, '293F', transform=tb, ha='center', va='bottom', color=C_293F, clip_on=False)
    ax.text(4.0, 1.10, '293T', transform=tb, ha='center', va='bottom', color=C_293T, clip_on=False)

fig_b, axes_b = plt.subplots(1, 2, figsize=FIGSIZE)
_violin(axes_b[0], [prec_f500, prec_f100, prec_t500, prec_t100], 'Annotated fraction (%)')
_violin(axes_b[1], [rec_f500,  rec_f100,  rec_t500,  rec_t100],  'Subunits recovered (%)')
fig_b.tight_layout()
for ext in ('pdf','png','svg'):
    fig_b.savefig(OUT / f'f4_b_precision_recall.{ext}', dpi=300 if ext=='png' else None, bbox_inches='tight', pad_inches=0.12)
plt.show()
'''.strip()

PANEL_A = r'''
# Panel a — EMC2 input titration (293T, 500 SPD)
FIGSIZE = (5.04, 3.5)
cdf_emc = pd.read_csv(PAPER / 'figures/figure3/source_data/figure3B_recovery.csv')
emc_row = cdf_emc[cdf_emc['short_name'] == 'EMC'].iloc[0]
EMC_SUBUNITS = [m.strip() for m in emc_row['all_subunits'].split(',')]
if 'EMC8' not in EMC_SUBUNITS:
    EMC_SUBUNITS.append('EMC8')   # paralog (EMC8 variant of the EMC, CPX-5848); shown for completeness
emc_colors = {'EMC1':'#5B6E92','EMC2':C_BAIT_EDGE,'EMC3':'#8B6B82','EMC4':'#7D9682','MMGT1':'#95906A',
              'EMC6':'#5E848B','EMC7':'#B59B6A','EMC8':'#8E7CA8','EMC9':'#A6614F','EMC10':'#7C6B92'}

def _conc(name): return float(name.replace('EMC2@','').replace('ugmL',''))
conc_cols = sorted([(c, _conc(c)) for c in de_tit.varm['DE_log2FC'].columns], key=lambda x: -x[1])
ug_input = [c*0.05 for _, c in conc_cols]

fc_rows, sig_rows = {s: [] for s in EMC_SUBUNITS}, {s: [] for s in EMC_SUBUNITS}
for s in EMC_SUBUNITS:
    p_acc = gtp_tit.get(s)
    for col, _ in conc_cols:
        if p_acc is None:
            fc_rows[s].append(np.nan); sig_rows[s].append(False); continue
        fc = float(de_tit.varm['DE_log2FC'].loc[p_acc, col]); fdr = float(de_tit.varm['DE_FDR'].loc[p_acc, col])
        fc_rows[s].append(fc if np.isfinite(fc) else np.nan)
        sig_rows[s].append(np.isfinite(fc) and fc > 0 and np.isfinite(fdr) and fdr < FDR)
plot_subs = [s for s in EMC_SUBUNITS if not all(not np.isfinite(v) for v in fc_rows[s])]

fig_a, ax_a = plt.subplots(figsize=FIGSIZE)
plot_order = [s for s in plot_subs if s != 'EMC2'] + (['EMC2'] if 'EMC2' in plot_subs else [])
for s in plot_order:
    xs, ys, sg = [], [], []
    for i, fc in enumerate(fc_rows[s]):
        if np.isfinite(fc): xs.append(i); ys.append(fc); sg.append(sig_rows[s][i])
    if not xs: continue
    is_bait = (s == 'EMC2')
    ax_a.plot(xs, ys, '-', color=emc_colors[s], lw=2.2 if is_bait else 1.6, zorder=4 if is_bait else 2, label=s)
    for xi, yi, sig in zip(xs, ys, sg):
        if sig:
            ax_a.plot(xi, yi, 'o', color=emc_colors[s], markersize=10, markeredgecolor='none', zorder=5 if is_bait else 4)
        else:
            ax_a.plot(xi, yi, 'o', color='white', markeredgecolor=emc_colors[s], markeredgewidth=1.4, markersize=5, zorder=3)
ax_a.axhline(LFC, color='#aaa', ls='--', lw=0.6, zorder=1)
ax_a.set_xticks(np.arange(len(ug_input)))
ax_a.set_xticklabels([f'{u:g}' for u in ug_input], rotation=45, ha='right')   # plain decimals, no 1e+02
ax_a.set_xlabel('Input (µg)'); ax_a.set_ylabel('log$_2$ FC')
ax_a.spines['top'].set_visible(False); ax_a.spines['right'].set_visible(False)
fig_a.tight_layout()
for ext in ('pdf','png','svg'):
    fig_a.savefig(OUT / f'f4_a_titration.{ext}', dpi=600 if ext=='png' else None, bbox_inches='tight', pad_inches=0.1)
plt.show()
print('titration subunits plotted:', plot_subs)

# ── Standalone legend for the titration panel (subunit colours + marker key) ──
sub_handles = [Line2D([0], [0], marker='o', color=emc_colors[s],
                      lw=2.2 if s == 'EMC2' else 1.6,
                      markersize=6, markerfacecolor=emc_colors[s],
                      markeredgecolor='white', markeredgewidth=0.8, label=s)
               for s in plot_subs]
# One narrow column: the subunits, and the marker key directly below them. The significance label
# is broken over two lines so the block stays about as wide as the subunit names.
mk_legend = [
    Line2D([0], [0], marker='o', color='#444', markerfacecolor='#444',
           markersize=10, mew=0, lw=0,
           label=f'Significantly enriched\n(FDR < {FDR}, log$_2$ FC > {LFC})'),
    Line2D([0], [0], marker='o', color='#444', markerfacecolor='white',
           markersize=5, mew=1.4, lw=0, label='Detected, n.s.'),
]
spacer = Line2D([0], [0], lw=0, marker='', label=' ')
fig_lg = plt.figure(figsize=(2.2, 3.4))
ax_lg = fig_lg.add_axes([0, 0, 1, 1]); ax_lg.axis('off')
lg_sub = ax_lg.legend(handles=sub_handles + [spacer] + mk_legend, frameon=False, loc='upper left',
                       bbox_to_anchor=(0.0, 1.0),
                       handlelength=1.5, handletextpad=0.5,
                       labelspacing=0.3, borderpad=0.2, fontsize=LEGEND_SIZE,
                       title='EMC subunit', title_fontsize=LEGEND_SIZE)
lg_sub._legend_box.align = 'left'
# Crop to the legend itself: the invisible axes fill the canvas, so 'tight' would keep the empty room
# below. The ink is measured on a full-canvas render made by savefig itself, so it is exactly what
# the saved files will contain.
import io
from matplotlib.transforms import Bbox
_bio = io.BytesIO(); fig_lg.savefig(_bio, format='png', dpi=200, bbox_inches=None); _bio.seek(0)
_buf = (plt.imread(_bio)[..., :3] * 255).astype(int)
_ink = np.argwhere((_buf < 250).any(axis=2))
(_y0, _x0), (_y1, _x1) = _ink.min(axis=0), _ink.max(axis=0) + 1
_H, _W = _buf.shape[:2]
_wi, _hi = fig_lg.get_size_inches()
bb_lg = Bbox([[_x0 / _W * _wi, (_H - _y1) / _H * _hi], [_x1 / _W * _wi, (_H - _y0) / _H * _hi]]).padded(0.04)
for ext in ('pdf', 'png', 'svg'):
    fig_lg.savefig(OUT / f'f4_a_legend.{ext}',
                   dpi=600 if ext == 'png' else None,
                   bbox_inches=bb_lg)
plt.show()
print('Saved f4_a_legend.[pdf|png|svg]')
'''.strip()

PANEL_C = r'''
# Panel c — cross-cell-line FC scatter of known interactors (500 SPD)
FIGSIZE = (5.04, 5.04)
rows = []
for b_f, b_t in zip(BAITS_F, BAITS_T):
    if b_f not in de_f500.varm['DE_log2FC'].columns or b_t not in de_t500.varm['DE_log2FC'].columns:
        continue
    known = (set(string_f.get(b_f, [])) | set(cp_f.get(b_f, []))
             | set(string_t.get(b_f, [])) | set(cp_t.get(b_f, [])))
    if not known: continue
    fc_f = pd.Series(de_f500.varm['DE_log2FC'][b_f].values, index=de_f500.var_names)
    fc_t = pd.Series(de_t500.varm['DE_log2FC'][b_t].values, index=de_t500.var_names)
    for p in sorted(set(fc_f.dropna().index) & set(fc_t.dropna().index)):
        gene = ptg_f.get(p, ptg_t.get(p, ''))
        if gene in known:
            rows.append({'bait': b_f, 'interactor': gene, 'fc_293F': fc_f[p], 'fc_293T': fc_t[p]})
fc_df = pd.DataFrame(rows).dropna(subset=['fc_293F', 'fc_293T'])
r, pval = pearsonr(fc_df['fc_293F'], fc_df['fc_293T'])
slope, intercept = np.polyfit(fc_df['fc_293F'], fc_df['fc_293T'], 1)
print(f'Panel c: R={r:.3f} slope={slope:.3f} n={len(fc_df)} pairs')

fig_c, ax_c = plt.subplots(figsize=FIGSIZE)
fig_c.subplots_adjust(left=0.15, right=0.95, top=0.93, bottom=0.13)
ax_c.scatter(fc_df['fc_293F'], fc_df['fc_293T'], s=26, color=C_293F, alpha=0.45, edgecolors='none', rasterized=True, zorder=2)
lims = [min(fc_df['fc_293F'].min(), fc_df['fc_293T'].min())-0.5, max(fc_df['fc_293F'].max(), fc_df['fc_293T'].max())+0.5]
ax_c.plot(lims, lims, '--', color='#bbb', lw=0.8, zorder=0)
xs = np.linspace(lims[0], lims[1], 100)
ax_c.plot(xs, slope*xs+intercept, '-', color=C_293T, lw=2.0, alpha=0.85, zorder=3)
ax_c.text(0.04, 0.96, f'R = {r:.2f}\nn = {len(fc_df)} known pairs\nslope = {slope:.2f}',
          transform=ax_c.transAxes, va='top', bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#ccc', alpha=0.9))
ax_c.set_xlabel('log$_2$ FC (293F)'); ax_c.set_ylabel('log$_2$ FC (293T)')
ax_c.set_xlim(lims); ax_c.set_ylim(lims)
for ext in ('pdf','png','svg'):
    fig_c.savefig(OUT / f'f4_c_scatter.{ext}', dpi=600 if ext=='png' else None, bbox_inches='tight', pad_inches=0.1)
plt.show()
'''.strip()

PANEL_D = r'''
# Panel d — complex completeness, 293F vs 293T at 500 SPD
FIGSIZE = (5.04, 5.04)   # match panel c so both bottom-row panels are the same size
# A subunit counts as recovered when it passes the paper's enrichment call (FDR < 0.05 and
# log2 FC > 1.5, or the detection test) in any bait targeting the complex: the same rule as
# Figure 3b and panel b, so the 293F counts here equal Figure 3b's.
def _n_recovered(adata, gtp_map, baits_arm, members):
    union = set()
    for sb in baits_arm:
        if sb not in adata.varm['DE_log2FC'].columns: continue
        sig = enriched_mask(adata, sb)
        union |= {m for m in members if gtp_map.get(m) in sig.index and bool(sig[gtp_map[m]])}
    return len(union)
cdf = pd.read_csv(PAPER / 'figures/figure3/source_data/figure3B_recovery.csv')
rows = []
for _, r in cdf.iterrows():
    members = [m.strip() for m in r['all_subunits'].split(',')]
    baits_F = [b.strip() for b in r['baits'].split(',')]
    baits_T = baits_F
    nt = len(members)
    rows.append({'short_name': r['short_name'], 'n_total': nt,
                 'n_f': _n_recovered(de_f500, gtp_f, baits_F, members),
                 'n_t': _n_recovered(de_t500, gtp_t, baits_T, members)})
cdf2 = pd.DataFrame(rows)
cdf2['pct_f'] = 100*cdf2['n_f']/cdf2['n_total']; cdf2['pct_t'] = 100*cdf2['n_t']/cdf2['n_total']
cdf2 = cdf2.sort_values('pct_f', ascending=True).reset_index(drop=True)
n = len(cdf2); y = np.arange(n); h = 0.32; gap = 0.02
y_f = y - h/2 - gap; y_t = y + h/2 + gap
fig_d, ax_d = plt.subplots(figsize=FIGSIZE)
ax_d.barh(y_f, [100]*n, height=h, color=COLOR_LIGHT, edgecolor='white', linewidth=0.8)
ax_d.barh(y_t, [100]*n, height=h, color=COLOR_LIGHT, edgecolor='white', linewidth=0.8)
ax_d.barh(y_f, cdf2['pct_f'], height=h, color=C_293F, edgecolor='white', linewidth=0.8, label='293F')
ax_d.barh(y_t, cdf2['pct_t'], height=h, color=C_293T, edgecolor='white', linewidth=0.8, label='293T')
for i, r in cdf2.iterrows():
    ax_d.text(102, y_f[i], f"{int(r['n_f'])}/{r['n_total']}", va='center', ha='left', color=C_293F, fontsize=VOLCANO_LABEL_SIZE)
    ax_d.text(102, y_t[i], f"{int(r['n_t'])}/{r['n_total']}", va='center', ha='left', color=C_293T, fontsize=VOLCANO_LABEL_SIZE)
ax_d.set_yticks(y); ax_d.set_yticklabels([n.replace('Ca2+', 'Ca$^{2{+}}$') for n in cdf2['short_name']], fontsize=11)   # superscript via mathtext (Arial lacks U+207A)
ax_d.set_xlabel('Subunits recovered (%)'); ax_d.set_xlim(0, 116); ax_d.set_xticks([0,25,50,75,100])
ax_d.set_ylim(-0.7, n-0.3)
ax_d.spines['top'].set_visible(False); ax_d.spines['right'].set_visible(False)
fig_d.subplots_adjust(left=0.30, right=0.95, top=0.97, bottom=0.10)
for ext in ('pdf','png','svg'):
    fig_d.savefig(OUT / f'f4_d_complex.{ext}', dpi=300 if ext=='png' else None, bbox_inches='tight', pad_inches=0.1)
plt.show()
print(f'Panel d: {n} complexes')

# ── Standalone legend for panel d (cell-line key) — place manually like f4_a_legend ──
from matplotlib.patches import Patch
d_handles = [Patch(facecolor=C_293F, edgecolor='white', label='293F'),
             Patch(facecolor=C_293T, edgecolor='white', label='293T'),
             Patch(facecolor=COLOR_LIGHT, edgecolor='white', label='Full complex (100%)')]
fig_dlg = plt.figure(figsize=(2.0, 1.0))
ax_dlg = fig_dlg.add_axes([0, 0, 1, 1]); ax_dlg.axis('off')
ax_dlg.legend(handles=d_handles, frameon=False, loc='center left',
              handlelength=1.3, handletextpad=0.6, labelspacing=0.5, borderpad=0.2)
for ext in ('pdf', 'png', 'svg'):
    fig_dlg.savefig(OUT / f'f4_d_legend.{ext}', dpi=600 if ext == 'png' else None,
                    bbox_inches='tight', pad_inches=0.05)
plt.show()
print('Saved f4_d_legend.[pdf|png|svg]')
'''.strip()

PANEL_F_BIOPLEX = r"""
# Panel f — CORUM complexes, subunits coloured by which method recovered them.
# Are interactions recovered by HIP-MS, including those absent from databases,
# reproduced by an independent method in the same cell line?
# BioPlex 3.0 (Huttlin et al., Cell 2021) profiled 10,128 baits in HEK293T, the same
# line as our 293T arm.
#
# CORUM is used as the scaffold rather than STRING: 63% of BioPlex interactions for
# these baits are already present in STRING's physical subnetwork with experimental
# evidence, so a STRING-scored comparison would not be independent. CORUM is curated
# from individual focused studies; complexes citing BioPlex are removed below, and
# none of the remaining complexes for these baits derive from either method.
import re
from matplotlib.patches import Patch

C_HIP_E, C_BP_E, C_SH_E, C_NONE_E, C_BAIT_E = C_293F, C_293T, '#8E8E8A', '#FFFFFF', '#2C2C2A'

corum = pd.read_csv(PAPER / 'data/ref/corum_allComplexes.txt', sep='\t', low_memory=False)
corum = corum[corum.organism == 'Human'].copy()
corum['pmid'] = corum.pmid.astype(str)
corum = corum[~corum.pmid.str.contains('33961781|26186194|28514442', na=False)]   # BioPlex 1-3
corum['members'] = (corum.subunits_gene_name.astype(str).str.split(';')
                    .apply(lambda L: {x.strip() for x in L if x.strip()}))

# BioPlex bait-prey table, pre-subset to our baits from the 1.2 GB unfiltered release
# (BioPlex_BaitPreyPairs_noFilters_293T_10K_Dec_2019.tsv, bioplex.hms.harvard.edu).
bpx = pd.read_csv(PAPER / 'data/ref/bioplex_293t_nofilter_ourbaits.tsv', sep='\t')

hits_e, bp_e = {}, {}
for b in de_t500.varm['DE_log2FC'].columns:
    sig = enriched_mask(de_t500, b)
    hits_e[b] = {ptg_t.get(p, '') for p, f in zip(de_t500.var_names, sig) if f} - {''}
    g = bpx[bpx.bait_symbol == b]
    bp_e[b] = set(g[g.pInt >= 0.75].symbol) if len(g) else set()

COMPLEXES_E = ['26S proteasome', 'Anti-HDAC2 complex', 'anti-BHC110 complex',
               'Exosome', 'PRC1.1d complex']
FIGSIZE = (12.0, 2.8)       # five complexes across the COMBINED_WIDTH page
fig_e, axes_e = plt.subplots(1, 5, figsize=FIGSIZE)
e_rows = []
for ax, name in zip(axes_e, COMPLEXES_E):
    r = corum[corum.complex_name.astype(str).str.startswith(name)].iloc[0]
    baits_c = sorted([b for b in r.members if b in hits_e])
    H = set().union(*[hits_e[b] for b in baits_c])
    B = (set().union(*[bp_e[b] for b in baits_c if bp_e.get(b)])
         if any(bp_e.get(b) for b in baits_c) else set())
    subs = sorted(r.members - set(baits_c))
    th = np.linspace(np.pi/2, np.pi/2 - 2*np.pi, len(subs), endpoint=False)
    for t, s in zip(th, subs):
        in_h, in_b = s in H, s in B
        col = (C_SH_E if (in_h and in_b) else C_HIP_E if in_h else C_BP_E if in_b else C_NONE_E)
        x, y = np.cos(t), np.sin(t)
        ax.plot([0.42*x, x], [0.42*y, y], color='#CCCCC8' if col == C_NONE_E else col,
                lw=0.8, alpha=0.65, zorder=1)
        ax.scatter([x], [y], s=105, c=col, edgecolors='#444', lw=0.7, zorder=3)
        rot = np.degrees(t); ha = 'left'
        if 90 < rot % 360 < 270:
            rot += 180; ha = 'right'
        ax.text(1.20*x, 1.20*y, s, fontsize=ANNOT_SIZE-2.5, rotation=rot,
                rotation_mode='anchor', ha=ha, va='center', color='#222')
    ax.add_patch(plt.Circle((0, 0), 0.40, facecolor=C_BAIT_E, edgecolor='none', zorder=5))
    ax.text(0, 0, '\n'.join(baits_c), color='white', fontsize=ANNOT_SIZE-2,
            fontweight='bold', ha='center', va='center', zorder=6, linespacing=1.3)
    ax.set_xlim(-1.95, 1.95); ax.set_ylim(-1.8, 1.8)
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(str(r.complex_name)[:30], fontsize=ANNOT_SIZE-0.5, fontweight='bold', pad=3)
    e_rows.append(dict(complex_name=str(r.complex_name), baits=','.join(baits_c),
                       n_subunits=len(subs),
                       both=sum(s in H and s in B for s in subs),
                       hip_ms_only=sum(s in H and s not in B for s in subs),
                       bioplex_only=sum(s in B and s not in H for s in subs),
                       neither=sum(s not in H and s not in B for s in subs),
                       subunits=';'.join(subs)))
fig_e.subplots_adjust(left=0.005, right=0.995, top=0.90, bottom=0.01, wspace=0.04)
for ext in ('pdf', 'png', 'svg'):
    fig_e.savefig(OUT / f'f4_f_corum_network.{ext}', dpi=300 if ext == 'png' else None,
                  bbox_inches='tight', pad_inches=0.12)
plt.show()

fig_elg = plt.figure(figsize=(2.8, 1.3))
ax_elg = fig_elg.add_axes([0, 0, 1, 1]); ax_elg.axis('off')
ax_elg.legend(handles=[Patch(facecolor=C_SH_E, edgecolor='#444', label='both methods'),
                       Patch(facecolor=C_HIP_E, edgecolor='#444', label='HIP-MS only'),
                       Patch(facecolor=C_BP_E, edgecolor='#444', label='BioPlex 3.0 only'),
                       Patch(facecolor=C_NONE_E, edgecolor='#444', label='neither')],
              frameon=False, loc='center left', handlelength=1.1, labelspacing=0.5)
for ext in ('pdf', 'png', 'svg'):
    fig_elg.savefig(OUT / f'f4_f_legend.{ext}', dpi=300 if ext == 'png' else None,
                    bbox_inches='tight', pad_inches=0.05)
plt.show()
e_df = pd.DataFrame(e_rows)
print('Panel f:'); print(e_df[['complex_name','baits','n_subunits','both','hip_ms_only',
                               'bioplex_only','neither']].to_string(index=False))
""".strip()


PANEL_E_STABLE = r"""
# Panel e — stable lentiviral lines vs transient transfection: complex subunits recovered per
# input for five baits (EXOSC4, EMC2, TOMM20, OST4, PSMA3), HEK293T, 500 SPD, one 384-well plate,
# six inputs (2-200 ug) x 4 wells, tested per input WITHIN each arm (bait vs all other wells of
# the arm, per-slab bottom-10% imputation, as panel a). Reference complexes from Complex Portal
# as in Figure 3b (EMC + EMC8 as in panel a), bait excluded. Built by
# nbs/pipeline/build_293T_stable_vs_transient_500spd.ipynb. The curves per bait and the 80 ug
# volcanos are in Supplementary Figure 8.
from bm_utils import primary_groups as _pg
SV_DS = '293T_stable_vs_transient_500spd'
SV_BAITS = ['EXOSC4', 'EMC2', 'TOMM20', 'OST4', 'PSMA3']
ARMS = ['stable', 'transient']
ARM_COLORS = {'stable': '#5B9279', 'transient': '#C97064'}
ARM_LABEL = {'stable': 'stable line', 'transient': 'transient'}
sv = ad.read_h5ad(RESULTS / SV_DS / f'adata_{SV_DS}.h5ad'); sv = sv[:, sv.var['in_directlfq']].copy()
gtp_sv = _pg(sv); FC_SV, FD_SV = sv.varm['DE_log2FC'], sv.varm['DE_FDR']
CONCS_SV = sorted({float(c.split('@')[1].replace('ugmL', '')) for c in FC_SV.columns})
UG_SV_LABEL = ['2', '5', '13', '32', '80', '200']
cpx_sv = {c['ac']: c for c in json.loads((PAPER / 'data/ref/complex_portal_per_complex.json').read_text())}
COMPLEX_SV = {'EXOSC4': ('CPX-592', 'RNA exosome'), 'EMC2': ('CPX-5881', 'EMC'), 'TOMM20': ('CPX-6121', 'TOM complex'),
              'OST4': ('CPX-5621', 'OST complex'), 'PSMA3': ('CPX-9063', '20S proteasome')}
MEMBERS_SV = {}
for b, (ac, _) in COMPLEX_SV.items():
    m = sorted(set(cpx_sv[ac]['members']) - {b})
    if b == 'EMC2' and 'EMC8' not in m: m.append('EMC8')
    MEMBERS_SV[b] = m

FIGSIZE = (12.0, 2.6)
fig_f, axes_f = plt.subplots(1, 5, figsize=FIGSIZE)
fig_f.subplots_adjust(left=0.05, right=0.99, top=0.86, bottom=0.22, wspace=0.42)
f_rows = []
for ax, bait in zip(axes_f, SV_BAITS):
    members = MEMBERS_SV[bait]
    for arm in ARMS:
        ys = []
        for c in CONCS_SV:
            col = f'{bait}|{arm}@{c:g}ugmL'; k = 0
            for g in members:
                pg = gtp_sv.get(g)
                if pg is None: continue
                fc = float(FC_SV.loc[pg, col]); fdr = float(FD_SV.loc[pg, col])
                k += int(np.isfinite(fc) and fc > LFC and np.isfinite(fdr) and fdr < FDR)
            ys.append(100 * k / len(members))
            f_rows.append(dict(bait=bait, arm=arm, complex=COMPLEX_SV[bait][0], input_conc_ugmL=c, input_ug=c * 0.05,
                               n_recovered=k, n_members=len(members), n_quantified=sum(g in gtp_sv for g in members),
                               recovered_pct=100 * k / len(members)))
        ax.plot(np.arange(len(CONCS_SV)), ys, '-o', color=ARM_COLORS[arm], lw=1.8, ms=5, mec='white', mew=0.6, zorder=3)
    ax.set_ylim(-4, 104); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks(np.arange(len(CONCS_SV))); ax.set_xticklabels(UG_SV_LABEL, fontsize=TICK_SIZE - 1)
    ax.set_title(f'{bait}  ({COMPLEX_SV[bait][1]}, n = {len(members)})', fontsize=ANNOT_SIZE - 0.5, fontweight='bold', pad=3)   # as the panel f titles
    ax.set_xlabel('Input (µg)')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
axes_f[0].set_ylabel('Subunits recovered (%)')
for ext in ('pdf', 'png', 'svg'):
    fig_f.savefig(OUT / f'f4_e_stable_vs_transient.{ext}', dpi=300 if ext == 'png' else None, bbox_inches='tight', pad_inches=0.05)
plt.show()
from matplotlib.lines import Line2D
# same size and spacing as the BioPlex legend (f4_f_legend); text stays editable (fonttype 42 / svg none)
fig_flg = plt.figure(figsize=(2.8, 0.8)); ax_flg = fig_flg.add_axes([0, 0, 1, 1]); ax_flg.axis('off')
ax_flg.legend(handles=[Line2D([0], [0], marker='o', color=ARM_COLORS[a], lw=2.0, ms=6, mec='white', label=ARM_LABEL[a]) for a in ARMS],
              frameon=False, loc='center left', handlelength=1.4, labelspacing=0.5)
for ext in ('pdf', 'png', 'svg'):
    fig_flg.savefig(OUT / f'f4_e_legend.{ext}', dpi=300 if ext == 'png' else None, bbox_inches='tight', pad_inches=0.05)
plt.show()
f_df = pd.DataFrame(f_rows); f_df['input_ug'] = f_df['input_ug'].round(3)
# per-subunit calls behind each point (log2 FC, FDR, call), for the source data
fm_rows = []
for bait in SV_BAITS:
    for arm in ARMS:
        for g in MEMBERS_SV[bait]:
            pg = gtp_sv.get(g)
            for c in CONCS_SV:
                col = f'{bait}|{arm}@{c:g}ugmL'
                fc = float(FC_SV.loc[pg, col]) if pg is not None else np.nan
                fdr = float(FD_SV.loc[pg, col]) if pg is not None else np.nan
                fm_rows.append(dict(bait=bait, arm=arm, complex=COMPLEX_SV[bait][0], subunit=g, protein_group=pg, input_ug=round(c * 0.05, 3),
                                    log2FC=fc, FDR=fdr, enriched=bool(np.isfinite(fc) and fc > LFC and np.isfinite(fdr) and fdr < FDR)))
fm_df = pd.DataFrame(fm_rows)
print('Panel e:'); print(f_df.pivot_table(index=['bait', 'arm'], columns='input_ug', values='n_recovered').to_string())
""".strip()

SRCDATA = r'''
e_df.to_csv(SRC / 'figure4F_corum_network.csv', index=False)
f_df.to_csv(SRC / 'figure4E_stable_vs_transient.csv', index=False)
fm_df.to_csv(SRC / 'figure4E_complex_members_per_input.csv', index=False)

# ── Source data → figures/figure4/source_data/ ──
# Panel a — titration
arows = []
for s in EMC_SUBUNITS:
    for i, (col, conc) in enumerate(conc_cols):
        arows.append({'subunit': s, 'input_conc_ugmL': conc, 'input_ug': ug_input[i],
                      'log2FC': fc_rows[s][i], 'significant': sig_rows[s][i]})
pd.DataFrame(arows).to_csv(SRC / 'figure4A_titration.csv', index=False)

# Panel b — precision (per bait, STRING∪CP, bait-excluded) and recall (per Complex Portal
# complex = Fig 3 panel b metric). Two tidy tables, one per metric, since they have different units.
def _prec_rows(adata_de, baits_arm, ptg_map, sdict, cdict, arm):
    out = []
    for b in baits_arm:
        if b not in adata_de.varm['DE_log2FC'].columns:
            continue
        known = set(sdict.get(b, [])) | set(cdict.get(b, []))
        if not known:
            continue
        sig = enriched_mask(adata_de, b)
        sg = {ptg_map.get(p, '') for p in sig.index[sig] if ptg_map.get(p, '')} - {b}
        n_sig = len(sg); n_hit = len(sg & known)
        if n_sig == 0:
            continue
        out.append({'arm': arm, 'bait': b, 'n_upregulated': n_sig, 'n_known_recovered': n_hit,
                    'n_known_annotated': len(known), 'precision_pct': 100.0*n_hit/n_sig})
    return out
pd.DataFrame(_prec_rows(de_f500, BAITS_F, ptg_f,    string_f, cp_f, '293F_500spd') +
             _prec_rows(de_f100, BAITS_F, ptg_f100, string_f, cp_f, '293F_100spd') +
             _prec_rows(de_t500, BAITS_T, ptg_t,    string_t, cp_t, '293T_500spd') +
             _prec_rows(de_t100, BAITS_T, ptg_t100, string_t, cp_t, '293T_100spd')
             ).to_csv(SRC / 'figure4B_precision.csv', index=False)

def _recall_rows(adata_de, ptg_map, arm):
    out = []
    for _, r in _recov_cdf.iterrows():
        members = [m.strip() for m in r['all_subunits'].split(',')]
        baits = [b.strip() for b in r['baits'].split(',')]
        union = set()
        for b in baits:
            if b not in adata_de.varm['DE_log2FC'].columns:
                continue
            sig = enriched_mask(adata_de, b)
            sg = {ptg_map.get(p, '') for p in sig.index[sig] if ptg_map.get(p, '')}
            union |= (set(members) & sg)
        out.append({'arm': arm, 'complex': r['short_name'], 'baits': r['baits'],
                    'n_recovered': len(union), 'n_total': len(members),
                    'recall_pct': 100.0*len(union)/len(members)})
    return out
pd.DataFrame(_recall_rows(de_f500, ptg_f,    '293F_500spd') +
             _recall_rows(de_f100, ptg_f100, '293F_100spd') +
             _recall_rows(de_t500, ptg_t,    '293T_500spd') +
             _recall_rows(de_t100, ptg_t100, '293T_100spd')
             ).to_csv(SRC / 'figure4B_recall.csv', index=False)

# Panel c — cross-cell-line scatter
fc_df.to_csv(SRC / 'figure4C_scatter.csv', index=False)

# Panel d — complex completeness
cdf2.rename(columns={'n_f': 'n_293F', 'n_t': 'n_293T', 'pct_f': 'pct_293F', 'pct_t': 'pct_293T'}
            ).to_csv(SRC / 'figure4D_complex.csv', index=False)
print('Source data written:')
for f in sorted(SRC.glob('*.csv')): print('  ', f.name)
'''.strip()


def build():
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell('# Figure 4 — sensitive at low input + cross-cell-line (500 SPD only)\n\n'
                          'Reads consolidated objects from `results/`. Panels: **a** EMC2 titration, '
                          '**b** precision+recall (293F vs 293T, **500 SPD only** — 100 SPD arms dropped), '
                          '**c** cross-cell-line FC scatter, **d** complex completeness. Precision uses the '
                          'corrected bait-excluded denominator. Output -> `figures/`.'),
        new_code_cell(SETUP),
        new_markdown_cell('## Load consolidated 500 SPD objects'), new_code_cell(LOAD),
        new_markdown_cell('## Panel a — EMC2 input titration'), new_code_cell(PANEL_A),
        new_markdown_cell('## Panel b — precision (per bait) + recall (per complex, = Fig 3 recovery)'), new_code_cell(PANEL_B),
        new_markdown_cell('## Panel c — cross-cell-line FC scatter'), new_code_cell(PANEL_C),
        new_markdown_cell('## Panel d — complex completeness'), new_code_cell(PANEL_D),
        new_markdown_cell('## Panel e — stable lentiviral lines vs transient transfection'), new_code_cell(PANEL_E_STABLE),
        new_markdown_cell('## Panel f — CORUM complexes vs BioPlex 3.0'), new_code_cell(PANEL_F_BIOPLEX),
        new_markdown_cell('## Source data'), new_code_cell(SRCDATA),
    ]
    nb.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}}
    nbf.write(nb, str(HERE / 'figure4.ipynb'))
    print('wrote figure4.ipynb')


if __name__ == '__main__':
    build()
