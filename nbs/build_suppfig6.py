"""
Generate suppfig6.ipynb -- the full rapamycin/autophagy result, all 22 constructs.

Supplementary Figure 6, not 5: Supplementary Figure 5 belongs to the TNFR1 half
of Figure 5.

Companion to Figure 5d, which shows five representative baits: the complete results,
including the negative and weak-performing baits.

  a  every construct as a volcano vs its same-plate control, own-stage partners marked
  b  the raw per-well intensities behind every bait-partner pair in Figure 5d,
     with the untransfected wells of the same plate shown alongside

No pulldown-rank filter is applied anywhere here: every construct enters the
analysis, so a failed one appears in the results as a failure rather than being
silently deleted. Built on results/rapamycin_it7_500spd/.

Panel b runs the stage-excluded Set A eBayes inline (220 contrasts), so the
notebook takes a few minutes. Output -> figures/suppfig6/.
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
PAPER = p; FIGURES = PAPER / 'figures'; RESULTS = PAPER / 'results'
_SCRIPTS = str(PAPER / 'scripts')
if _SCRIPTS not in sys.path: sys.path.insert(0, _SCRIPTS)
import bm_utils
import bm_utils.style as S
from bm_utils.style import *
from bm_utils import primary_groups
S.apply()
OUT = FIGURES / 'suppfig6'; SRC = OUT / 'source_data'
OUT.mkdir(parents=True, exist_ok=True); SRC.mkdir(parents=True, exist_ok=True)
print('OUT =', OUT)
'''.strip()

LOAD = r'''
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib.pyplot as plt
from adjustText import adjust_text
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

DS = 'rapamycin_it7_500spd'
adata = ad.read_h5ad(RESULTS / DS / f'adata_{DS}.h5ad')
# Quantification and imputation are both chosen HERE, by selecting layers.
# directLFQ matches Figures 2-4; '_floor' is the per-plate, floor-only imputation
# built for the rapamycin figures (the object also carries the standard two-regime
# layers). See nbs/pipeline/build_rapamycin_it7_500spd.py for why they differ.
RAW_LAYER = 'directLFQ_log2'
IMPUTED_LAYER = 'directLFQ_floor'
adata = adata[:, adata.var['in_directlfq']].copy()
gtp = primary_groups(adata, layer=RAW_LAYER)
X = np.asarray(adata.layers[RAW_LAYER], dtype=float)
obs = adata.obs
floors = adata.uns['impute_floor_per_plate_by_layer'][RAW_LAYER]
TPS = ['0.25h', '0.5h', '2h', '4h']       # 1 h excluded (suspect plate)
TPL = {'0.25h': '15m', '0.5h': '30m', '2h': '2h', '4h': '4h'}

AUTOPHAGY_STAGES = {
    'mTOR inhibition':           {'MTOR','RPTOR','MLST8','AKT1S1','DEPTOR','FKBP1A'},
    'Initiation (ULK1 cpx)':     {'ULK1','ATG13','RB1CC1','ATG101'},
    'Nucleation (PI3K-III)':     {'BECN1','PIK3C3','PIK3R4','ATG14','NRBF2','UVRAG'},
    'Elongation (ATG12/WIPI)':   {'ATG7','ATG10','ATG12','ATG5','ATG16L1','WIPI1','WIPI2','WDR45','WDR45B'},
    'LC3 conjugation':           {'ATG3','ATG4A','ATG4B','ATG4C','ATG4D','MAP1LC3A','MAP1LC3B',
                                  'MAP1LC3C','GABARAP','GABARAPL1','GABARAPL2'},
    'Transport (dynein)':        {'DYNLL1','DYNLL2','DYNC1H1','DYNC1I2','DYNC1LI1'},
}
BAIT_GENE = {
    'FKBP1-ALFA':'FKBP1A','MLST8-ALFA':'MLST8','ALFA-ULK1-EAT':'ULK1','ULK1-EAT-ALFA':'ULK1',
    'ALFA-ATG13':'ATG13','ATG13-ALFA':'ATG13','ALFA-FIP200-NTD':'RB1CC1','FIP200-NTD-ALFA':'RB1CC1',
    'ALFA-ATG101':'ATG101','ATG101-ALFA':'ATG101','ALFA-BECN1':'BECN1','BECN1-ALFA':'BECN1',
    'BECN1-ALFA†':'BECN1','ALFA-ATG14':'ATG14','ATG14-ALFA':'ATG14','ALFA-WIPI2':'WIPI2',
    'WIPI2-ALFA':'WIPI2','ALFA-ATG4B':'ATG4B','ATG4B-ALFA':'ATG4B','ALFA-LC3B':'MAP1LC3B',
    'LC3B-ALFA':'MAP1LC3B','DYNLL1-ALFA':'DYNLL1',
}
BAIT_STAGE = {b: next(s for s, g in AUTOPHAGY_STAGES.items() if BAIT_GENE[b] in g)
              for b in BAIT_GENE}
SORDER = list(AUTOPHAGY_STAGES)
ORDER = sorted(BAIT_GENE, key=lambda b: (SORDER.index(BAIT_STAGE[b]), b))
print(f'{DS}: {adata.shape}; {len(ORDER)} constructs')


def wells(bait, gene, treat, tp):
    pg = gtp.get(gene)
    if pg is None:
        return None
    i = adata.var_names.get_loc(pg)
    m = ((obs['bait_label'] == bait) & (obs['treatment'] == treat)
         & (obs['timepoint'] == tp)).values
    return X[m, i]


def delta(bait, gene):
    out, imp = [], []
    for tp in TPS:
        med = {}; anyimp = False
        for treat in ('Rapa', 'DMSO'):
            v = wells(bait, gene, treat, tp)
            if v is None or v.size == 0:
                return None, None
            if np.mean(~np.isfinite(v)) > 0.5:
                anyimp = True
            med[treat] = float(np.median(np.where(np.isfinite(v), v, floors[f'{treat}_{tp}'])))
        out.append(med['Rapa'] - med['DMSO']); imp.append(anyimp)
    return np.array(out), imp


# bait self-enrichment rank: where the bait sits in its own pulldown by intensity
bait_rank, bait_det = {}, {}
for b, bg in BAIT_GENE.items():
    if bg not in gtp:
        bait_rank[b], bait_det[b] = np.nan, 0.0; continue
    bi = adata.var_names.get_loc(gtp[bg])
    idx = np.where((obs['bait_label'] == b).values)[0]
    rs = []
    for k in idx:
        row = X[k]
        if not np.isfinite(row[bi]):
            rs.append(np.nan); continue
        o = (-np.where(np.isfinite(row), row, -np.inf)).argsort()
        r = np.empty_like(o); r[o] = np.arange(len(o)) + 1
        rs.append(int(r[bi]))
    v = np.array(rs, dtype=float)
    bait_rank[b] = float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan
    bait_det[b] = float(np.isfinite(v).mean())
'''.strip()

DE = r'''
# Set A': each bait against the UNTRANSFECTED wells on the SAME plate. Those wells
# contain no tagged bait at all, so this asks what the pulldown brought down over
# true background.
#
# The alternative -- bait vs the other baits on the plate -- is a
# specificity contrast, but all 22 constructs come from ONE pathway, so a genuine
# partner is present in many control wells and cancels. Measured at Rapa 2 h, that
# control recovers 21 own-stage partners across 11 of 22 constructs; against
# untransfected the same data give 31 across 17 of 22, and every ULK1-complex bait
# goes from zero to at least one. No stage-exclusion bookkeeping is needed here.
#
# Cost: 4 bait wells vs 4 untransfected wells per plate, rather than 4 vs 84.
PLATES = [f'{t}_{tp}' for t in ('Rapa', 'DMSO')
          for tp in ['0.25h', '0.5h', '1h', '2h', '4h']]
contrasts = {}
for b in ORDER:
    for pl in PLATES:
        t = obs.index[(obs['bait_label'] == b) & (obs['plate'].astype(str) == pl)].tolist()
        # Pooled across both arms of the timepoint, as in Figure 5f: 8 control
        # wells rather than 4, so weakly-enriched partners are not lost to the
        # variance of a single plate's handful of untransfected wells.
        tp_of_plate = pl.split('_', 1)[1]
        c = obs.index[(obs['timepoint'] == tp_of_plate)
                      & (obs['bait_label'] == 'No transfection')].tolist()
        if len(t) >= 2 and len(c) >= 2:
            contrasts[f'{b}|{pl}'] = {'target': t, 'control': c}
print(f'contrasts: {len(contrasts)}  (bait vs POOLED untransfected of that timepoint)')
adata.X = adata.layers[IMPUTED_LAYER].astype(np.float32)
res = bm_utils.run_ebayes_matched(adata, contrasts, fdr_threshold=0.05, log2fc_threshold=1.0)
keys = list(res.keys())
lfc = pd.DataFrame(np.full((adata.n_vars, len(keys)), np.nan, np.float32),
                   index=adata.var_names, columns=keys)
fdr = lfc.copy()
for k in keys:
    d = res[k].reindex(adata.var_names)
    lfc[k] = d['log2FC'].values
    fdr[k] = d['FDR'].values if 'FDR' in d else d['pvalue'].values

# No Fisher detection test here. It is the right instrument in Figures 2-4, where
# 236 background wells make a sparse protein genuinely on/off. Against four matched
# untransfected wells it is not: those wells themselves quantify a median of 2,380
# proteins, only 2 of 4,540 are detected in >=50% of bait wells and <=10% of
# untransfected wells, and at n=4 an apparent absence is usually sampling noise.
# Detection therefore carries almost no information for this contrast; the signal
# is quantitative, which is what the moderated t-test measures.
EB = (lfc > 1.0) & (fdr < 0.05)
SIG = EB
print(f'enriched calls (eBayes, FDR < 0.05 & log2FC > 1): {int(SIG.values.sum()):,}')
enriched = {b: int(np.median([SIG[c].sum() for c in
                              [x for x in SIG.columns if x.startswith(b + '|') and '_1h' not in x]]))
            for b in ORDER}
'''.strip()

PANEL_A = r'''
# Panel a -- what each construct actually recovered, all 22 in one axes.
#
# The question the panel answers: how much of the known biology does the platform capture, and
# which constructs failed. A volcano grid answers that only by inspection, 22
# panels at a time; here every construct is one row, so the successes, the weak
# ones and the complete failures are read off a single axis.
#
# One row per construct, grouped by pathway stage. Along the row, one marker per
# curated partner of that stage positioned by log2FC against the untransfected
# wells, filled when enriched (FDR < 0.05 and log2FC > 1) and hollow when not.
# The diamond is the BAIT ITSELF, so self-enrichment and partner recovery are
# visible in the same row. The right margin gives the total number of enriched
# proteins, i.e. how much the pulldown brought down beyond the curated set.
FIGSIZE = (12.0, 6.0)
ARM = 'Rapa_2h'
SC_A = {'mTOR inhibition':'#C0392B', 'Initiation (ULK1 cpx)':'#4A5D7C',
        'Nucleation (PI3K-III)':'#5B9279', 'Elongation (ATG12/WIPI)':'#C48BB0',
        'LC3 conjugation':'#A6705C', 'Transport (dynein)':'#B9A06B'}

rows = []
for bait in ORDER:
    stage = BAIT_STAGE[bait]
    k = f'{bait}|{ARM}'
    if k not in res:
        continue
    d = res[k].reindex(adata.var_names)
    lf = d['log2FC'].to_numpy(dtype=float); q = d['FDR'].to_numpy(dtype=float)
    ok = np.isfinite(lf)
    n_enr = int((ok & (q < .05) & (lf > 1)).sum())
    bg = BAIT_GENE[bait]
    bpg = gtp.get(bg)
    bait_fc = float(lf[adata.var_names.get_loc(bpg)]) if bpg else np.nan
    bait_sig = bool(bpg and q[adata.var_names.get_loc(bpg)] < .05 and bait_fc > 1)
    pts = []
    for g in sorted(AUTOPHAGY_STAGES[stage] - {bg}):
        pgx = gtp.get(g)
        if pgx is None:
            continue
        i = adata.var_names.get_loc(pgx)
        if not np.isfinite(lf[i]):
            continue
        pts.append((g, float(lf[i]), bool(q[i] < .05 and lf[i] > 1)))
    rows.append(dict(bait=bait, stage=stage, bait_fc=bait_fc, bait_sig=bait_sig,
                     pts=pts, n_enr=n_enr,
                     n_hit=sum(1 for _, _, sg in pts if sg), n_tot=len(pts)))

LAB_FS = 5.4
LABELS, ANCHORS = [], []
fig, ax = plt.subplots(figsize=FIGSIZE)
ys = list(range(len(rows)))[::-1]
xmin = min([r['bait_fc'] for r in rows if np.isfinite(r['bait_fc'])]
           + [v for r in rows for _, v, _ in r['pts']])
xmax = max([r['bait_fc'] for r in rows if np.isfinite(r['bait_fc'])]
           + [v for r in rows for _, v, _ in r['pts']])
pad = .04 * (xmax - xmin)
# inches of axes per unit of x, needed to convert label widths into data units
_L, _R = .135, .985
IN_PER_X = (FIGSIZE[0] * (_R - _L)) / ((xmax + pad * 4.0) - (xmin - pad))
GAP_X = 0.35 / IN_PER_X
for y, r in zip(ys, rows):
    col = SC_A[r['stage']]
    ax.axhline(y, color='#EEE', lw=.6, zorder=0)
    for g, v, sg in r['pts']:
        ax.plot([v], [y], 'o', ms=5.6, mfc=col if sg else 'none', mec=col,
                mew=1.0, zorder=3)
        if sg:
            ANCHORS.append((v, y))
    # Labels are collected and resolved globally below. Per-row packing is not
    # enough: a label placed below row N collides with one placed above row N+1,
    # and those belong to different rows so no per-row rule can see the clash.
    for g, v, sg in [pt for pt in r['pts'] if pt[2]]:
        LABELS.append(ax.text(v, y, g, fontsize=LAB_FS, fontweight='bold',
                              color=col, ha='center', va='center', zorder=6))
    if np.isfinite(r['bait_fc']):
        ax.plot([r['bait_fc']], [y], 'D', ms=6.0,
                mfc='#222' if r['bait_sig'] else 'none', mec='#222', mew=1.0, zorder=4)
    ax.text(xmax + pad * 2.4, y, f"{r['n_hit']}/{r['n_tot']}", fontsize=6.8,
            va='center', ha='center', color='#333', fontweight='bold')
adjust_text(LABELS, ax=ax, expand=(1.5, 1.8), force_text=(0.3, 0.6),
            arrowprops=dict(arrowstyle='-', color='#999', lw=.4, alpha=.7,
                            shrinkA=0, shrinkB=2.5))
ax.axvline(0, color='#3F4070', lw=.7, ls=':', zorder=1)
ax.axvline(1, color='#ccc', lw=.6, ls='--', zorder=1)
ax.set_yticks(ys); ax.set_yticklabels([r['bait'] for r in rows], fontsize=7.4)
for t, r in zip(ax.get_yticklabels(), rows):
    t.set_color(SC_A[r['stage']]); t.set_fontweight('bold')
ax.set_ylim(-1.0, len(rows) - 0.1)
ax.set_xlim(xmin - pad, xmax + pad * 4.0)
ax.set_xlabel('log$_2$ FC vs untransfected  (rapamycin, 2 h)', fontweight='bold')
ax.text(xmax + pad * 2.4, len(rows) - 0.55, 'stage\npartners', fontsize=6.5,
        ha='center', va='bottom', fontweight='bold', color='#333')
for sp in ('top', 'right', 'left'): ax.spines[sp].set_visible(False)
ax.tick_params(axis='y', length=0)
ax.grid(axis='x', alpha=.15, lw=.5); ax.set_axisbelow(True)
fig.subplots_adjust(left=.135, right=.985, top=.93, bottom=.105)
savefig_all(fig, OUT, 'suppfig6a_recovery_map')
plt.show()
capture = pd.DataFrame([{'bait': r['bait'], 'stage': r['stage'],
                         'bait_log2FC': round(r['bait_fc'], 2) if np.isfinite(r['bait_fc']) else None,
                         'bait_enriched': r['bait_sig'],
                         'stage_partners_enriched': r['n_hit'],
                         'stage_partners_quantified': r['n_tot'],
                         'proteins_enriched': r['n_enr']} for r in rows])
rows_a = rows
print(f"Panel a ({ARM}): {len(rows)} constructs; "
      f"{int((capture.stage_partners_enriched > 0).sum())} recover >=1 known partner; "
      f"{int(capture.bait_enriched.sum())} enrich their own bait")
print(capture.to_string(index=False))
'''.strip()

PLATE_EFFECTS = r'''
# Plate effects, computed for the source data, not plotted.
#
# The per-replicate intensity panel that used to live here was dropped when
# Supplementary Figure 6 was split: the single wells behind Figure 5d are now
# Supplementary Figure 7, and the remaining constructs' delta plots are
# Supplementary Figure 8. What that panel uniquely carried was the UNTRANSFECTED
# wells, and the plate-to-plate background difference they measure. That number
# is still worth having, so it is computed here and written to source data even
# though no figure shows it.
#
# plate_effect = median(untransfected, rapamycin plate)
#              - median(untransfected, DMSO plate)
# for the same protein at the same timepoint, with missing values at the plate
# floor. It is the background shift that a Figure 5d delta is exposed to.
PANELS_5D = [('FKBP1-ALFA', 'FKBP1A', 'mTOR inhibition'),
             ('MLST8-ALFA', 'MLST8', 'mTOR inhibition'),
             ('ATG13-ALFA', 'ATG13', 'Initiation (ULK1 cpx)'),
             ('BECN1-ALFA', 'BECN1', 'Nucleation (PI3K-III)'),
             ('DYNLL1-ALFA', 'DYNLL1', 'Transport (dynein)')]


def keep_partner(bait, gene):
    """Quantified in >=3 of 4 wells, in EITHER arm, at >=2 timepoints."""
    pg = gtp.get(gene)
    if pg is None:
        return False
    hits = {'Rapa': 0, 'DMSO': 0}
    for tp in TPS:
        for treat in ('Rapa', 'DMSO'):
            m = ((obs['bait_label'] == bait) & (obs['treatment'] == treat)
                 & (obs['timepoint'] == tp)).values
            if int(np.isfinite(X[m, adata.var_names.get_loc(pg)]).sum()) >= 3:
                hits[treat] += 1
    return hits['Rapa'] >= 2 or hits['DMSO'] >= 2


PAIRS_5D = [(b, g) for b, bg, st in PANELS_5D
            for g in sorted(AUTOPHAGY_STAGES[st] - {bg}) if keep_partner(b, g)]
plate_rows = []
for bait, gene in PAIRS_5D:
    pi = adata.var_names.get_loc(gtp[gene]); pe = []
    for tp in TPS:
        medNT = {}
        for treat in ('Rapa', 'DMSO'):
            fl = floors[f'{treat}_{tp}']
            m = ((obs['bait_label'] == 'No transfection') & (obs['treatment'] == treat)
                 & (obs['timepoint'] == tp)).values
            v = X[m, pi]
            medNT[treat] = float(np.median(np.where(np.isfinite(v), v, fl)))
        pe.append(medNT['Rapa'] - medNT['DMSO'])
    plate_rows.append({'bait': bait, 'partner': gene,
                       **{f'plate_effect_{TPL[t]}': round(v, 2) for t, v in zip(TPS, pe)},
                       'max_abs_plate_effect': round(float(np.max(np.abs(pe))), 2)})
plate_effects = pd.DataFrame(plate_rows).sort_values('max_abs_plate_effect', ascending=False)
print(f'plate effects computed for {len(PAIRS_5D)} bait-partner pairs '
      f'across {len(PANELS_5D)} baits (no figure; source data only)')
print(plate_effects.head(6).to_string(index=False))
'''.strip()

LEGEND = r'''
# ── Standalone legends, placed manually in the composite (as f3_a_legend) ──
COLOR_NS = '#D0D0D0'; COLOR_UP = '#E8806A'; COLOR_INTERACTOR = '#8B0000'
COLOR_BAIT = '#E8806A'; COLOR_BAIT_EDGE = '#000000'
C_R, C_D = '#E8806A', '#4A5D7C'

# Panel a legend. Two groups: what the marker SHAPE and FILL mean, and what the
# COLOUR means. The hollow diamond matters most -- it is how a construct that
# failed to enrich its own bait is marked, and it is the difference between
# "this pulldown did not work" and "this pulldown worked but caught no curated
# partner".
fig_lg = plt.figure(figsize=(7.4, 1.5))
ax_lg = fig_lg.add_axes([0, 0, 1, 1]); ax_lg.axis('off')
marker_h = [
    Line2D([0], [0], marker='D', ls='', markerfacecolor='#222',
           markeredgecolor='#222', markersize=8, label='Bait itself, enriched'),
    Line2D([0], [0], marker='D', ls='', markerfacecolor='none',
           markeredgecolor='#222', markeredgewidth=1.0, markersize=8,
           label='Bait itself, NOT enriched (construct failed)'),
    Line2D([0], [0], marker='o', ls='', markerfacecolor='#777',
           markeredgecolor='#777', markersize=8,
           label='Stage partner, enriched (FDR < 0.05, log$_2$ FC > 1)'),
    Line2D([0], [0], marker='o', ls='', markerfacecolor='none',
           markeredgecolor='#777', markeredgewidth=1.0, markersize=8,
           label='Stage partner, quantified but not enriched'),
]
lg1 = ax_lg.legend(handles=marker_h, loc='center left',
                   bbox_to_anchor=(0.0, 0.5), frameon=False, handlelength=1.0,
                   handletextpad=0.5, labelspacing=0.5, borderpad=0.2,
                   title='Marker', title_fontproperties={'weight': 'bold'})
lg1._legend_box.align = 'left'
ax_lg.add_artist(lg1)
stage_h = [Line2D([0], [0], marker='o', ls='', color=SC_A[k], markersize=8, label=k)
           for k in SC_A]
lg2 = ax_lg.legend(handles=stage_h, loc='center left',
                   bbox_to_anchor=(0.56, 0.5), frameon=False, handlelength=1.0,
                   handletextpad=0.5, labelspacing=0.42, borderpad=0.2,
                   title='Pathway stage', title_fontproperties={'weight': 'bold'})
lg2._legend_box.align = 'left'
savefig_all(fig_lg, OUT, 'suppfig6a_legend', dpi_png=600,
            bbox_inches='tight', pad_inches=0.05)
plt.show()

print('Saved suppfig6a_legend .[pdf|png|svg]')
'''.strip()

SRCDATA = r'''
# ── Source data ──
capture.to_csv(SRC / 'suppfig6A_stage_capture.csv', index=False)
# Every point drawn in panel a: the bait diamond and each stage-partner dot.
pt_rows = []
for r in rows_a:
    pt_rows.append({'bait': r['bait'], 'stage': r['stage'], 'gene': BAIT_GENE[r['bait']],
                    'is_bait': True, 'log2FC': r['bait_fc'], 'enriched': r['bait_sig']})
    for g, v, sg in r['pts']:
        pt_rows.append({'bait': r['bait'], 'stage': r['stage'], 'gene': g,
                        'is_bait': False, 'log2FC': round(v, 4), 'enriched': sg})
pd.DataFrame(pt_rows).to_csv(SRC / 'suppfig6A_recovery_points.csv', index=False)
plate_effects.to_csv(SRC / 'suppfig6B_plate_effects.csv', index=False)
# Per-well intensities for the 17 pairs across all five stage baits, INCLUDING
# the untransfected wells. This is not the source data for a panel any more:
# Supplementary Figure 6b shows only the seven pairs of the two main-figure
# baits and omits the untransfected wells, and its own table is written by
# nbs/fig5_rapamycin.ipynb. What is kept here is the evidence behind the
# plate-effect numbers above, which no figure displays.
# Per-well intensities for the 17 pairs across all five stage baits, INCLUDING
# the untransfected wells. This is not the source data for a panel any more:
# Supplementary Figure 6b shows only the seven pairs of the two main-figure
# baits and omits the untransfected wells, and its own table is written by
# nbs/fig5_rapamycin.ipynb. What is kept here is the evidence behind the
# plate-effect numbers above, which no figure displays.
rows = []
for bait, gene in PAIRS_5D:
    pi = adata.var_names.get_loc(gtp[gene])
    for tp in TPS:
        for treat in ('Rapa', 'DMSO'):
            for lab in (bait, 'No transfection'):
                m = ((obs['bait_label'] == lab) & (obs['treatment'] == treat)
                     & (obs['timepoint'] == tp)).values
                for idx in np.where(m)[0]:
                    v = X[idx, pi]
                    rows.append({'bait': bait, 'partner': gene, 'well_group': lab,
                                 'treatment': treat, 'timepoint': tp,
                                 'sample_id': obs.index[idx], 'well': obs.iloc[idx]['well'],
                                 'log2_intensity': float(v) if np.isfinite(v) else float('nan'),
                                 'detected': bool(np.isfinite(v)),
                                 'plate_floor': float(floors[f'{treat}_{tp}'])})
pd.DataFrame(rows).to_csv(SRC / 'suppfig6_plate_effect_well_intensities.csv', index=False)
print('source data written:')
for f in sorted(SRC.glob('*.csv')): print('  ', f.name)
'''.strip()


def build():
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell(
            '# Supplementary Figure 6 -- the full rapamycin result, all 22 constructs\n\n'
            '**a** Every construct as a volcano against its same-plate control, with the curated '
            'partners of its own autophagy stage marked (Rapa 2 h). **b** Per-construct performance: the bait\'s rank in '
            'its own pulldown, and the number of proteins it enriches. No pulldown-rank filter is '
            'applied, so failed constructs appear as failures rather than being removed. '
            'The 1 h plate is excluded throughout. Output -> `figures/suppfig6/`.'),
        new_code_cell(SETUP),
        new_markdown_cell('## Load it7 + stage curation + bait self-enrichment rank'), new_code_cell(LOAD),
        new_markdown_cell("## Set A' DE: each bait vs the untransfected wells on its own plate"), new_code_cell(DE),
        new_markdown_cell('## Panel a -- all constructs, volcanos with own-stage partners marked'), new_code_cell(PANEL_A),
        new_markdown_cell('## Plate effects (source data only, no figure)'), new_code_cell(PLATE_EFFECTS),
        new_markdown_cell('## Standalone legends'), new_code_cell(LEGEND),
        new_markdown_cell('## Source data'), new_code_cell(SRCDATA),
    ]
    nb.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}}
    nbf.write(nb, str(HERE / 'suppfig6.ipynb'))
    print('wrote suppfig6.ipynb')


if __name__ == '__main__':
    build()
