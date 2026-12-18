"""
Generate fig5_rapamycin.ipynb -- the RAPAMYCIN/AUTOPHAGY half of Figure 5.

Figure 5 combines two experiments, so it has one generator per half: this one
produces panel d, and the TNFR1 panels are generated separately. Both write
into figures/figure5/.

Built on results/rapamycin_it7_500spd/: the 22-construct autophagy panel
in HEK293F suspension, 10 plates x 5 timepoints, 958 of 960 samples, 4,540
protein groups.

Produces Fig 5d: five baits, each showing the curated partners of its own pathway
stage as median(Rapa) - median(DMSO) over time. The TNFR1 half is integrated
separately. Output -> figures/figure5/.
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
OUT = FIGURES / 'figure5'; SRC = OUT / 'source_data'
OUT.mkdir(parents=True, exist_ok=True); SRC.mkdir(parents=True, exist_ok=True)
print('OUT =', OUT)
'''.strip()

LOAD = r'''
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from adjustText import adjust_text

# The 22-construct autophagy panel in HEK293F suspension, 10 plates,
# 5 timepoints, 958/960 samples, 4,540 protein groups.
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
print(f'{DS}: {adata.shape}, per-plate floors '
      f'{min(floors.values()):.2f}-{max(floors.values()):.2f}')

# The Rapa_1h plate carries a uniform, bait-independent lift (DYNC1H1 +1.06 log2
# in Rapa vs DMSO across every bait) while global median intensity is unchanged,
# so it is excluded from the figure.
TPS = ['0.25h', '0.5h', '2h', '4h']
TPL = {'0.25h': '15m', '0.5h': '30m', '2h': '2h', '4h': '4h'}
MIN_HALF = 2.0   # noise floor; a flat panel must not be magnified into signal

AUTOPHAGY_STAGES = {
    'mTOR inhibition':           {'MTOR','RPTOR','MLST8','AKT1S1','DEPTOR','FKBP1A'},
    'Initiation (ULK1 complex)': {'ULK1','ATG13','RB1CC1','ATG101'},
    'Nucleation (PI3K-III)':     {'BECN1','PIK3C3','PIK3R4','ATG14','NRBF2','UVRAG'},
    'Transport (dynein)':        {'DYNLL1','DYNLL2','DYNC1H1','DYNC1I2','DYNC1LI1'},
}
# Partners are listed explicitly rather than derived from a detection filter, so
# that each panel shows the subunits of its stage that the pulldown actually
# reaches. DEPTOR is deliberately ABSENT from the FKBP1-ALFA panel: it is
# quantified in 0 of 4 wells in BOTH arms at every timepoint there, so any trace
# would be drawn entirely from the imputation floor. It is shown in the
# MLST8-ALFA panel, where it is measured (4/4 vs 4/4 at 2 h).
# The full 22-construct map, defined once here so the main-figure panels, the
# supplementary delta panels and the Set A' contrasts cannot disagree.
STAGES_ALL = {
    'mTOR inhibition':           {'MTOR','RPTOR','MLST8','AKT1S1','DEPTOR','FKBP1A'},
    'Initiation (ULK1 cpx)':     {'ULK1','ATG13','RB1CC1','ATG101'},
    'Nucleation (PI3K-III)':     {'BECN1','PIK3C3','PIK3R4','ATG14','NRBF2','UVRAG'},
    'Elongation (ATG12/WIPI)':   {'ATG7','ATG10','ATG12','ATG5','ATG16L1','WIPI1','WIPI2',
                                  'WDR45','WDR45B'},
    'LC3 conjugation':           {'ATG3','ATG4A','ATG4B','ATG4C','ATG4D','MAP1LC3A','MAP1LC3B',
                                  'MAP1LC3C','GABARAP','GABARAPL1','GABARAPL2'},
    'Transport (dynein)':        {'DYNLL1','DYNLL2','DYNC1H1','DYNC1I2','DYNC1LI1'},
}
BAIT_GENE_ALL = {
    'FKBP1-ALFA':'FKBP1A','MLST8-ALFA':'MLST8','ALFA-ULK1-EAT':'ULK1','ULK1-EAT-ALFA':'ULK1',
    'ALFA-ATG13':'ATG13','ATG13-ALFA':'ATG13','ALFA-FIP200-NTD':'RB1CC1','FIP200-NTD-ALFA':'RB1CC1',
    'ALFA-ATG101':'ATG101','ATG101-ALFA':'ATG101','ALFA-BECN1':'BECN1','BECN1-ALFA':'BECN1',
    'BECN1-ALFA†':'BECN1','ALFA-ATG14':'ATG14','ATG14-ALFA':'ATG14','ALFA-WIPI2':'WIPI2',
    'WIPI2-ALFA':'WIPI2','ALFA-ATG4B':'ATG4B','ATG4B-ALFA':'ATG4B','ALFA-LC3B':'MAP1LC3B',
    'LC3B-ALFA':'MAP1LC3B','DYNLL1-ALFA':'DYNLL1',
}
BAIT_STAGE_ALL = {b: next(st for st, g in STAGES_ALL.items() if BAIT_GENE_ALL[b] in g)
                  for b in BAIT_GENE_ALL}
ORDER_ALL = sorted(BAIT_GENE_ALL,
                   key=lambda b: (list(STAGES_ALL).index(BAIT_STAGE_ALL[b]), b))

# Figure 5d is FKBP1 and MLST8 only. BECN1 was dropped from the main figure:
# its one apparently rapamycin-dependent partner, PIK3C3, is detected only
# intermittently and sits at ~19-20 log2 in BOTH arms whenever it IS quantified,
# so the apparent change is produced by how many wells fell to the imputation
# floor rather than by a change in amount. The two other BECN1 constructs give
# the opposite sign, and PIK3R4 -- quantified in 4/4 wells throughout the same
# pulldown -- is flat. BECN1-ALFA is therefore shown in Supplementary Figure 8
# with the other constructs, not in the main figure.
#
# Panels are emitted as SEPARATE files, numbered i and ii, so the pathway cartoon
# can be placed beside them in Illustrator.
PANELS = [
    ('FKBP1-ALFA', 'FKBP1A', 'mTOR inhibition', ['MLST8','MTOR','RPTOR'], 'i'),
    ('MLST8-ALFA', 'MLST8',  'mTOR inhibition', ['FKBP1A','DEPTOR','RPTOR','MTOR'], 'ii'),
]
# Each panel carries its own legend, so colour only has to separate traces WITHIN
# a panel; one set from the paper's palette is reused everywhere. Partners are
# ordered by how much they move, so the salmon trace is always the largest change.
PANEL_COLORS = [COLOR_UP, '#4A5D7C', '#5B9279', '#C48BB0']


def wells(bait, gene, treat, tp):
    pg = gtp.get(gene)
    if pg is None:
        return None
    i = adata.var_names.get_loc(pg)
    m = ((obs['bait_label'] == bait) & (obs['treatment'] == treat)
         & (obs['timepoint'] == tp)).values
    return X[m, i]


def filled(bait, gene, treat, tp):
    """Well values with missing entries set to that plate's own floor.

    Returns (values, detected_mask). The mask is what distinguishes a measured
    ratio from a detection event, and is carried through to the markers.
    """
    v = wells(bait, gene, treat, tp)
    if v is None:
        return None, None
    det = np.isfinite(v)
    return np.where(det, v, floors[f'{treat}_{tp}']), det


def delta(bait, gene):
    """median(Rapa) - median(DMSO) per timepoint; missing filled at plate floor."""
    out = []
    for tp in TPS:
        r, _ = filled(bait, gene, 'Rapa', tp)
        d, _ = filled(bait, gene, 'DMSO', tp)
        out.append(float(np.median(r)) - float(np.median(d)))
    return np.array(out)


def measurable(bait, gene):
    """Quantified in >=3 of 4 wells, in EITHER arm, at >=1 timepoint.

    Without this a partner that is never actually detected contributes a trace
    drawn entirely from the imputation floor -- a flat line made of nothing. It
    is the rule that keeps DEPTOR out of the FKBP1-ALFA panel (0/4 everywhere)
    while keeping MLST8 in it (0/4 early, 4/4 from 2 h).
    """
    if gtp.get(gene) is None:
        return False
    for tp in TPS:
        for treat in ('Rapa', 'DMSO'):
            v = wells(bait, gene, treat, tp)
            if v is not None and int(np.isfinite(v).sum()) >= 3:
                return True
    return False


def panel_series(bait, partners):
    """Partners of one bait, largest mover first -- the order that sets colour."""
    s = [(g, delta(bait, g)) for g in partners if gtp.get(g) is not None]
    s.sort(key=lambda gd: -float(np.max(np.abs(gd[1]))))
    return s


# Resolved once, so the delta plot and the replicate plot below it cannot drift
# apart on which partner is which colour.
COLOR_OF = {(b, g): PANEL_COLORS[i % len(PANEL_COLORS)]
            for b, bg, st, ps, _ in PANELS
            for i, (g, _) in enumerate(panel_series(b, ps))}


'''.strip()

PANEL_D = r'''
# Fig 5d -- one standalone panel per bait, written as separate files (i, ii) so
# the pathway cartoon can be placed next to them in Illustrator.
#
# Each panel is median(Rapa) - median(DMSO) over time for the curated partners of
# that bait's stage. NOTE a change involving a protein absent from one arm
# reflects DETECTION; its magnitude is set by the imputation floor, not by a
# measured ratio. The single wells behind every trace are Supplementary Figure 7.
PANEL_SIZE = (3.4, 3.4)
for bait, bgene, stage, partners, numeral in PANELS:
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    handles, pmax = [], 0.0
    for gene, d in panel_series(bait, partners):
        col = COLOR_OF[(bait, gene)]
        pmax = max(pmax, float(np.max(np.abs(d))))
        ax.plot(range(len(TPS)), d, '-', color=col, lw=2.3, zorder=4, solid_capstyle='round')
        ax.plot(range(len(TPS)), d, 'o', color=col, ms=5.6, zorder=5)
        handles.append(Line2D([], [], color=col, lw=2.3, marker='o', mfc=col, mec=col,
                              ms=5, label=gene))
    ax.axhline(0, color='#3F4070', lw=.7, ls=':', zorder=1)
    ax.set_xlim(-.35, len(TPS) - .65)
    half = max(MIN_HALF, pmax * 1.22); ax.set_ylim(-half, half)
    ax.set_xticks(range(len(TPS))); ax.set_xticklabels([TPL[t] for t in TPS], fontsize=ANNOT_SIZE)
    ax.tick_params(axis='y', labelsize=ANNOT_SIZE)
    ax.grid(True, axis='y', alpha=.18, lw=.5, color='#888'); ax.set_axisbelow(True)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    ax.set_title(bait, fontsize=TICK_SIZE, fontweight='bold', pad=12)
    ax.text(.5, 1.012, stage, transform=ax.transAxes, ha='center', va='bottom',
            fontsize=7.2, color='#666', style='italic')
    ax.set_xlabel('Time', fontweight='bold', fontsize=9)
    ax.set_ylabel('Δ log2 intensity\nRapamycin − DMSO', fontweight='bold', fontsize=8.5)
    ax.legend(handles=handles, frameon=False, fontsize=7.6,
              ncol=2 if len(handles) > 2 else 1, loc='upper center',
              bbox_to_anchor=(.5, -.235), columnspacing=.9, handlelength=1.3,
              handletextpad=.4, labelspacing=.35, borderpad=0)
    fig.subplots_adjust(left=.235, right=.975, top=.845, bottom=.285)
    stem = f'f5_d_{numeral}_{bgene.lower()}'
    savefig_all(fig, OUT, stem)
    plt.show()
    lo, hi = ax.get_ylim()
    print(f'  {numeral:<3} {stem:<20} {bait:<12} ylim {lo:6.2f} .. {hi:5.2f}  '
          f'{PANEL_SIZE[0]:.1f} x {PANEL_SIZE[1]:.1f} in')
'''.strip()

SUPP_WELLS = r'''
# Supplementary Figure 6b -- the single wells behind Figure 5d, ONE PANEL PER
# bait-partner pair, as rapamycin-vs-DMSO boxplots.
#
# Generated HERE rather than in build_suppfig6.py because it shares the bait,
# partner and colour definitions with Figure 5d; splitting them across two
# generators is how a supplementary panel silently stops matching the main
# figure it is supposed to explain. It is written into figures/suppfig6/, where
# It is panel b of Supplementary Figure 6.
#
# The untransfected wells are deliberately left out. The plate effect they
# measure is reported in figures/suppfig6/source_data/suppfig6B_plate_effects.csv.
#
# Filled box = rapamycin, open box = DMSO; the colour is the partner's colour in
# Figure 5d. Dots are the individual wells; open dots are wells where the protein
# was not quantified, placed at that plate's imputation floor (dotted line), so a
# step that is really a DETECTION event rather than a measured ratio stays
# visible.
SUPP_OUT = FIGURES / 'suppfig6'; SUPP_OUT.mkdir(parents=True, exist_ok=True)
# COLOUR ENCODES THE ARM here: salmon for rapamycin, dark blue for vehicle. The
# partner is named in the panel title, so colour is free to carry the comparison.
C_R, C_D = '#E8806A', '#4A5D7C'
PAIRS_W = [(b, g) for b, bg, st, ps, _ in PANELS for g, _ in panel_series(b, ps)]
# Columns chosen to balance the rows rather than fixed at 6: with 7 pairs a
# 6-wide grid leaves a row holding a single panel.
NC = min(6, max(3, int(np.ceil(len(PAIRS_W) / 2))))
NR = int(np.ceil(len(PAIRS_W) / NC))
FIGSIZE_W = (12.0, 2.05 * NR)
GW = 0.78
fig = plt.figure(figsize=FIGSIZE_W)
gs = gridspec.GridSpec(NR, NC, figure=fig, hspace=.52, wspace=.32,
                       top=1 - 0.38 / FIGSIZE_W[1], bottom=0.52 / FIGSIZE_W[1],
                       left=.055, right=.99)
rng = np.random.default_rng(0)
slot = GW / 2
for i, (bait, gene) in enumerate(PAIRS_W):
    ax = fig.add_subplot(gs[divmod(i, NC)])
    pi = adata.var_names.get_loc(gtp[gene])
    for j, tp in enumerate(TPS):
        for ai, (treat, ccol) in enumerate((('Rapa', C_R), ('DMSO', C_D))):
            fl = floors[f'{treat}_{tp}']
            m = ((obs['bait_label'] == bait) & (obs['treatment'] == treat)
                 & (obs['timepoint'] == tp)).values
            v = X[m, pi]; det = np.isfinite(v); vv = np.where(det, v, fl)
            xc = j - GW / 2 + slot * ai + slot / 2
            xs = xc + rng.uniform(-slot * .20, slot * .20, size=vv.size)
            ax.scatter(xs[det], vv[det], s=26, c=ccol, lw=0, alpha=.95, zorder=4)
            ax.scatter(xs[~det], vv[~det], s=26, facecolors='none', edgecolors=ccol,
                       lw=.9, zorder=3)
            ax.plot([xc - slot * .34, xc + slot * .34], [fl, fl], color=ccol,
                    lw=.8, ls=':', alpha=.65, zorder=1)
    ax.set_xlim(-.55, len(TPS) - .45)
    ax.set_xticks(range(len(TPS))); ax.set_xticklabels([TPL[t] for t in TPS], fontsize=VOLCANO_LABEL_SIZE)
    ax.tick_params(labelsize=VOLCANO_LABEL_SIZE)
    ax.grid(axis='y', alpha=.15, lw=.5); ax.set_axisbelow(True)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    ax.set_title(f'{gene} ({bait})', fontsize=8.2, fontweight='bold', pad=4)
    if divmod(i, NC)[1] == 0:
        ax.set_ylabel('log2 intensity', fontsize=7.5, fontweight='bold')
    if divmod(i, NC)[0] == NR - 1:
        ax.set_xlabel('Time', fontsize=7.5, fontweight='bold')
for j in range(len(PAIRS_W), NR * NC):
    fig.add_subplot(gs[divmod(j, NC)]).axis('off')
savefig_all(fig, SUPP_OUT, 'suppfig6b_single_wells')
plt.show()
print(f'Supp 6b: {len(PAIRS_W)} bait-partner panels '
      f'({NR} x {NC}), {FIGSIZE_W[0]:.1f} x {FIGSIZE_W[1]:.1f} in')

fig_lg = plt.figure(figsize=(3.0, 1.2))
ax_lg = fig_lg.add_axes([0, 0, 1, 1]); ax_lg.axis('off')
ax_lg.legend(handles=[
    Line2D([], [], marker='o', ls='', color=C_R, ms=8, label='Rapamycin well'),
    Line2D([], [], marker='o', ls='', color=C_D, ms=8, label='Vehicle (DMSO) well'),
    Line2D([], [], marker='o', ls='', mfc='none', mec='#555', mew=1.0, ms=8,
           label='Not quantified (at plate floor)'),
], loc='center left', frameon=False, handlelength=1.0, handletextpad=.5,
   labelspacing=.5, borderpad=.2)
savefig_all(fig_lg, SUPP_OUT, 'suppfig6b_legend', dpi_png=600,
            bbox_inches='tight', pad_inches=0.05)
plt.show()
'''.strip()

SUPP_DELTA = r'''
# Supplementary Figure 7a -- the Figure 5d delta plot for every OTHER construct.
#
# Figure 5d shows three baits. This panel gives the same quantity,
# median(Rapa) - median(DMSO) against its own stage partners, for the remaining
# constructs, so the main figure's three are not a silent selection: the reader
# can see what the other pulldowns did, including the ones that did nothing.
#
# A partner is shown only if it is actually quantified somewhere (see
# measurable()); otherwise the trace would be drawn from the imputation floor.
# Constructs with no measurable stage partner at all still get a panel, labelled
# as such, because "this bait recovered none of its complex" is a result.
#
# Two things make this panel readable as evidence rather than as 20 unrelated
# plots:
#
# COLOUR IS FIXED PER GENE within a stage, not assigned by trace magnitude. The
# same partners recur across every construct of a stage (seven panels share the
# ULK1 complex), and a palette that reshuffles per panel makes it impossible to
# follow one partner across constructs.
#
# MARKERS DISTINGUISH MEASURED FROM DETECTION-DRIVEN points: solid where at
# least 3 of 4 wells were quantified in BOTH arms, hollow otherwise. Without
# this the panel shows unexplained swings of 10 log2 that are produced by the
# imputation floor, which argues against the very claim the panel supports.
GENE_COLOR = {}
for _st, _genes in STAGES_ALL.items():
    for _i, _g in enumerate(sorted(_genes)):
        GENE_COLOR[(_st, _g)] = PANEL_COLORS[_i % len(PANEL_COLORS)]
MIN_DET_SUPP = 3
SUPP7_OUT = FIGURES / 'suppfig7'; SUPP7_OUT.mkdir(parents=True, exist_ok=True)
OTHERS = [b for b in ORDER_ALL if b not in {p[0] for p in PANELS}]
NC = 5; NR = int(np.ceil(len(OTHERS) / NC))
FIGSIZE_S = (12.0, 2.35 * NR)
fig = plt.figure(figsize=FIGSIZE_S)
gs = gridspec.GridSpec(NR, NC, figure=fig, hspace=1.02, wspace=.34,
                       top=1 - 0.34 / FIGSIZE_S[1], bottom=0.34 / FIGSIZE_S[1],
                       left=.055, right=.99)
empty = []
for i, bait in enumerate(OTHERS):
    ax = fig.add_subplot(gs[divmod(i, NC)])
    stage = BAIT_STAGE_ALL[bait]
    partners = sorted(STAGES_ALL[stage] - {BAIT_GENE_ALL[bait]})
    series = [(g, delta(bait, g)) for g in partners if measurable(bait, g)]
    series.sort(key=lambda gd: -float(np.max(np.abs(gd[1]))))
    handles, pmax = [], 0.0
    for ci, (gene, d) in enumerate(series):
        col = GENE_COLOR[(stage, gene)]
        pmax = max(pmax, float(np.max(np.abs(d))))
        solid = []
        for tp in TPS:
            _, rdet = filled(bait, gene, 'Rapa', tp)
            _, ddet = filled(bait, gene, 'DMSO', tp)
            solid.append(int(rdet.sum()) >= MIN_DET_SUPP
                         and int(ddet.sum()) >= MIN_DET_SUPP)
        solid = np.array(solid)
        xs = np.arange(len(TPS))
        ax.plot(xs, d, '-', color=col, lw=1.8, zorder=4, solid_capstyle='round')
        ax.plot(xs[solid], d[solid], 'o', color=col, ms=4.2, zorder=5)
        ax.plot(xs[~solid], d[~solid], 'o', mfc='white', mec=col, mew=1.1,
                ms=4.2, zorder=5)
        handles.append(Line2D([], [], color=col, lw=1.8, marker='o', mfc=col, mec=col,
                              ms=4, label=gene))
    if not series:
        empty.append(bait)
        ax.text(.5, .5, 'no stage partner\nquantified', transform=ax.transAxes,
                ha='center', va='center', fontsize=VOLCANO_LABEL_SIZE, color='#999', style='italic')
    ax.axhline(0, color='#3F4070', lw=.7, ls=':', zorder=1)
    ax.set_xlim(-.35, len(TPS) - .65)
    half = max(MIN_HALF, pmax * 1.22); ax.set_ylim(-half, half)
    ax.set_xticks(range(len(TPS))); ax.set_xticklabels([TPL[t] for t in TPS], fontsize=VOLCANO_LABEL_SIZE)
    ax.tick_params(axis='y', labelsize=VOLCANO_LABEL_SIZE)
    ax.grid(True, axis='y', alpha=.18, lw=.5, color='#888'); ax.set_axisbelow(True)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    ax.set_title(bait, fontsize=8.4, fontweight='bold', pad=9)
    ax.text(.5, 1.015, stage, transform=ax.transAxes, ha='center', va='bottom',
            fontsize=6.2, color='#666', style='italic')
    if divmod(i, NC)[1] == 0:
        ax.set_ylabel('Δ log2 intensity\nRapa − DMSO', fontsize=7.2, fontweight='bold')
    if divmod(i, NC)[0] == NR - 1:
        ax.set_xlabel('Time', fontsize=7.2, fontweight='bold')
    if handles:
        ax.legend(handles=handles, frameon=False, fontsize=6.0,
                  ncol=2 if len(handles) > 2 else 1, loc='upper center',
                  bbox_to_anchor=(.5, -.30), columnspacing=.7, handlelength=1.1,
                  handletextpad=.3, labelspacing=.25, borderpad=0)
for j in range(len(OTHERS), NR * NC):
    fig.add_subplot(gs[divmod(j, NC)]).axis('off')
savefig_all(fig, SUPP7_OUT, 'suppfig7a_other_baits')
plt.show()
print(f'Supp 7: {len(OTHERS)} constructs ({NR} x {NC}), '
      f'{FIGSIZE_S[0]:.1f} x {FIGSIZE_S[1]:.1f} in')

fig_lg = plt.figure(figsize=(3.4, 0.9))
ax_lg = fig_lg.add_axes([0, 0, 1, 1]); ax_lg.axis('off')
ax_lg.legend(handles=[
    Line2D([], [], marker='o', ls='', color='#555', ms=6,
           label='≥3 of 4 wells quantified in both arms'),
    Line2D([], [], marker='o', ls='', mfc='white', mec='#555', mew=1.1, ms=6,
           label='Detection-driven (value set by imputation floor)'),
], loc='center left', frameon=False, handlelength=1.0, handletextpad=.5,
   labelspacing=.5, borderpad=.2)
savefig_all(fig_lg, SUPP7_OUT, 'suppfig7a_legend', dpi_png=600,
            bbox_inches='tight', pad_inches=0.05)
plt.show()
print(f'  no measurable stage partner: {len(empty)}'
      + (f" -> {', '.join(empty)}" if empty else ''))
'''.strip()

PANEL_E_DE = r'''
# Fig 5f needs a fold change per ARM, which the panel-d deltas do not provide.
# Each bait is scored against the untransfected wells of its own TIMEPOINT,
# POOLING the wells from both the rapamycin and the vehicle plate (8 wells).
#
# Why pooled rather than the same-plate control used in Supplementary Figure 6a:
# with a per-plate control the two axes have DIFFERENT baselines, so the distance
# from the diagonal is
#     y - x = (bait_Rapa - bait_DMSO) - (NT_Rapa - NT_DMSO)
# i.e. the drug effect MINUS however much the two untransfected plates happened
# to differ. That second term is not small. At 2 h, 526 of 4,415 groups have
# |NT_Rapa - NT_DMSO| > 1 log2, and 177 of 463 off-diagonal points were explained
# by it rather than by the drug. RB1CC1 in the ATG13-ALFA pulldown was the worst
# case: the untransfected DMSO wells detected it in 2 of 4 wells at ~23 log2,
# manufacturing a +6.55 "drug effect" where the bait wells themselves differ by
# -0.37.
#
# Pooling gives both arms the SAME baseline, so the term cancels exactly:
#     y - x = (bait_Rapa - NT_pool) - (bait_DMSO - NT_pool) = bait_Rapa - bait_DMSO
# which is precisely the quantity panel 5d plots. Measured effect: off-diagonal
# points fall 463 -> 265, of which plate-confounded 177 -> 12; r over enriched
# proteins rises to 0.81-0.97 and median |y-x| falls to 0.23-0.30 log2. Power
# also goes UP (8 control wells rather than 4), so more proteins pass, not fewer.
PLATES = [f'{t}_{tp}' for t in ('Rapa', 'DMSO')
          for tp in ['0.25h', '0.5h', '1h', '2h', '4h']]
BAIT_GENE, STAGES_E = BAIT_GENE_ALL, STAGES_ALL
BAIT_STAGE_E = BAIT_STAGE_ALL
ORDER_E = ORDER_ALL

contrasts = {}
for b in ORDER_E:
    for pl in PLATES:
        t = obs.index[(obs['bait_label'] == b) & (obs['plate'].astype(str) == pl)].tolist()
        tp_of_plate = pl.split('_', 1)[1]
        c = obs.index[(obs['timepoint'] == tp_of_plate)
                      & (obs['bait_label'] == 'No transfection')].tolist()
        if len(t) >= 2 and len(c) >= 2:
            contrasts[f'{b}|{pl}'] = {'target': t, 'control': c}
print(f'contrasts: {len(contrasts)}  (bait vs POOLED untransfected of that timepoint)')
adata.X = adata.layers[IMPUTED_LAYER].astype(np.float32)
res = bm_utils.run_ebayes_matched(adata, contrasts, fdr_threshold=0.05, log2fc_threshold=1.0)

rows = []
for b in ORDER_E:
    stage = BAIT_STAGE_E[b]
    for tp in TPS:
        kR, kD = f'{b}|Rapa_{tp}', f'{b}|DMSO_{tp}'
        if kR not in res or kD not in res:
            continue
        dR = res[kR].reindex(adata.var_names); dD = res[kD].reindex(adata.var_names)
        for gene in sorted(STAGES_E[stage] - {BAIT_GENE[b]}):
            pg = gtp.get(gene)
            if pg is None:
                continue
            r, d = float(dR.loc[pg, 'log2FC']), float(dD.loc[pg, 'log2FC'])
            qR, qD = float(dR.loc[pg, 'FDR']), float(dD.loc[pg, 'FDR'])
            if not (np.isfinite(r) and np.isfinite(d)):
                continue
            sigR, sigD = (qR < .05 and r > 1), (qD < .05 and d > 1)
            rows.append(dict(bait=b, stage=stage, partner=gene, tp=TPL[tp],
                             rapa=r, dmso=d, qR=qR, qD=qD,
                             sigR=sigR, sigD=sigD, both=sigR and sigD))
arm = pd.DataFrame(rows)
print(f'bait x own-stage-partner x timepoint observations: {len(arm)}')
'''.strip()

PANEL_E = r"""
# Fig 5f -- is the module already assembled, or built by the drug?
#
# Within a timepoint, every protein is scored twice against the UNTRANSFECTED
# wells of its own plate: once in the vehicle arm (x) and once in the rapamycin
# arm (y). Comparing the two arms at the SAME timepoint keeps the plate pairing
# the experiment was designed around. A pulldown whose composition the drug does
# not change falls ON the diagonal; a contact created by rapamycin sits above it.
#
# EVERY quantified protein group is plotted, not just the curated partners, so the
# background they sit in is visible. The curated partners of the bait's own stage are then highlighted
# and labelled on top.
#
# One column per stage, using the best-performing construct for that stage,
# chosen from the data (see below) rather than by hand.

# ---- pick one construct per stage: most own-stage partners recovered across
# ---- the timecourse, ties broken by how well the bait enriches itself.
def _bait_rank(bait):
    bg = BAIT_GENE_ALL[bait]
    if bg not in gtp:
        return np.inf
    bi = adata.var_names.get_loc(gtp[bg])
    idx = np.where((obs["bait_label"] == bait).values)[0]
    rs = []
    for k in idx:
        row = X[k]
        if not np.isfinite(row[bi]):
            continue
        o = (-np.where(np.isfinite(row), row, -np.inf)).argsort()
        r = np.empty_like(o); r[o] = np.arange(len(o)) + 1
        rs.append(int(r[bi]))
    return float(np.median(rs)) if rs else np.inf


def _n_partners(bait):
    stage = BAIT_STAGE_ALL[bait]
    genes = [g for g in STAGES_ALL[stage] - {BAIT_GENE_ALL[bait]} if gtp.get(g)]
    n = 0
    for g in genes:
        pg = gtp[g]
        for tp in TPS:
            hit = False
            for arm_key in (f"{bait}|Rapa_{tp}", f"{bait}|DMSO_{tp}"):
                if arm_key in res:
                    d = res[arm_key]
                    if pg in d.index and float(d.loc[pg, "FDR"]) < .05 \
                       and float(d.loc[pg, "log2FC"]) > 1:
                        hit = True
            if hit:
                n += 1
                break
    return n


# A "good working bait" has to pull itself down first. Ranking on partner count
# alone picked ALFA-LC3B for LC3 conjugation, whose own bait protein is never
# quantified (rank inf) -- the C-terminal ALFA tag on LC3B is removed by ATG4B
# cleavage at Gly120. Require self-detection, then take the most partners.
SELF_RANK_MAX = 50
SEL = {}
for stage in STAGES_ALL:
    cands = [b for b in ORDER_ALL if BAIT_STAGE_ALL[b] == stage]
    working = [b for b in cands if _bait_rank(b) <= SELF_RANK_MAX]
    pool = working or cands          # fall back if a stage has no working bait
    if pool:
        SEL[stage] = max(pool, key=lambda b: (_n_partners(b), -_bait_rank(b)))
print("construct chosen per stage (partners recovered, bait rank):")
for stage, b in SEL.items():
    r = _bait_rank(b)
    flag = "" if r <= SELF_RANK_MAX else "   <- no self-enriching construct in this stage"
    print(f"  {stage:<26} {b:<16} {_n_partners(b)} partners, "
          f"bait rank {r:.0f}{flag}")

SC = {"mTOR inhibition":"#C0392B", "Initiation (ULK1 cpx)":"#4A5D7C",
      "Nucleation (PI3K-III)":"#5B9279", "Elongation (ATG12/WIPI)":"#C48BB0",
      "LC3 conjugation":"#A6705C", "Transport (dynein)":"#B9A06B"}
STAGE_ORDER = [st for st in STAGES_ALL if st in SEL]
MAX_LAB = 6

# per-column limits, shared down the column so the timecourse is comparable
collim = {}
for stage in STAGE_ORDER:
    bait = SEL[stage]; vals = []
    for tp in TPS:
        for k in (f"{bait}|Rapa_{tp}", f"{bait}|DMSO_{tp}"):
            if k in res:
                v = res[k]["log2FC"].to_numpy(dtype=float)
                vals.append(v[np.isfinite(v)])
    v = np.concatenate(vals) if vals else np.array([0.0, 1.0])
    lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
    pad = .06 * (hi - lo)
    collim[stage] = (lo - pad, hi + pad)

def draw_armcorr(timepoints, out_dir, stem, figsize, label_rows=True):
    '''One column per stage, one row per timepoint. Returns the stats table.'''
    fig, axes = plt.subplots(len(timepoints), len(STAGE_ORDER), figsize=figsize,
                             squeeze=False)
    stats_rows = []
    for ci, stage in enumerate(STAGE_ORDER):
        bait = SEL[stage]
        partners = sorted(g for g in STAGES_ALL[stage] - {BAIT_GENE_ALL[bait]} if gtp.get(g))
        col = SC[stage]
        for ri, tp in enumerate(timepoints):
            ax = axes[ri][ci]
            kR, kD = f"{bait}|Rapa_{tp}", f"{bait}|DMSO_{tp}"
            lim = collim[stage]
            ax.plot(lim, lim, ls="--", lw=.8, color="#bbb", zorder=1)
            if kR in res and kD in res:
                dR = res[kR].reindex(adata.var_names); dD = res[kD].reindex(adata.var_names)
                y = dR["log2FC"].to_numpy(dtype=float); x = dD["log2FC"].to_numpy(dtype=float)
                ok = np.isfinite(x) & np.isfinite(y)
                ax.scatter(x[ok], y[ok], s=2.2, c="#D8D8D8", lw=0, zorder=2, rasterized=True)
                rr = float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() > 2 else np.nan
                # r across ALL proteins is dominated by the thousands of
                # non-enriched groups sitting in a blob at the origin, where the
                # two arms agree only because both are near zero. The informative
                # number is over proteins the pulldown actually brought down.
                qR = dR["FDR"].to_numpy(dtype=float); qD = dD["FDR"].to_numpy(dtype=float)
                enr = ok & (((qR < .05) & (y > 1)) | ((qD < .05) & (x > 1)))
                rr_e = (float(np.corrcoef(x[enr], y[enr])[0, 1])
                        if enr.sum() > 2 else np.nan)
                pts = []
                for g in partners:
                    i = adata.var_names.get_loc(gtp[g])
                    if not (np.isfinite(x[i]) and np.isfinite(y[i])):
                        continue
                    pts.append((g, float(x[i]), float(y[i])))
                if pts:
                    ax.scatter([q[1] for q in pts], [q[2] for q in pts], s=26, c=col,
                               lw=.5, edgecolors="white", zorder=4)
                lab = sorted(pts, key=lambda q: -max(abs(q[1]), abs(q[2])))[:MAX_LAB]
                texts = [ax.text(q[1], q[2], q[0],
                                 fontsize=6.4 if len(timepoints) == 1 else 5.6,
                                 fontweight="bold", color=col, zorder=6) for q in lab]
                if texts:
                    adjust_text(texts, ax=ax, expand=(1.15, 1.3),
                                arrowprops=dict(arrowstyle="-", color="#aaa", lw=.35))
                # Reported statistic is the median distance from the diagonal,
                # not r. With both arms now sharing a baseline, that distance IS
                # the drug effect, so it is the quantity the claim rests on; r
                # only measures linear association and would not notice a
                # uniform shift of every protein in one arm. r is kept in the
                # source data for reference.
                md = (float(np.median(np.abs(y[enr] - x[enr])))
                      if enr.sum() else float("nan"))
                stats_rows.append({"stage": stage, "bait": bait, "timepoint": TPL[tp],
                                   "n_proteins": int(ok.sum()),
                                   "n_enriched": int(enr.sum()),
                                   "median_abs_dev": None if np.isnan(md) else round(md, 3),
                                   "r_enriched": None if np.isnan(rr_e) else round(rr_e, 3),
                                   "r_all": round(rr, 3),
                                   "n_stage_partners": len(pts)})
                ax.text(.96, .05,
                        f"median |Δ| = {md:.2f}\nn = {enr.sum():,} enriched",
                        transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=6.3 if len(timepoints) == 1 else 5.8, color="#555")
            else:
                ax.text(.5, .5, "not measured", transform=ax.transAxes, ha="center",
                        va="center", fontsize=VOLCANO_LABEL_SIZE, color="#999", style="italic")
            ax.set_xlim(*lim); ax.set_ylim(*lim)
            ax.tick_params(labelsize=6.5)
            for sp in ("top", "right"): ax.spines[sp].set_visible(False)
            if ri == 0:
                ax.set_title(f"{bait}\n{stage}", fontsize=7.6, fontweight="bold", pad=6)
            if ci == 0:
                pre = f"{TPL[tp]}\n" if label_rows else ""
                ax.set_ylabel(pre + "log$_2$ FC, rapamycin", fontsize=7.2,
                              fontweight="bold")
            if ri == len(timepoints) - 1:
                ax.set_xlabel("log$_2$ FC, DMSO", fontsize=7.2, fontweight="bold")
    bottom = .215 if len(timepoints) == 1 else .058
    top = .785 if len(timepoints) == 1 else .915
    fig.subplots_adjust(left=.065, right=.99, top=top, bottom=bottom,
                        wspace=.26, hspace=.30)
    savefig_all(fig, out_dir, stem)
    plt.show()
    return pd.DataFrame(stats_rows)


# Main figure: 2 h only. It carries by far the most enriched proteins, shows no
# directional bias between the arms and the tightest agreement of the four.
arm_stats_main = draw_armcorr(['2h'], OUT, 'f5_f_armcorr_2h', (12.0, 3.2),
                              label_rows=False)
print(arm_stats_main.to_string(index=False))

# Supplementary: the full timecourse.
SUPP7_OUT = FIGURES / 'suppfig7'; SUPP7_OUT.mkdir(parents=True, exist_ok=True)
arm_stats = draw_armcorr(TPS, SUPP7_OUT, 'suppfig7b_armcorr_timecourse', (12.0, 8.6))
print(arm_stats.to_string(index=False))

fig_lg = plt.figure(figsize=(3.0, 1.1))
ax_lg = fig_lg.add_axes([0, 0, 1, 1]); ax_lg.axis("off")
ax_lg.legend(handles=[
    Line2D([], [], marker="o", ls="", color="#D8D8D8", ms=6,
           label="All quantified protein groups"),
    Line2D([], [], marker="o", ls="", color="#777", ms=7, mec="white", mew=.6,
           label="Curated partner of the bait's stage"),
], loc="center left", frameon=False, handlelength=1.0, handletextpad=.5,
   labelspacing=.5, borderpad=.2)
for _tgt, _stem in ((OUT, "f5_f_legend"), (SUPP7_OUT, "suppfig7b_legend")):
    savefig_all(fig_lg, _tgt, _stem, dpi_png=600,
                bbox_inches="tight", pad_inches=0.05)
plt.show()
""".strip()

SRCDATA = r'''
# ── Source data ──
rows = []
for bait, bgene, stage, partners, _ in PANELS:
    for gene in partners:
        if gtp.get(gene) is None:
            continue
        d = delta(bait, gene)
        for j, tp in enumerate(TPS):
            n = {}
            for treat in ('Rapa', 'DMSO'):
                v = wells(bait, gene, treat, tp)
                n[treat] = (int(np.isfinite(v).sum()), int(v.size))
            rows.append({'bait': bait, 'stage': stage, 'partner': gene, 'timepoint': tp,
                         'delta_log2_rapa_minus_dmso': float(d[j]),
                         'rapa_wells_detected': n['Rapa'][0], 'rapa_wells': n['Rapa'][1],
                         'dmso_wells_detected': n['DMSO'][0], 'dmso_wells': n['DMSO'][1],
                         'plate_floor_rapa': float(floors[f'Rapa_{tp}']),
                         'plate_floor_dmso': float(floors[f'DMSO_{tp}'])})
pd.DataFrame(rows).to_csv(SRC / 'figure5D_delta_and_detection.csv', index=False)
arm.to_csv(SRC / 'figure5F_arm_foldchanges.csv', index=False)
arm_stats_main.to_csv(SRC / 'figure5F_2h_stats.csv', index=False)

# ── Supplementary Figures 6b, 7a, 7b ──────────────────────────────────────────
# These panels are drawn by this notebook, so their source data is written here.
S6 = FIGURES / 'suppfig6' / 'source_data'; S6.mkdir(parents=True, exist_ok=True)
S7 = FIGURES / 'suppfig7' / 'source_data'; S7.mkdir(parents=True, exist_ok=True)

# Supp 6b: every well drawn, for the pairs the panel actually shows.
rows = []
for bait, gene in PAIRS_W:
    pi = adata.var_names.get_loc(gtp[gene])
    for tp in TPS:
        for treat in ('Rapa', 'DMSO'):
            m = ((obs['bait_label'] == bait) & (obs['treatment'] == treat)
                 & (obs['timepoint'] == tp)).values
            for idx in np.where(m)[0]:
                v = X[idx, pi]
                rows.append({'bait': bait, 'partner': gene, 'treatment': treat,
                             'timepoint': tp, 'sample_id': obs.index[idx],
                             'log2_intensity': float(v) if np.isfinite(v) else None,
                             'quantified': bool(np.isfinite(v)),
                             'plate_floor': float(floors[f'{treat}_{tp}'])})
pd.DataFrame(rows).to_csv(S6 / 'suppfig6B_single_wells.csv', index=False)

# Supp 7a: the delta and the detection behind every trace, all 20 constructs.
rows = []
for bait in OTHERS:
    stage = BAIT_STAGE_ALL[bait]
    for gene in sorted(STAGES_ALL[stage] - {BAIT_GENE_ALL[bait]}):
        if not measurable(bait, gene):
            continue
        d = delta(bait, gene)
        for j, tp in enumerate(TPS):
            n = {}
            for treat in ('Rapa', 'DMSO'):
                v = wells(bait, gene, treat, tp)
                n[treat] = int(np.isfinite(v).sum())
            rows.append({'bait': bait, 'stage': stage, 'partner': gene, 'timepoint': tp,
                         'delta_log2_rapa_minus_dmso': round(float(d[j]), 4),
                         'rapa_wells_detected': n['Rapa'], 'dmso_wells_detected': n['DMSO'],
                         'detection_driven': not (n['Rapa'] >= MIN_DET_SUPP
                                                  and n['DMSO'] >= MIN_DET_SUPP)})
pd.DataFrame(rows).to_csv(S7 / 'suppfig7A_delta_other_baits.csv', index=False)

# Supp 7b: per-timepoint summary, and every point plotted. The panels show all
# quantified protein groups, so the summary alone would not let a reader redraw
# them; the full table carries both arms' fold change and FDR per protein.
arm_stats.to_csv(S7 / 'suppfig7B_per_timepoint_stats.csv', index=False)
rows = []
for stage in STAGE_ORDER:
    bait = SEL[stage]
    partners = set(STAGES_ALL[stage]) - {BAIT_GENE_ALL[bait]}
    pg2gene = {gtp[g]: g for g in partners if gtp.get(g)}
    for tp in TPS:
        kR, kD = f'{bait}|Rapa_{tp}', f'{bait}|DMSO_{tp}'
        if kR not in res or kD not in res:
            continue
        dR = res[kR].reindex(adata.var_names); dD = res[kD].reindex(adata.var_names)
        y = dR['log2FC'].to_numpy(dtype=float); x = dD['log2FC'].to_numpy(dtype=float)
        qR = dR['FDR'].to_numpy(dtype=float); qD = dD['FDR'].to_numpy(dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        for i in np.where(ok)[0]:
            pgx = adata.var_names[i]
            rows.append({'stage': stage, 'bait': bait, 'timepoint': TPL[tp],
                         'protein_group': pgx, 'gene': pg2gene.get(pgx, ''),
                         'curated_stage_partner': pgx in pg2gene,
                         'log2FC_dmso': round(float(x[i]), 4),
                         'log2FC_rapa': round(float(y[i]), 4),
                         'FDR_dmso': float(qD[i]), 'FDR_rapa': float(qR[i])})
allpts = pd.DataFrame(rows)
allpts.to_csv(S7 / 'suppfig7B_armcorr_all_proteins.csv.gz', index=False,
              compression='gzip')
allpts[allpts.timepoint == '2h'].to_csv(SRC / 'figure5F_2h_all_proteins.csv.gz',
                                        index=False, compression='gzip')
print(f'   supp 6b/7a/7b written; arm-correlation points {len(allpts):,} rows')
print('source data written:')
for f in sorted(SRC.glob('*.csv')): print('  ', f.name)
'''.strip()


def build():
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell(
            '# Figure 5 panels d and f -- rapamycin / autophagy (e is a schematic)\n\n'
            'Built on `results/rapamycin_it7_500spd/` (it7: 22 constructs, HEK293F '
            'suspension, 10 plates x 5 timepoints), directLFQ quantification with per-plate '
            'floor-only imputation.\n\n'
            '- **Panel d** -- five baits, each showing curated partners of its own autophagy '
            'stage as `median(Rapa) - median(DMSO)`, with the individual wells behind each '
            'summary line.\n'
            '- **Panel f** -- enrichment against untransfected wells in the rapamycin arm '
            'against the same in the vehicle arm, which separates preformed modules from '
            'drug-created contacts.\n\n'
            'The 1 h plate is excluded as a suspect plate. Output -> `figures/figure5/`.'),
        new_code_cell(SETUP),
        new_markdown_cell('## Load it7 + stage curation'), new_code_cell(LOAD),
        new_markdown_cell('## Fig 5d -- rapamycin-induced vs constitutive'), new_code_cell(PANEL_D),
        new_markdown_cell('## Supp Fig 6b -- single wells behind panel d'),
        new_code_cell(SUPP_WELLS),
        new_markdown_cell('## Supp Fig 7 -- delta plots, remaining constructs'),
        new_code_cell(SUPP_DELTA),
        new_markdown_cell("## Set A' fold changes per arm"), new_code_cell(PANEL_E_DE),
        new_markdown_cell('## Fig 5f -- arm correlation, one plot per timepoint'), new_code_cell(PANEL_E),
        new_markdown_cell('## Source data'), new_code_cell(SRCDATA),
    ]
    nb.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}}
    nbf.write(nb, str(HERE / 'fig5_rapamycin.ipynb'))
    print('wrote fig5_rapamycin.ipynb')


if __name__ == '__main__':
    build()
