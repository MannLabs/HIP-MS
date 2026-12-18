"""
Supplementary Figure 3 — (a) compact volcano grid for the curated baits NOT
shown in main Figure 3a, (b) annotated fraction and subunits recovered across
log2FC cut-offs, across FDR cut-offs, and the trade-off curve (one row), (c) bait abundance in the whole-proteome lysate, (d) bait overexpression from
the matched lysates, (e) the bait's rank in lysate vs pulldown and (f) overexpression vs
subunits recovered, (g) summed-fragment XIC fold changes vs GFP in lysate and
pulldown for EMC2 and PSMB5 and (h) example XICs (xic_enrichment/). Main Fig 3a shows 6 representative baits; this grid
shows the remaining 19, so there is no duplication. 293F 500 SPD, reads the
consolidated object from results/. Output -> figures/suppfig3/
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
OUT = TEST_OUT / 'suppfig3'; SRC = OUT / 'source_data'
OUT.mkdir(parents=True, exist_ok=True); SRC.mkdir(parents=True, exist_ok=True)
print(f'OUT = {OUT}  | style FDR={FDR} LFC={LFC}')
'''.strip()

LOAD = r'''
import json
import anndata as ad
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

COLOR_NS = '#D0D0D0'; COLOR_UP = '#E8806A'; COLOR_INTERACTOR = '#8B0000'
COLOR_BAIT = '#E8806A'; COLOR_BAIT_EDGE = '#000000'
LFC_VOLCANO = 1.0   # softer per-panel cutoff (matches main Fig 3a volcanos)

adata_de = ad.read_h5ad(RESULTS / '293F_500spd/adata_293F_500spd.h5ad')
adata_de = adata_de[:, adata_de.var['in_directlfq']].copy()
ptg = dict(zip(adata_de.var.index, adata_de.var['gene']))
from bm_utils import primary_groups
gtp = primary_groups(adata_de)
STRING_PHYS_MIN = 0.40   # STRING physical subnetwork
string = {k: {g for g, sc in v.items() if sc['score'] >= STRING_PHYS_MIN}
          for k, v in json.loads((PAPER / 'data/ref/string_physical_cache_293F.json').read_text()).items()}
cp     = json.loads((PAPER / 'data/ref/complex_portal_cache_293F.json').read_text())

# Baits shown in main Figure 3a (exclude them here to avoid duplication)
MAIN_SHOWCASE = {'PSMB5', 'POLR2H', 'EXOSC4', 'EMC2', 'COX5B', 'RBX1'}
GRID_BAITS = [b for b in CURATED if b not in MAIN_SHOWCASE]
print(f'Grid baits (CURATED minus main Fig 3a showcase): {len(GRID_BAITS)}')
print('  ', GRID_BAITS)
'''.strip()

PANEL = r'''
# Compact volcano grid (4 x 5) for the 19 non-showcase baits
FIGSIZE = (12.0, 10.0)

def plot_volcano_compact(ax, gene):
    bait_prot = gtp.get(gene)
    known = set(string.get(gene, [])) | set(cp.get(gene, []))
    df = pd.DataFrame({'log2FC': adata_de.varm['DE_log2FC'][gene],
                       'FDR': adata_de.varm['DE_FDR'][gene]}, index=adata_de.var_names).dropna()
    fdr64 = df['FDR'].to_numpy(dtype=np.float64)
    df['nlfdr'] = -np.log10(np.maximum(fdr64, 1e-50))
    df = df[df['log2FC'] >= -0.5]
    up = (df['FDR'] < FDR) & (df['log2FC'] > LFC_VOLCANO)
    inter = pd.Series(False, index=df.index)
    for pr in df.index:
        if ptg.get(pr, '') in known and up.loc[pr]: inter.loc[pr] = True
    bait_m = pd.Series(False, index=df.index)
    if bait_prot and bait_prot in df.index: bait_m.loc[bait_prot] = True
    PT = 15
    ax.scatter(df.loc[~up & ~bait_m, 'log2FC'], df.loc[~up & ~bait_m, 'nlfdr'],
               s=PT, c=COLOR_NS, alpha=0.4, zorder=1, rasterized=True, linewidths=0)
    ax.scatter(df.loc[up & ~inter & ~bait_m, 'log2FC'], df.loc[up & ~inter & ~bait_m, 'nlfdr'],
               s=PT, c=COLOR_UP, alpha=0.8, zorder=2, rasterized=True, linewidths=0)
    if inter.any():
        ax.scatter(df.loc[inter, 'log2FC'], df.loc[inter, 'nlfdr'],
                   s=PT*1.8, c=COLOR_INTERACTOR, alpha=0.9, zorder=3, edgecolors='#4a0000', linewidths=0.4)
    if bait_m.any():
        ax.scatter(df.loc[bait_m, 'log2FC'], df.loc[bait_m, 'nlfdr'],
                   s=PT*3, c=COLOR_BAIT, alpha=1, zorder=4, edgecolors=COLOR_BAIT_EDGE, linewidths=1.0)
    elif bait_prot is None:   # OST4: 37 aa, no tryptic peptide in the library's length range
        ax.text(0.97, 0.97, 'bait not detectable\n(no tryptic peptide)', transform=ax.transAxes, ha='right', va='top',
                fontsize=7, color='#666666')
    ax.axhline(-np.log10(FDR), color='#999', ls='--', lw=0.5, zorder=0)
    ax.axvline(LFC_VOLCANO, color='#999', ls='--', lw=0.5, zorder=0)
    fx = df['log2FC'][np.isfinite(df['log2FC'])]; fy = df['nlfdr'][np.isfinite(df['nlfdr'])]
    xmax = float(fx.max()); ymax = float(fy.max())
    ax.set_xlim(-0.8, xmax + xmax*0.1); ax.set_ylim(-ymax*0.02, ymax*1.04)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.set_title(gene, fontsize=9, pad=2, fontweight='bold')
    ax.tick_params(labelsize=6)

NROW, NCOL = 4, 5
fig = plt.figure(figsize=FIGSIZE)
gs = gridspec.GridSpec(NROW, NCOL, figure=fig, hspace=0.55, wspace=0.4,
                       top=0.96, bottom=0.06, left=0.06, right=0.98)
for i, gene in enumerate(GRID_BAITS):
    row, col = divmod(i, NCOL)
    ax = fig.add_subplot(gs[row, col])
    plot_volcano_compact(ax, gene)
    if row == NROW - 1: ax.set_xlabel('log$_2$ FC', fontsize=ANNOT_SIZE)
    if col == 0: ax.set_ylabel('$-$log$_{10}$(FDR)', fontsize=ANNOT_SIZE)
for ext in ('pdf', 'png', 'svg'):
    fig.savefig(OUT / f'suppfig3a_volcanos.{ext}', dpi=300)
plt.show()
print('Saved suppfig3a_volcanos.[pdf|png|svg] ->', OUT)
'''.strip()

PANEL_B = r'''
# Panel b — annotated fraction and subunits recovered across a range of cut-offs.
#
# A fixed cut-off is standard, but it is informative to look
# across a few cut-offs to explore the trade-off. Both metrics below are
# recomputed exactly as main Figure 3 defines them (panel c annotated fraction,
# panel b complex subunit recovery) while the log2FC threshold is swept at the
# published FDR (top row) and the FDR threshold is swept at the published log2FC
# (bottom row); the detection-test union is left as published in both.
#
# One deliberate difference from Fig 3b: the complexes are chosen ONCE at the
# published cut-off and then held fixed. Fig 3b re-picks the best-recovered
# complex per bait, which at each new threshold would silently change the rows
# being measured and make the curve uninterpretable (it reads non-monotonic).
FIGSIZE = (12.0, 2.5)   # one row of the panel-a volcano grid (12 x 10 in, 4 rows)
from bm_utils import fisher_detection_test

CP_PC = json.loads((PAPER / 'data/ref/complex_portal_per_complex.json').read_text())
MIN_CX, MAX_CX = 5, 30
LFCS = np.round(np.arange(0, 4.01, 0.25), 2)
FDRS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
ARMS = [('293F_500spd', '500 SPD', '#4A5D7C'), ('293F_100spd', '100 SPD', '#A8B4C6')]


def known_for(bait):
    return set(string.get(bait, [])) | set(cp.get(bait, []))


def sweep_arm(ds):
    a = ad.read_h5ad(RESULTS / f'{ds}/adata_{ds}.h5ad')
    a = a[:, a.var['in_directlfq']].copy()
    genes = a.var['gene'].astype(str).to_numpy()
    cols = set(a.varm['DE_log2FC'].columns)
    baits = [b for b in CURATED if b in cols]
    FISH = fisher_detection_test(a, baits)
    FC = {b: a.varm['DE_log2FC'][b].to_numpy() for b in baits}
    QV = {b: a.varm['DE_FDR'][b].to_numpy(dtype=np.float64) for b in baits}
    FS = {b: (np.array([bool(FISH[b]['significant'].get(p, False)) for p in a.var_names])
              if b in FISH else np.zeros(a.n_vars, bool)) for b in baits}

    def hits_at(lfc_t, fdr_t=FDR):
        # hit sets INCLUDING the bait itself: Fig 3b counts the bait as a recovered subunit
        # (complexes with several baits pool them); the annotated fraction below removes it,
        # as Fig 3c does
        out = {}
        for b in baits:
            m = ((QV[b] < fdr_t) & (FC[b] > lfc_t)) | FS[b]
            out[b] = set(genes[m]) - {''}
        return out

    def rows_for(sig):
        picks = {}
        for b, gs in sig.items():
            cands = [c for c in CP_PC if b in c['members'] and MIN_CX <= c['size'] <= MAX_CX]
            if not cands:
                continue
            picks[b] = sorted(((sum(1 for m in c['members'] if m in gs), c['size'], c)
                               for c in cands), key=lambda x: (-x[0], x[1]))[0][2]
        gr = {}
        for b, c in picks.items():
            gr.setdefault(c['ac'], (c, []))[1].append(b)
        return gr

    ROWS = rows_for(hits_at(LFC))          # fixed at the published cut-offs
    rec = []
    for sweep, lfc_t, fdr_t in [('lfc', l, FDR) for l in LFCS] + [('fdr', LFC, f) for f in FDRS]:
        sig = hits_at(lfc_t, fdr_t)
        fr = []
        for b in baits:
            gs = sig[b] - {b}          # bait excluded, as Fig 3c
            kn = known_for(b)
            if gs:                                          # no hits -> no annotated fraction (COX5B), as Fig 3c / 4b
                fr.append(100 * len(gs & kn) / len(gs))
        pct = []
        for ac, (c, bs) in ROWS.items():
            u = set()
            for b in bs:
                u |= {m for m in c['members'] if m in sig[b]}
            pct.append(100 * len(u) / c['size'])
        rec.append(dict(dataset=ds, sweep=sweep, lfc=float(lfc_t), fdr=float(fdr_t),
                        n_hits=int(sum(len(v) for v in sig.values())),
                        annotated_fraction=float(np.median(fr)) if fr else np.nan,
                        n_baits_with_hits=len(fr),
                        subunits_recovered=float(np.median(pct)),
                        n_complexes=len(pct)))
    return pd.DataFrame(rec)


sweep_all = pd.concat([sweep_arm(ds) for ds, _, _ in ARMS], ignore_index=True)
sweep_df = sweep_all[sweep_all.sweep == 'lfc'].drop(columns=['sweep', 'fdr']).reset_index(drop=True)      # log2 FC sweep at FDR 0.05
fdr_df = sweep_all[sweep_all.sweep == 'fdr'].drop(columns=['sweep']).reset_index(drop=True)              # FDR sweep at log2 FC 1.5

# one row: log2 FC sweep (two plots) | FDR sweep (two plots) | trade-off curve
fig, _ax = plt.subplots(1, 5, figsize=FIGSIZE, gridspec_kw=dict(wspace=0.4, left=0.05, right=0.98, top=0.9, bottom=0.26))
axes = np.array([[_ax[0], _ax[1]], [_ax[2], _ax[3]]])
ax_t = _ax[4]
for ax, col, ylab in zip(axes[0], ['annotated_fraction', 'subunits_recovered'], ['Annotated fraction (%)', 'Subunits recovered (%)']):
    ax.axvline(LFC, color='#C0392B', ls='--', lw=1.2, zorder=0)
    ax.text(LFC + 0.08, 96, 'cut-off used', color='#C0392B', fontsize=VOLCANO_LABEL_SIZE, va='top')
    for ds, lab, c in ARMS:
        s = sweep_df[sweep_df.dataset == ds].sort_values('lfc')
        ax.plot(s['lfc'], s[col], '-o', color=c, lw=1.6, ms=3, label=f'293F {lab}', zorder=3)
    ax.set_xlabel('log$_2$ FC cut-off (FDR < 0.05)', fontsize=ANNOT_SIZE); ax.set_ylabel(ylab, fontsize=ANNOT_SIZE); ax.tick_params(labelsize=6)
    ax.set_xlim(-0.1, 4.1); ax.set_ylim(0, 100)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
axes[0, 0].legend(frameon=False, fontsize=VOLCANO_LABEL_SIZE, loc='lower right', handlelength=1.2)
for ax, col, ylab in zip(axes[1], ['annotated_fraction', 'subunits_recovered'], ['Annotated fraction (%)', 'Subunits recovered (%)']):
    ax.axvline(FDR, color='#C0392B', ls='--', lw=1.2, zorder=0)
    ax.text(FDR * 1.12, 96, 'cut-off used', color='#C0392B', fontsize=VOLCANO_LABEL_SIZE, va='top')
    for ds, lab, c in ARMS:
        s = fdr_df[fdr_df.dataset == ds].sort_values('fdr')
        ax.plot(s['fdr'], s[col], '-o', color=c, lw=1.6, ms=3, label=f'293F {lab}', zorder=3)
    ax.set_xscale('log'); ax.set_xticks([0.001, 0.01, 0.05, 0.2]); ax.set_xticklabels(['0.001', '0.01', '0.05', '0.2'], fontsize=6)
    ax.minorticks_off()
    ax.set_xlabel('FDR cut-off (log$_2$ FC > 1.5)', fontsize=ANNOT_SIZE); ax.set_ylabel(ylab, fontsize=ANNOT_SIZE); ax.tick_params(labelsize=6)
    ax.set_ylim(0, 100)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
# trade-off: annotated fraction against subunits recovered, one point per log2 FC cut-off
for ds, lab, c in ARMS:
    sw = sweep_df[sweep_df.dataset == ds].sort_values('lfc')
    ax_t.scatter(sw['subunits_recovered'], sw['annotated_fraction'], s=18, color=c, zorder=3, label=f'293F {lab}')
    for _, r in sw.iterrows():
        if r['lfc'] in (0.0, 1.0, 2.0, 3.0, 4.0):
            ax_t.annotate(f"{r['lfc']:g}", (r['subunits_recovered'], r['annotated_fraction']), xytext=(4, 3),
                          textcoords='offset points', fontsize=ANNOT_SIZE - 2, color=c)
    r = sw[sw['lfc'] == LFC].iloc[0]
    ax_t.scatter([r['subunits_recovered']], [r['annotated_fraction']], s=70, facecolors='none', edgecolors='#C0392B', lw=1.4, zorder=4)
    ax_t.annotate('1.5', (r['subunits_recovered'], r['annotated_fraction']), xytext=(6, 4), textcoords='offset points', fontsize=ANNOT_SIZE - 2, color='#C0392B')
ax_t.set_xlabel('Subunits recovered (%)', fontsize=ANNOT_SIZE); ax_t.set_ylabel('Annotated fraction (%)', fontsize=ANNOT_SIZE); ax_t.tick_params(labelsize=6)
ax_t.set_xlim(10, 80); ax_t.set_ylim(30, 85)
ax_t.spines['top'].set_visible(False); ax_t.spines['right'].set_visible(False)
for ext in ('pdf', 'png', 'svg'):
    fig.savefig(OUT / f'suppfig3b_cutoff_sweep.{ext}', dpi=300)
plt.show()
for ds, lab, _ in ARMS:
    s = sweep_df[(sweep_df.dataset == ds) & (sweep_df['lfc'] == LFC)].iloc[0]
    print(f'293F {lab} at the published cut-off: {s.annotated_fraction:.0f}% annotated, '
          f'{s.subunits_recovered:.0f}% subunits, {int(s.n_hits)} hits')
    f = fdr_df[fdr_df.dataset == ds].set_index('fdr')
    print('   FDR sweep at log2 FC 1.5: ' + ', '.join(f'FDR {q:g}: {f.loc[q, "annotated_fraction"]:.0f}% / {f.loc[q, "subunits_recovered"]:.0f}% ({int(f.loc[q, "n_hits"])} hits)' for q in FDRS))
'''.strip()

PANEL_D = r"""
# Panel d — bait overexpression in the whole-proteome lysate, 25 curated baits.
#
# Bait abundance and the size of the overexpression.
# Whole-proteome lysates of the same 288 wells used for the pulldowns were measured
# at 100 SPD (287 usable wells; results/293F_whole_proteome_100spd/).
# Overexpression = median directLFQ log2 of the bait protein in its own 4 wells minus
# the median in the control wells (untransfected and GFP, the pipeline's control
# convention; the tag-only His_3C_PKI wells count as a construct, as in the pulldowns).
# The library carries no tag sequence, so endogenous and transgenic copies are
# summed: this is the TOTAL amount of the bait protein relative to the untouched
# cell. Where the endogenous protein is below detection in most control wells the
# baseline is a detection limit and the value is a lower bound (hatched).
# OST4 (37 aa) has no tryptic peptide in the library's length range and is never
# identified; it has no bar here and is absent from panels c, e and f (24 baits).
FIGSIZE = (3.4, 2.5)   # c-f are drawn at the size they occupy in the figure (no rescaling)
MIN_BASELINE_FRAC = 0.5
WP = ad.read_h5ad(RESULTS / '293F_whole_proteome_100spd/adata_293F_whole_proteome_100spd.h5ad')   # built by nbs/pipeline/build_293F_whole_proteome_100spd.ipynb
wp_X = pd.DataFrame(np.asarray(WP.layers['directLFQ_log2'], dtype=float), index=WP.obs_names, columns=WP.var_names)   # directLFQ, as in every figure
wp_gene = WP.var['gene'].astype(str)
wp_ctrl = WP.obs['is_control'].astype(bool).values
N_PG_WP = WP.n_vars
print(f'whole proteome: {WP.n_obs} wells ({wp_ctrl.sum()} no-transgene controls), {N_PG_WP:,} protein groups')


# the bait's protein group in the lysate: the most abundant group carrying its
# gene symbol (same rule as every other figure, bm_utils.primary_groups)
gtp_wp = primary_groups(WP, layer='directLFQ_log2')
def wp_bait_pg(bait):
    return gtp_wp.get(bait)


oe_rows = []
for b in CURATED:
    pg = wp_bait_pg(b)
    own = (WP.obs['gene'].astype(str) == b).values & ~wp_ctrl
    if pg is None or own.sum() == 0:
        print('  no lysate data for', b); continue
    v_own, v_ctrl = wp_X.loc[own, pg], wp_X.loc[wp_ctrl, pg]
    oe_rows.append(dict(bait=b, protein_group=pg, n_own_wells=int(own.sum()),
                        own_median_log2=v_own.median(), control_median_log2=v_ctrl.median(),
                        control_detected_frac=float(v_ctrl.notna().mean()),
                        overexpression_log2=v_own.median() - v_ctrl.median(),
                        lower_bound=bool(v_ctrl.notna().mean() < MIN_BASELINE_FRAC)))
oe = pd.DataFrame(oe_rows).sort_values('overexpression_log2', ascending=False).reset_index(drop=True)
print(f"median overexpression {oe.overexpression_log2.median():+.2f} log2 ({2**oe.overexpression_log2.median():.1f}-fold); "
      f">2-fold: {(oe.overexpression_log2 > 1).sum()} of {len(oe)}; <= 0.5 log2: {(oe.overexpression_log2 <= 0.5).sum()}")

C_OE = '#4A5D7C'
fig, ax = plt.subplots(figsize=FIGSIZE)
fig.subplots_adjust(left=0.15, right=0.98, top=0.95, bottom=0.30)
x = np.arange(len(oe))
ax.bar(x, oe['overexpression_log2'], width=0.7, color=C_OE, lw=0,
       hatch=['///' if lb else '' for lb in oe['lower_bound']], edgecolor='white')
ax.axhline(0, color='#2C2C2A', lw=0.8)
ax.axhline(1, color='#999999', lw=0.8, ls=(0, (4, 2)))
ax.text(len(oe) - 0.5, 1.15, '2-fold', ha='right', va='bottom', fontsize=ANNOT_SIZE, color='#666666')
ax.set_xticks(x); ax.set_xticklabels(oe['bait'], rotation=90, fontsize=ANNOT_SIZE)
ax.set_xlim(-0.7, len(oe) - 0.3)
ax.set_ylabel('Bait overexpression\n(log$_2$, lysate vs control)')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
for _a in fig.axes:
    _a.xaxis.label.set_size(ANNOT_SIZE); _a.yaxis.label.set_size(ANNOT_SIZE); _a.tick_params(labelsize=6)
for ext in ('pdf', 'png', 'svg'):
    fig.savefig(OUT / f'suppfig3d_overexpression.{ext}', dpi=600 if ext == 'png' else None)
plt.show()
print(oe[['bait', 'overexpression_log2', 'lower_bound']].round(2).to_string(index=False))
""".strip()

PANEL_E = r"""
# Panel e — where the bait sits among all protein groups: in the lysate of the
# untouched cell, in the lysate of its own transfected wells, and in its own
# pulldown. Rank 1 = most intense protein group in the median profile of that
# group of wells (directLFQ log2 in both experiments). The transgene moves the bait
# modestly in the lysate; the capture moves it to the top of the pulldown
# regardless of how much it was overexpressed.
FIGSIZE = (2.5, 2.5)
PD = ad.read_h5ad(RESULTS / '293F_500spd/adata_293F_500spd.h5ad')
pd_gene = PD.var['gene'].astype(str)
# The capture reagents (LysC, trypsin, streptavidin, NbALFA, the tag, GFP) sit at
# the top of every pulldown; they are removed so that rank counts human protein
# groups only. The lysate library carries none of them.
REAGENT_GENES = {'LYSC', 'SAV', 'NBALFA', 'ALFA', 'GFP', 'BSA'}
REAGENT_PGS = {'P00761', 'P02769', 'P22629', 'P42212', 'ALFATAG', 'NBALFA_ST'}
keep = ~(pd_gene.isin(REAGENT_GENES) | PD.var_names.isin(REAGENT_PGS))
print(f'pulldown: removing {int((~keep).sum())} reagent protein groups before ranking')
pd_X = pd.DataFrame(np.asarray(PD.layers['directLFQ_log2'], dtype=float), index=PD.obs_names, columns=PD.var_names).loc[:, keep.values]
N_PG_PD = PD.n_vars
prof_wp_ctrl = wp_X.loc[wp_ctrl].median()
rank_wp_ctrl = prof_wp_ctrl.rank(ascending=False)

rk_rows = []
for _, r in oe.iterrows():
    b = r['bait']
    own_wp = (WP.obs['gene'].astype(str) == b).values & ~wp_ctrl
    rank_wp_own = wp_X.loc[own_wp].median().rank(ascending=False)
    own_pd = (PD.obs['gene'].astype(str) == b).values
    pg_pd = gtp.get(b)
    if pg_pd is None or pg_pd not in pd_X.columns or own_pd.sum() == 0:
        print('  no pulldown data for', b); continue
    rank_pd_own = pd_X.loc[own_pd].median().rank(ascending=False)
    rk_rows.append(dict(bait=b, overexpression_log2=r['overexpression_log2'],
                        rank_lysate_control=float(rank_wp_ctrl[r['protein_group']]),
                        rank_lysate_own=float(rank_wp_own[r['protein_group']]),
                        rank_pulldown_own=float(rank_pd_own[pg_pd]),
                        n_pg_lysate=int(prof_wp_ctrl.notna().sum()), n_pg_pulldown=int(pd_X.loc[own_pd].median().notna().sum())))
rk = pd.DataFrame(rk_rows)
print(f"lysate (control): median rank {rk.rank_lysate_control.median():.0f} (range {rk.rank_lysate_control.min():.0f}-{rk.rank_lysate_control.max():.0f}) of {rk.n_pg_lysate.iloc[0]:,}")
print(f"pulldown (own wells): median rank {rk.rank_pulldown_own.median():.0f} (range {rk.rank_pulldown_own.min():.0f}-{rk.rank_pulldown_own.max():.0f}) of ~{rk.n_pg_pulldown.median():.0f}; "
      f"{(rk.rank_pulldown_own <= 10).sum()} of {len(rk)} baits in the top 10")

import matplotlib as mpl
fig, ax = plt.subplots(figsize=FIGSIZE)
fig.subplots_adjust(left=0.22, right=0.76, top=0.95, bottom=0.22)
cols = ['rank_lysate_control', 'rank_lysate_own', 'rank_pulldown_own']
xs = np.arange(3)
norm = mpl.colors.Normalize(vmin=0, vmax=max(2.0, float(rk.overexpression_log2.max())))
cmap = mpl.cm.get_cmap('viridis')
for _, r in rk.iterrows():
    c = cmap(norm(max(0.0, r['overexpression_log2'])))
    ax.plot(xs, [r[c_] for c_ in cols], '-o', color=c, lw=1.1, ms=4, alpha=0.85, mew=0)
ax.set_yscale('log'); ax.invert_yaxis()
ax.set_ylim(2e4, 0.7)
# label the six baits shown in main Fig 3a, spread along log10(rank) so they do not overlap
_lab = rk[rk['bait'].isin(MAIN_SHOWCASE)].sort_values('rank_pulldown_own')
_y = np.log10(_lab['rank_pulldown_own'].to_numpy()); MIN_GAP = 0.16
for i in range(1, len(_y)):
    _y[i] = max(_y[i], _y[i - 1] + MIN_GAP)
for (_, r), y in zip(_lab.iterrows(), _y):
    ax.annotate(r['bait'], xy=(2.0, r['rank_pulldown_own']), xytext=(2.12, 10 ** y),
                fontsize=ANNOT_SIZE - 1, va='center', ha='left',
                arrowprops=dict(arrowstyle='-', color='#999999', lw=0.5, shrinkA=0, shrinkB=2))
ax.set_xticks(xs); ax.set_xticklabels(['lysate\ncontrol', 'lysate\nbait wells', 'pulldown\nbait wells'], fontsize=ANNOT_SIZE + 1)
ax.set_xlim(-0.3, 2.7)
ax.set_ylabel('Rank of the bait\n(1 = most intense)')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
cax = fig.add_axes([0.83, 0.40, 0.025, 0.45])
cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap, norm=norm)
cb.set_label('overexpression (log$_2$)', fontsize=ANNOT_SIZE); cb.ax.tick_params(labelsize=ANNOT_SIZE - 1)
for _a in fig.axes:
    _a.xaxis.label.set_size(ANNOT_SIZE); _a.yaxis.label.set_size(ANNOT_SIZE); _a.tick_params(labelsize=6)
for ext in ('pdf', 'png', 'svg'):
    fig.savefig(OUT / f'suppfig3e_bait_rank.{ext}', dpi=600 if ext == 'png' else None)
plt.show()
""".strip()

PANEL_C = r"""
# Panel c — how abundant the 25 curated baits are in the untouched cell: the
# whole-proteome lysate of the no-transgene control wells sorted by median
# directLFQ log2 intensity, with each curated bait marked and labelled.
FIGSIZE = (2.6, 2.5)
prof = wp_X.loc[wp_ctrl].median().dropna().sort_values(ascending=False)
rank_pos = pd.Series(np.arange(1, len(prof) + 1), index=prof.index)
abund = oe[['bait', 'protein_group']].copy()
abund['lysate_log2'] = prof.reindex(abund['protein_group']).values
abund['lysate_rank'] = rank_pos.reindex(abund['protein_group']).values
abund['lysate_rank_pct'] = 100 * abund['lysate_rank'] / len(prof)
print(f"{len(prof):,} protein groups in the control lysate; bait ranks {abund.lysate_rank.min():.0f}-{abund.lysate_rank.max():.0f}, "
      f"median {abund.lysate_rank.median():.0f} ({abund.lysate_rank_pct.median():.0f}th percentile); "
      f"top 10%: {(abund.lysate_rank_pct <= 10).sum()}, 10-50%: {((abund.lysate_rank_pct > 10) & (abund.lysate_rank_pct <= 50)).sum()}, "
      f"bottom 50%: {(abund.lysate_rank_pct > 50).sum()}")

fig, ax = plt.subplots(figsize=FIGSIZE)
fig.subplots_adjust(left=0.18, right=0.72, top=0.97, bottom=0.20)
ax.scatter(rank_pos.values, prof.values, s=3, color='#BDBDBD', lw=0, rasterized=True, zorder=1)
ax.scatter(abund['lysate_rank'], abund['lysate_log2'], s=22, color=COLOR_TARGET, edgecolors='white',
           linewidths=0.5, zorder=3)
# labels in a column at the right edge, ordered by abundance (most abundant at the top),
# with leader lines to the points, as in the Figure 3 volcanos
_ord = abund.sort_values('lysate_rank')
_yf = np.linspace(0.97, 0.03, len(_ord))
for (_, r), yf in zip(_ord.iterrows(), _yf):
    ax.annotate(r['bait'], xy=(r['lysate_rank'], r['lysate_log2']), xytext=(1.04, yf),
                textcoords='axes fraction', fontsize=ANNOT_SIZE - 1.5, va='center', ha='left',
                annotation_clip=False,
                arrowprops=dict(arrowstyle='-', color='#AAAAAA', lw=0.4, shrinkA=0, shrinkB=2.5))
ax.set_xscale('log')
ax.set_xlabel('Abundance rank in HEK293F lysate')
ax.set_ylabel('log$_2$ intensity')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
for _a in fig.axes:
    _a.xaxis.label.set_size(ANNOT_SIZE); _a.yaxis.label.set_size(ANNOT_SIZE); _a.tick_params(labelsize=6)
for ext in ('pdf', 'png', 'svg'):
    fig.savefig(OUT / f'suppfig3c_bait_abundance_rank.{ext}', dpi=600 if ext == 'png' else None,
                bbox_inches='tight', pad_inches=0.05)
plt.show()
""".strip()



PANEL_F = r"""
# Panel f — does overexpression change the outcome? Overexpression of each curated bait
# (panel d) against the subunits recovered of its complex (Figure 3b, per-complex
# metric; baits on the same complex share the value). Spearman correlation annotated.
FIGSIZE = (2.5, 2.5)
from scipy.stats import spearmanr
from adjustText import adjust_text
_rec = pd.read_csv(FIGURES / 'figure3' / 'source_data' / 'figure3B_recovery.csv')
_rec_of = {}
for _, r in _rec.iterrows():
    for b in str(r['baits']).split(','):
        _rec_of[b.strip()] = float(r['recovery_pct'])
ovr = oe[['bait', 'overexpression_log2']].copy()
ovr['subunits_recovered_pct'] = ovr['bait'].map(_rec_of)
rho, pval = spearmanr(ovr['overexpression_log2'], ovr['subunits_recovered_pct'])
print(f'overexpression vs subunits recovered: Spearman rho = {rho:.2f}, p = {pval:.2f}, n = {len(ovr)}')

fig, ax = plt.subplots(figsize=FIGSIZE)
fig.subplots_adjust(left=0.20, right=0.97, top=0.95, bottom=0.21)
ax.scatter(ovr['overexpression_log2'], ovr['subunits_recovered_pct'], s=22, color=COLOR_TARGET,
           edgecolors='white', linewidths=0.5, zorder=3)
texts = [ax.text(r.overexpression_log2, r.subunits_recovered_pct, r.bait, fontsize=ANNOT_SIZE - 2, color='#333333')
         for r in ovr.itertuples()]
adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle='-', color='#AAAAAA', lw=0.4), expand=(1.2, 1.4))
ax.text(0.98, 0.04, f'Spearman ρ = {rho:.2f}, p = {pval:.2f}', transform=ax.transAxes, ha='right', va='bottom',
        fontsize=ANNOT_SIZE, color='#444444')
ax.axvline(0, color='#2C2C2A', lw=0.6, zorder=1)
ax.set_xlabel('Bait overexpression (log$_2$)')   # 'lysate vs control' is defined in d
ax.set_ylabel('Subunits recovered (%)')
ax.set_ylim(-4, 108); ax.set_yticks([0, 25, 50, 75, 100])
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
for _a in fig.axes:
    _a.xaxis.label.set_size(ANNOT_SIZE); _a.yaxis.label.set_size(ANNOT_SIZE); _a.tick_params(labelsize=6)
for ext in ('pdf', 'png', 'svg'):
    fig.savefig(OUT / f'suppfig3f_overexpression_vs_recovery.{ext}', dpi=600 if ext == 'png' else None,
                bbox_inches='tight', pad_inches=0.05)
plt.show()
""".strip()

PANEL_G = r"""
# Panel g — raw-signal check of the enrichment: summed-fragment XICs extracted from the
# .raw files (xic_enrichment/, alpharaw). For EMC2 and PSMB5, every precursor of
# the bait and of its enriched complex subunits was integrated in the four own-bait wells
# and the four GFP wells, in the 500 SPD pulldown and in the 100 SPD whole-proteome lysate
# of the same wells. log2 fold change vs GFP per precursor -> median per protein -> one
# value per well (dots); bars = median of the four wells. The lysate bars show that the
# subunits are not co-overexpressed with the bait; only the pulldown enriches them.
FIGSIZE = (12.0, 2.5)
XIC = PAPER / 'xic_enrichment' / 'output'
xic_fc = pd.read_csv(XIC / 'figures' / 'fold_change_enrichment_EMC2_PSMB5_sourcedata.csv')
xic_fc['sample_type'] = xic_fc['sample_type'].replace({'whole proteome': 'lysate'})
C_LYSATE = '#A8A8A8'
C_PULLDOWN = {'EMC2': '#C48BB0', 'PSMB5': '#5B5D8E'}   # Fig 2 compartment colours: EMC membrane, proteasome soluble
XIC_BAITS = ['EMC2', 'PSMB5']
order = {}
for b in XIC_BAITS:
    d = xic_fc[(xic_fc.bait == b) & (xic_fc.sample_type == 'pulldown')]
    pdm = d.groupby('target_gene')['log2fc'].median()
    order[b] = [b] + list(pdm.drop(b).sort_values(ascending=False).index)
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, sharey=True,
                         gridspec_kw=dict(width_ratios=[len(order[b]) for b in XIC_BAITS], wspace=0.08,
                                          left=0.05, right=0.99, top=0.88, bottom=0.30))
bar_w = 0.38
rng = np.random.default_rng(0)
for ax, b in zip(axes, XIC_BAITS):
    d = xic_fc[xic_fc.bait == b]
    for gi, g in enumerate(order[b]):
        for si, (st, col) in enumerate((('lysate', C_LYSATE), ('pulldown', C_PULLDOWN[b]))):
            v = d[(d.target_gene == g) & (d.sample_type == st)]['log2fc'].dropna()
            x = gi + (si - 0.5) * bar_w * 1.1
            ax.bar(x, v.median(), width=bar_w, color=col, lw=0, zorder=2)
            ax.scatter(x + rng.uniform(-bar_w * 0.2, bar_w * 0.2, len(v)), v, s=5, color='black',
                       linewidths=0.3, edgecolors='white', zorder=5)
    ax.axhline(0, color='#2C2C2A', lw=0.8)
    ax.set_xticks(range(len(order[b]))); ax.set_xticklabels(order[b], rotation=90)
    ax.get_xticklabels()[0].set_fontweight('bold')
    ax.set_xlim(-0.7, len(order[b]) - 0.3)
    ax.set_title(f'{b} pulldown', fontsize=ANNOT_SIZE, fontweight='bold')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
axes[0].set_ylabel('log$_2$ fold change vs GFP wells')
axes[1].tick_params(axis='y', length=0)
for _a in fig.axes:
    _a.xaxis.label.set_size(ANNOT_SIZE); _a.yaxis.label.set_size(ANNOT_SIZE); _a.tick_params(labelsize=6)
for ext in ('pdf', 'png', 'svg'):
    fig.savefig(OUT / f'suppfig3g_xic_fold_change.{ext}', dpi=600 if ext == 'png' else None)
plt.show()
_med = xic_fc.groupby(['bait', 'target_gene', 'sample_type'])['log2fc'].median().unstack()
print(_med.round(2).to_string())

# colour key (placed in Illustrator)
figL, axL = plt.subplots(figsize=(4.2, 0.5)); axL.axis('off')
handles = [plt.Rectangle((0, 0), 1, 1, color=C_LYSATE)] + [plt.Rectangle((0, 0), 1, 1, color=C_PULLDOWN[b]) for b in XIC_BAITS]
axL.legend(handles, ['lysate (100 SPD)'] + [f'{b} pulldown (500 SPD)' for b in XIC_BAITS], loc='center', ncol=3, frameon=False,
           fontsize=ANNOT_SIZE, handlelength=1.2, columnspacing=1.2)
for ext in ('pdf', 'svg'):
    figL.savefig(OUT / f'suppfig3g_legend.{ext}', bbox_inches='tight', pad_inches=0.02)
plt.show()
""".strip()

PANEL_H = r"""
# Panel h — example chromatograms behind g: for each bait, the bait and four complex
# subunits in one typical own-bait well (EMC2: box2 E5; PSMB5: see source data), one
# precursor each. Summed-fragment XIC in the bait pulldown, in the GFP pulldown with the
# median area (the denominator of the fold change) and in the whole-proteome lysate of the
# same well, aligned on the precursor's expected apex. Shading = integration window in the
# pulldown (bait colour) and lysate (grey).
FIGSIZE = (12.0, 5.2)
xic_ex = pd.concat([pd.read_csv(XIC / 'figures' / f'{b}_example_pulldown_vs_lysate_sourcedata.csv') for b in XIC_BAITS])
xic_pk = pd.read_csv(XIC / 'fragment_xic_peaks.csv', usecols=['raw_file', 'Precursor.Id', 'expected_rt', 'int_rt_start', 'int_rt_end'])
C_LYSATE_LINE = '#4D4D4D'; C_GFP = COLOR_OTHER
fig, axes = plt.subplots(len(XIC_BAITS), 5, figsize=FIGSIZE,
                         gridspec_kw=dict(wspace=0.38, hspace=0.75, left=0.05, right=0.99, top=0.90, bottom=0.12))
for row, b in zip(axes, XIC_BAITS):
    ex = xic_ex[xic_ex.bait == b]
    panels_h = [(g, r, pid) for (g, r, pid), _ in ex.groupby(['gene', 'role', 'precursor_id'], sort=False)]
    panels_h = sorted(panels_h, key=lambda t: (t[1] != 'bait', -ex[ex.gene == t[0]]['protein_pulldown_log2fc_vs_gfp'].iloc[0]))[:5]
    well_lbl = ex[ex.well == b]['raw_file'].iloc[0].rsplit('_', 2)[-2:]
    print(b, 'example well', '_'.join(well_lbl))
    for ax, (g, role, pid) in zip(row, panels_h):
        d = ex[ex.precursor_id == pid]
        ymax = 0
        for st, well, ls, col, lw, z in (('whole proteome', b, (0, (3, 1.5)), C_LYSATE_LINE, 1.0, 2),
                                         ('pulldown', b, '-', C_PULLDOWN[b], 1.2, 3),
                                         ('pulldown', 'GFP', '-', C_GFP, 0.9, 2)):
            t = d[(d.sample_type == st) & (d.well == well)].sort_values('dt_s')
            ax.plot(t['dt_s'], t['intensity'], ls=ls, color=col, lw=lw, zorder=z)
            ymax = max(ymax, t['intensity'].max())
            if well == b:
                r = xic_pk[(xic_pk.raw_file == t['raw_file'].iloc[0]) & (xic_pk['Precursor.Id'] == pid)].iloc[0]
                ax.axvspan(60 * (r.int_rt_start - r.expected_rt), 60 * (r.int_rt_end - r.expected_rt),
                           color=col, alpha=0.10, lw=0, zorder=1)
        ax.set_ylim(0, ymax * 1.1); ax.set_xlim(d['dt_s'].min(), d['dt_s'].max())
        ax.set_title(f'{g} ({role})\n{pid[:-1]}, {pid[-1]}+', fontsize=ANNOT_SIZE - 1, fontweight='bold')
        ax.set_xlabel('RT from expected apex (s)')
        ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
        ax.yaxis.get_offset_text().set_fontsize(6)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    row[0].set_ylabel('Summed fragment intensity')
for _a in fig.axes:
    _a.xaxis.label.set_size(ANNOT_SIZE); _a.yaxis.label.set_size(ANNOT_SIZE); _a.tick_params(labelsize=6)
for ext in ('pdf', 'png', 'svg'):
    fig.savefig(OUT / f'suppfig3h_xic_examples.{ext}', dpi=600 if ext == 'png' else None)
plt.show()

figL, axL = plt.subplots(figsize=(5.0, 0.5)); axL.axis('off')
handles = [plt.Line2D([], [], color=C_PULLDOWN['EMC2'], lw=1.2), plt.Line2D([], [], color=C_PULLDOWN['PSMB5'], lw=1.2),
           plt.Line2D([], [], color=C_GFP, lw=0.9), plt.Line2D([], [], color=C_LYSATE_LINE, ls=(0, (3, 1.5)), lw=1.0)]
axL.legend(handles, ['EMC2 pulldown', 'PSMB5 pulldown', 'GFP pulldown', 'lysate'], loc='center', ncol=4, frameon=False,
           fontsize=ANNOT_SIZE, handlelength=1.8, columnspacing=1.2)
for ext in ('pdf', 'svg'):
    figL.savefig(OUT / f'suppfig3h_legend.{ext}', bbox_inches='tight', pad_inches=0.02)
plt.show()
""".strip()


SRCDATA = r'''
# ── Source data → figures/suppfig3/source_data/ ──
vrows = []
for gene in GRID_BAITS:
    known = set(string.get(gene, [])) | set(cp.get(gene, []))
    bait_prot = gtp.get(gene)
    fc = adata_de.varm['DE_log2FC'][gene]; fdr = adata_de.varm['DE_FDR'][gene]
    for pr in adata_de.var_names:
        f, q = fc[pr], fdr[pr]
        if not (np.isfinite(f) and np.isfinite(q)): continue
        g = ptg.get(pr, '')
        vrows.append({'bait': gene, 'protein_group': pr, 'gene': g,
                      'log2FC': float(f), 'FDR': float(q),
                      'is_known_interactor': g in known, 'is_bait': pr == bait_prot})
pd.DataFrame(vrows).to_csv(SRC / 'suppfig3A_volcanos.csv', index=False)
sweep_df.to_csv(SRC / 'suppfig3B_cutoff_sweep.csv', index=False)
fdr_df.to_csv(SRC / 'suppfig3B_fdr_sweep.csv', index=False)
abund.to_csv(SRC / 'suppfig3C_bait_abundance_in_lysate.csv', index=False)
oe.to_csv(SRC / 'suppfig3D_bait_overexpression.csv', index=False)
rk.to_csv(SRC / 'suppfig3E_bait_rank_lysate_vs_pulldown.csv', index=False)
ovr.assign(spearman_rho=rho, spearman_p=pval).to_csv(SRC / 'suppfig3F_overexpression_vs_recovery.csv', index=False)
xic_fc.drop(columns=['x']).to_csv(SRC / 'suppfig3G_xic_fold_change.csv', index=False)
xic_ex.to_csv(SRC / 'suppfig3H_xic_example_traces.csv', index=False)
print('Source data written:')
for f in sorted(SRC.glob('*.csv')): print('  ', f.name)
'''.strip()


def build():
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell('# Supplementary Figure 3 — per-bait volcanos for the 19 baits not in main Fig 3a\n\n'
                          '**a** Compact volcano grid (4×5) of the curated baits **not** shown as representatives in '
                          'main Figure 3a, so the two figures do not duplicate baits (293F 500 SPD). '
                          '**b** Annotated fraction and complex subunit recovery across a range of log2FC '
                          'cut-offs, both gradients: the trade-off between annotated fraction and subunits recovered '
                          'rather than a single threshold. '
                          '**c** Abundance of the 25 curated baits in the whole-proteome lysate of no-transgene '
                          'control wells (100 SPD). **d** Overexpression of each curated bait in the lysate of its '
                          'own wells relative to the control wells. **e** Rank of the bait among all protein groups '
                          'in the control lysate, its own lysate and its own pulldown. **f** Overexpression of each bait against '
                          'the subunits recovered of its complex (Fig 3b). **g** Raw-signal check: summed-fragment XIC fold changes vs GFP '
                          'for the EMC2 and PSMB5 complexes in the lysate and in the pulldown of the same wells (`xic_enrichment/`). '
                          '**h** Example chromatograms, one well per bait. '
                          'Output -> `figures/suppfig3/`.'),
        new_code_cell(SETUP),
        new_markdown_cell('## Load 293F 500 SPD consolidated object'), new_code_cell(LOAD),
        new_markdown_cell('## Panel a - volcano grid (19 non-showcase baits)'), new_code_cell(PANEL),
        new_markdown_cell('## Panel b - annotated fraction and subunits recovered across cut-offs'), new_code_cell(PANEL_B),
        new_markdown_cell('## Panel d - bait overexpression in the whole-proteome lysate (loads the lysate object)'), new_code_cell(PANEL_D),
        new_markdown_cell('## Panel c - abundance of the curated baits in the control lysate'), new_code_cell(PANEL_C),
        new_markdown_cell('## Panel e - rank of the bait: lysate vs pulldown'), new_code_cell(PANEL_E),
        new_markdown_cell('## Panel f - overexpression vs subunits recovered'), new_code_cell(PANEL_F),
        new_markdown_cell('## Panel g - summed-fragment XIC fold changes, lysate vs pulldown (EMC2, PSMB5)'), new_code_cell(PANEL_G),
        new_markdown_cell('## Panel h - example XICs, one well per bait'), new_code_cell(PANEL_H),
        new_markdown_cell('## Source data'), new_code_cell(SRCDATA),
    ]
    nb.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}}
    nbf.write(nb, str(HERE / 'suppfig3.ipynb'))
    print('wrote suppfig3.ipynb')


if __name__ == '__main__':
    build()
