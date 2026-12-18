"""
Figure 5 b-c and Supplementary Figure 5d — the TNFR1 half of Figure 5, from the
consolidated object built by nbs/pipeline/build_TNF_timecourse_100spd.ipynb: directLFQ,
per-contrast 10th-percentile imputation and eBayes (each stimulation vs the untreated
wells), as the Figure 4a titration.
Call threshold: FDR < 0.05 and log2 FC > 1.0 (the Figure 5 convention; the global 1.5
is used elsewhere).
  b  log2 FC vs control over 0/1/2/5/10 min for TNF, TNFR1, TRADD, RIPK1, CHMP1A, CHMP4B
  c  volcanos 1/2/5/10 min vs control (2 x 2)
  Supp 5d  plate vs beads side by side (iteration 9, A549, 500 SPD; ALFA-TNF vs PBS, 4 vs 4 per format):
           detection heatmap of the receptor-complex members per run, from the re-search of the 16 raw
           files without match-between-runs (nbs/pipeline/build_TNF_plate_vs_bead_it9_noMBR_500spd.ipynb),
           directLFQ intensity, nothing imputed; capture reagents and abundant proteins as background reference.
Output -> figures/figure5/f5_b_*, f5_c_*; figures/suppfig5/suppfig5d_*; source_data/.

History, so older notes and figure versions still parse: the plate-vs-bead panel was Supp. Fig. 5e
until the superseded 3-vs-3 ALFA Selector bead volcano was dropped from the paper (2026-11-01), and
its files carried the suppfig5e_ stem until they were renamed to suppfig5d_ on 2026-11-04. The
retired volcano (suppfig5d_tnf_beads_volcano.*) is produced by no code and has been deleted.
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
OUT = FIGURES / 'figure5'; SRC = OUT / 'source_data'
OUT_S = FIGURES / 'suppfig5'; SRC_S = OUT_S / 'source_data'
for d in (OUT, SRC, OUT_S, SRC_S): d.mkdir(parents=True, exist_ok=True)
LFC_TNF = 1.0        # Figure 5 call threshold (see the builder docstring)
VOLCANO_LABEL_SIZE = globals().get('VOLCANO_LABEL_SIZE', 7)
print(f'OUT = {OUT} | FDR={FDR} LFC_TNF={LFC_TNF}')
'''.strip()

LOAD = r'''
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib.pyplot as plt
from bm_utils import primary_groups

DISPLAY = {'TNF': 'TNFα', 'TNFRSF1A': 'TNFR1'}
HIGHLIGHT = ['TNFRSF1A', 'TRADD', 'RIPK1', 'CHMP1A', 'CHMP4B']            # the Figure 5 interactors
TPS = [1, 2, 5, 10]

def load(ds):
    a = ad.read_h5ad(RESULTS / ds / f'adata_{ds}.h5ad'); a = a[:, a.var['in_directlfq']].copy()
    return a, primary_groups(a), dict(zip(a.var_names, a.var['gene'].astype(str)))

tc, gtp_tc, ptg_tc = load('TNF_timecourse_100spd')
print('time course', tc.shape, list(tc.varm['DE_log2FC'].columns))

def de_table(a, gtp, ptg, col, lfc=LFC_TNF):
    """One contrast as volcano input: index = gene symbol (primary protein group
    per symbol), columns log2FC, FDR, neg_log10_padj, significance in {Up, Down, NS}."""
    fc = a.varm['DE_log2FC'][col].astype(float); fdr = a.varm['DE_FDR'][col].astype(np.float64)
    keep = [pg for g, pg in gtp.items() if g]                              # one row per symbol
    df = pd.DataFrame({'protein_group': keep, 'log2FC': fc.loc[keep].values, 'FDR': fdr.loc[keep].values},
                      index=[ptg[pg] for pg in keep])
    df = df[np.isfinite(df['log2FC']) & np.isfinite(df['FDR'])]
    df['neg_log10_padj'] = -np.log10(np.clip(df['FDR'], 1e-30, 1))
    df['significance'] = np.where((df['FDR'] < FDR) & (df['log2FC'] > lfc), 'Up',
                         np.where((df['FDR'] < FDR) & (df['log2FC'] < -lfc), 'Down', 'NS'))
    return df
'''.strip()

VOLCANO = r'''
# Volcano function shared by panel c and Supplementary Figure 5d.
def place_labels(ax, annotations, x_range, x_min, x_max, y_max):
    if not annotations:
        return
    labels = sorted(annotations, key=lambda a: -a['y'])
    y_spacing = y_max * 0.110
    y_start   = y_max * 0.97
    for k, a in enumerate(labels):
        ax.annotate(a['text'], xy=(a['x'], a['y']), xycoords='data',
                    xytext=(1.02, (y_start - k * y_spacing) / (y_max * 1.04)), textcoords='axes fraction',
                    fontsize=a.get('fontsize', 10), fontweight=a.get('fontweight', 'normal'), color=a['color'],
                    ha='left', va='center',
                    arrowprops=dict(arrowstyle='-', color=a.get('linecolor', '#aaa'), lw=0.4, shrinkA=1, shrinkB=2, relpos=(0, 0.5)),
                    zorder=5, bbox=dict(boxstyle='round,pad=0.06', fc='white', ec='none', alpha=0.8))

def plot_tnf_volcano(ax, df_result, bait='TNF', highlight=None, n_top_labels=4, label_fontsize=VOLCANO_LABEL_SIZE,
                     FC_THRESHOLD=LFC_TNF, PVAL_THRESHOLD=FDR, require_up_for_highlight=True, highlight_marker='o'):
    df = df_result.copy()
    up_mask = df['significance'] == 'Up'; down_mask = df['significance'] == 'Down'
    highlight = {g: DISPLAY.get(g, g) for g in (highlight or []) if g in df.index}
    inter_mask = pd.Series(False, index=df.index)
    for g in highlight:
        if up_mask.loc[g] or not require_up_for_highlight:
            inter_mask.loc[g] = True
    bait_mask = pd.Series(False, index=df.index)
    if bait in df.index: bait_mask.loc[bait] = True
    PT = 55
    sel = ~up_mask & ~down_mask & ~bait_mask & ~inter_mask
    ax.scatter(df.loc[sel, 'log2FC'], df.loc[sel, 'neg_log10_padj'], s=PT, c=COLOR_NS, alpha=0.5, zorder=1, rasterized=True, linewidths=0)
    sel = down_mask & ~bait_mask & ~inter_mask
    ax.scatter(df.loc[sel, 'log2FC'], df.loc[sel, 'neg_log10_padj'], s=PT, c=COLOR_DOWN, alpha=0.7, zorder=2, linewidths=0)
    sel = up_mask & ~inter_mask & ~bait_mask
    ax.scatter(df.loc[sel, 'log2FC'], df.loc[sel, 'neg_log10_padj'], s=PT, c=COLOR_UP, alpha=0.8, zorder=2, linewidths=0)
    if inter_mask.any():
        ax.scatter(df.loc[inter_mask, 'log2FC'], df.loc[inter_mask, 'neg_log10_padj'], s=PT * 1.8, c=COLOR_INTERACTOR, alpha=0.9,
                   zorder=3, edgecolors='#4a0000', linewidths=0.6, marker=highlight_marker)
    if bait_mask.any():
        ax.scatter(df.loc[bait_mask, 'log2FC'], df.loc[bait_mask, 'neg_log10_padj'], s=PT * 4, c=COLOR_BAIT, alpha=1, zorder=4,
                   edgecolors=COLOR_BAIT_EDGE, linewidths=1.5)
    ax.axhline(-np.log10(PVAL_THRESHOLD), color='#999', ls='--', lw=0.5, zorder=0)
    ax.axvline(FC_THRESHOLD, color='#999', ls='--', lw=0.5, zorder=0); ax.axvline(-FC_THRESHOLD, color='#999', ls='--', lw=0.5, zorder=0)
    annots, labeled = [], set()
    if bait in df.index:
        annots.append(dict(x=df.loc[bait, 'log2FC'], y=df.loc[bait, 'neg_log10_padj'], text=DISPLAY.get(bait, bait), color='#000',
                           linecolor='#000', fontsize=label_fontsize + 2, fontweight='bold')); labeled.add(bait)
    for g in sorted(df.index[inter_mask], key=lambda g: -df.loc[g, 'neg_log10_padj']):
        if g not in labeled:
            annots.append(dict(x=df.loc[g, 'log2FC'], y=df.loc[g, 'neg_log10_padj'], text=highlight[g], color=COLOR_INTERACTOR,
                               linecolor=COLOR_INTERACTOR, fontsize=label_fontsize, fontweight='semibold')); labeled.add(g)
    top = df[up_mask & ~df.index.isin(labeled)].nlargest(n_top_labels, 'neg_log10_padj')
    for g in top.index:
        annots.append(dict(x=df.loc[g, 'log2FC'], y=df.loc[g, 'neg_log10_padj'], text=g, color='#333', linecolor='#aaa', fontsize=label_fontsize - 1))
    fx = df['log2FC']; fy = df['neg_log10_padj']
    xmin, xmax, ymax = float(fx.min()), float(fx.max()), float(fy.max()); x_range = xmax - xmin
    ax.set_xlim(xmin - x_range * 0.05, xmax + x_range * 0.30); ax.set_ylim(-ymax * 0.02, ymax * 1.04)
    place_labels(ax, annots, x_range, xmin, xmax, ymax)
    ax.set_xlabel('log$_2$ FC'); ax.set_ylabel('$-$log$_{10}$(FDR)')
    return int(up_mask.sum()), int((inter_mask & up_mask).sum())
'''.strip()

PANEL_B = r'''
# Panel b — log2 FC vs control over the stimulation series, ± SEM, on directLFQ values
# with the per-contrast 10th-percentile floor, so the means equal the DE estimates of panel c.
FIGSIZE = (4.5, 3.5)
plot_groups = {'Complex I (proximal)': ('#2E8B6E', '-', ['TNFRSF1A', 'TRADD', 'RIPK1']),
               'ESCRT-III (distal)':   ('#D8553A', '-', ['CHMP4B', 'CHMP1A']),
               'TNFα (bait)':          ('#7A7A7A', '--', ['TNF'])}
X = pd.DataFrame(np.asarray(tc.layers['directLFQ_log2'], dtype=float), index=tc.obs_names, columns=tc.var_names)
grp = tc.obs['contrast_group'].astype(str)

def fc_mean_sem(gene):
    pg = gtp_tc[gene]; means, sems = [0.0], [0.0]
    for t in TPS:
        m = grp.isin([f'TNF_{t}min', 'control']).values
        p10 = float(np.nanpercentile(X.loc[m].values, 10)); v = X.loc[m, pg].fillna(p10)
        a_ = v[(grp[m] == f'TNF_{t}min').values]; c_ = v[(grp[m] == 'control').values]
        means.append(a_.mean() - c_.mean()); sems.append(np.sqrt(a_.var(ddof=1) / len(a_) + c_.var(ddof=1) / len(c_)))
    return np.array(means), np.array(sems)

x_pos = np.arange(5); tp_labels = ['ctrl', '1 min', '2 min', '5 min', '10 min']
fig, ax = plt.subplots(figsize=FIGSIZE)
endpoints = []; b_rows = []
for group, (color, ls, members) in plot_groups.items():
    for g in members:
        means, sems = fc_mean_sem(g)
        ax.plot(x_pos, means, color=color, linestyle=ls, lw=1.6, marker='o', ms=5, mec=color, mfc=color, zorder=3)
        ax.fill_between(x_pos, means - sems, means + sems, color=color, alpha=0.15, lw=0, zorder=2)
        endpoints.append((means[-1], color, DISPLAY.get(g, g)))
        for t, mu, se in zip([0] + TPS, means, sems):
            b_rows.append(dict(group=group, gene=g, protein_group=gtp_tc[g], stimulation_min=t, log2FC_vs_control=mu, sem=se))
ax.relim(); ax.autoscale_view(); y_min, y_max = ax.get_ylim(); min_gap = (y_max - y_min) * 0.045
endpoints.sort(key=lambda t: -t[0]); placed = []; prev_y = None
for y, color, name in endpoints:
    if prev_y is not None and prev_y - y < min_gap: y = prev_y - min_gap
    placed.append((y, color, name)); prev_y = y
for y, color, name in placed:
    ax.text(x_pos[-1] + 0.15, y, name, color=color, va='center', ha='left', fontsize=TICK_SIZE, fontweight='bold')
escrt = sorted(y for y, c, _ in placed if c == '#D8553A')
if escrt:
    pad_y = min_gap * 0.7; box_y0, box_y1 = escrt[0] - pad_y, escrt[-1] + pad_y; box_x0, box_x1 = x_pos[-1] + 0.10, x_pos[-1] + 1.10
    ax.add_patch(plt.Rectangle((box_x0, box_y0), box_x1 - box_x0, box_y1 - box_y0, fill=False, edgecolor='#D8553A', linewidth=1.0, zorder=4, clip_on=False))
    ax.text((box_x0 + box_x1) / 2, box_y1 + min_gap * 0.6, 'ESCRT-III', ha='center', va='bottom', color='#D8553A', fontsize=TICK_SIZE, fontweight='bold')
ax.set_xticks(x_pos); ax.set_xticklabels(tp_labels); ax.set_xlabel('TNFα stimulation'); ax.set_ylabel('log$_2$ FC vs control')
ax.axhline(0, color='#cccccc', lw=0.6, zorder=1); ax.set_xlim(-0.3, x_pos[-1] + 0.1); ax.set_ylim(0, max(8.5, y_max))
plt.tight_layout()
savefig_all(fig, OUT, 'f5_b_tnf_timecourse', dpi_png=300, bbox_inches='tight', pad_inches=0.05)
plt.show()
# separate colour key for panel b (group colours; same size as the other Figure 5 legends)
from matplotlib.lines import Line2D
fig_lg = plt.figure(figsize=(2.8, 1.0)); ax_lg = fig_lg.add_axes([0, 0, 1, 1]); ax_lg.axis('off')
ax_lg.legend(handles=[Line2D([0], [0], color=c, ls=ls, lw=1.8, marker='o', ms=5, label=g.replace('TNFα (bait)', 'TNFα bait'))
                      for g, (c, ls, _) in plot_groups.items()],
             frameon=False, loc='center left', handlelength=1.8, labelspacing=0.5)
savefig_all(fig_lg, OUT, 'f5_b_legend', dpi_png=300, bbox_inches='tight', pad_inches=0.05)
plt.close(fig_lg)
b_df = pd.DataFrame(b_rows)
print(b_df.pivot(index='gene', columns='stimulation_min', values='log2FC_vs_control').round(2).to_string())
'''.strip()

PANEL_C = r'''
# Panel c — volcanos 1/2/5/10 min vs control, 2 x 2, shared axes.
FIGSIZE = (4.5, 3.7)
tables_c = {t: de_table(tc, gtp_tc, ptg_tc, f'TNF_{t}min_vs_control') for t in TPS}
_xs = np.concatenate([d['log2FC'].values for d in tables_c.values()]); _ys = np.concatenate([d['neg_log10_padj'].values for d in tables_c.values()])
_xmin, _xmax, _ymax = -0.1, float(_xs.max()), float(_ys.max()); _xr = _xmax - _xmin
common_xlim = (_xmin - _xr * 0.05, _xmax + _xr * 0.30); common_ylim = (-_ymax * 0.02, _ymax * 1.06)
fig, axes = plt.subplots(2, 2, figsize=FIGSIZE)
c_counts = []
for ax, t in zip(axes.flatten(), TPS):
    n_up, n_int = plot_tnf_volcano(ax, tables_c[t], bait='TNF', highlight=HIGHLIGHT, n_top_labels=4)
    ax.set_xlim(common_xlim); ax.set_ylim(common_ylim); ax.grid(False)
    c_counts.append(dict(stimulation_min=t, n_enriched=n_up, n_interactors_enriched=n_int))
plt.tight_layout()
savefig_all(fig, OUT, 'f5_c_tnf_volcanos', dpi_png=300, bbox_inches='tight', pad_inches=0.05)
plt.show()
# separate colour key for the volcanos (panel c)
fig_lg = plt.figure(figsize=(2.8, 1.3)); ax_lg = fig_lg.add_axes([0, 0, 1, 1]); ax_lg.axis('off')
ax_lg.legend(handles=[Line2D([0], [0], marker='o', ls='', color=COLOR_BAIT, mec=COLOR_BAIT_EDGE, mew=1.2, ms=9, label='bait (TNFα)'),
                      Line2D([0], [0], marker='o', ls='', color=COLOR_INTERACTOR, mec='#4a0000', mew=0.5, ms=7, label='known interactor'),
                      Line2D([0], [0], marker='o', ls='', color=COLOR_UP, ms=6, label='enriched'),
                      Line2D([0], [0], marker='o', ls='', color=COLOR_DOWN, ms=6, label='depleted'),
                      Line2D([0], [0], marker='o', ls='', color=COLOR_NS, ms=6, label='not significant')],
             frameon=False, loc='center left', handlelength=1.1, labelspacing=0.5)
savefig_all(fig_lg, OUT, 'f5_c_legend', dpi_png=300, bbox_inches='tight', pad_inches=0.05)
plt.close(fig_lg)
print(pd.DataFrame(c_counts).to_string(index=False))
for t in TPS:
    d = tables_c[t]; print(f'{t} min: ' + ', '.join(f"{g} {d.loc[g, 'log2FC']:+.1f} ({d.loc[g, 'significance']})" for g in ['TNF'] + HIGHLIGHT if g in d.index))
'''.strip()

PANEL_S5D = r'''
# Supplementary Figure 5d — detection of the receptor-complex members, run by run, in the re-search of the
# same 16 raw files WITHOUT match-between-runs, built by nbs/pipeline/build_TNF_plate_vs_bead_it9_noMBR_500spd.ipynb.
# Cell colour = directLFQ protein intensity (log2, the paper's quantification layer, nothing imputed), white = not
# quantified in that run. Upper block: ligand and complex members. Lower block (background reference): the capture
# reagents NbALFA and streptavidin (SAV; plate coating only) and two abundant cellular proteins present in every run.
# Top strip: proteins quantified per run.
FIGSIZE = (3.25, 3.25)   # renders to ~4.0 x 3.2 in with the colour bar: the footprint of Supp 5b, beside the 5c forest in the bottom row
S5D_COMPLEX = ['TNF', 'TNFRSF1A', 'TRADD', 'RIPK1']
S5D_BACKGROUND = ['NBALFA', 'SAV', 'FLNA', 'NCL', 'CHMP4B']
S5D_GENES = S5D_COMPLEX + S5D_BACKGROUND
S5D_LABEL = {'NBALFA': 'NbALFA', 'SAV': 'streptavidin'}
nm, gtp_nm, ptg_nm = load('TNF_plate_vs_bead_it9_noMBR_500spd')
Xnm = pd.DataFrame(np.asarray(nm.layers['directLFQ_log2'], dtype=float), index=nm.obs_names, columns=nm.var_names)
runs = nm.obs[['format', 'contrast_group', 'well']].astype(str).assign(cond=lambda d: d['contrast_group'].replace({'TNF_old': 'TNF', 'control': 'PBS'}))
runs['o1'] = runs['format'].map({'plate': 0, 'bead': 1}); runs['o2'] = runs['cond'].map({'TNF': 0, 'PBS': 1})
runs = runs.sort_values(['o1', 'o2', 'well']); runs['n_proteins_quantified'] = Xnm.loc[runs.index].notna().sum(axis=1).values
runs['rep'] = runs.groupby(['o1', 'o2']).cumcount() + 1    # replicate number within format and condition (well IDs stay in the source data)
inten = pd.DataFrame({g: Xnm.loc[runs.index, gtp_nm[g]].values if g in gtp_nm else np.nan for g in S5D_GENES}, index=runs.index).T
fig, (ax_top, ax) = plt.subplots(2, 1, figsize=FIGSIZE, sharex=True, gridspec_kw=dict(height_ratios=[1, 5.5], hspace=0.22))
cmap = plt.get_cmap('viridis').copy(); cmap.set_bad('#ffffff')
im = ax.imshow(np.ma.masked_invalid(inten.values), aspect='auto', cmap=cmap, vmin=np.nanmin(inten.values), vmax=np.nanmax(inten.values))
ax.axhline(len(S5D_COMPLEX) - 0.5, color='black', lw=1.0)
ax.set_yticks(range(len(S5D_GENES))); ax.set_yticklabels([S5D_LABEL.get(g, DISPLAY.get(g, g)) for g in S5D_GENES])
ax.set_xticks(range(len(runs))); ax.set_xticklabels([f'rep{r}' for r in runs['rep']], fontsize=TICK_SIZE - 1, rotation=90)
pos = 0
for (f, c), n in runs.groupby(['o1', 'o2'], sort=True).size().items():
    if pos > 0:
        ax.axvline(pos - 0.5, color='white', lw=1.5)
    ax_top.text(pos + n / 2 - 0.5, 1.10, f"{'plate' if f == 0 else 'beads'}\n{'TNFα' if c == 0 else 'PBS'}", ha='center', va='bottom', fontsize=TICK_SIZE - 1, linespacing=1.15, transform=ax_top.get_xaxis_transform())    # two lines: the groups are only 4 columns wide at this panel size
    pos += n
ax.axvline(7.5, color='black', lw=1.2); ax.tick_params(length=0)
ax_top.bar(range(len(runs)), runs['n_proteins_quantified'] / 1000, color='#9a9a9a', width=0.8)
ax_top.set_ylabel('proteins\nquantified (k)', fontsize=TICK_SIZE - 1, rotation=0, ha='right', va='center', labelpad=6); ax_top.set_ylim(0, 3); ax_top.set_yticks([0, 2])
ax_top.tick_params(axis='y', labelsize=TICK_SIZE - 1); ax_top.tick_params(axis='x', length=0)
for s_ in ['top', 'right']: ax_top.spines[s_].set_visible(False)
cb = fig.colorbar(im, ax=[ax_top, ax], fraction=0.04, pad=0.02); cb.set_label('protein intensity (log$_2$)', fontsize=TICK_SIZE); cb.ax.tick_params(labelsize=TICK_SIZE - 1)
# Panel d of Supplementary Figure 5.
savefig_all(fig, OUT_S, 'suppfig5d_tnf_plate_vs_bead_detection', dpi_png=300, bbox_inches='tight', pad_inches=0.05)
plt.show()
det_f = inten.stack(dropna=False).rename('directLFQ_log2').reset_index(); det_f.columns = ['gene', 'run', 'directLFQ_log2']
det_f = det_f.merge(runs[['format', 'cond', 'rep', 'well', 'n_proteins_quantified']], left_on='run', right_index=True)
print(det_f.assign(q=det_f['directLFQ_log2'].notna()).groupby(['gene', 'format', 'cond'])['q'].apply(lambda s: f'{int(s.sum())}/4 runs').unstack(['format', 'cond']).reindex(S5D_GENES).to_string())
'''.strip()

SRCDATA = r'''
# ── Source data ──
b_df.to_csv(SRC / 'figure5B_tnf_timecourse.csv', index=False)
pd.concat([d.assign(stimulation_min=t).rename_axis('gene').reset_index() for t, d in tables_c.items()], ignore_index=True)[
    ['stimulation_min', 'gene', 'protein_group', 'log2FC', 'FDR', 'neg_log10_padj', 'significance']].to_csv(SRC / 'figure5C_tnf_volcanos.csv', index=False)
det_f[['gene', 'format', 'cond', 'rep', 'well', 'run', 'n_proteins_quantified', 'directLFQ_log2']].to_csv(SRC_S / 'suppfig5D_tnf_plate_vs_bead_detection.csv', index=False)
print('Source data written:')
for f in sorted(SRC.glob('figure5[BC]*.csv')) + sorted(SRC_S.glob('*.csv')): print('  ', f.name)
'''.strip()


def build():
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell('# Figure 5 b–c and Supplementary Figure 5d — TNFR1 pulldowns on the paper pipeline\n\n'
                          'Time course (A549, ALFA-IZ-TNF 1/2/5/10 min vs untreated, 12 wells each, 100 SPD) and the side-by-side plate vs bead experiment '
                          '(iteration 9, 500 SPD, ALFA-TNF vs PBS, 4 vs 4 per format, searched without match-between-runs), all built by `nbs/pipeline/build_TNF_*.ipynb` '
                          '(directLFQ, per-contrast floor imputation, eBayes). Call threshold FDR < 0.05 and '
                          'log2 FC > 1.0 (the Figure 5 convention). '
                          'Output -> `figures/figure5/`, `figures/suppfig5/`.'),
        new_code_cell(SETUP),
        new_markdown_cell('## Load the consolidated objects'), new_code_cell(LOAD),
        new_markdown_cell('## Volcano function'), new_code_cell(VOLCANO),
        new_markdown_cell('## Panel b — time course'), new_code_cell(PANEL_B),
        new_markdown_cell('## Panel c — volcanos per stimulation time'), new_code_cell(PANEL_C),
        new_markdown_cell('## Supplementary Figure 5d — plate vs beads: detection per run (iteration 9, no match-between-runs)'), new_code_cell(PANEL_S5D),
        new_markdown_cell('## Source data'), new_code_cell(SRCDATA),
    ]
    nb.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}}
    nbf.write(nb, str(HERE / 'figure5_tnf.ipynb'))
    print('wrote figure5_tnf.ipynb')


if __name__ == '__main__':
    build()
