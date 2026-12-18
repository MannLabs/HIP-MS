"""
Supplementary Figure 8 — stable lentiviral lines vs transient transfection.
The workflow relies on transient (over)expression; does it still work at
lower bait levels, and can bait delivery be swapped? Five ALFA baits (EXOSC4, EMC2,
TOMM20, OST4, PSMA3) as blasticidin-selected polyclonal stable HEK293T lines (control:
empty-vector line) and as transient transfections (control: ALFA-GFP), six inputs
(2-200 ug) x 4 wells on one 384-well plate, 500 SPD. Built by
nbs/pipeline/build_293T_stable_vs_transient_500spd.ipynb: per input and WITHIN each
arm, bait vs all other wells of that arm (per-slab bottom-10% imputation), as the
Fig 4a titration. DE columns `<bait>|<arm>@<conc>ugmL`.
Complex subunits recovered per input is main Figure 4f (nbs/build_figure4.py).
  a  bait enrichment per input (log2 FC vs the other wells of the arm)
  b  volcanos at 80 ug input, stable (top) vs transient (bottom), one column per bait; the
     colour keys (suppfig8_legend_arms, suppfig8b_legend) are placed in Illustrator
Output -> figures/suppfig8/ (panels + source_data/).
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
OUT = FIGURES / 'suppfig8'; SRC = OUT / 'source_data'
OUT.mkdir(parents=True, exist_ok=True); SRC.mkdir(parents=True, exist_ok=True)
print(f'OUT = {OUT}  | style FDR={FDR} LFC={LFC}')
'''.strip()

LOAD = r'''
import json
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib.pyplot as plt
from bm_utils import primary_groups

DS = '293T_stable_vs_transient_500spd'
BAITS = ['EXOSC4', 'EMC2', 'TOMM20', 'OST4', 'PSMA3']
ARMS = ['stable', 'transient']
ARM_COLORS = {'stable': '#5B9279', 'transient': '#C97064'}
ARM_LABEL = {'stable': 'stable line', 'transient': 'transient'}

sv = ad.read_h5ad(RESULTS / DS / f'adata_{DS}.h5ad')
sv = sv[:, sv.var['in_directlfq']].copy()
gtp = primary_groups(sv); ptg = dict(zip(sv.var_names, sv.var['gene'].astype(str)))
FC, FD = sv.varm['DE_log2FC'], sv.varm['DE_FDR']
def _conc(col): return float(col.split('@')[1].replace('ugmL', ''))
CONCS = sorted({_conc(c) for c in FC.columns})                 # ascending, 2 -> 200 ug
UG = [c * 0.05 for c in CONCS]                                 # 50 uL per well
UG_LABEL = ['2', '5', '13', '32', '80', '200']
print(f'{DS}: {sv.shape}, inputs {[f"{u:.3g}" for u in UG]} ug; DE columns {FC.shape[1]}')
print(sv.obs.groupby(['arm', 'gene', 'input_ug']).size().unstack().to_string())

# Reference complexes (Complex Portal, as in Figure 3b / Supp Fig 4e); bait excluded.
cpx = {c['ac']: c for c in json.loads((PAPER / 'data/ref/complex_portal_per_complex.json').read_text())}
COMPLEX = {'EXOSC4': ('CPX-592', 'RNA exosome'), 'EMC2': ('CPX-5881', 'EMC'), 'TOMM20': ('CPX-6121', 'TOM complex'),
           'OST4': ('CPX-5621', 'OST complex'), 'PSMA3': ('CPX-9063', '20S proteasome')}
MEMBERS = {}
for b, (ac, _) in COMPLEX.items():
    m = sorted(set(cpx[ac]['members']) - {b})
    if b == 'EMC2' and 'EMC8' not in m: m.append('EMC8')
    MEMBERS[b] = m
for b in BAITS:
    print(f"{b}: {COMPLEX[b][1]} ({COMPLEX[b][0]}), {len(MEMBERS[b])} members, {sum(g in gtp for g in MEMBERS[b])} quantified")

def de_col(bait, arm, conc): return f'{bait}|{arm}@{conc:g}ugmL'

def curve(bait, arm, gene):
    """log2 FC, FDR and the paper's call (FDR < 0.05 and log2 FC > 1.5) of one gene across inputs."""
    pg = gtp.get(gene); rows = []
    for c in CONCS:
        col = de_col(bait, arm, c)
        if pg is None or col not in FC.columns:
            rows.append((c, np.nan, np.nan, False)); continue
        fc = float(FC.loc[pg, col]); fdr = float(FD.loc[pg, col])
        rows.append((c, fc, fdr, bool(np.isfinite(fc) and fc > LFC and np.isfinite(fdr) and fdr < FDR)))
    return pd.DataFrame(rows, columns=['conc', 'log2FC', 'FDR', 'sig'])

def xaxis(ax):
    ax.set_xticks(np.arange(len(UG))); ax.set_xticklabels(UG_LABEL, fontsize=TICK_SIZE - 1)
    ax.set_xlabel('Input (µg)')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
'''.strip()

PANEL_B = r'''
# Panel a -- bait enrichment per input (log2 FC vs the other wells of the same arm), one row of
# five panels, one per bait. OST4 (37 aa) has no tryptic peptide inside the library's length
# range; its panel is annotated and the complex (Figure 4e) is the only readout.
FIGSIZE = (12.0, 2.6)
fig, axes = plt.subplots(1, 5, figsize=FIGSIZE)
fig.subplots_adjust(left=0.05, right=0.99, top=0.86, bottom=0.22, wspace=0.42)
bait_rows = []
for ax, bait in zip(axes, BAITS):
    for arm in ARMS:
        d = curve(bait, arm, bait); d.insert(0, 'arm', arm); d.insert(0, 'bait', bait); bait_rows.append(d)
        x = np.arange(len(CONCS)); y = d['log2FC'].values; ok = np.isfinite(y); s = d['sig'].values & ok
        if not ok.any(): continue
        ax.plot(x[ok], y[ok], '-', color=ARM_COLORS[arm], lw=1.8, zorder=2)
        ax.plot(x[s], y[s], 'o', color=ARM_COLORS[arm], ms=6, mec='none', zorder=4)
        ax.plot(x[ok & ~s], y[ok & ~s], 'o', color='white', mec=ARM_COLORS[arm], mew=1.2, ms=4.5, zorder=3)
    ax.axhline(LFC, color='#aaa', ls='--', lw=0.6, zorder=1)
    if bait == 'OST4':
        ax.text(0.5, 0.5, 'no detectable\ntryptic peptide', transform=ax.transAxes, ha='center', va='center',
                fontsize=ANNOT_SIZE - 1, color='#666666')
    ax.set_title(bait, fontsize=ANNOT_SIZE - 0.5, fontweight='bold', pad=3)
    ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
    xaxis(ax)
axes[0].set_ylabel('Bait log$_2$ FC')
savefig_all(fig, OUT, 'suppfig8a_bait_capture', dpi_png=300, bbox_inches='tight', pad_inches=0.05)
plt.show()
bait_fc = pd.concat(bait_rows, ignore_index=True); bait_fc['input_ug'] = (bait_fc['conc'] * 0.05).round(3)
print(bait_fc.pivot_table(index=['bait', 'arm'], columns='input_ug', values='log2FC').round(1).to_string())
'''.strip()

PANEL_C = r'''
# Panel b -- volcanos at 80 ug input, stable (top) vs transient (bottom), one column per bait.
# Complex subunits dark red, bait with black edge; grey = not enriched, light coral = other hits.
VOLC_UG = 80.0; VOLC_CONC = VOLC_UG / 0.05
C_NS_V, C_UP_V, C_INT_V, C_BAIT_V = '#D0D0D0', '#E8806A', '#8B0000', '#E8806A'
FIGSIZE = (12.0, 4.6)
fig, axes = plt.subplots(2, 5, figsize=FIGSIZE)
fig.subplots_adjust(left=0.06, right=0.99, top=0.91, bottom=0.11, wspace=0.42, hspace=0.55)
genes_v = np.array([ptg[p] for p in sv.var_names]); volc_rows = []; volc_counts = []
for i, arm in enumerate(ARMS):
    for j, bait in enumerate(BAITS):
        ax = axes[i, j]; col = de_col(bait, arm, VOLC_CONC)
        fc = FC[col].to_numpy(dtype=float); fdr = FD[col].to_numpy(dtype=np.float64)
        ok = np.isfinite(fc) & np.isfinite(fdr); y = -np.log10(np.clip(fdr, 1e-30, 1))
        sig = ok & (fc > LFC) & (fdr < FDR); mem = np.isin(genes_v, MEMBERS[bait])
        ax.scatter(fc[ok & ~sig], y[ok & ~sig], s=4, c=C_NS_V, lw=0, rasterized=True)
        ax.scatter(fc[sig & ~mem], y[sig & ~mem], s=6, c=C_UP_V, lw=0)
        ax.scatter(fc[ok & mem], y[ok & mem], s=14, c=C_INT_V, edgecolors='white', lw=0.4, zorder=4)
        pg = gtp.get(bait)
        if pg is not None and np.isfinite(FC.loc[pg, col]):
            ax.scatter([FC.loc[pg, col]], [-np.log10(max(float(FD.loc[pg, col]), 1e-30))], s=36, c=C_BAIT_V,
                       edgecolors='black', lw=0.8, zorder=5)
        n_sig, n_mem, n_memtot = int(sig.sum()), int((sig & mem).sum()), int((np.isfinite(fc) & mem).sum())   # quantified = finite log2FC, not finite FDR (the quantification rule blanks FDR)
        ax.axvline(LFC, color='#aaa', ls='--', lw=0.5); ax.axhline(-np.log10(FDR), color='#aaa', ls='--', lw=0.5)
        ax.set_title(f'{bait}, {ARM_LABEL[arm]}', fontsize=ANNOT_SIZE - 0.5, fontweight='bold', pad=3)   # as row a
        volc_counts.append(dict(bait=bait, arm=arm, input_ug=VOLC_UG, n_enriched=n_sig, subunits_enriched=n_mem, subunits_quantified=n_memtot))
        ax.set_xlabel('log$_2$ FC', fontsize=ANNOT_SIZE); ax.tick_params(labelsize=TICK_SIZE - 1)
        if j == 0: ax.set_ylabel('$-$log$_{10}$ FDR', fontsize=ANNOT_SIZE)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        for p_, f_, q_, s_, m_ in zip(sv.var_names[ok], fc[ok], fdr[ok], sig[ok], mem[ok]):
            volc_rows.append(dict(bait=bait, arm=arm, input_ug=VOLC_UG, protein_group=p_, gene=ptg[p_], log2FC=float(f_),
                                  FDR=float(q_), enriched=bool(s_), complex_subunit=bool(m_), is_bait=(p_ == pg)))
savefig_all(fig, OUT, 'suppfig8b_volcanos_80ug', dpi_png=300, bbox_inches='tight', pad_inches=0.05)
plt.show()
volc_df = pd.DataFrame(volc_rows); volc_counts = pd.DataFrame(volc_counts)
print(volc_counts.to_string(index=False))

# separate legends: arm colours (row a) and volcano colours (row b)
from matplotlib.lines import Line2D
fig_lg = plt.figure(figsize=(2.8, 0.8)); ax_lg = fig_lg.add_axes([0, 0, 1, 1]); ax_lg.axis('off')
ax_lg.legend(handles=[Line2D([0], [0], marker='o', color=ARM_COLORS[a], lw=2.0, ms=6, mec='white', label=ARM_LABEL[a]) for a in ARMS],
             frameon=False, loc='center left', handlelength=1.4, labelspacing=0.5)
savefig_all(fig_lg, OUT, 'suppfig8_legend_arms', dpi_png=600, bbox_inches='tight', pad_inches=0.05); plt.close(fig_lg)
fig_lg = plt.figure(figsize=(2.8, 1.3)); ax_lg = fig_lg.add_axes([0, 0, 1, 1]); ax_lg.axis('off')
ax_lg.legend(handles=[Line2D([0], [0], marker='o', ls='', color=C_BAIT_V, mec='black', mew=0.8, ms=8, label='bait'),
                      Line2D([0], [0], marker='o', ls='', color=C_INT_V, mec='white', mew=0.4, ms=6.5, label='complex subunit'),
                      Line2D([0], [0], marker='o', ls='', color=C_UP_V, ms=5, label='other enriched'),
                      Line2D([0], [0], marker='o', ls='', color=C_NS_V, ms=5, label='not enriched')],
             frameon=False, loc='center left', handlelength=1.1, labelspacing=0.5)
savefig_all(fig_lg, OUT, 'suppfig8b_legend', dpi_png=600, bbox_inches='tight', pad_inches=0.05); plt.close(fig_lg)
'''.strip()

SRCDATA = r'''
# ── Source data → figures/suppfig8/source_data/ ──
bait_fc[['bait', 'arm', 'conc', 'input_ug', 'log2FC', 'FDR', 'sig']].to_csv(SRC / 'suppfig8A_bait_capture.csv', index=False)
volc_df.to_csv(SRC / 'suppfig8B_volcanos_80ug.csv', index=False)
volc_counts.to_csv(SRC / 'suppfig8B_counts_80ug.csv', index=False)
print('Source data written:')
for f in sorted(SRC.glob('*.csv')): print('  ', f.name)
'''.strip()


def build():
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell('# Supplementary Figure 8 — stable lentiviral lines vs transient transfection\n\n'
                          'Five ALFA baits (EXOSC4, EMC2, TOMM20, OST4, PSMA3) delivered as polyclonal stable '
                          'HEK293T lines or by transient transfection, six inputs (2–200 µg), four wells each, '
                          'tested per input within each arm. Complex recovery per input is main Figure 4f. **a** bait '
                          'enrichment, **b** volcanos at 80 µg. Output -> `figures/suppfig8/`.'),
        new_code_cell(SETUP),
        new_markdown_cell('## Load the consolidated object and the reference complexes'), new_code_cell(LOAD),
        new_markdown_cell('## Panel a — bait enrichment per input'), new_code_cell(PANEL_B),
        new_markdown_cell('## Panel b — volcanos at 80 µg, stable vs transient'), new_code_cell(PANEL_C),
        new_markdown_cell('## Source data'), new_code_cell(SRCDATA),
    ]
    nb.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}}
    nbf.write(nb, str(HERE / 'suppfig8.ipynb'))
    print('wrote suppfig8.ipynb')


if __name__ == '__main__':
    build()
