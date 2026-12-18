"""
Generate figure3.ipynb -- Figure 3, complex recovery at 500 SPD (HEK293F).

Panels: a row of example volcanos spanning the cellular compartments (SHOWCASE
baits), b complex subunit recovery per Complex Portal complex, c per-bait
annotated fraction. Hits are the union of the eBayes call (FDR, LFC) and the
Fisher detection test; the reference annotation is STRING (physical) + Complex
Portal. Reads results/293F_500spd/.

Output -> figures/figure3/ (panels + source_data/).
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
OUT = FIGURES / 'figure3'                 # per-figure folder: panels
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

COLOR_NS = '#D0D0D0'; COLOR_UP = '#E8806A'; COLOR_INTERACTOR = '#8B0000'
COLOR_BAIT = '#E8806A'; COLOR_BAIT_EDGE = '#000000'
COLOR_SOL = '#5B5D8E'; COLOR_MEM = '#C48BB0'; COLOR_LIGHT = '#E8E0ED'
LFC_VOLCANO = 1.0

# Single consolidated object; subset to in_directlfq.
adata_de = ad.read_h5ad(RESULTS / '293F_500spd/adata_293F_500spd.h5ad')
adata_de = adata_de[:, adata_de.var['in_directlfq']].copy()
ptg = dict(zip(adata_de.var.index, adata_de.var['gene']))
from bm_utils import primary_groups, fisher_detection_test
gtp = primary_groups(adata_de)   # one group per symbol

# Hits are the UNION of the moderated t-test and a Fisher test on detection
# pattern, matching Figure 2. A protein never seen in a control well has no
# measurable background, so its fold change reflects the imputation constant
# rather than its enrichment; the detection test reads that evidence directly.
FISHER = fisher_detection_test(adata_de, list(adata_de.varm['DE_log2FC'].columns))
print(f'Fisher detection test: {len(FISHER)} baits')


def enriched_mask(bait, df):
    """eBayes OR detection test, indexed like df."""
    eb = (df['fdr'] < FDR) & (df['fc'] > LFC)
    fh = FISHER.get(bait)
    if fh is None:
        return eb
    return eb | df.index.map(lambda p: bool(fh['significant'].get(p, False))).to_numpy()
# STRING PHYSICAL subnetwork rather than the combined score, which reads as
# functional association rather than physical interaction.
STRING_PHYS_MIN = 0.40
string_phys = json.loads((PAPER / 'data/ref/string_physical_cache_293F.json').read_text())
cp     = json.loads((PAPER / 'data/ref/complex_portal_cache_293F.json').read_text())
membrane_acc = set(json.loads((PAPER / 'data/ref/uniprot_membrane_cache.json').read_text())['membrane_accessions'])
BAIT_ACCESSION = {'OST4': 'P0C6T2'}   # baits never identified by MS (no tryptic peptide in the library's length range)
print(f'adata_DE 293F 500spd: {adata_de.shape[1]} proteins, {len(CURATED)} curated baits')


def known_set(bait):
    """STRING physical-interaction partners (score >= 0.40) plus Complex Portal."""
    return ({g for g, sc in string_phys.get(bait, {}).items() if sc['score'] >= STRING_PHYS_MIN}
            | set(cp.get(bait, [])))
'''.strip()

PANEL_A = r'''
# Panel a — compartment-spanning row of clean example volcanos (500 SPD)
# Edit SHOWCASE to swap baits / compartments. (bait_screen_name, organelle label)
SHOWCASE = [
    ('PSMB5',  'Cytosol — 20S proteasome'),
    ('POLR2H', 'Nucleus — RNA Pol II'),
    ('EXOSC4', 'RNA processing — exosome'),
    ('EMC2',   'ER membrane — EMC'),
    ('COX5B',  'Mitochondrion — Complex IV'),
    ('RBX1',   'Cytosol — cullin-RING ligase'),
]

def place_labels(ax, annotations, x_max, y_max, max_labels=7):
    if not annotations: return
    # priority annots (bait + flagged examples) are always kept; the rest fill remaining slots by significance
    priority = [a for a in annotations if a.get('priority')]
    regular  = sorted([a for a in annotations if not a.get('priority')], key=lambda a: -a['y'])
    labels = sorted((priority + regular)[:max_labels], key=lambda a: -a['y'])
    anchor_x = x_max * 1.02
    y_spacing = y_max * 0.07; y_start = y_max * 0.97
    for k, a in enumerate(labels):
        ax.annotate(a['text'], xy=(a['x'], a['y']), xytext=(anchor_x, y_start - k * y_spacing),
                    fontsize=a.get('fontsize', 8), fontweight=a.get('fontweight', 'normal'),
                    color=a['color'], ha='left', va='center',
                    arrowprops=dict(arrowstyle='-', color=a.get('linecolor', '#aaa'), lw=0.4, shrinkA=1, shrinkB=2),
                    zorder=5, bbox=dict(boxstyle='round,pad=0.06', fc='white', ec='none', alpha=0.8))

def plot_volcano(ax, gene, organelle, extra=None):
    bait_prot = gtp.get(gene)
    known = known_set(gene)
    df = pd.DataFrame({'log2FC': adata_de.varm['DE_log2FC'][gene],
                       'FDR': adata_de.varm['DE_FDR'][gene]}, index=adata_de.var_names).dropna()
    fdr64 = df['FDR'].to_numpy(dtype=np.float64)
    df['nlfdr'] = -np.log10(np.maximum(fdr64, 1e-50))
    df = df[df['log2FC'] >= -0.5]
    up = (df['FDR'] < FDR) & (df['log2FC'] > LFC_VOLCANO)
    inter = pd.Series(False, index=df.index)
    for p in df.index:
        if ptg.get(p, '') in known and up.loc[p]:
            inter.loc[p] = True
    bait_m = pd.Series(False, index=df.index)
    if bait_prot and bait_prot in df.index:
        bait_m.loc[bait_prot] = True
    PT = 26
    ax.scatter(df.loc[~up & ~bait_m, 'log2FC'], df.loc[~up & ~bait_m, 'nlfdr'],
               s=PT, c=COLOR_NS, alpha=0.5, zorder=1, rasterized=True, linewidths=0)
    ax.scatter(df.loc[up & ~inter & ~bait_m, 'log2FC'], df.loc[up & ~inter & ~bait_m, 'nlfdr'],
               s=PT, c=COLOR_UP, alpha=0.8, zorder=2, rasterized=True, linewidths=0)
    if inter.any():
        ax.scatter(df.loc[inter, 'log2FC'], df.loc[inter, 'nlfdr'],
                   s=PT*1.8, c=COLOR_INTERACTOR, alpha=0.9, zorder=3, edgecolors='#4a0000', linewidths=0.5)
    if bait_m.any():
        ax.scatter(df.loc[bait_m, 'log2FC'], df.loc[bait_m, 'nlfdr'],
                   s=PT*3, c=COLOR_BAIT, alpha=1, zorder=4, edgecolors=COLOR_BAIT_EDGE, linewidths=1.2)
    ax.axhline(-np.log10(FDR), color='#999', ls='--', lw=0.5, zorder=0)
    ax.axvline(LFC_VOLCANO, color='#999', ls='--', lw=0.5, zorder=0)
    annots = []; labeled = set()
    if bait_prot and bait_prot in df.index:
        annots.append({'x': df.loc[bait_prot, 'log2FC'], 'y': df.loc[bait_prot, 'nlfdr'],
                       'text': ptg.get(bait_prot, gene), 'color': '#000', 'linecolor': '#000',
                       'fontsize': 9, 'fontweight': 'bold', 'priority': True}); labeled.add(bait_prot)
    for p in df.index[inter]:
        if p not in labeled:
            annots.append({'x': df.loc[p, 'log2FC'], 'y': df.loc[p, 'nlfdr'],
                           'text': ptg.get(p, p), 'color': '#8B0000', 'linecolor': '#8B0000', 'fontsize': 7.5})
            labeled.add(p)
    # extra: enriched-but-unannotated proteins to label (kept their pink dot colour; neutral label) — e.g. POLR2H R2TP module
    for g in (extra or []):
        pe = gtp.get(g)
        if pe and pe in df.index and pe not in labeled:
            annots.append({'x': df.loc[pe, 'log2FC'], 'y': df.loc[pe, 'nlfdr'],
                           'text': g, 'color': COLOR_UP, 'linecolor': COLOR_UP, 'fontsize': 7.5, 'priority': True})
            labeled.add(pe)
    fx = df['log2FC'][np.isfinite(df['log2FC'])]; fy = df['nlfdr'][np.isfinite(df['nlfdr'])]
    xmax = float(fx.max()); ymax = float(fy.max())
    ax.set_xlim(-0.8, xmax + xmax*0.30); ax.set_ylim(-ymax*0.02, ymax*1.06)
    place_labels(ax, annots, xmax, ymax, max_labels=9)
    ax.set_title(f'{gene}\n{organelle}', fontsize=8.5, fontweight='bold', pad=3)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

fig = plt.figure(figsize=(11, 6.2))
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.30,
                       top=0.90, bottom=0.10, left=0.07, right=0.97)
# POLR2H: also label the R2TP/PAQosome co-chaperone module (enriched, real, but unannotated) — see text
EXTRA_LABELS = {'POLR2H': ['URI1', 'UXT', 'RPAP3', 'PIH1D1', 'GPN1'], 'PSMB5': ['PSMG1']}
for i, (gene, organelle) in enumerate(SHOWCASE):
    ax = fig.add_subplot(gs[i // 3, i % 3])
    plot_volcano(ax, gene, organelle, extra=EXTRA_LABELS.get(gene))
    if i // 3 == 1:
        ax.set_xlabel('log$_2$ FC')
    if i % 3 == 0:
        ax.set_ylabel('$-$log$_{10}$(FDR)')
for ext in ('pdf', 'png', 'svg'):
    fig.savefig(OUT / f'f3_a_volcanos.{ext}', dpi=300, bbox_inches='tight', pad_inches=0.1)
plt.show()
print('Panel a volcanos:', [g for g, _ in SHOWCASE])

# ── Standalone legend for the panel-a volcano grid ─────────────────────
from matplotlib.lines import Line2D
fig_lg = plt.figure(figsize=(2.4, 1.4))
ax_lg = fig_lg.add_axes([0, 0, 1, 1]); ax_lg.axis('off')
handles = [
    Line2D([0], [0], marker='o', color='none', markerfacecolor=COLOR_BAIT,
           markeredgecolor=COLOR_BAIT_EDGE, markeredgewidth=1.2, markersize=11, lw=0,
           label='Bait'),
    Line2D([0], [0], marker='o', color='none', markerfacecolor=COLOR_INTERACTOR,
           markeredgecolor='#4a0000', markeredgewidth=0.5, markersize=9, lw=0,
           label='Annotated interactor (STRING / Complex Portal)'),
    Line2D([0], [0], marker='o', color='none', markerfacecolor=COLOR_UP,
           markeredgecolor='none', markersize=8, lw=0,
           label=f'Enriched (FDR < {FDR}, log$_2$ FC > {LFC_VOLCANO})'),
    Line2D([0], [0], marker='o', color='none', markerfacecolor=COLOR_NS,
           markeredgecolor='none', markersize=8, lw=0,
           label='Non-significant'),
]
ax_lg.legend(handles=handles, loc='center left', frameon=False,
             handlelength=1.0, handletextpad=0.5, labelspacing=0.5, borderpad=0.2)
for ext in ('pdf', 'png', 'svg'):
    fig_lg.savefig(OUT / f'f3_a_legend.{ext}', dpi=600 if ext == 'png' else None,
                   bbox_inches='tight', pad_inches=0.05)
plt.show()
print('Saved f3_a_legend.[pdf|png|svg]')
'''.strip()

PANEL_B = r'''
# Panel b — complex subunit recovery (500 SPD), CP-derived rows
FIGSIZE = (5.04, 5.04); MIN_COMPLEX_SIZE = 5; MAX_COMPLEX_SIZE = 30
with open(PAPER / 'data/ref/complex_portal_per_complex.json') as f:
    CP_PC = json.load(f)
CP_BY_AC = {c['ac']: c for c in CP_PC}
CPX_INFO = {
    'CPX-9063': ('20S proteasome', 'soluble'), 'CPX-5881': ('EMC', 'membrane'),
    'CPX-6031': ('SMN complex', 'soluble'), 'CPX-20429': ('COP9 signalosome', 'soluble'),
    'CPX-24954': ('SUMO E1/E2', 'soluble'), 'CPX-20617': ('Dynein-1 cargo', 'soluble'),
    'CPX-592': ('Exosome', 'soluble'), 'CPX-17170': ('PI3K class III', 'membrane'),
    'CPX-14890': ('NuRD / MIDEAS', 'soluble'), 'CPX-26182': ('Pol II/III + Mediator', 'soluble'),
    'CPX-2214': ('CRL2-LRR1 ligase', 'soluble'), 'CPX-14424': ('GRB2 / WASL', 'soluble'),
    'CPX-6441': ('Integrator core', 'soluble'), 'CPX-23411': ('Nuclear import + RAN', 'soluble'),   # RAN is a soluble bait (Fig 2a), not one of the six membrane baits
    'CPX-18369': ('AP-1 / JUN-FOS', 'soluble'), 'CPX-16291': ('SCF (F-box ensemble)', 'soluble'),
    'CPX-26221': ('Cyclin / CDK', 'soluble'), 'CPX-6123': ('Complex IV (COX)', 'membrane'),
    'CPX-1860': ('APC / cyclosome', 'soluble'), 'CPX-5966': ('Mito Ca2+ uniporter', 'membrane'),
    'CPX-5621': ('OST translocon (A)', 'membrane'), 'CPX-5622': ('OST translocon (B)', 'membrane'),   # OST4 sits in both; the rule picks the better-recovered one
}
def get_sig_genes(bait):
    if bait not in adata_de.varm['DE_log2FC'].columns:
        return set()
    df = pd.DataFrame({'fc': adata_de.varm['DE_log2FC'][bait], 'fdr': adata_de.varm['DE_FDR'][bait]},
                      index=adata_de.var_names).dropna()
    sig = df[enriched_mask(bait, df)]
    return {ptg.get(p, '') for p in sig.index if ptg.get(p, '')}
picks = {}
for bait in CURATED:
    sig = get_sig_genes(bait)
    hits = [c for c in CP_PC if bait in c['members'] and MIN_COMPLEX_SIZE <= c['size'] <= MAX_COMPLEX_SIZE]
    if not hits:
        continue
    scored = [(sum(1 for m in c['members'] if m in sig), c) for c in hits]
    scored.sort(key=lambda x: (-x[0], x[1]['size']))
    picks[bait] = scored[0]
groups = {}
for b, (_, c) in picks.items():
    g = groups.setdefault(c['ac'], {'complex': c, 'baits': []}); g['baits'].append(b)
for ac, g in groups.items():
    union = set()
    for b in g['baits']:
        union |= {m for m in g['complex']['members'] if m in get_sig_genes(b)}
    g['recovered_subunits'] = sorted(union)
    g['n_rec'] = len(union); g['n_total'] = g['complex']['size']; g['pct'] = g['n_rec']/g['n_total']*100
    short, comp = CPX_INFO.get(ac, (g['complex']['name'][:30], 'soluble'))
    g['short_name'] = short; g['compartment'] = comp
rows = sorted(groups.values(), key=lambda g: g['pct'])
fig, ax = plt.subplots(figsize=FIGSIZE)
y = np.arange(len(rows)); h = 0.7
pcts = [r['pct'] for r in rows]
fill_colors = [COLOR_MEM if r['compartment'] == 'membrane' else COLOR_SOL for r in rows]
ax.barh(y, [100]*len(rows), height=h, color=COLOR_LIGHT, edgecolor='white', linewidth=1)
ax.barh(y, pcts, height=h, color=fill_colors, edgecolor='white', linewidth=1)
for i, r in enumerate(rows):
    ax.text(102, y[i], f"{r['n_rec']}/{r['n_total']}", va='center', color=fill_colors[i])
ax.set_yticks(y); ax.set_yticklabels([r['short_name'].replace('Ca2+', 'Ca$^{2{+}}$') for r in rows])   # Arial has no superscript plus; mathtext draws it
ax.set_xlabel('Subunits recovered (%)'); ax.set_xlim(0, 110); ax.set_xticks([0, 25, 50, 75, 100])
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
fig.subplots_adjust(left=0.30, right=0.97, top=0.96, bottom=0.12)
for ext in ('pdf', 'png', 'svg'):
    fig.savefig(OUT / f'f3_b_recovery.{ext}', dpi=300)
plt.show()
print(f'Panel b: {len(rows)} complexes')
'''.strip()

PANEL_C = r'''
# Panel c — per-bait annotated fraction (500 SPD)
FIGSIZE = (5.04, 5.04)
prows = []
for gene in CURATED:
    known = known_set(gene)
    if gene not in adata_de.varm['DE_log2FC'].columns:
        continue
    df = pd.DataFrame({'fc': adata_de.varm['DE_log2FC'][gene], 'fdr': adata_de.varm['DE_FDR'][gene]},
                      index=adata_de.var_names).dropna()
    sig = df[enriched_mask(gene, df)]
    sig_genes = {ptg.get(p, '') for p in sig.index if ptg.get(p, '')} - {gene}
    rec = sig_genes & known
    frac = len(rec) / len(sig_genes) * 100 if sig_genes else np.nan   # undefined without enriched proteins (COX5B)
    # OST4 (37 aa, no tryptic peptide) has no protein group in the data; its accession is looked up directly
    bait_prot = gtp.get(gene, '') or BAIT_ACCESSION.get(gene, '')
    prows.append({'bait': gene,
                  'compartment': 'membrane' if bait_prot in membrane_acc else 'soluble',
                  'n_enriched': len(sig_genes), 'n_annotated': len(rec), 'annotated_fraction': frac})
pdf = pd.DataFrame(prows).sort_values('annotated_fraction', ascending=True, na_position='first')
fig, ax = plt.subplots(figsize=FIGSIZE)
y = np.arange(len(pdf)); h = 0.65
bar_colors = [COLOR_MEM if c == 'membrane' else COLOR_SOL for c in pdf['compartment']]
ax.barh(y, pdf['annotated_fraction'], height=h, color=bar_colors, edgecolor='white', linewidth=1)
for i, (_, r) in enumerate(pdf.iterrows()):
    if np.isnan(r['annotated_fraction']):
        ax.text(1, y[i], f"{r['n_annotated']}/{r['n_enriched']} (not defined)", va='center', color='#555')
    else:
        ax.text(r['annotated_fraction'] + 1, y[i], f"{r['n_annotated']}/{r['n_enriched']}", va='center', color='#555')
med = pdf['annotated_fraction'].median()          # over baits with >= 1 enriched protein, as Fig 4b
n_def = int(pdf['annotated_fraction'].notna().sum())
ax.axvline(med, color='black', ls='--', lw=2, zorder=0)
ax.text(med + 1, len(pdf) - 0.5, f'median: {med:.0f}%', color='black', va='bottom')
ax.set_yticks(y); ax.set_yticklabels(list(pdf['bait']))
ax.set_xlabel('Annotated fraction (%)'); ax.set_xlim(0, 110)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
fig.subplots_adjust(left=0.30, right=0.97, top=0.96, bottom=0.12)
for ext in ('pdf', 'png', 'svg'):
    fig.savefig(OUT / f'f3_c_annotated_fraction.{ext}', dpi=300)
plt.show()
print(f'Panel c: median annotated fraction {med:.0f}% over {n_def} baits with enriched proteins ({len(pdf) - n_def} undefined)')

# ── Standalone compartment legend (soluble vs membrane) — place manually like f3_a_legend ──
from matplotlib.patches import Patch
comp_handles = [Patch(facecolor=COLOR_SOL, edgecolor='white', label='Soluble'),
                Patch(facecolor=COLOR_MEM, edgecolor='white', label='Membrane')]
fig_clg = plt.figure(figsize=(1.8, 0.8))
ax_clg = fig_clg.add_axes([0, 0, 1, 1]); ax_clg.axis('off')
ax_clg.legend(handles=comp_handles, frameon=False, loc='center left',
              handlelength=1.3, handletextpad=0.6, labelspacing=0.5, borderpad=0.2)
for ext in ('pdf', 'png', 'svg'):
    fig_clg.savefig(OUT / f'f3_legend_compartment.{ext}', dpi=600 if ext == 'png' else None,
                    bbox_inches='tight', pad_inches=0.05)
plt.show()
print('Saved f3_legend_compartment.[pdf|png|svg]')
'''.strip()

SRCDATA = r'''
# ── Source data → figures/figure3/source_data/ ──
# Panel a — volcano points for the SHOWCASE baits
vrows = []
for gene, organelle in SHOWCASE:
    known = known_set(gene)
    bait_prot = gtp.get(gene)
    fc = adata_de.varm['DE_log2FC'][gene]; fdr = adata_de.varm['DE_FDR'][gene]
    for p in adata_de.var_names:
        f, q = fc[p], fdr[p]
        if not (np.isfinite(f) and np.isfinite(q)):
            continue
        g = ptg.get(p, '')
        vrows.append({'bait': gene, 'organelle': organelle, 'protein_group': p, 'gene': g,
                      'log2FC': float(f), 'FDR': float(q),
                      'is_known_interactor': g in known, 'is_bait': p == bait_prot})
pd.DataFrame(vrows).to_csv(SRC / 'figure3A_volcanos.csv', index=False)
# Panel b — complex recovery (rich table; also used downstream by Fig 4 panels a & d)
pd.DataFrame([{
    'short_name': r['short_name'],
    'compartment': r['compartment'],
    'cpx_accession': r['complex']['ac'],
    'complex_portal_url': f"https://www.ebi.ac.uk/complexportal/complex/{r['complex']['ac']}",
    'cp_name': r['complex']['name'],
    'baits': ','.join(r['baits']),
    'n_recovered': r['n_rec'],
    'n_total': r['n_total'],
    'recovery_pct': r['pct'],
    'recovered_subunits': ','.join(r['recovered_subunits']),
    'all_subunits': ','.join(r['complex']['members']),
} for r in rows]).to_csv(SRC / 'figure3B_recovery.csv', index=False)
# Panel c — per-bait annotated fraction
pdf.to_csv(SRC / 'figure3C_annotated_fraction.csv', index=False)
print('Source data written:')
for f in sorted(SRC.glob('*.csv')): print('  ', f.name)
'''.strip()


def build():
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell('# Figure 3 — Complex recovery at 500 SPD (HEK293F)\n\nPanels: **a** compartment-spanning row of example volcanos, **b** complex subunit recovery, **c** per-bait annotated fraction. 500 SPD only. Output -> `figures/figure3/`.'),
        new_code_cell(SETUP),
        new_markdown_cell('## Load 293F 500 SPD DE results'), new_code_cell(LOAD),
        new_markdown_cell('## Panel a — compartment-spanning example volcanos (edit SHOWCASE to swap baits)'), new_code_cell(PANEL_A),
        new_markdown_cell('## Panel b — complex subunit recovery'), new_code_cell(PANEL_B),
        new_markdown_cell('## Panel c — per-bait annotated fraction'), new_code_cell(PANEL_C),
        new_markdown_cell('## Source data'), new_code_cell(SRCDATA),
    ]
    nb.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}}
    nbf.write(nb, str(HERE / 'figure3.ipynb'))
    print('wrote figure3.ipynb')


if __name__ == '__main__':
    build()
