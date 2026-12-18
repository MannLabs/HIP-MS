"""Generator for bioplex_comparison.ipynb.

Direct comparison with BioPlex: both HIP-MS and BioPlex
use HEK293T, so for shared baits we can ask whether the interactions we recover,
including those absent from annotation databases, are reproduced by an
independent method in the same cell line.

Run:  python3 build_bioplex.py && jupyter nbconvert --to notebook --execute --inplace bioplex_comparison.ipynb
"""
from pathlib import Path
import nbformat as nbf
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell
HERE = Path(__file__).parent

SETUP = r'''
import sys, json, warnings
from pathlib import Path
warnings.filterwarnings('ignore')
p = Path.cwd().resolve()
while p != p.parent and not (p / 'scripts' / 'bm_utils').exists():
    p = p.parent
PAPER = p; RESULTS = PAPER / 'results'
if str(PAPER / 'scripts') not in sys.path:
    sys.path.insert(0, str(PAPER / 'scripts'))
import bm_utils.style as S
from bm_utils.style import *
S.apply()
OUT = PAPER / 'figures' / 'bioplex'; SRC = OUT / 'source_data'
OUT.mkdir(parents=True, exist_ok=True); SRC.mkdir(parents=True, exist_ok=True)
print(f'PAPER = {PAPER}\nOUT   = {OUT}\nstyle: FDR={FDR}, LFC={LFC}')
'''.strip()

LOAD_BP = r'''
# ── BioPlex 3.0, HEK293T ─────────────────────────────────────────────────────
# Source : https://bioplex.hms.harvard.edu/data/BioPlex_293T_Network_10K_Dec_2019.tsv
# Release: BioPlex 3.0, 293T network, ~10,000 baits, December 2019
# Citation: Huttlin et al., Cell 2021, "Dual proteome-scale networks reveal
#           cell-specific remodeling of the human interactome"
# The file as distributed is already filtered to pInt >= 0.75, BioPlex's standard
# high-confidence cutoff, so no further filtering is applied here.
import pandas as pd, numpy as np

BP_PATH = PAPER / 'data/ref/bioplex_293t.tsv'
bp = pd.read_csv(BP_PATH, sep='\t')
bp.columns = [c.strip('"') for c in bp.columns]
for c in ('SymbolA', 'SymbolB', 'UniprotA', 'UniprotB'):
    bp[c] = bp[c].astype(str).str.strip('"')
print(f'{len(bp):,} interactions | {bp.SymbolA.nunique():,} baits | {bp.SymbolB.nunique():,} preys')
bp.head(10)
'''.strip()

VALIDATE = r'''
# ── Sanity checks on the downloaded file ─────────────────────────────────────
print('pInt (probability of interaction):')
print(f'   min {bp.pInt.min():.4f}  median {bp.pInt.median():.4f}  max {bp.pInt.max():.4f}')
print(f'   -> minimum is exactly 0.75, so the file is pre-filtered at BioPlex\'s '
      f'high-confidence threshold\n')

pairs = set(zip(bp.SymbolA, bp.SymbolB))
recip = sum(1 for a, b in pairs if (b, a) in pairs)
print(f'pairs also present reversed: {recip:,} of {len(pairs):,} '
      f'({100*recip/len(pairs):.1f}%)  -> the file is DIRECTED, column A is the bait\n')

# does A-as-bait give the expected biology?
print('SKP1 as bait (SymbolA), first 12 partners:')
print('  ', sorted(bp[bp.SymbolA == 'SKP1'].SymbolB)[:12])
print(f'  SKP1 appears as bait {int((bp.SymbolA=="SKP1").sum())} times, '
      f'as prey {int((bp.SymbolB=="SKP1").sum())} times')
print('\nAn interaction is evidence regardless of which protein was the bait, so the')
print('partner sets below are built SYMMETRICALLY (union of both directions).')
'''.strip()

BUILD_SETS = r'''
# ── Symmetric partner sets, and our 293T hits ────────────────────────────────
import anndata as ad, logging
logging.disable(logging.INFO)
from bm_utils import primary_groups, fisher_detection_test

bp_partners = {}
for x, y in zip(bp.SymbolA, bp.SymbolB):
    bp_partners.setdefault(x, set()).add(y)
    bp_partners.setdefault(y, set()).add(x)

STRING_PHYS_MIN = 0.40
phys = json.loads((PAPER / 'data/ref/string_physical_cache_293T.json').read_text())
cp   = json.loads((PAPER / 'data/ref/complex_portal_cache_293T.json').read_text())


def known_set(bait):
    return ({g for g, s in phys.get(bait, {}).items() if s['score'] >= STRING_PHYS_MIN}
            | set(cp.get(bait, [])))


a = ad.read_h5ad(RESULTS / '293T_500spd/adata_293T_500spd.h5ad')
a = a[:, a.var['in_directlfq']].copy()
ptg = dict(zip(a.var_names, a.var['gene'].astype(str)))
FISHER = fisher_detection_test(a, list(a.varm['DE_log2FC'].columns))
ALL_GENES = {g for g in ptg.values() if g}


def hits_for(bait):
    """HIP-MS hits: eBayes OR detection test, matching the main figures."""
    fc = a.varm['DE_log2FC'][bait]; fdr = a.varm['DE_FDR'][bait].astype(np.float64)
    sig = (fdr < FDR) & (fc > LFC)
    fh = FISHER.get(bait)
    if fh is not None:
        sig = sig | fh['significant'].reindex(a.var_names).fillna(False)
    return {ptg.get(p, '') for p, f in zip(a.var_names, sig) if f} - {'', bait}


shared = [b for b in CURATED if b in a.varm['DE_log2FC'].columns
          and b in bp_partners]
print(f'curated baits present in BioPlex (either direction): {len(shared)} of {len(CURATED)}')
print(f'absent: {[b for b in CURATED if b not in bp_partners]}')
'''.strip()

COMPARE = r'''
# ── Per-bait comparison ──────────────────────────────────────────────────────
# MIN_BP_PARTNERS: BioPlex depth varies widely per bait (median 6 partners across
# the whole dataset). Baits it barely covers cannot confirm or refute anything,
# so the statistics below use baits where BioPlex detected at least 10 partners
# that we also quantify.
MIN_BP_PARTNERS = 10

rows = []
for b in shared:
    bpset = bp_partners[b] & ALL_GENES
    kn = known_set(b)
    h = hits_for(b)
    ann, unann = h & kn, h - kn
    rows.append(dict(bait=b, bp_partners_detected=len(bpset),
                     hits=len(h),
                     annotated=len(ann), annotated_in_bioplex=len(ann & bpset),
                     unannotated=len(unann), unannotated_in_bioplex=len(unann & bpset),
                     used=len(bpset) >= MIN_BP_PARTNERS))
per_bait = pd.DataFrame(rows).sort_values('bp_partners_detected', ascending=False)
per_bait
'''.strip()

STATS = r'''
# ── Is the unannotated fraction reproduced above chance? ─────────────────────
from scipy.stats import fisher_exact

use = per_bait[per_bait.used]
tab = [[0, 0], [0, 0]]          # [unannotated hits][in BioPlex, not] / [other detected][...]
for b in shared:
    bpset = bp_partners[b] & ALL_GENES
    if len(bpset) < MIN_BP_PARTNERS:
        continue
    kn = known_set(b); h = hits_for(b)
    unann = h - kn
    other = (ALL_GENES - h - kn) - {b}
    tab[0][0] += len(unann & bpset); tab[0][1] += len(unann - bpset)
    tab[1][0] += len(other & bpset); tab[1][1] += len(other - bpset)

odds, pval = fisher_exact(tab, alternative='greater')
r_un = 100 * tab[0][0] / sum(tab[0])
r_bg = 100 * tab[1][0] / sum(tab[1])
r_an = 100 * use.annotated_in_bioplex.sum() / use.annotated.sum()

print(f'baits used: {len(use)} (>= {MIN_BP_PARTNERS} BioPlex partners detected)\n')
print(f'  annotated hits confirmed by BioPlex   : '
      f'{int(use.annotated_in_bioplex.sum())}/{int(use.annotated.sum())} = {r_an:.1f}%')
print(f'  UNANNOTATED hits confirmed by BioPlex : {tab[0][0]}/{sum(tab[0])} = {r_un:.2f}%')
print(f'  background (all other detected)       : {tab[1][0]}/{sum(tab[1])} = {r_bg:.2f}%')
print(f'\n  odds ratio {odds:.1f}   Fisher exact P = {pval:.2e}   '
      f'({r_un/r_bg:.0f}-fold enrichment over background)')

sub = use[use.bait != 'DYNLL1']
print(f'\n  robustness: DYNLL1 contributes {int(use.loc[use.bait=="DYNLL1","unannotated_in_bioplex"].sum())} '
      f'of {tab[0][0]} confirmations;')
print(f'  excluding it gives {int(sub.unannotated_in_bioplex.sum())}/{int(sub.unannotated.sum())} = '
      f'{100*sub.unannotated_in_bioplex.sum()/sub.unannotated.sum():.2f}%, still '
      f'{(100*sub.unannotated_in_bioplex.sum()/sub.unannotated.sum())/r_bg:.0f}-fold over background.')
'''.strip()

PANEL = r'''
# ── Panel: confirmation rate by category ─────────────────────────────────────
import matplotlib.pyplot as plt
FIGSIZE = (3.0, 2.8)
fig, ax = plt.subplots(figsize=FIGSIZE)
vals = [r_an, r_un, r_bg]
labs = ['Annotated\nhits', 'Unannotated\nhits', 'All other\ndetected']
cols = ['#5B5D8E', '#E8806A', '#C9C9C5']
ax.bar(range(3), vals, color=cols, width=0.65)
for i, v in enumerate(vals):
    ax.text(i, v * 1.35, f'{v:.2f}%' if v < 10 else f'{v:.0f}%',
            ha='center', va='bottom', fontsize=ANNOT_SIZE)
ax.set_yscale('log')
ax.set_ylim(0.05, 300)
ax.set_ylabel('Confirmed by BioPlex (%)')
ax.set_xticks(range(3)); ax.set_xticklabels(labs, fontsize=ANNOT_SIZE)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
fig.subplots_adjust(left=0.22, right=0.97, top=0.95, bottom=0.22)
for ext in ('pdf', 'png', 'svg'):
    fig.savefig(OUT / f'bioplex_confirmation.{ext}', dpi=600 if ext == 'png' else None,
                bbox_inches='tight', pad_inches=0.05)
plt.show()
print(f'annotated {r_an:.1f}% | unannotated {r_un:.2f}% | background {r_bg:.2f}%')
'''.strip()

SRCDATA = r'''
# ── Source data ──────────────────────────────────────────────────────────────
per_bait.to_csv(SRC / 'bioplex_per_bait.csv', index=False)

# every HIP-MS 293T hit for the shared baits, with its BioPlex status
rows = []
for b in shared:
    bpset = bp_partners[b] & ALL_GENES
    kn = known_set(b)
    for g in sorted(hits_for(b)):
        rows.append({'bait': b, 'prey': g,
                     'annotated_string_cp': g in kn,
                     'in_bioplex': g in bp_partners.get(b, set()),
                     'bait_used_in_statistics': len(bpset) >= MIN_BP_PARTNERS})
pd.DataFrame(rows).to_csv(SRC / 'bioplex_hits.csv', index=False)
print('Source data written:')
for f in sorted(SRC.glob('*.csv')):
    print('  ', f.name)
'''.strip()


def build():
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell(
            '# HIP-MS vs BioPlex 3.0 (HEK293T)\n\n'
            'Both HIP-MS and BioPlex use HEK293T, so for baits that appear in both we ask whether the '
            'interactions HIP-MS recovers, including the ones not in databases, are reproduced by an '
            'independent method in the same cell line.\n\n'
            '**Dataset**: `BioPlex_293T_Network_10K_Dec_2019.tsv`, downloaded from '
            '<https://bioplex.hms.harvard.edu/data/>. This is the HEK293T network of **BioPlex 3.0** '
            '(Huttlin et al., *Cell* 2021), ~10,000 baits, December 2019 release, distributed '
            'pre-filtered at pInt >= 0.75.\n\n'
            'Output -> `figures/bioplex/`.'),
        new_code_cell(SETUP),
        new_markdown_cell('## Load BioPlex and inspect it'), new_code_cell(LOAD_BP),
        new_markdown_cell('## Sanity checks on the file'), new_code_cell(VALIDATE),
        new_markdown_cell('## Build symmetric partner sets and our 293T hits'), new_code_cell(BUILD_SETS),
        new_markdown_cell('## Per-bait comparison'), new_code_cell(COMPARE),
        new_markdown_cell('## Statistics'), new_code_cell(STATS),
        new_markdown_cell('## Panel'), new_code_cell(PANEL),
        new_markdown_cell('## Source data'), new_code_cell(SRCDATA),
    ]
    nb.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}}
    nbf.write(nb, str(HERE / 'bioplex_comparison.ipynb'))
    print('wrote bioplex_comparison.ipynb')


if __name__ == '__main__':
    build()
