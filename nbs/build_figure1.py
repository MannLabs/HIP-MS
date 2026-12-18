"""
Generate figure1.ipynb.
Content identical: Panels A/B regenerated, C/D static PNGs composited (read from the
production figures/figure1/ folder, read-only). All output -> figures/.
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
RES     = RESULTS

_SCRIPTS = str(PAPER / 'scripts')
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import bm_utils.style as S
from bm_utils.style import *
S.apply()

TEST_OUT = FIGURES   # figures live directly under PAPER/figures/
OUT       = TEST_OUT / 'figure1'          # per-figure folder: panels
SRC       = OUT / 'source_data'
OUT.mkdir(parents=True, exist_ok=True); SRC.mkdir(parents=True, exist_ok=True)
print(f'PAPER = {PAPER}\nOUT   = {OUT}\nstyle: FDR={FDR}, LFC={LFC}')
'''.strip()

STUDIES = r'''
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D

# ── SCALE ────────────────────────────────────────────────────────────
# The panel design is defined at BASE_FIGSIZE. SCALE shrinks or grows the WHOLE
# design uniformly (figure size, margins, fonts, marker areas, line widths), so
# a resized panel is a true scaled copy rather than the same fonts on a smaller
# canvas. 0.789 -> 5.52 in wide = the composite slot width (0.46 x 12.0).
SCALE          = 0.789
BASE_FIGSIZE   = (7.0, 4.6)
BASE_LABEL_COL = 1.65            # inches RIGHT of the axes for the label column
BASE_LEFT      = 1.05            # inches LEFT of the axes for y ticks + ylabel

FIGSIZE_SCALED = (BASE_FIGSIZE[0] * SCALE, BASE_FIGSIZE[1] * SCALE)
LABEL_COL_IN   = BASE_LABEL_COL * SCALE
LEFT_IN        = BASE_LEFT * SCALE
LABEL_FONTSIZE = TICK_SIZE * SCALE
TICK_SIZE_S    = TICK_SIZE * SCALE
AXIS_LABEL_S   = AXIS_LABEL_SIZE * SCALE
LEGEND_SIZE_S  = (LEGEND_SIZE - 1) * SCALE
MARKER_S       = 110 * SCALE ** 2          # scatter area scales as length^2
MARKER_S_TW    = 280 * SCALE ** 2
LINEW_S        = AXIS_LINEWIDTH * SCALE

SHOW_LABELS    = True
LABEL_COLOR    = '#333'
LABEL_LINECOLOR = '#aaa'

# Expression system -> marker: transiently transfected and stably expressing
# studies are distinguished in panel b. Per-study basis is in
# figures/figure1/source_data/figure1_data_sources.md.
MARKER = {'stable': 's', 'transient': 'o'}

# X-axis jitter: same-publication-year studies would otherwise overplot.
# Presentation offset only, so it is not part of the exported source data.
X_JITTER = {
    'Krogan et al. 2006':                +0.5,
    'Keilhauer et al. 2015':             -0.3,
    'Huttlin et al. 2015 (BioPlex 1.0)': +0.4,
    'BioPlex 3.0 (Huttlin et al. 2021)': +0.4,
    'Frommelt et al. 2024 (DIP-MS)':     +0.4,
    'Frommelt et al. 2025 (SLC)':        -0.4,
}

# (label, publication year, throughput SPD, input ug per pulldown, expression system)
# Input values verified against each paper's Methods; see source_data/figure1_data_sources.md
# for the per-study derivation, including the cells -> protein-mass conversion
# (10^8 cells ~ 10 mg) applied consistently to Hubner, Jaeger and Frommelt.
studies_raw = [
    ('Gavin et al. 2006',                 2006,   8, 25000, 'stable'),
    ('Krogan et al. 2006',                2006,   6, 15000, 'stable'),
    ('Hubner et al. 2010',                2010,  11, 10000, 'stable'),
    ('Jäger et al. 2011',                 2011,  12,  3000, 'transient'),
    ('Smits et al. 2013',                 2013,  10,  1000, 'stable'),
    ('Keilhauer et al. 2015',             2015,  11,  5000, 'stable'),
    ('Hein et al. 2015',                  2015,  15,  4000, 'stable'),
    ('Huttlin et al. 2015 (BioPlex 1.0)', 2015,  21,  5000, 'stable'),
    ('Huttlin et al. 2017 (BioPlex 2.0)', 2017,  21,  5000, 'stable'),
    ('Furlan et al. 2019 (on-chip)',      2019,  24,     4, 'stable'),
    ('Gordon et al. 2020',                2020,  20,  2000, 'transient'),
    ('Stukalov et al. 2021',              2021,  15,  3000, 'stable'),
    ('BioPlex 3.0 (Huttlin et al. 2021)', 2021,  20,  5000, 'stable'),
    ('Cho et al. 2022',                   2022,  60,  1500, 'stable'),
    ('Michaelis et al. 2023',             2023,  60,   425, 'stable'),
    ('Huuskonen et al. 2024',             2024,  60, 15000, 'stable'),
    ('Frommelt et al. 2024 (DIP-MS)',     2024,  60, 60000, 'stable'),
    ('Frommelt et al. 2025 (SLC)',        2025,  10,  1000, 'stable'),
    ('Serrano et al. 2025',               2025, 178,  1000, 'stable'),
    ('This work',                         2026, 500,  1.25, 'transient'),
]
# plotting tuples carry the jittered year; source data keeps the true year
studies = [(lab, yr + X_JITTER.get(lab, 0.0), spd, inp, expr)
           for lab, yr, spd, inp, expr in studies_raw]

years   = np.array([s[1] for s in studies], dtype=float)
tp_vals = np.array([s[2] for s in studies], dtype=float)
baseline_input = studies[0][3]
rel_sens = np.array([baseline_input / s[3] for s in studies], dtype=float)

COLOR_TP = '#5B5D8E'
COLOR_SENS = '#C48BB0'
COLOR_TW = '#C97064'


def _short_label(label):
    if 'This work' in label: return 'This work'
    if 'BioPlex 1.0' in label: return 'BioPlex 1.0'
    if 'BioPlex 2.0' in label: return 'BioPlex 2.0'
    if 'BioPlex 3.0' in label: return 'BioPlex 3.0'
    # drop a trailing qualifier like "(on-chip)" so the "Name YYYY" rule still
    # applies; the year already disambiguates the two Frommelt entries
    if label.endswith(')') and '(' in label:
        label = label[:label.rfind('(')].strip()
    parts = label.replace('et al.', '').strip().split()
    if len(parts) >= 2 and parts[-1].isdigit():
        return f'{parts[0]} {parts[-1]}'
    return label


def _place_column_labels(ax, anchor_x, items, ylims):
    """Label column in the margin OUTSIDE the axes.

    The connector runs from the data point to the LEFT EDGE of its label,
    vertically centred on the text. Drawn with clip_on=False so the x-axis does
    not have to be extended past the data to make room for the text.
    """
    if not items: return
    ymin, ymax = ylims
    log_top = np.log10(ymax) - 0.02 * (np.log10(ymax) - np.log10(ymin))
    log_bot = np.log10(ymin) + 0.02 * (np.log10(ymax) - np.log10(ymin))
    text_pad = (anchor_x - ax.get_xlim()[0]) * 0.012
    for slot, it in zip(np.linspace(log_top, log_bot, len(items)),
                        sorted(items, key=lambda d: -d['y'])):
        y_slot = 10 ** slot
        ax.plot([it['x'], anchor_x], [it['y'], y_slot], color=LABEL_LINECOLOR,
                lw=0.4 * SCALE, zorder=2, clip_on=False, solid_capstyle='butt')
        ax.text(anchor_x + text_pad, y_slot, it['text'], fontsize=LABEL_FONTSIZE,
                fontweight=it.get('weight', 'semibold'), color=it['color'],
                ha='left', va='center', fontfamily='Arial', zorder=10, clip_on=False)


def make_panel(yvals, color, ylabel, title, yticks, ylims, annot_label,
               outname, figsize=None):
    figsize = figsize or FIGSIZE_SCALED
    # Axis stops just past the data; the label column lives in the reserved
    # right margin, so it is not part of the x scale.
    xlims = (2005, 2027) if SHOW_LABELS else (2005, 2027.5)
    fig, ax = plt.subplots(figsize=figsize)
    for (label, yr, spd, inp, expr), y in zip(studies, yvals):
        is_tw = 'This work' in label
        ax.scatter(yr, y, marker=MARKER[expr],
                   s=MARKER_S_TW if is_tw else MARKER_S,
                   c=COLOR_TW if is_tw else color,
                   edgecolors='white' if is_tw else color,
                   linewidths=2 * SCALE if is_tw else 0,
                   alpha=1.0 if is_tw else 0.85, zorder=5 if is_tw else 4)
    ax.set_yscale('log'); ax.set_ylim(*ylims)
    ax.set_yticks(yticks[0]); ax.set_yticklabels(yticks[1])
    ax.yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=(2,3,4,5,6,7,8,9), numticks=12))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xlim(*xlims)
    ax.set_xticks([2006, 2010, 2014, 2018, 2022, 2026])
    ax.set_xticklabels(['2006','2010','2014','2018','2022','2026'])
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.set_ylabel(ylabel, fontsize=AXIS_LABEL_S)
    ax.set_xlabel('Publication year', fontsize=AXIS_LABEL_S)
    ax.tick_params(axis='both', labelsize=TICK_SIZE_S,
                   width=TICK_WIDTH * SCALE, length=TICK_LENGTH * SCALE)
    for sp in ax.spines.values():
        sp.set_linewidth(LINEW_S)
    if SHOW_LABELS:
        anchor_x = xlims[1] + 0.012 * (xlims[1] - xlims[0])
        items = [{'x': yr, 'y': y, 'text': _short_label(label),
                  'color': COLOR_TW if 'This work' in label else LABEL_COLOR,
                  'weight': 'bold' if 'This work' in label else 'semibold'}
                 for (label, yr, spd, inp, expr), y in zip(studies, yvals)]
        _place_column_labels(ax, anchor_x, items, ylims)
    else:
        ax.annotate('Gavin et al.\n2006', xy=(2006, yvals[0]), xytext=(2006.5, yvals[0]*0.4),
                    color='#666', ha='left', fontsize=ANNOT_SIZE)
        ax.annotate(annot_label, xy=(2026, yvals[-1]), xytext=(2022.5, yvals[-1]*0.45),
                    color=COLOR_TW, ha='left', fontsize=ANNOT_SIZE)
    ax.legend(handles=[
        Line2D([], [], marker=MARKER['stable'], ls='', color='#888', ms=7 * SCALE,
               label='Stable expression'),
        Line2D([], [], marker=MARKER['transient'], ls='', color='#888', ms=7 * SCALE,
               label='Transient transfection'),
    ], loc='upper left', frameon=True, framealpha=0.9, edgecolor='none',
        facecolor='white', fontsize=LEGEND_SIZE_S,
        handletextpad=0.4, borderpad=0.35).set_zorder(12)
    # tight_layout cannot see the clip_on=False label column, so reserve the
    # margins explicitly in inches (stable across figsizes).
    fig.subplots_adjust(left=LEFT_IN / figsize[0],
                        right=1.0 - LABEL_COL_IN / figsize[0],
                        top=0.97, bottom=0.135)
    for ext in ('pdf', 'png', 'svg'):
        fig.savefig(OUT / f'{outname}.{ext}', dpi=300 if ext == 'png' else None)
    plt.show()
    print(f'Saved {outname}.[pdf|png|svg]  (SCALE={SCALE}, figsize={figsize})')
'''.strip()

PANEL_A = r'''
# Panel a — MS-acquisition throughput
make_panel(yvals=tp_vals, color=COLOR_TP, ylabel='MS throughput (samples per day)',
           title='MS acquisition throughput',
           yticks=([1, 10, 100, 1000], ['1', '10', '100', '1,000']), ylims=(1, 2000),
           annot_label='This work\n500 SPD', outname='f1_a_throughput')
'''.strip()

PANEL_B = r'''
# Panel b — input sensitivity (fold-decrease vs Gavin et al. 2006)
# ylim floor lowered to 0.3: Frommelt et al. 2024 (60 mg) sits at 0.42x.
make_panel(yvals=rel_sens, color=COLOR_SENS, ylabel='Sensitivity (fold vs. Gavin et al.)',
           title='Input sensitivity',
           yticks=([1, 10, 100, 1000, 10000, 100000],
                   ['1×', '10×', '100×', '1,000×', '10,000×', '100,000×']),
           ylims=(0.3, 100000),
           annot_label='This work\n20,000×', outname='f1_b_sensitivity')
'''.strip()

SRCDATA = r'''
# ── Source data → figures/figure1/source_data/ ──
# studies_raw carries the TRUE publication year (studies[] holds the jittered
# x-position used only for plotting). fold_sensitivity is derived here so it can
# never disagree with what panel b shows.
import pandas as pd
sd = pd.DataFrame(studies_raw, columns=['study', 'year', 'throughput_spd',
                                        'input_ug_per_pulldown', 'expression_system'])
sd['input_mg_per_pulldown'] = sd['input_ug_per_pulldown'] / 1000
sd['fold_sensitivity_vs_Gavin2006'] = baseline_input / sd['input_ug_per_pulldown']
sd.to_csv(SRC / 'figure1AB_studies.csv', index=False)
assert np.allclose(sd['fold_sensitivity_vs_Gavin2006'].to_numpy(), rel_sens, rtol=1e-9)
print('Source data written:')
for f in sorted(SRC.glob('*.csv')): print('  ', f.name)
'''.strip()


def build():
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell('# Figure 1 — 384-well workflow + throughput/sensitivity benchmark\n\n'
                          'Panels **a** throughput, '
                          '**b** sensitivity; **c** workflow and **d** timeline are drawn schematics, not generated here. '
                          'Output -> `figures/figure1/`.'),
        new_code_cell(SETUP),
        new_markdown_cell('## Studies list + make_panel() helper'),
        new_code_cell(STUDIES),
        new_markdown_cell('## Panel a — MS-acquisition throughput'),
        new_code_cell(PANEL_A),
        new_markdown_cell('## Panel b — input sensitivity'),
        new_code_cell(PANEL_B),
        new_markdown_cell('## Source data'),
        new_code_cell(SRCDATA),
    ]
    nb.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}}
    nbf.write(nb, str(HERE / 'figure1.ipynb'))
    print('wrote figure1.ipynb')


if __name__ == '__main__':
    build()
