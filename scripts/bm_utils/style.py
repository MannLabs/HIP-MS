"""Global figure style — ONLY constants that are consistent across every figure.

Anything used in just one figure (per-arm colors, panel-specific palettes,
the heatmap colormap, etc.) lives in the relevant figure notebook, not here.

CURATED is an exception: it's the single source of truth for the bait list
used in Figures 2, 3, and supplementary panels. Edit it here and every
downstream notebook/script picks up the change via `from bm_utils.style import *`.

Usage in a notebook:

    import bm_utils.style as S
    from bm_utils.style import *      # bring in named constants
    S.apply()                         # set matplotlib rcParams

    ax.scatter(..., color=COLOR_UP, s=DOT_SIZE)
    ax.set_title('Foo', fontsize=TITLE_SIZE)
"""

from __future__ import annotations

import matplotlib as mpl

# ─── Statistical thresholds (used by every DE figure) ────────────────────────
FDR = 0.05                # significance cutoff (BH-corrected)
LFC = 1.5                 # absolute log2 fold-change cutoff (raised from 1.0 to tighten noise from the 2026-05-07 NbALFA re-search)

# ─── Curated bait list (used by Figures 2, 3, and supplementary panels) ─────
CURATED = ['PSMB5', 'PSMA7', 'PSMA3', 'SKP1', 'RBX1', 'UBE2I', 'EMC2', 'EMC3',
           'HDAC1', 'POLR2H', 'COPS7B', 'CDKN1A', 'JUN', 'GEMIN7',
           'GRB2', 'BECN1', 'RAN', 'DYNLL1', 'EXOSC4', 'EXOSC8', 'INTS14', 'COX5B',
           'ANAPC13', 'MICU1', 'OST4']

# ─── Universal colour palette ────────────────────────────────────────────────
# Used identically across figures 2, 3, 4 and the supplementary volcanos.
COLOR_NS = '#D0D0D0'              # non-significant (light grey)
COLOR_NOT_DETECTED = '#E5E5E2'    # not quantified in this sample

COLOR_UP = '#E8806A'              # upregulated significant (salmon)
COLOR_DOWN = '#99CCFF'            # downregulated significant (pastel blue)
COLOR_INTERACTOR = '#8B0000'      # STRING / Complex-Portal known interactor
COLOR_BAIT = '#E8806A'            # the bait itself (same hue as UP for consistency)
COLOR_BAIT_EDGE = '#000000'

# Sample-status (target = transfected bait, control = the rest)
COLOR_TARGET = '#5B9279'
COLOR_OTHER = '#C97064'

# ─── Conventions ─────────────────────────────────────────────────────────────
# Figures do NOT show in-figure titles — panel identity comes from the A/B/C/D
# letter on the composite. ax.set_title() / fig.suptitle() calls in inlined
# panel code are stripped at notebook-generation time.
SHOW_TITLES = False

# ─── Font sizes (Arial, 42-fonttype for vector outputs) ──────────────────────
AXIS_LABEL_SIZE = 12
TICK_SIZE = 10
LEGEND_SIZE = 10
ANNOT_SIZE = 8
PANEL_LABEL_SIZE = 15    # the a / b / c / d letter labels on composite figures
VOLCANO_LABEL_SIZE = 7    # in-plot bait/interactor labels on dense volcanos
                          # (smaller to reduce overlap in cramped panel slots)

# ─── Line widths (axes spines + ticks) ───────────────────────────────────────
AXIS_LINEWIDTH = 1.2      # spine line width
TICK_WIDTH = 1.0          # tick mark line width
TICK_LENGTH = 4.0         # tick mark length (pt)

# ─── Combined-figure width ───────────────────────────────────────────────────
# Every figureN_v3_combined.pdf is built at this width. Individual panel
# FIGSIZE values across the notebooks are pre-scaled so that when composited
# into a COMBINED_WIDTH-wide figure they keep their original proportions.
COMBINED_WIDTH = 12.0     # inches

# ─── matplotlib rcParams ─────────────────────────────────────────────────────
RCPARAMS = {
    'font.family': 'Arial',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.fonttype': 'none',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.labelweight': 'bold',  # all axis labels bold (consistency across panels)
    'axes.labelsize': AXIS_LABEL_SIZE,
    'axes.linewidth': AXIS_LINEWIDTH,
    'xtick.labelsize': TICK_SIZE,
    'ytick.labelsize': TICK_SIZE,
    'xtick.major.width': TICK_WIDTH,
    'ytick.major.width': TICK_WIDTH,
    'xtick.major.size': TICK_LENGTH,
    'ytick.major.size': TICK_LENGTH,
    'legend.fontsize': LEGEND_SIZE,
    # resolution of rasterised layers (the dense point clouds) inside the vector PDF/SVG panels;
    # without it they are stored at the 100 dpi screen default
    'savefig.dpi': 600,
}


def apply() -> None:
    """Apply the paper-wide matplotlib style. Call once at the top of a notebook."""
    mpl.rcParams.update(RCPARAMS)


__all__ = [
    # figure saving
    'savefig_all',
    # thresholds
    'FDR', 'LFC',
    # curated bait list
    'CURATED',
    # universal colours
    'COLOR_NS', 'COLOR_NOT_DETECTED',
    'COLOR_UP', 'COLOR_DOWN', 'COLOR_INTERACTOR', 'COLOR_BAIT', 'COLOR_BAIT_EDGE',
    'COLOR_TARGET', 'COLOR_OTHER',
    # font sizes
    'AXIS_LABEL_SIZE', 'TICK_SIZE', 'LEGEND_SIZE', 'ANNOT_SIZE',
    'PANEL_LABEL_SIZE', 'VOLCANO_LABEL_SIZE',
    # line widths
    'AXIS_LINEWIDTH', 'TICK_WIDTH', 'TICK_LENGTH',
    # layout
    'COMBINED_WIDTH',
    # conventions
    'SHOW_TITLES',
    # rcParams
    'RCPARAMS', 'apply',
]


def savefig_all(fig, out_dir, stem, exts=('pdf', 'png', 'svg'), dpi_png=300, **kw):
    """Save one figure in several formats and stamp each file's mtime to now.

    The mtime stamp is not cosmetic. This project tree lives under a Desktop
    folder covered by iCloud "Desktop & Documents" sync, and the sync daemon
    rewrites file metadata after a write lands: a freshly written PDF can end up
    carrying the mtime of a PREVIOUS version while holding current content.
    Adobe Illustrator decides whether a placed link is out of date by comparing
    mtimes, so a figure that was genuinely regenerated silently reads as
    unchanged and Illustrator never offers to update it.

    Re-stamping after the write makes the timestamp agree with the content, and
    makes "is the combined figure newer than its panels?" a usable check again.
    """
    import os
    from pathlib import Path
    out_dir = Path(out_dir)
    written = []
    for ext in exts:
        p = out_dir / f'{stem}.{ext}'
        fig.savefig(p, dpi=dpi_png if ext == 'png' else None, **kw)
        os.utime(p, None)
        written.append(p)
    return written
