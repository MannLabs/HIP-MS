#!/usr/bin/env python3
"""Derive data/ref/bioplex_293t_nofilter_ourbaits.tsv from the BioPlex 3.0 release.

Figure 4e and Supplementary Figure 4e compare our hits against BioPlex 3.0. That
comparison needs BioPlex's UNFILTERED CompPASS output, not the published network:
the published network is already thresholded at pInt >= 0.75, so it cannot tell us
whether a protein we call was scored and rejected by BioPlex or never observed by
them at all. The unfiltered table is ~1.2 GB and is gitignored; this script reduces
it to the rows for the baits our screen shares with BioPlex (36 of 50), which is
the 944 KB file the figure notebooks actually read.

Inputs
  data/ref/bioplex_293t_nofilter.tsv   ~1.2 GB, gitignored, 20 columns.
      "BioPlex 3.0 Unfiltered Interaction List (293T)", downloaded 2026-09-25 from
      https://bioplex.hms.harvard.edu/data/BioPlex_BaitPreyPairs_noFilters_293T_10K_Dec_2019.tsv
      (1,191,298,612 bytes; re-download with the UNFILTERED_URL constant below).

  Note this is NOT the same as the published network,
  https://bioplex.hms.harvard.edu/data/BioPlex_293T_Network_10K_Dec_2019.tsv,
  which is used elsewhere in the repo. That one is already thresholded at
  pInt >= 0.75, which is exactly why it cannot answer the question Figure 4e
  asks.

Output
  data/ref/bioplex_293t_nofilter_ourbaits.tsv   19,655 rows x 9 columns, tracked.

Usage
  python3 nbs/make_bioplex_subset.py
"""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'data/ref/bioplex_293t_nofilter.tsv'
UNFILTERED_URL = ('https://bioplex.hms.harvard.edu/data/'
                  'BioPlex_BaitPreyPairs_noFilters_293T_10K_Dec_2019.tsv')
UNFILTERED_BYTES = 1_191_298_612
DST = ROOT / 'data/ref/bioplex_293t_nofilter_ourbaits.tsv'

# Columns kept: identity, the CompPASS score components, and the classifier
# posteriors. The rest (descriptions, plate-level and ratio diagnostics) are not
# used by any figure.
KEEP = ['CompPASS_ID', 'bait_symbol', 'symbol', 'ave_apsm', 'nwdscore',
        'zscore', 'uPeps', 'pNoInt', 'pInt']

CHUNK = 500_000


def screen_baits() -> set[str]:
    """Gene symbols of every ALFA-tagged bait in the screen (not just CURATED).

    The 293T sample map is the authority; `none` and `GFP` are controls, and
    His_3C_PKI is a tag-only construct with no gene symbol in BioPlex.
    """
    sm = pd.read_csv(ROOT / 'data/sample_maps/sample_map_293T_500spd.csv')
    genes = set(sm['gene'].astype(str)) - {'none', 'GFP', 'nan'}
    return genes


def main() -> int:
    if not SRC.exists():
        sys.exit(f'Missing {SRC.relative_to(ROOT)} (gitignored, ~1.2 GB).\n'
                 f'  curl -o {SRC.relative_to(ROOT)} {UNFILTERED_URL}')

    size = SRC.stat().st_size
    if size != UNFILTERED_BYTES:
        print(f'warning: {SRC.name} is {size:,} bytes, expected '
              f'{UNFILTERED_BYTES:,} -- may be a different release', file=sys.stderr)

    baits = screen_baits()
    parts = []
    for chunk in pd.read_csv(SRC, sep='\t', chunksize=CHUNK, low_memory=False):
        parts.append(chunk.loc[chunk['bait_symbol'].isin(baits), KEEP])
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(DST, sep='\t', index=False)

    found = sorted(out['bait_symbol'].unique())
    print(f'screen baits               : {len(baits)}')
    print(f'also baits in BioPlex 293T : {len(found)}')
    print(f'absent from BioPlex        : {", ".join(sorted(baits - set(found)))}')
    print(f'wrote {DST.relative_to(ROOT)}: {len(out):,} rows x {out.shape[1]} columns')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
