"""Fetch STRING PHYSICAL-subnetwork interaction partners for every screen bait.

The analysis scores bait-prey pairs against STRING's PHYSICAL subnetwork, not the
default combined score (functional association including text-mining and
co-expression), and STRING's default 50-partner cap would truncate most baits.

This script caches the FULL physical partner list WITH per-channel scores, so the
confidence threshold is applied downstream rather than baked into the cache and the
data never has to be re-fetched to change it.

Output: data/ref/string_physical_cache_{cell}.json
    {bait_gene: {partner_gene: {"score": float, "escore": float, "dscore": float,
                                "tscore": float, "ascore": float}}}

Usage:  python3 scripts/fetch_string_physical.py [293F|293T ...]
"""
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

REF = Path(__file__).resolve().parent.parent / 'data' / 'ref'
API = 'https://string-db.org/api/tsv/interaction_partners'
SPECIES = 9606          # Homo sapiens
LIMIT = 2000            # effectively uncapped for single baits
REQUIRED_SCORE = 0      # cache everything; threshold is applied downstream
PAUSE = 0.35            # be polite to the STRING API


def fetch(gene: str) -> dict:
    q = urllib.parse.urlencode({
        'identifiers': gene,
        'species': SPECIES,
        'limit': LIMIT,
        'required_score': REQUIRED_SCORE,
        'network_type': 'physical',
    })
    with urllib.request.urlopen(f'{API}?{q}', timeout=60) as fh:
        text = fh.read().decode('utf-8')

    lines = text.strip().split('\n')
    if len(lines) < 2:
        return {}
    head = lines[0].split('\t')
    idx = {c: i for i, c in enumerate(head)}
    out = {}
    for ln in lines[1:]:
        f = ln.split('\t')
        out[f[idx['preferredName_B']]] = {
            k: float(f[idx[k]])
            for k in ('score', 'escore', 'dscore', 'tscore', 'ascore')
            if k in idx
        }
    return out


def screen_baits(cell):
    """Baits of the screen in that cell line, from the committed sample map (controls excluded)."""
    import csv
    rows = csv.DictReader(open(REF.parent / 'sample_maps' / f'sample_map_{cell}_500spd.csv'))
    return sorted({r['gene'] for r in rows if r['gene'] not in ('none', 'GFP')})


def main(cells):
    for cell in cells:
        baits = screen_baits(cell)
        dst = REF / f'string_physical_cache_{cell}.json'
        cache = json.loads(dst.read_text()) if dst.exists() else {}

        for i, g in enumerate(baits, 1):
            if g in cache:
                continue
            try:
                cache[g] = fetch(g)
            except Exception as exc:                     # noqa: BLE001
                print(f'  [{i}/{len(baits)}] {g}: FAILED ({exc})')
                continue
            print(f'  [{i}/{len(baits)}] {g}: {len(cache[g])} physical partners')
            dst.write_text(json.dumps(cache, indent=1))  # checkpoint as we go
            time.sleep(PAUSE)

        dst.write_text(json.dumps(cache, indent=1))
        n = [len(v) for v in cache.values()]
        print(f'{cell}: {len(cache)} baits -> {dst.name} '
              f'(median {sorted(n)[len(n) // 2] if n else 0} partners)')


if __name__ == '__main__':
    main(sys.argv[1:] or ['293F', '293T'])
