#!/usr/bin/env python3
"""Place the deposited data into this checkout, as listed in data/deposit/MANIFEST.csv.

    python3 data/deposit/fetch_data.py --tier processed          # Zenodo record -> results/ (figure notebooks)
    python3 data/deposit/fetch_data.py --tier search             # PRIDE -> data/parquet/ (pipeline notebooks)
    python3 data/deposit/fetch_data.py --tier processed --from /path/to/unpacked/bundle   # local copy

Each file is written to the `path` column of the manifest and its SHA-256 is verified.
Without --from, each file is downloaded from the repository its manifest row names
(`repository` column): from the Zenodo record ZENODO_RECORD, where it is stored under the
row's remote_name (the manifest path with '/' replaced by '__'), or from the PRIDE project
in the `accession` column, where it is stored under its manifest basename. The processed
tier is on Zenodo, the search tier on PRIDE.
"""
import argparse, csv, hashlib, shutil, sys, time, urllib.error, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'data' / 'deposit' / 'MANIFEST.csv'
ZENODO_RECORD = '25377215'    # DOI 10.5281/zenodo.25377215 -> https://zenodo.org/records/25377215/files/<name>?download=1
PRIDE_FTP = 'https://ftp.pride.ebi.ac.uk/pride/data/archive'   # + /YYYY/MM/PXD... is resolved via the API


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def zenodo_url(remote_name):
    if not ZENODO_RECORD:
        sys.exit('ZENODO_RECORD is not set yet; use --from with a local copy of the bundle')
    return f'https://zenodo.org/records/{ZENODO_RECORD}/files/{remote_name}?download=1'


def pride_url(accession, rel):
    import json
    api = f'https://www.ebi.ac.uk/pride/ws/archive/v2/files/byProject?accession={accession}'
    with urllib.request.urlopen(api) as r:
        files = json.load(r)
    name = Path(rel).name
    for f in files:
        if f.get('fileName') == name:
            for loc in f.get('publicFileLocations', []):
                if loc.get('name') == 'FTP Protocol':
                    return loc['value']
    sys.exit(f'{name} not found in {accession}')


def retrieve(url, dst, tries=8):
    """Download url to dst; the repositories throttle rapid requests (HTTP 429), so wait and retry."""
    for attempt in range(tries):
        try:
            urllib.request.urlretrieve(url, dst)
            return
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == tries - 1:
                raise
            wait = int(e.headers.get('Retry-After') or 60) + 1
            print(f'rate limited, waiting {wait} s', file=sys.stderr)
            time.sleep(wait)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=['processed', 'search'], required=True)
    ap.add_argument('--from', dest='src', help='local directory holding the files under their manifest paths')
    ap.add_argument('--dataset', help='only this dataset')
    args = ap.parse_args()
    with open(MANIFEST) as f:
        rows = [r for r in csv.DictReader(f) if r['tier'] == args.tier and (not args.dataset or r['dataset'] == args.dataset)]
    for r in rows:
        dst = ROOT / r['path']
        if dst.exists() and r['sha256'] and sha256(dst) == r['sha256']:
            print('ok      ', r['path']); continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink():
            dst.unlink()
        if args.src:
            src = Path(args.src) / r['path']
            if not src.exists():
                src = Path(args.src) / (r.get('remote_name') or r['path'].replace('/', '__'))
            shutil.copyfile(src, dst)
        else:
            url = zenodo_url(r.get('remote_name') or r['path'].replace('/', '__')) if r['repository'] == 'Zenodo' else pride_url(r['accession'], r['path'])
            print('download', url, file=sys.stderr)
            retrieve(url, dst)
        if r['sha256'] and sha256(dst) != r['sha256']:
            sys.exit(f'checksum mismatch: {r["path"]}')
        print('placed  ', r['path'])


if __name__ == '__main__':
    main()
