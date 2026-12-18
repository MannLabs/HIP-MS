"""Summed-fragment MS2 XICs of bait and prey peptides, and their enrichment in pulldowns.

Standalone: from Thermo .raw files and DIA-NN reports to the fold-change and example-XIC
figures, with no dependency beyond the public packages below.

Inputs
------
runs table (--runs, csv)
    One row per raw file: raw_file, sample_type ('pulldown' / 'whole proteome'),
    condition (the transfected bait, or the control, e.g. 'GFP'), box, well. Pulldown
    and lysate of one well share (box, well). Only these runs are analysed.
DIA-NN report per sample type (--report 'pulldown=<report.parquet>', repeatable)
    The main DIA-NN report of the search those runs were in (DIA-NN 1.9+/2.x parquet).
    It may hold any superset of runs and any subset of proteins/precursors: it is read
    filtered to the runs above, precursor and protein-group q <= FDR, no decoys, and the
    target proteins. Fragments come from report_lib.parquet next to it (DIA-NN's
    empirical library) when present, else from the Fr.N.Id columns of the report.
target table (--targets, csv)
    bait, role ('bait'/'prey'), and gene (matched against DIA-NN Genes) or protein_group
    (matched against Protein.Group). An optional precursor column (DIA-NN Precursor.Id)
    restricts a protein to those precursors; leave it empty for all of them.

What it does
------------
1. Targets. Every precursor of the target proteins identified in the report, with its
   fragments ABOVE the precursor m/z - b/y ions below it overlap precursor isotopes and
   short ions many peptides share. RT window per precursor: its DIA-NN RT range over the
   runs of that sample type, padded (RT_PAD), and the SAME in every run, so runs where
   DIA-NN did not identify the precursor still get a comparable trace.
2. XIC. Per run (Thermo .raw, centroided, read with alpharaw), per precursor: the MS2
   scans of the one isolation window the precursor sits most centrally in; in each scan
   the intensities within +-MZ_TOL_PPM of every fragment are summed into one trace.
   +-10 ppm, fixed: on these centroided Astral spectra fragment centroids sit at -0.4 ppm
   (IQR -2.4/+2.3) and the centroid signal density per ppm is lowest at 7.5-10 ppm and
   rises beyond it (neighbouring ions); at +-10 ppm 0.5% of windows hold a 2nd centroid.
3. Quantity. Area of the trace between DIA-NN's RT.Start and RT.Stop in that run (its
   median boundaries placed at the median RT where it was not identified), over an
   off-peak baseline. A peak is also picked (half-maximum, off-peak baseline) around
   the expected RT; only its apex is used, to tell whether the trace maximum is the
   integrated peak.
4. Fold change. Per precursor and own-bait well: log2(area / median area in the
   CONTROL wells), within one sample type. Per protein: the median over its precursors,
   then over the wells. Median of precursor ratios, not the ratio of summed areas: a sum
   follows its most abundant precursor, and when that one is interfered by something in
   every well the protein reads as unenriched (EMC10 +0.63 summed vs +2.53 median).

Figures (out/figures/, PDF + PNG at 300 dpi + a _sourcedata.csv each)
----------------------------------------------------------------------
fold_change_enrichment_<baits>
    Per protein, log2 FC vs the control in the whole-proteome lysate (grey) and in the
    pulldown (bait colour); bars = median of the own-bait wells, dots = wells.
<bait>_example_pulldown_vs_lysate
    One typical own-bait well (median bait fold change): its pulldown, its lysate (the
    same well) and the control pulldown whose area is the median of the control wells,
    for the bait and four preys. The precursor shown is the one whose fold changes in this
    well are closest to its protein's, among precursors whose trace maximum lies inside
    the integration window (shaded). Preys without such a precursor within
    MAX_EXAMPLE_DEV of the protein are skipped. x = seconds from the expected RT. Any
    other set of precursors can be drawn: figure_examples(..., panels=[...]).

Usage
-----
    python xic_enrichment.py --runs runs.csv --targets targets.csv \
        --report "pulldown=<pulldown search>/report.parquet" \
        --report "whole proteome=<lysate search>/report.parquet" \
        --raw-dir <folder searched recursively for the .raw files> --out <output folder>
        [--cache-dir <alpharaw HDF cache>] [--no-cache] [--figures-only]

Raw files are read directly. An alpharaw HDF copy of each run is written to the cache
and reused when present and newer than the .raw file (parsing takes ~15 s for a 1 GB
pulldown to ~60 s for a 10 GB lysate and up to ~17 GB of memory; the cache is ~0.4 /
~3.5 GB per run); --no-cache never writes or reads it. Extracted runs are kept in
<out>/peaks and <out>/traces and reused while the targets are unchanged.

Requirements (versions used): python 3.12, numpy 2.3.5, pandas 2.3.3, pyarrow 22.0.0,
matplotlib 3.10.7, alpharaw 0.4.8 with pythonnet 3.0.5 (Thermo RawFileReader; needs
.NET - present on Windows, Mono/.NET runtime on Linux and macOS).
"""
import argparse
import hashlib
import os
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ------------------------------------------------------------------ configuration
PULLDOWN, LYSATE = 'pulldown', 'whole proteome'      # sample_type values
CONTROL = 'GFP'                     # condition the fold changes are taken against
FDR = 0.01                          # DIA-NN Q.Value and PG.Q.Value
RT_PAD = {LYSATE: 0.5, PULLDOWN: 0.15}   # XIC window beyond the RT range [min]
MZ_TOL_PPM = 10.0
PICK_HALF_FWHM = 3.0                # peak picked within expected RT +- 3 DIA-NN FWHMs
INTERPOLATE_POINTS = 500
OFFPEAK_EXCLUDE_FWHM = 3.0          # off-peak baseline: exclude 3 half-widths around apex
OFFPEAK_MIN_POINTS = 5

N_PREYS = 4
MAX_EXAMPLE_DEV = 1.0
HALF_WINDOW_S = 8.0

PALETTE = ['#FA7A61', '#B178E2', '#78B8E2', '#6BC88F', '#F5C842', '#E85D9A']
LYSATE_GREY = '#9E9E9E'             # fold-change bars
LYSATE_LINE = '#4D4D4D'             # example traces
FS_TICK, FS_LABEL, FS_TITLE = 8, 9, 9


def baits_of(pk):
    """Baits in alphabetical order."""
    return sorted(pk.loc[pk.role == 'bait', 'target_of'].dropna().unique())


def colors(pk):
    """One colour per condition: the baits first, then the control, then the rest."""
    conds = baits_of(pk) + [CONTROL]
    conds += sorted(set(pk.run_bait.dropna()) - set(conds))
    return {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(conds)}


def init_plotting():
    """Editable text in PDFs (TrueType), DejaVu Sans, no top/right spines."""
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
        'mathtext.fontset': 'dejavusans', 'font.size': 11,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 1.0,
        'savefig.bbox': 'tight', 'savefig.dpi': 300,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})


# ------------------------------------------------------------------ raw files
def load_run(raw_path, cache_dir=None):
    """alpharaw MSData for one Thermo .raw (centroided).

    With a cache_dir, an HDF copy is reused when present and newer than the raw file,
    and written after parsing otherwise. cache_dir=None always parses the raw file.
    """
    from alpharaw.ms_data_base import MSData_Base
    cache = None
    if cache_dir is not None:
        stem = os.path.splitext(os.path.basename(raw_path))[0]
        cache = os.path.join(cache_dir, stem + '.ms_data.hdf')
        if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(raw_path):
            ms = MSData_Base(centroided=True)
            ms.load_hdf(cache)
            return ms
    from alpharaw.thermo import ThermoRawData
    ms = ThermoRawData(centroided=True)
    ms.import_raw(raw_path)
    if cache is not None:
        os.makedirs(cache_dir, exist_ok=True)
        ms.save_hdf(cache)
    return ms


class Scans:
    """The run's MS2 spectra grouped by isolation window, each sorted by RT."""

    def __init__(self, ms):
        s = ms.spectrum_df
        self.rt = s['rt'].to_numpy(float)
        self.start = s['peak_start_idx'].to_numpy(np.int64)
        self.stop = s['peak_stop_idx'].to_numpy(np.int64)
        self.pmz = ms.peak_df['mz'].to_numpy()
        self.pint = ms.peak_df['intensity'].to_numpy()
        level = s['ms_level'].to_numpy()
        lo = s['isolation_lower_mz'].to_numpy(float)
        hi = s['isolation_upper_mz'].to_numpy(float)
        pos = np.nonzero((level == 2) & np.isfinite(lo) & np.isfinite(hi))[0]
        pos = pos[np.lexsort((self.rt[pos], hi[pos], lo[pos]))]
        brk = np.nonzero((np.diff(lo[pos]) != 0) | (np.diff(hi[pos]) != 0))[0] + 1
        edges = np.concatenate(([0], brk, [pos.size]))
        self.win_lo, self.win_hi, self.win_scans = [], [], []
        for a, b in zip(edges[:-1], edges[1:]):
            p = pos[a:b]
            p = p[np.argsort(self.rt[p], kind='stable')]
            self.win_lo.append(lo[pos[a]])
            self.win_hi.append(hi[pos[a]])
            self.win_scans.append((self.rt[p], p))
        self.win_lo = np.asarray(self.win_lo)
        self.win_hi = np.asarray(self.win_hi)

    def window_scans(self, precursor_mz, rt_range):
        """Scans of the window the precursor sits most centrally in, within rt_range."""
        hit = np.nonzero((self.win_lo <= precursor_mz) & (self.win_hi >= precursor_mz))[0]
        if not hit.size:
            return np.array([], dtype=np.int64)
        margin = np.minimum(precursor_mz - self.win_lo[hit], self.win_hi[hit] - precursor_mz)
        srt, p = self.win_scans[hit[int(np.argmax(margin))]]
        a = np.searchsorted(srt, rt_range[0], 'left')
        b = np.searchsorted(srt, rt_range[1], 'right')
        return np.unique(p[a:b])

    def summed_xic(self, precursor_mz, fragment_mz, rt_range, tol_ppm=MZ_TOL_PPM):
        """(rt, intensity): every fragment's +-tol window summed per scan, sorted by rt."""
        idx = self.window_scans(precursor_mz, rt_range)
        windows = [(m - m * tol_ppm * 1e-6, m + m * tol_ppm * 1e-6)
                   for m in (float(x) for x in fragment_mz)]
        out_rt = np.empty(len(idx), dtype=float)
        out_int = np.zeros(len(idx), dtype=float)
        for k, i in enumerate(idx):
            out_rt[k] = self.rt[i]
            smz = self.pmz[self.start[i]:self.stop[i]]
            sint = self.pint[self.start[i]:self.stop[i]]
            total = 0.0
            for lo, hi in windows:
                sel = (smz >= lo) & (smz <= hi)
                if sel.any():
                    total += float(sint[sel].sum())
            out_int[k] = total
        order = np.argsort(out_rt)
        return out_rt[order], out_int[order]


# ------------------------------------------------------------------ peaks
_trapz = getattr(np, 'trapezoid', None) or np.trapz


def pick_peak(rt, intensity, rt_range=None, baseline='offpeak', height_fraction=0.5,
              interpolate_points=INTERPOLATE_POINTS):
    """Dominant peak by half-maximum over a baseline: apex, half-height bounds, area.

    'offpeak' baseline: pick once over the 5th percentile, then take the median of the
    trace more than OFFPEAK_EXCLUDE_FWHM half-widths from that apex, and pick again; 5th
    percentile when fewer than OFFPEAK_MIN_POINTS points remain. The trace is first
    resampled onto interpolate_points even points.
    """
    rt = np.asarray(rt, dtype=float)
    intensity = np.asarray(intensity, dtype=float)
    if rt_range is not None:
        m = (rt >= rt_range[0]) & (rt <= rt_range[1])
        rt, intensity = rt[m], intensity[m]
    empty = dict(apex_rt=np.nan, apex_intensity=np.nan, left_rt=np.nan, right_rt=np.nan,
                 fwhm=0.0, area=0.0, baseline=np.nan, sn=np.nan, n_points=0)
    if intensity.size == 0 or not np.any(intensity > 0):
        return empty
    if interpolate_points and rt.size >= 2:
        fine = np.linspace(rt.min(), rt.max(), int(interpolate_points))
        intensity = np.interp(fine, rt, intensity)
        rt = fine
    if baseline == 'offpeak':
        rough = pick_peak(rt, intensity, baseline='p5', height_fraction=height_fraction,
                          interpolate_points=None)
        base = None
        if np.isfinite(rough['apex_rt']) and rough['fwhm'] > 0:
            keep = np.abs(rt - rough['apex_rt']) > OFFPEAK_EXCLUDE_FWHM * rough['fwhm'] / 2.0
            if keep.sum() >= OFFPEAK_MIN_POINTS:
                base = float(np.median(intensity[keep]))
        if base is None:
            base = float(np.percentile(intensity, 5.0))
    elif baseline == 'p5':
        base = float(np.percentile(intensity, 5.0))
    else:
        raise ValueError(baseline)
    apex = int(np.argmax(intensity))
    sn = float(intensity[apex] / base) if base > 0 else np.inf
    thr = base + height_fraction * (intensity[apex] - base)
    lo = apex
    while lo > 0 and intensity[lo] > thr:
        lo -= 1
    hi = apex
    while hi < len(intensity) - 1 and intensity[hi] > thr:
        hi += 1
    return dict(apex_rt=float(rt[apex]), apex_intensity=float(intensity[apex]),
                left_rt=float(rt[lo]), right_rt=float(rt[hi]),
                fwhm=float(rt[hi] - rt[lo]),
                area=float(_trapz(intensity[lo:hi + 1], rt[lo:hi + 1])),
                baseline=base, sn=sn, n_points=int(hi - lo + 1))


def integrate(rt, intensity, rt_start, rt_end):
    """Trapezoidal area between rt_start and rt_end over an OFF-PEAK baseline: the mean
    of the trace more than OFFPEAK_EXCLUDE_FWHM half-windows from the window centre
    (5th percentile of the window when fewer than OFFPEAK_MIN_POINTS lie there).
    Clipped at zero."""
    rt = np.asarray(rt, dtype=float)
    intensity = np.asarray(intensity, dtype=float)
    m = (rt >= rt_start) & (rt <= rt_end)
    rt_w, int_w = rt[m], intensity[m]
    if rt_w.size < 2:
        return 0.0
    half = (rt_end - rt_start) / 2.0
    off = np.abs(rt - (rt_start + rt_end) / 2.0) > OFFPEAK_EXCLUDE_FWHM * half
    base = (float(np.mean(intensity[off])) if off.sum() >= OFFPEAK_MIN_POINTS
            else float(np.percentile(int_w, 5.0)))
    return float(_trapz(np.clip(int_w - base, 0, None), rt_w))


# ------------------------------------------------------------------ extraction
def run_key(row):
    return f"{row.sample_type.replace(' ', '_')}_{row.box}_{row.well}"


def read_runs(path):
    runs = pd.read_csv(path)
    need = {'raw_file', 'sample_type', 'condition', 'box', 'well'}
    if need - set(runs.columns):
        raise ValueError(f'{path}: missing columns {sorted(need - set(runs.columns))}')
    runs['run'] = runs.raw_file.str.replace(r'\.raw$', '', regex=True, case=False)
    return runs


def read_targets(path):
    t = pd.read_csv(path)
    key = 'gene' if 'gene' in t.columns else 'protein_group'
    need = {'bait', 'role', key}
    if need - set(t.columns):
        raise ValueError(f'{path}: needs bait, role and gene or protein_group')
    if 'precursor' not in t.columns:
        t['precursor'] = np.nan
    return t, key


def read_diann(report, sample_type, runs, targets, key, library=None):
    """Per-run identifications and fragments of the target precursors in one report.

    Returns (per_run, frags): per_run has one row per (run, precursor) identified at
    q <= FDR; frags one row per (precursor, fragment m/z), in library order.
    """
    import pyarrow.dataset as ds
    import pyarrow.compute as pc
    d = ds.dataset(report)
    names = d.schema.names
    flt = (pc.field('Run').isin(list(runs.run)) & (pc.field('Q.Value') <= FDR)
           & (pc.field('PG.Q.Value') <= FDR))
    if 'Decoy' in names:
        flt = flt & (pc.field('Decoy') == 0)
    cols = ['Run', 'Precursor.Id', 'Precursor.Mz', 'Protein.Group', 'Genes', 'RT',
            'RT.Start', 'RT.Stop', 'FWHM']
    fr_cols = [c for c in names if c.startswith('Fr.') and c.endswith('.Id')]
    r = d.to_table(columns=cols + fr_cols, filter=flt).to_pandas()
    missing = sorted(set(runs.run) - set(r.Run))
    if missing:
        print(f'  [{sample_type}] no identifications in the report for: {missing}')

    # target proteins: DIA-NN Genes (or Protein.Group) split on ';', as one label
    col = 'Genes' if key == 'gene' else 'Protein.Group'
    wanted = set(targets[key].dropna())
    lists = r[col].fillna('').str.split(';')
    hit = lists.map(lambda g: bool(wanted.intersection(g)))
    r = r[hit].copy()
    r['target_gene'] = lists[hit].map(lambda g: ';'.join(x for x in g if x in wanted))
    t = targets.drop_duplicates(key)[['bait', 'role', key]].rename(
        columns={'bait': 'target_of', key: 'target_gene'})
    r = r.merge(t, on='target_gene', how='left')   # shared groups keep target_of NaN
    # optional precursor subset per protein
    restrict = targets.dropna(subset=['precursor']).groupby(key).precursor.apply(set)
    if len(restrict):
        keep = [(g not in restrict.index) or (p in restrict[g])
                for g, p in zip(r.target_gene, r['Precursor.Id'])]
        r = r[keep]
    r = r.merge(runs[['run', 'raw_file']], left_on='Run', right_on='run')
    r.insert(0, 'sample_type', sample_type)

    precursors = list(r['Precursor.Id'].unique())
    library = library or os.path.join(os.path.dirname(report), 'report_lib.parquet')
    if os.path.exists(library):
        lib = ds.dataset(library).to_table(
            columns=['Precursor.Id', 'Precursor.Mz', 'Product.Mz', 'Relative.Intensity'],
            filter=pc.field('Precursor.Id').isin(precursors)).to_pandas()
        lib = lib.sort_values(['Precursor.Id', 'Relative.Intensity'], ascending=[True, False])
        source = os.path.basename(library)
    else:                       # the fragments DIA-NN used, from the report itself
        rows = []
        for pid, g in r.groupby('Precursor.Id', sort=True):
            seen = []
            for c in fr_cols:
                for v in g[c].dropna():
                    mz = float(str(v).split('/')[-1])
                    if mz not in seen:
                        seen.append(mz)
            rows += [(pid, g['Precursor.Mz'].iloc[0], mz) for mz in seen]
        lib = pd.DataFrame(rows, columns=['Precursor.Id', 'Precursor.Mz', 'Product.Mz'])
        source = 'report Fr.N.Id columns'
    lib.insert(0, 'sample_type', sample_type)
    print(f'  [{sample_type}] {r.Run.nunique()} runs, {len(precursors)} target precursors '
          f'({r.target_of.notna().groupby(r["Precursor.Id"]).first().sum()} assigned), '
          f'fragments from {source}')
    per_run = r.drop(columns=fr_cols + ['run'])
    return per_run, lib


def build_targets(per_run, lib):
    """One row per (sample type, precursor): shared RT window and annotation."""
    g = per_run.groupby(['sample_type', 'Precursor.Id'])
    tgt = g.agg(target_of=('target_of', 'first'), role=('role', 'first'),
                target_gene=('target_gene', 'first'), precursor_mz=('Precursor.Mz', 'first'),
                rt_median=('RT', 'median'), rt_min=('RT', 'min'), rt_max=('RT', 'max'),
                fwhm_median=('FWHM', 'median'))
    rel = per_run.assign(lo=per_run['RT.Start'] - per_run.RT,
                         hi=per_run['RT.Stop'] - per_run.RT)
    rel = rel.groupby(['sample_type', 'Precursor.Id'])[['lo', 'hi']].median()
    tgt = tgt.join(rel).reset_index()
    pad = tgt.sample_type.map(RT_PAD)
    tgt['win_lo'] = tgt.rt_min - pad
    tgt['win_hi'] = tgt.rt_max + pad
    lib = lib[lib['Product.Mz'] > lib['Precursor.Mz']]
    frags = lib.drop_duplicates(['sample_type', 'Precursor.Id', 'Product.Mz'])
    frags = {k: v['Product.Mz'].to_numpy() for k, v in
             frags.groupby(['sample_type', 'Precursor.Id'])}
    tgt = tgt[[(s, p) in frags for s, p in zip(tgt.sample_type, tgt['Precursor.Id'])]]
    return tgt, frags


def find_raw(raw_dir, name, listing):
    hits = listing.get(name.lower())
    if not hits:
        raise FileNotFoundError(f'{name} not found under {raw_dir}')
    return hits[0]


def extract_run(row, raw_path, tgt, frags, per_run, cache_dir):
    t0 = time.time()
    ms = load_run(raw_path, cache_dir)
    t_load = time.time() - t0
    scans = Scans(ms)
    own = per_run[(per_run.sample_type == row.sample_type) & (per_run.raw_file == row.raw_file)]
    own = own.drop_duplicates('Precursor.Id').set_index('Precursor.Id')
    traces, peaks = [], []
    for t in tgt[tgt.sample_type == row.sample_type].itertuples(index=False):
        pid = t[1]                                         # 'Precursor.Id'
        rt, inten = scans.summed_xic(t.precursor_mz, frags[(row.sample_type, pid)],
                                     (t.win_lo, t.win_hi))
        traces.append(pd.DataFrame({'Precursor.Id': pid, 'rt': rt, 'intensity': inten}))
        ident = pid in own.index
        if ident:
            o = own.loc[pid]
            centre, i_lo, i_hi = o.RT, o['RT.Start'], o['RT.Stop']
        else:
            centre = t.rt_median
            i_lo, i_hi = centre + t.lo, centre + t.hi
        half = PICK_HALF_FWHM * t.fwhm_median
        pk = pick_peak(rt, inten, rt_range=(centre - half, centre + half))
        peaks.append({
            'sample_type': row.sample_type, 'raw_file': row.raw_file, 'box': row.box,
            'well': row.well, 'run_bait': row.condition, 'Precursor.Id': pid,
            'target_of': t.target_of, 'role': t.role, 'target_gene': t.target_gene,
            'precursor_mz': t.precursor_mz,
            'n_fragments': len(frags[(row.sample_type, pid)]),
            'identified_in_run': ident, 'expected_rt': centre, 'n_scans': len(rt),
            'pick_apex_rt': pk['apex_rt'], 'pick_apex_intensity': pk['apex_intensity'],
            'pick_fwhm': pk['fwhm'],
            'area_diann_bounds': integrate(rt, inten, i_lo, i_hi),
            'int_rt_start': i_lo, 'int_rt_end': i_hi,
        })
    print(f'  {run_key(row)}: {len(peaks)} precursors, load {t_load:.0f} s, '
          f'extract {time.time() - t0 - t_load:.0f} s')
    return pd.concat(traces, ignore_index=True), pd.DataFrame(peaks)


def _signature(tgt, frags):
    """Fingerprint of what is extracted, so a changed target set is never served from
    peak tables extracted for another one."""
    h = hashlib.sha1()
    for t in tgt.sort_values(['sample_type', 'Precursor.Id']).itertuples(index=False):
        h.update(f'{t.sample_type}|{t[1]}|{t.win_lo!r}|{t.win_hi!r}|{t.precursor_mz!r}|'
                 f'{t.target_of}|{t.role}|'.encode())
        h.update(np.asarray(frags[(t.sample_type, t[1])], dtype=float).tobytes())
    h.update(f'{MZ_TOL_PPM}|{PICK_HALF_FWHM}|{INTERPOLATE_POINTS}'.encode())
    return h.hexdigest()


def extract_all(runs, reports, targets, raw_dir, out, cache_dir=None, libraries=None):
    """Extract every run of the runs table; returns the combined peak table.

    runs, targets   paths of the runs and target tables (or DataFrames: runs as from
                    read_runs, targets as (DataFrame, key) from read_targets)
    reports         {sample_type: report.parquet}
    libraries       optional {sample_type: library parquet}; default report_lib.parquet
                    next to each report, else the report's own fragment columns
    """
    runs = read_runs(runs) if isinstance(runs, str) else runs
    targets, key = read_targets(targets) if isinstance(targets, str) else targets
    per_run, lib = [], []
    for stype, rep in reports.items():
        st_runs = runs[runs.sample_type == stype]
        if st_runs.empty:
            continue
        p, l = read_diann(rep, stype, st_runs, targets, key,
                          (libraries or {}).get(stype))
        per_run.append(p)
        lib.append(l)
    no_report = sorted(set(runs.sample_type) - set(reports))
    if no_report:
        raise ValueError(f'no --report for sample type(s) {no_report}')
    per_run = pd.concat(per_run, ignore_index=True)
    tgt, frags = build_targets(per_run, pd.concat(lib, ignore_index=True))

    listing = {}
    for root, _, names in os.walk(raw_dir):
        for n in names:
            if n.lower().endswith('.raw'):
                listing.setdefault(n.lower(), []).append(os.path.join(root, n))
    for sub in ('traces', 'peaks'):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    sig_path = os.path.join(out, 'targets_signature.txt')
    sig = _signature(tgt, frags)
    if not (os.path.exists(sig_path) and open(sig_path).read() == sig):
        stale = [f for f in os.listdir(os.path.join(out, 'peaks')) if f.endswith('.peaks.csv')]
        if stale:
            print(f'targets changed: re-extracting ({len(stale)} runs on file are replaced)')
            for f in stale:
                os.remove(os.path.join(out, 'peaks', f))
        open(sig_path, 'w').write(sig)
    for row in runs.itertuples(index=False):
        stem = os.path.splitext(row.raw_file)[0]
        pk_path = os.path.join(out, 'peaks', stem + '.peaks.csv')
        if os.path.exists(pk_path):
            continue
        tr, pk = extract_run(row, find_raw(raw_dir, row.raw_file, listing), tgt, frags,
                             per_run, cache_dir)
        tr.to_csv(os.path.join(out, 'traces', stem + '.xic.csv.gz'), index=False)
        pk.to_csv(pk_path, index=False)
    wanted = {os.path.splitext(f)[0] + '.peaks.csv' for f in runs.raw_file}
    parts = [pd.read_csv(os.path.join(out, 'peaks', f), float_precision='round_trip')
             for f in sorted(os.listdir(os.path.join(out, 'peaks'))) if f in wanted]
    allpk = pd.concat(parts, ignore_index=True)
    allpk.to_csv(os.path.join(out, 'fragment_xic_peaks.csv'), index=False)
    return allpk


# ------------------------------------------------------------------ fold changes
def precursor_fold_changes(pk, bait):
    """log2(area / median GFP area) per (own-bait well, precursor), within sample type."""
    d = pk[pk.target_of == bait]
    key = ['sample_type', 'Precursor.Id']
    ctrl = d[d.run_bait == CONTROL].groupby(key).area_diann_bounds.median().rename('ctrl')
    own = d[d.run_bait == bait].join(ctrl, on=key)
    a, c = own.area_diann_bounds, own.ctrl
    own['log2fc'] = np.log2(a.where(a > 0) / c.where(c > 0))
    return own


def fold_changes(pk, bait):
    """Per (own-bait well, protein): median precursor log2 FC."""
    p = precursor_fold_changes(pk, bait)
    return (p.groupby(['sample_type', 'target_gene', 'raw_file', 'box', 'well'])
             .agg(log2fc=('log2fc', 'median'),
                  n_precursors=('log2fc', lambda s: int(s.notna().sum())))
             .reset_index())


# ------------------------------------------------------------------ figure: fold change
def bar_width_inches(ax):
    fig = ax.figure
    fig.canvas.draw()
    w = []
    for patch in ax.patches:
        x0 = patch.get_x()
        (p0, _), (p1, _) = ax.transData.transform([(x0, 0.0), (x0 + patch.get_width(), 0.0)])
        w.append(abs(p1 - p0) / fig.dpi)
    return float(np.median(w))


def scale_points(ax, collections):
    """Replicate dots: diameter 0.45 x drawn bar width, clamped to 4.5-9 pt."""
    d = np.clip(0.45 * bar_width_inches(ax) * 72.0, 4.5, 9.0)
    for c in collections:
        c.set_sizes([d ** 2])


def figure_fold_change(pk, fig_dir, baits=None):
    """Per protein, log2 FC vs CONTROL in lysate (grey) and pulldown (bait colour)."""
    BAITS = list(baits or baits_of(pk))
    COLOR = colors(pk)
    bar_w = 0.38
    stypes = ('whole proteome', 'pulldown')
    fcs = {b: fold_changes(pk, b) for b in BAITS}
    genes = {}
    for b, fc in fcs.items():
        pdm = fc[fc.sample_type == 'pulldown'].groupby('target_gene').log2fc.median()
        genes[b] = [b] + list(pdm.drop(b).sort_values(ascending=False).index)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.2), sharey=True,
                             gridspec_kw={'width_ratios': [len(genes[b]) for b in BAITS]})
    src = []
    for ax, bait in zip(axes, BAITS):
        fc = fcs[bait]
        rng = np.random.default_rng(0)
        dots = []
        for gi, gene in enumerate(genes[bait]):
            for si, stype in enumerate(stypes):
                v = fc[(fc.target_gene == gene) & (fc.sample_type == stype)]
                x = gi + (si - 0.5) * bar_w * 1.1
                col = LYSATE_GREY if stype == 'whole proteome' else COLOR[bait]
                med = v.log2fc.median()
                ax.bar(x, med, width=bar_w, color=col, alpha=0.75, edgecolor='none')
                ok = v.log2fc.notna()
                dots.append(ax.scatter(x + rng.uniform(-bar_w * 0.2, bar_w * 0.2, ok.sum()),
                                       v.log2fc[ok], s=12, color='black', alpha=0.85,
                                       linewidth=0.3, edgecolor='white', zorder=5))
                src.append(v.assign(bait=bait, x=x, bar_median=med))
        ax.axhline(0, color='black', lw=0.6)
        ax.set_xticks(range(len(genes[bait])))
        ax.set_xticklabels(genes[bait], rotation=45, ha='right', fontsize=FS_TICK)
        ax.get_xticklabels()[0].set_fontweight('bold')
        ax.set_xlim(-0.6, len(genes[bait]) - 0.4)
        ax.tick_params(axis='y', labelsize=FS_TICK)
        ax.set_title(f'{bait} vs {CONTROL}', fontsize=FS_TITLE, fontweight='bold')
        ax._dots = dots
        med = fc.groupby(['target_gene', 'sample_type']).log2fc.median().unstack()
        print(f'{bait}: median log2 FC vs {CONTROL} (whole proteome -> pulldown)')
        for g in genes[bait]:
            print(f'  {g:8s} {med.loc[g, "whole proteome"]:+6.2f} -> {med.loc[g, "pulldown"]:+6.2f}')
    axes[0].set_ylabel(f'log2 FC vs {CONTROL} wells', fontsize=FS_LABEL)
    handles = [plt.Rectangle((0, 0), 1, 1, color=LYSATE_GREY, alpha=0.75)]
    handles += [plt.Rectangle((0, 0), 1, 1, color=COLOR[b], alpha=0.75) for b in BAITS]
    fig.legend(handles, ['whole proteome'] + [f'{b} pulldown' for b in BAITS],
               frameon=False, fontsize=FS_TICK, loc='upper right', ncol=3,
               bbox_to_anchor=(1.0, 1.0), handlelength=1.2)
    fig.tight_layout(w_pad=1.0, rect=(0, 0, 1, 0.94))
    for ax in axes:
        scale_points(ax, ax._dots)
    save(fig, fig_dir, 'fold_change_enrichment_' + '_'.join(BAITS), pd.concat(src))
    return fig


# ------------------------------------------------------------------ figure: examples
def median_index(s):
    s = s.sort_values()
    return s.index[(len(s) - 1) // 2]


def example_context(pk, bait, well=None):
    """Everything the example selection and figure need for one bait.

    well: (box, well) of an own-bait well, e.g. ('box2', 'E5'); default the typical
    one, i.e. the well whose bait pulldown fold change is the median of the four.
    """
    prot = fold_changes(pk, bait)
    prec = precursor_fold_changes(pk, bait)
    ppd = prot[prot.sample_type == 'pulldown']
    pmed = ppd.groupby('target_gene').log2fc.median()
    wmed = prot[prot.sample_type == 'whole proteome'].groupby('target_gene').log2fc.median()
    if well is None:
        well = median_index(ppd[ppd.target_gene == bait].set_index(['box', 'well']).log2fc)
    well = tuple(well)
    here = prec[(prec.box == well[0]) & (prec.well == well[1])]
    if here.empty:
        raise ValueError(f'{well} is not a {bait} well; have '
                         f'{sorted(set(zip(prec.box, prec.well)))}')
    per = (here.set_index(['target_gene', 'Precursor.Id', 'sample_type']).log2fc
               .unstack('sample_type'))
    pp = prec[prec.sample_type == 'pulldown']
    inside = (pp.pick_apex_rt >= pp.int_rt_start) & (pp.pick_apex_rt <= pp.int_rt_end)
    n_in = inside.groupby(pp['Precursor.Id']).sum()
    hin = (here.pick_apex_rt >= here.int_rt_start) & (here.pick_apex_rt <= here.int_rt_end)
    in_here = hin.groupby(here['Precursor.Id']).all()
    area = pp.groupby('Precursor.Id').area_diann_bounds.median()
    return dict(prot=prot, prec=prec, pmed=pmed, wmed=wmed, well=well, per=per,
                n_in=n_in, in_here=in_here, area=area)


def candidate_precursors(pk, bait, gene, well=None):
    """Every precursor of `gene` that can be drawn in the example well, with the numbers
    that decide whether it is a fair example. `default` marks the automatic choice.

    pd_fc / wp_fc        log2 FC vs GFP of this precursor IN THE EXAMPLE WELL
    protein_pd/wp_fc     the protein's bar in the fold-change figure
    apex_inside_n        own-bait pulldowns (of 4) whose trace maximum lies inside the
                         integration window - below 3, the drawn peak may be a neighbour
    apex_inside_here     the same in this well, both sample types
    pd_area_median       median pulldown area over the own-bait wells
    """
    ctx = example_context(pk, bait, well)
    if gene not in ctx['per'].index.get_level_values(0):
        raise ValueError(f'{gene} has no precursor in {bait} wells')
    c = ctx['per'].loc[gene].reindex(columns=['pulldown', 'whole proteome'])
    c = c.dropna().rename(columns={'pulldown': 'pd_fc', 'whole proteome': 'wp_fc'})
    c['protein_pd_fc'] = ctx['pmed'][gene]
    c['protein_wp_fc'] = ctx['wmed'][gene]
    c['apex_inside_n'] = ctx['n_in'].reindex(c.index).fillna(0).astype(int)
    c['apex_inside_here'] = ctx['in_here'].reindex(c.index).fillna(False).astype(bool)
    c['pd_area_median'] = ctx['area'].reindex(c.index)
    c['default'] = c.index == _representative(ctx, gene)
    return c.sort_values('pd_area_median', ascending=False).round(2)


def _representative(ctx, gene):
    """The automatic example precursor of `gene`, or None if it has no fair one."""
    per, pmed, wmed = ctx['per'].dropna(), ctx['pmed'], ctx['wmed']
    # the trace maximum must be the integrated peak (a neighbour a few s outside the
    # window would otherwise be drawn as the peptide)
    ok = (set(ctx['n_in'][ctx['n_in'] >= 3].index)
          & set(ctx['in_here'][ctx['in_here']].index))
    if gene not in per.index.get_level_values(0):
        return None
    c = per.loc[gene]
    c = c[c.index.isin(ok)]
    if c.empty:
        return None
    a = ctx['area'].reindex(c.index)
    if len(c) > 3:
        c = c[a >= a.median()]
    dist = ((c['pulldown'] - pmed[gene]).abs() + (c['whole proteome'] - wmed[gene]).abs())
    best = dist.idxmin()
    if abs(c.loc[best, 'pulldown'] - pmed[gene]) > MAX_EXAMPLE_DEV:
        return None
    return best


def choose_examples(pk, bait, well=None):
    """Default panels: [(gene, precursor, role), ...] - the bait, then the N_PREYS
    most enriched preys that have a fair example precursor."""
    ctx = example_context(pk, bait, well)
    pmed = ctx['pmed']
    ranked = list(pmed.drop(bait).sort_values(ascending=False).index)

    chosen = {bait: _representative(ctx, bait)}
    preys = []
    for gene in ranked:
        pid = _representative(ctx, gene)
        if pid is None:
            print(f'  {gene}: no clean precursor within {MAX_EXAMPLE_DEV} log2 of its '
                  f'pulldown FC in this well - skipped as an example')
            continue
        chosen[gene] = pid
        preys.append(gene)
        if len(preys) == N_PREYS:
            break
    return [(bait, chosen[bait], 'bait')] + [(g, chosen[g], 'prey') for g in preys]


def gfp_well(pk, pid):
    g = pk[(pk['Precursor.Id'] == pid) & (pk.run_bait == CONTROL) & (pk.sample_type == 'pulldown')]
    return median_index(g.set_index('raw_file').area_diann_bounds)


def _as_panels(pk, bait, panels):
    """Accept precursor ids, (gene, precursor) or (gene, precursor, role)."""
    d = pk[pk.target_of == bait].drop_duplicates('Precursor.Id').set_index('Precursor.Id')
    out = []
    for p in panels:
        pid = p if isinstance(p, str) else p[1]
        if pid not in d.index:
            raise ValueError(f'{pid!r} is not a {bait} bait/prey precursor')
        gene = d.loc[pid, 'target_gene'] if isinstance(p, str) else p[0]
        role = p[2] if not isinstance(p, str) and len(p) > 2 else d.loc[pid, 'role']
        out.append((gene, pid, role))
    return out


def figure_examples(pk, out, fig_dir, bait, panels=None, well=None, name=None):
    """Example pulldown-vs-lysate XICs for one bait, one panel per precursor.

    panels   default: choose_examples(). Otherwise a list of precursor ids (or
             (gene, precursor[, role]) tuples), drawn left to right; any number
             works, at 2.4 in per panel.
    well     (box, well) of the own-bait well to draw; default the typical one.
    fig_dir  None to only return the figure; name overrides the file name.
    """
    COLOR = colors(pk)
    ctx = example_context(pk, bait, well)
    prec, pmed, wmed = ctx['prec'], ctx['pmed'], ctx['wmed']
    box, well = ctx['well']
    panels = (choose_examples(pk, bait, ctx['well']) if panels is None
              else _as_panels(pk, bait, panels))
    runs = (pk[(pk.box == box) & (pk.well == well)].drop_duplicates('sample_type')
              .set_index('sample_type').raw_file)
    print(f'{bait}: example well {box}_{well}')
    cache = {}

    def trace(f, pid):
        if f not in cache:
            cache[f] = pd.read_csv(os.path.join(out, 'traces', f[:-4] + '.xic.csv.gz'),
                                   float_precision='round_trip')
        t = cache[f]
        return t[t['Precursor.Id'] == pid]

    fig, axes = plt.subplots(1, len(panels), figsize=(2.4 * len(panels), 2.6),
                             squeeze=False)
    axes = axes[0]
    src = []
    for ax, (gene, pid, role) in zip(axes, panels):
        fc, centre, ymax = {}, {}, 0.0
        gfp_file = gfp_well(pk, pid)
        lines = (('whole proteome', runs['whole proteome'], '--', LYSATE_LINE, 1.3),
                 ('pulldown', runs['pulldown'], '-', COLOR[bait], 1.3),
                 ('pulldown', gfp_file, '-', COLOR[CONTROL], 0.9))
        for stype, f, ls, col, lw in lines:
            row = pk[(pk.raw_file == f) & (pk['Precursor.Id'] == pid)].iloc[0]
            ctrl = f == gfp_file
            if not ctrl:
                centre[stype] = row.expected_rt
                p = prec[(prec.raw_file == f) & (prec['Precursor.Id'] == pid)]
                fc[stype] = p.log2fc.iloc[0]
                ax.axvspan(60 * (row.int_rt_start - row.expected_rt),
                           60 * (row.int_rt_end - row.expected_rt),
                           color=col, alpha=0.12, lw=0, zorder=1)
            t = trace(f, pid)
            dt = 60 * (t.rt.to_numpy() - centre[stype])
            m = np.abs(dt) <= HALF_WINDOW_S
            ax.plot(dt[m], t.intensity.to_numpy()[m], ls=ls, color=col, lw=lw,
                    zorder=2 if ctrl else 3)
            ymax = max(ymax, float(t.intensity.to_numpy()[m].max()))
            src.append(pd.DataFrame({
                'bait': bait, 'gene': gene, 'role': role, 'precursor_id': pid,
                'sample_type': stype, 'well': CONTROL if ctrl else row.run_bait,
                'raw_file': f, 'dt_s': dt[m], 'intensity': t.intensity.to_numpy()[m],
                'precursor_log2fc_vs_gfp': np.nan if ctrl else fc[stype],
                'protein_pulldown_log2fc_vs_gfp': pmed[gene]}))
        ax.set_ylim(top=ymax * 1.45)
        ax.text(0.97, 0.97, f'log2 FC vs GFP\nWP {fc["whole proteome"]:+.1f} → '
                            f'PD {fc["pulldown"]:+.1f}',
                transform=ax.transAxes, ha='right', va='top', fontsize=FS_TICK)
        ax.set_title(f'{gene} ({role})\n{pid}', fontsize=FS_TITLE, fontweight='bold')
        ax.set_xlim(-HALF_WINDOW_S, HALF_WINDOW_S)
        ax.set_xlabel('RT from expected apex [s]', fontsize=FS_LABEL)
        ax.tick_params(labelsize=FS_TICK)
        ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
        ax.yaxis.get_offset_text().set_fontsize(FS_TICK)
        print(f'  {gene:8s} {pid:26s} this well PD {fc["pulldown"]:+.2f} '
              f'WP {fc["whole proteome"]:+.2f} | protein PD {pmed[gene]:+.2f} '
              f'WP {wmed[gene]:+.2f}')
    axes[0].set_ylabel('summed fragment intensity', fontsize=FS_LABEL)
    handles = [plt.Line2D([], [], color=COLOR[bait], lw=1.5),
               plt.Line2D([], [], color=COLOR[CONTROL], lw=1.0),
               plt.Line2D([], [], color=LYSATE_LINE, ls='--', lw=1.5)]
    fig.legend(handles, [f'{bait} pulldown', f'{CONTROL} pulldown', 'whole proteome'],
               frameon=False, fontsize=FS_TICK, loc='upper right', ncol=3,
               handlelength=1.8, bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.93))
    save(fig, fig_dir, name or f'{bait}_example_pulldown_vs_lysate', pd.concat(src))
    return fig


def save(fig, fig_dir, name, src):
    """PDF + PNG + source data; nothing is written when fig_dir is None."""
    if fig_dir is None:
        return
    os.makedirs(fig_dir, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(fig_dir, f'{name}.{ext}'), dpi=300)
    src.to_csv(os.path.join(fig_dir, f'{name}_sourcedata.csv'), index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--runs', required=True, help='runs table (csv)')
    ap.add_argument('--targets', required=True, help='target table (csv)')
    ap.add_argument('--report', action='append', default=[], metavar='SAMPLE_TYPE=PATH',
                    help="DIA-NN report per sample type, e.g. 'pulldown=.../report.parquet'")
    ap.add_argument('--library', action='append', default=[], metavar='SAMPLE_TYPE=PATH',
                    help='optional fragment library per sample type '
                         '(default: report_lib.parquet next to the report)')
    ap.add_argument('--raw-dir', required=True,
                    help='folder searched recursively for the .raw files')
    ap.add_argument('--out', required=True, help='output folder')
    ap.add_argument('--cache-dir', default=None,
                    help='alpharaw HDF cache (default: <out>/ms_data_cache)')
    ap.add_argument('--no-cache', action='store_true',
                    help='always parse the .raw files; never read or write HDF')
    ap.add_argument('--figures-only', action='store_true',
                    help='skip extraction; use <out>/fragment_xic_peaks.csv and traces/')
    args = ap.parse_args()

    def pairs(items):
        out = {}
        for it in items:
            k, _, v = it.partition('=')
            if not v:
                raise SystemExit(f'expected SAMPLE_TYPE=PATH, got {it!r}')
            out[k.strip()] = v.strip()
        return out

    os.makedirs(args.out, exist_ok=True)
    cache_dir = None if args.no_cache else (args.cache_dir
                                           or os.path.join(args.out, 'ms_data_cache'))
    if args.figures_only:
        pk = pd.read_csv(os.path.join(args.out, 'fragment_xic_peaks.csv'),
                         float_precision='round_trip')
    else:
        pk = extract_all(args.runs, pairs(args.report), args.targets, args.raw_dir,
                         args.out, cache_dir, pairs(args.library))
    matplotlib.use('Agg')            # files only; a notebook keeps its inline backend
    init_plotting()
    fig_dir = os.path.join(args.out, 'figures')
    plt.close(figure_fold_change(pk, fig_dir))
    for bait in baits_of(pk):
        plt.close(figure_examples(pk, args.out, fig_dir, bait))


if __name__ == '__main__':        # alpharaw's Thermo reader spawns worker processes
    main()
