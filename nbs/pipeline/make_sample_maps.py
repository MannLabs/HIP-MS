#!/usr/bin/env python3
"""Sample maps derived from the DIA-NN run names.

    python3 nbs/pipeline/make_sample_maps.py

Writes data/sample_maps/sample_map_293F_whole_proteome_100spd.csv,
data/sample_maps/sample_map_edge_effects_500spd.csv and
data/sample_maps/sample_map_rapamycin_it7_500spd.csv in the same column layout as
the benchmarking maps (run, plate, well, replicate, gene, is_control, condition,
cell_line, sample_id), plus the plate-geometry columns the figures use.

293F whole proteome (100 SPD). Whole-proteome lysates of the same three 96-well
plates that were used for the 293F pulldowns, so the bait in each well is read
from sample_map_293F_500spd.csv. The pulldown map covers the 240 wells that
entered the pulldown analysis; the remaining wells (plate 2 row H, plate 3 rows
F-H) were never transfected and are labelled `none`. Controls follow the
pipeline convention: `none` and `GFP`. The tag-only construct His_3C_PKI is kept
as a construct, as in the pulldown datasets. 287 of 288 wells were acquired
(plate 3 H6 was never injected).

Edge effects (500 SPD). Three whole-plate transfections, one construct per
plate: plate 1 EMC2 in HEK293F, plate 2 GFP in HEK293T, plate 3 EMC2 in HEK293T.
Edge = outer ring (rows A/H, columns 1/12); `edge_distance` counts rings inward
(0 = edge, 3 = the central 2 x 6 block). The acquisition called the plates "box"
and abbreviated EMC2 to "EMC"; run names are kept verbatim.
"""
import re
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
PARQ = ROOT / "data" / "parquet"
MAPS = ROOT / "data" / "sample_maps"
CONTROLS = {"none", "GFP"}


def runs_in(parquet: Path) -> list[str]:
    t = pq.read_table(parquet, columns=["Run"])
    return sorted(pc.unique(t.column("Run")).to_pylist())


def geometry(well: str) -> dict:
    row, col = well[0], int(well[1:])
    r = "ABCDEFGH".index(row)
    dist = min(r, 7 - r, col - 1, 12 - col)
    return dict(row=row, col=col, is_edge=dist == 0, edge_distance=dist)


def whole_proteome() -> pd.DataFrame:
    layout = pd.read_csv(MAPS / "sample_map_293F_500spd.csv")
    gene_of = {(int(p), w): g for p, w, g in zip(layout["plate"], layout["well"], layout["gene"])}
    rows = []
    for run in runs_in(PARQ / "293F_whole_proteome_100spd_report.parquet"):
        m = re.search(r"whole_proteome_box(\d)_([A-H]\d{1,2})", run)
        plate, well = int(m.group(1)), m.group(2)
        gene = gene_of.get((plate, well), "none")
        rows.append(dict(run=run, plate=plate, well=well, gene=gene, is_control=gene in CONTROLS,
                         condition="whole_proteome", cell_line="293F", gradient="100 SPD",
                         sample_id=f"wp_293F_100spd_box{plate}_{well}", **geometry(well)))
    df = pd.DataFrame(rows)
    df["replicate"] = df.groupby("gene").cumcount() + 1
    cols = ["run", "plate", "well", "replicate", "gene", "is_control", "condition", "cell_line",
            "gradient", "sample_id", "row", "col", "is_edge", "edge_distance"]
    return df[cols]


def edge_effects() -> pd.DataFrame:
    plate_info = {1: ("EMC2", "293F"), 2: ("GFP", "293T"), 3: ("EMC2", "293T")}
    rows = []
    for run in runs_in(PARQ / "edge_effects_500spd_report.parquet"):
        m = re.search(r"edge_effects_box(\d)_(EMC|GFP)_(293[FT])_([A-H]\d{1,2})", run)
        plate, well = int(m.group(1)), m.group(4)
        construct, cell = plate_info[plate]
        rows.append(dict(run=run, plate=plate, well=well, gene=construct, is_control=construct in CONTROLS,
                         condition="edge_effects", cell_line=cell, gradient="500 SPD",
                         sample_id=f"edge_500spd_box{plate}_{well}",
                         plate_label=f"plate{plate}_{construct}_{cell}", **geometry(well)))
    df = pd.DataFrame(rows)
    df["replicate"] = df.groupby(["plate", "gene"]).cumcount() + 1
    cols = ["run", "plate", "well", "replicate", "gene", "is_control", "condition", "cell_line",
            "gradient", "sample_id", "plate_label", "row", "col", "is_edge", "edge_distance"]
    return df[cols]


def rapamycin_it7() -> pd.DataFrame | None:
    """Rapamycin it7 (500 SPD): 10 plates, rapamycin or DMSO x 0.25/0.5/1/2/4 h, the
    22-construct autophagy panel plus GFP-ALFA and untransfected wells. The plate
    layout (which construct sits in which well) is taken from the acquisition's
    annotated sample table, `adata_it7_raw.h5ad`, which is not part of this
    repository; the CSV this writes is committed, so the function only needs to
    run when the layout changes. Run name = raw-file basename, which encodes
    plate number, treatment, timepoint and well and is checked against the table.
    """
    raw = ROOT / "results" / "rapamycin_it7_500spd" / "adata_it7_raw.h5ad"
    if not raw.exists():
        print("rapamycin_it7_500spd: adata_it7_raw.h5ad not present, keeping the committed CSV")
        return None
    import anndata as ad
    o = ad.read_h5ad(raw, backed="r").obs.copy()
    o["run"] = [Path(str(x)).name[:-4] for x in o["sample_path"]]
    gene = o["gene"].astype(str).replace({"nan": "none"})
    df = pd.DataFrame({
        "run": o["run"].values, "plate": o["plate_no"].astype(int).values, "well": o["well"].astype(str).values,
        "replicate": o["replicate"].values, "gene": gene.values, "is_control": gene.isin(CONTROLS).values,
        "condition": o["plate"].astype(str).values, "cell_line": "293F", "gradient": "500 SPD",
        "sample_id": ("rapa_it7_500spd_plate" + o["plate_no"].astype(str) + "_" + o["well"].astype(str)).values,
        "treatment": o["treatment"].astype(str).values, "timepoint": o["timepoint"].astype(str).values,
        "plate_label": o["plate"].astype(str).values, "bait_label": o["bait_label"].astype(str).values,
        "bait_gene": o["Gene"].astype(str).replace({"nan": ""}).values,
        "tag_position": o["tag_position"].astype(str).replace({"nan": ""}).values,
        "stage": o["stage"].astype(str).values, "pathway_group": o["group"].astype(str).values,
        "source": o["source"].astype(str).values, "is_validated_bait": o["is_validated_bait"].astype(bool).values,
        "row": o["well_row"].astype(str).values, "col": o["well_col"].astype(int).values,
    }).sort_values(["plate", "well"]).reset_index(drop=True)
    enc = df["run"].str.extract(r"HEK293F_(\d+)_(rapa|dmso)(\d+p?\d*h)_([A-H]\d{1,2})$")
    assert (enc[0].astype(int) == df["plate"]).all() and (enc[3] == df["well"]).all()
    assert (enc[1].map({"rapa": "Rapa", "dmso": "DMSO"}) == df["treatment"]).all()
    return df


def titration_it4() -> pd.DataFrame | None:
    """Titration it4 (500 SPD, HEK293T): 12 input amounts (100 ug down to 0), six
    replicate pulldowns per bait and input, baits EMC2, PSMA3, INTS14 and GFP as
    control. TOMM20 and SEC61B were dropped from the paper and the remaining raw
    files were searched again without them; this map covers that search. Plate
    layout: data/sample_maps/plate_layout_titration_it4.csv (box, well -> bait,
    input). Spare `none` wells are excluded; the 24 `no-bait` wells (beads without
    lysate) are kept but are neither bait nor control. Run name = raw-file basename;
    one well (box 1 A12) carries a re-injection timestamp.
    """
    parquet = PARQ / "293T_titration_it4_500spd_report.parquet"
    if not parquet.exists():
        print("293T_titration_it4_500spd: parquet not present, keeping the committed CSV"); return None
    lay = pd.read_csv(MAPS / "plate_layout_titration_it4.csv").fillna({"note": ""})
    lay = lay.set_index(["box", "well"])
    rows = []
    for run in runs_in(parquet):
        m = re.search(r"pulldowns_box(\d)_([A-H]\d{1,2})(?:_\d{14})?$", run)
        box, well = int(m.group(1)), m.group(2)
        r = lay.loc[(box, well)]
        if r["bait"] == "none":
            continue
        rows.append(dict(run=run, plate=box, well=well, gene=r["bait"], is_control=r["bait"] in CONTROLS,
                         condition="titration", cell_line="293T", gradient="500 SPD",
                         sample_id=f"titration_it4_box{box}_{well}",
                         input_conc_ugmL=float(r["input_conc_ugmL"]), input_ug=float(r["input_ug"]),
                         note=r["note"], **geometry(well)))
    df = pd.DataFrame(rows).sort_values(["gene", "input_conc_ugmL", "plate", "well"]).reset_index(drop=True)
    df["replicate"] = df.groupby(["gene", "input_conc_ugmL"]).cumcount() + 1
    cols = ["run", "plate", "well", "replicate", "gene", "is_control", "condition", "cell_line", "gradient",
            "sample_id", "input_conc_ugmL", "input_ug", "note", "row", "col", "is_edge", "edge_distance"]
    return df[cols]


def titration_it4_whole_proteome() -> pd.DataFrame | None:
    """Whole-proteome lysates of the titration it4 transfections, 100 SPD, four
    replicates per dish; only GFP, EMC2, PSMA3 and INTS14 were searched for the
    paper. Layout: data/sample_maps/plate_layout_titration_it4_whole_proteome.csv
    (rows A-F = GFP, EMC2, PSMA3, SEC61B, TOMM20, INTS14; columns = replicates),
    inferred from the data.
    """
    parquet = PARQ / "293T_titration_it4_whole_proteome_100spd_report.parquet"
    if not parquet.exists():
        print("293T_titration_it4_whole_proteome_100spd: parquet not present, keeping the committed CSV"); return None
    lay = pd.read_csv(MAPS / "plate_layout_titration_it4_whole_proteome.csv").set_index("well")
    rows = []
    for run in runs_in(parquet):
        well = re.search(r"_([A-H]\d{1,2})$", run).group(1)
        r = lay.loc[well]
        rows.append(dict(run=run, plate=1, well=well, replicate=int(r["replicate"]), gene=r["bait"],
                         is_control=r["bait"] in CONTROLS, condition="whole_proteome", cell_line="293T",
                         gradient="100 SPD", sample_id=f"titration_it4_wp_{well}", **geometry(well)))
    df = pd.DataFrame(rows).sort_values(["gene", "replicate"]).reset_index(drop=True)
    cols = ["run", "plate", "well", "replicate", "gene", "is_control", "condition", "cell_line", "gradient",
            "sample_id", "row", "col", "is_edge", "edge_distance"]
    return df[cols]


def stable_vs_transient() -> pd.DataFrame | None:
    """Stable lentiviral lines vs transient transfection, HEK293T, 500 SPD. One
    384-well NbALFA plate, rows A-L: five ALFA baits (EXOSC4, EMC2, TOMM20, OST4,
    PSMA3) in a stable arm (rows A-E, control row F = empty-vector line) and a
    transient arm (rows G-K, control row L = ALFA-GFP), six inputs in a 1:2.5
    series from 200 ug (columns 1-4 = 2.048 ug ... 21-24 = 200 ug; measured stock
    4.0 ug/uL, so nominal = delivered), four replicates. Rows M-N (A549 TNF) were
    searched separately. The plate was processed as four 96-well quadrant boxes:
    384 row r (0-based) -> quadrant letter A (even) / B (odd), 96 row r // 2;
    384 column c -> quadrant number 1 (odd) / 2 (even), 96 column ceil(c / 2);
    box = A1 1, A2 2, B1 3, B2 4. Checked against the acquisition's sample table.
    """
    parquet = PARQ / "293T_stable_vs_transient_500spd_report.parquet"
    if not parquet.exists():
        print("293T_stable_vs_transient_500spd: parquet not present, keeping the committed CSV"); return None
    row_of = {"A": ("EXOSC4", "stable"), "B": ("EMC2", "stable"), "C": ("TOMM20", "stable"),
              "D": ("OST4", "stable"), "E": ("PSMA3", "stable"), "F": ("none", "stable"),
              "G": ("EXOSC4", "transient"), "H": ("EMC2", "transient"), "I": ("TOMM20", "transient"),
              "J": ("OST4", "transient"), "K": ("PSMA3", "transient"), "L": ("GFP", "transient")}
    inputs = [200 / 2.5 ** k for k in range(6)][::-1]          # 2.048 ... 200 ug per 50 uL well
    box_of = {"A1": 1, "A2": 2, "B1": 3, "B2": 4}
    rows = []
    for run in runs_in(parquet):
        m = re.search(r"stable_vs_transient_pulldowns_box(\d)_quadrant([AB][12])_([A-H])(\d{1,2})$", run)
        box, quad, r96, c96 = int(m.group(1)), m.group(2), m.group(3), int(m.group(4))
        assert box_of[quad] == box, run
        r384 = 2 * "ABCDEFGH".index(r96) + (0 if quad[0] == "A" else 1)
        c384 = 2 * c96 - (1 if quad[1] == "1" else 0)
        row384 = "ABCDEFGHIJKLMNOP"[r384]
        if row384 not in row_of:
            continue
        gene, arm = row_of[row384]
        ug = inputs[(c384 - 1) // 4]
        rows.append(dict(run=run, plate=1, well=f"{row384}{c384}", gene=gene, is_control=gene in CONTROLS,
                         condition=arm, cell_line="293T", gradient="500 SPD",
                         sample_id=f"stable_vs_transient_{row384}{c384}", arm=arm,
                         construct=f"{'EMPTY' if gene == 'none' else gene}-{'ST' if arm == 'stable' else 'TR'}",
                         input_ug=round(ug, 3), input_conc_ugmL=round(ug / 0.05, 1),
                         input_nominal_ug={200: 200, 80: 80, 32: 32, 12.8: 13, 5.12: 5, 2.048: 2}[round(ug, 3)],
                         row=row384, col=c384, box=box, well_96=f"{r96}{c96}"))
    df = pd.DataFrame(rows).sort_values(["arm", "gene", "input_ug", "col"]).reset_index(drop=True)
    df["replicate"] = df.groupby(["arm", "gene", "input_ug"]).cumcount() + 1
    cols = ["run", "plate", "well", "replicate", "gene", "is_control", "condition", "cell_line", "gradient",
            "sample_id", "arm", "construct", "input_ug", "input_conc_ugmL", "input_nominal_ug", "row", "col", "box", "well_96"]
    return df[cols]


def tnf_timecourse() -> pd.DataFrame | None:
    """TNFR1 time course (Figure 5a-c): A549 cells stimulated with ALFA-IZ-TNF for 1, 2, 5
    or 10 min or left untreated, pulled down on one 96-well NbALFA plate, 100 SPD, 12 wells
    per condition (rows A-E x columns 1-12) plus two blanks. The row-to-condition layout
    was recovered from the data: row E carries no TNFR1, TRADD or RIPK1 in any well
    (untreated control) and rows A-D carry the 10, 5, 2 and 1 min stimulations in that order.
    `gene` holds the stimulation ('TNF_10min' ...), control wells are `none`.
    """
    parquet = PARQ / "TNF_timecourse_100spd_report.parquet"
    if not parquet.exists():
        print("TNF_timecourse_100spd: parquet not present, keeping the committed CSV"); return None
    row_of = {"A": "TNF_10min", "B": "TNF_5min", "C": "TNF_2min", "D": "TNF_1min", "E": "none"}
    minutes = {"A": 10, "B": 5, "C": 2, "D": 1, "E": 0}
    rows = []
    for run in runs_in(parquet):
        m = re.search(r"TNF_pulldown_2_repetition_([A-E])(\d{1,2})$", run)
        if m is None:
            continue                                   # the two blank injections
        row, col = m.group(1), int(m.group(2)); gene = row_of[row]
        rows.append(dict(run=run, plate=1, well=f"{row}{col}", gene=gene, is_control=gene in CONTROLS,
                         condition="tnf_timecourse", cell_line="A549", gradient="100 SPD",
                         sample_id=f"tnf_tc_{row}{col}", stimulation_min=minutes[row], format="plate",
                         contrast_group="control" if gene == "none" else gene, **geometry(f"{row}{col}")))
    df = pd.DataFrame(rows).sort_values(["stimulation_min", "col"]).reset_index(drop=True)
    df["replicate"] = df.groupby("gene").cumcount() + 1
    cols = ["run", "plate", "well", "replicate", "gene", "is_control", "condition", "cell_line", "gradient",
            "sample_id", "stimulation_min", "format", "contrast_group", "row", "col", "is_edge", "edge_distance"]
    return df[cols]



if __name__ == "__main__":
    for name, fn in (("293F_whole_proteome_100spd", whole_proteome), ("edge_effects_500spd", edge_effects),
                     ("rapamycin_it7_500spd", rapamycin_it7), ("293T_titration_it4_500spd", titration_it4),
                     ("293T_titration_it4_whole_proteome_100spd", titration_it4_whole_proteome),
                     ("293T_stable_vs_transient_500spd", stable_vs_transient),
                     ("TNF_timecourse_100spd", tnf_timecourse)):
        df = fn()
        if df is None:
            continue
        out = MAPS / f"sample_map_{name}.csv"
        df.to_csv(out, index=False)
        print(f"{out.name}: {len(df)} runs, {df['gene'].nunique()} constructs, "
              f"{int(df['is_control'].sum())} controls" + (f", {int(df['is_edge'].sum())} edge wells" if 'is_edge' in df else ""))
