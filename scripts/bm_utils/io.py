"""I/O: sample maps, DIA-NN parquet readers."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq


def load_sample_map(csv_path: Path) -> pd.DataFrame:
    """Load and return a sample map CSV.

    Expected columns: run, plate, well, replicate, gene, is_control, condition,
    cell_line, sample_id (and optionally instrument).
    """
    return pd.read_csv(csv_path)


def load_maxlfq_matrix(
    parquet_path: Path, mapped_runs: set[str]
) -> pd.DataFrame:
    """Read DIA-NN parquet and pivot to a samples × proteins log2 matrix.

    Filters: PG.MaxLFQ valid AND > 0, Run in mapped_runs, deduplicates
    (Run, Protein.Group). Returns log2(PG.MaxLFQ); 0/NaN entries become NaN.
    """
    table = pq.read_table(parquet_path, columns=["Run", "Protein.Group", "PG.MaxLFQ"])
    mask = pc.and_(
        pc.is_valid(table.column("PG.MaxLFQ")),
        pc.greater(table.column("PG.MaxLFQ"), 0),
    )
    df = table.filter(mask).to_pandas()
    df = df[df["Run"].isin(mapped_runs)]
    df = df.drop_duplicates(subset=["Run", "Protein.Group"], keep="first")
    wide = df.pivot(index="Run", columns="Protein.Group", values="PG.MaxLFQ")
    wide = wide.replace(0, np.nan)
    return np.log2(wide)


def load_pg_matrix(tsv_path: Path, mapped_runs: set[str]) -> pd.DataFrame:
    """Read DIA-NN's own ``report.pg_matrix.tsv`` as a samples x proteins log2 matrix.

    This is DIA-NN's protein-group output filtered at 1% protein-group FDR (library
    protein-group q-value <= 0.01, with DIA-NN's per-run reporting rule), as opposed
    to :func:`load_maxlfq_matrix`, which pivots every ``PG.MaxLFQ`` value in the
    parquet report without a protein-group q-value filter. The two give identical
    values where both report a protein group; the pg_matrix simply reports fewer.
    Used for the rapamycin dataset only (see nbs/build_consolidated_quant.py).

    Run columns are raw-file paths; they are reduced to the file basename without
    extension so they match the ``run`` column of the sample map.
    """
    df = pd.read_csv(tsv_path, sep="\t")
    run_cols = [c for c in df.columns if c.endswith(".raw")]
    mat = df.set_index("Protein.Group")[run_cols].T
    mat.index = [Path(c).name[:-4] for c in mat.index]
    mat = mat[mat.index.isin(mapped_runs)]
    mat = mat.apply(pd.to_numeric, errors="coerce").replace(0, np.nan)
    mat.columns.name = None
    return np.log2(mat)


def load_precursors_for_directlfq(
    parquet_path: Path,
    mapped_runs: set[str],
    q_value_cutoff: float = 0.01,
) -> pd.DataFrame:
    """Read proteotypic precursors for directLFQ input.

    Filters: Proteotypic == 1 AND Q.Value < q_value_cutoff AND Run in mapped_runs.
    Adds dummy Lib.PG.Q.Value=0 (required by directLFQ; we already pre-filtered).
    """
    table = pq.read_table(
        parquet_path,
        columns=[
            "Run", "Protein.Group", "Precursor.Id",
            "Q.Value", "Proteotypic", "Precursor.Quantity",
        ],
    )
    mask = pc.and_(
        pc.equal(table.column("Proteotypic"), 1),
        pc.less(table.column("Q.Value"), q_value_cutoff),
    )
    df = table.filter(mask).to_pandas()
    df = df[df["Run"].isin(mapped_runs)]
    df = df[["Run", "Protein.Group", "Precursor.Id", "Precursor.Quantity"]].copy()
    df["Lib.PG.Q.Value"] = 0
    return df


def load_gene_protein_map(parquet_path: Path) -> tuple[dict, dict]:
    """Return (gene_to_protein, protein_to_gene) dicts from DIA-NN Genes column."""
    table = pq.read_table(parquet_path, columns=["Protein.Group", "Genes"])
    df = table.to_pandas().drop_duplicates(subset="Protein.Group", keep="first")
    gene_to_protein = dict(zip(df["Genes"], df["Protein.Group"]))
    protein_to_gene = dict(zip(df["Protein.Group"], df["Genes"]))
    return gene_to_protein, protein_to_gene


def primary_groups(adata, layer: str = "maxLFQ_log2") -> dict[str, str]:
    """Map each gene symbol to ONE protein group: the most abundant across all samples.

    DIA-NN emits more than one protein group for a handful of symbols (POLR1D,
    MACF1, ALB, TMPO, RAB34, TOR1AIP2, ...). The usual construction

        {gene: protein for protein, gene in protein_to_gene.items()}

    silently keeps whichever entry comes last, which is arbitrary — and when the
    source dict is built in descending-abundance order it systematically keeps the
    LEAST abundant group. Because ``var`` order differs between objects, the same
    symbol can even resolve to different groups in two datasets, so a cross-gradient
    or cross-cell-line comparison ends up comparing two different proteins.

    Resolving on mean intensity makes the mapping deterministic and consistent
    everywhere. Groups with no finite measurement lose to any group that has one.

    DIA-NN also emits groups whose ``gene`` field lists several symbols separated
    by ``;`` (e.g. ``MAP1LC3B;MAP1LC3B2``). Each symbol is registered separately,
    so a lookup for ``MAP1LC3B`` resolves. Keying on the raw string instead would
    silently lose every symbol that only ever appears inside a joint group. The
    benchmarking datasets contain no such groups, so this is a no-op there; the
    rapamycin it7 search does, and ``MAP1LC3B`` is one of its baits.
    """
    import numpy as np

    source = adata.layers[layer] if layer in adata.layers else adata.X
    values = np.asarray(source, dtype=float)
    with np.errstate(all="ignore"):
        mean_intensity = np.nanmean(values, axis=0)
    best: dict[str, tuple[str, float]] = {}
    for i, (protein, gene) in enumerate(
        zip(adata.var_names, adata.var["gene"].astype(str))
    ):
        if not gene or gene == "nan":
            continue
        value = mean_intensity[i]
        for symbol in (part.strip() for part in gene.split(";")):
            if not symbol:
                continue
            if symbol not in best:
                best[symbol] = (protein, value)
            else:
                _, current = best[symbol]
                if np.isfinite(value) and (
                    not np.isfinite(current) or value > current
                ):
                    best[symbol] = (protein, value)
    return {gene: protein for gene, (protein, _) in best.items()}
