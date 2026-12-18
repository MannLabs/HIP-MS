"""Thin wrapper around the directLFQ package."""

from pathlib import Path

import numpy as np
import pandas as pd


def run_directlfq(
    input_tsv: Path,
    num_cores: int = 10,
    min_nonan: int = 1,
) -> Path:
    """Run directLFQ on a pre-staged TSV; return path to protein_intensities output."""
    from directlfq import lfq_manager

    lfq_manager.run_lfq(
        str(input_tsv),
        num_cores=num_cores,
        min_nonan=min_nonan,
        input_type_to_use="diann_precursors",
    )
    return input_tsv.parent / f"{input_tsv.name}.diann_precursors.protein_intensities.tsv"


def load_directlfq_output(tsv_path: Path) -> pd.DataFrame:
    """Load directLFQ output and return a samples × proteins log2 matrix (NaN for missing)."""
    proteins = pd.read_csv(tsv_path, sep="\t", index_col=0)
    mat = proteins.T.apply(pd.to_numeric, errors="coerce").replace(0, np.nan)
    return np.log2(mat)
