"""Per-sample anchor normalization (NbALFA loading control)."""

import pandas as pd


def nbalfa_normalize(
    matrix_log2: pd.DataFrame,
    anchor_protein: str = "NBALFA_ST",
) -> pd.DataFrame:
    """Subtract per-sample NbALFA log2 intensity from every protein.

    For each sample (row), subtracts the sample's NbALFA log2 intensity from every
    protein column. NbALFA is the anti-ALFA nanobody coating every well, so its
    per-sample intensity reflects MS loading; subtracting it controls for loading
    variation across the plate.

    Samples missing the anchor are filled with the median anchor intensity across
    samples (so we don't lose those samples to all-NaN rows).

    Returns a new DataFrame; the anchor column itself becomes 0 (or close to it)
    in every sample after normalization.
    """
    if anchor_protein not in matrix_log2.columns:
        raise ValueError(
            f"Anchor '{anchor_protein}' not found in matrix columns "
            f"({matrix_log2.shape[1]} proteins)."
        )
    anchor = matrix_log2[anchor_protein]
    if anchor.isna().any():
        anchor = anchor.fillna(anchor.median())
    return matrix_log2.subtract(anchor, axis=0)
