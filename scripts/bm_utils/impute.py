"""Imputation strategies used in the pipeline."""

import zlib

import numpy as np
import pandas as pd


def gaussian_impute(
    matrix_log2: pd.DataFrame,
    width: float = 0.3,
    downshift: float = 1.8,
    seed: int = 42,
    sparse_frac: float = 0.05,
) -> pd.DataFrame:
    """Two-regime Gaussian imputation of a samples x proteins log2 matrix.

    Follows the scheme of Michaelis et al. 2023 (Nature 626:747, yeast interactome):

    * Proteins with >= `sparse_frac` valid values are imputed from their OWN
      downshifted distribution, N(mean - downshift*sd, width*sd). Their observed
      spread straddles enriched and background wells, so it carries real
      information about what "low" means for that protein.
    * Proteins with < `sparse_frac` valid values are imputed from the GLOBAL
      low-abundance distribution, N(global_mean - downshift*global_sd,
      width*global_sd). All of a sparse protein's observations may come from a
      single bait's replicate wells, in which case its own distribution contains
      no information about its background and using it is circular: the fold
      change then collapses to exactly `downshift * sd`, independent of how
      strongly the protein was enriched.

    Note the matrix is samples x proteins, so columns are PROTEINS. Each column is
    seeded independently from `seed` plus a hash of the column name, so the result
    does not depend on column order and is reproducible across rebuilds.

    Set `sparse_frac=0` for single-regime per-protein imputation.
    """
    result = matrix_log2.copy()
    observed = result.to_numpy(dtype=float)
    finite = observed[np.isfinite(observed)]
    global_mean = float(np.mean(finite))
    global_std = float(np.std(finite, ddof=1))
    n_rows = len(result.index)

    for col in result.columns:
        values = result[col]
        mask = values.isna()
        if not mask.any():
            continue
        valid = values.dropna()
        # deterministic per-column seed: independent of column order
        col_seed = (seed + zlib.crc32(str(col).encode())) % (2**32)
        rng = np.random.RandomState(col_seed)
        if len(valid) < 2 or (len(valid) / n_rows) < sparse_frac:
            imp_mean = global_mean - downshift * global_std
            imp_std = width * global_std
        else:
            imp_mean = valid.mean() - downshift * valid.std()
            imp_std = width * valid.std()
        result.loc[mask, col] = rng.normal(imp_mean, imp_std, int(mask.sum()))
    return result


def bottom10_impute(matrix_log2: pd.DataFrame) -> pd.DataFrame:
    """Replace NaN with global 10th-percentile of observed values."""
    all_values = matrix_log2.values[~np.isnan(matrix_log2.values)]
    p10 = np.percentile(all_values, 10)
    return matrix_log2.fillna(p10)


def halfmin_impute(matrix: np.ndarray) -> tuple[np.ndarray, float]:
    """Replace NaN with half the minimum observed value.

    Returns the imputed array and the imputation value (for provenance).
    """
    finite = matrix[np.isfinite(matrix)]
    impute_value = float(np.nanmin(finite)) / 2
    return np.where(np.isnan(matrix), impute_value, matrix), impute_value
