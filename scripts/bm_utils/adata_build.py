"""Assemble the multi-layer AnnData object."""

import anndata as ad
import numpy as np
import pandas as pd

from .impute import bottom10_impute, gaussian_impute
from .normalize import nbalfa_normalize


def build_adata(
    maxlfq_log2: pd.DataFrame,
    dlfq_log2: pd.DataFrame,
    sample_map: pd.DataFrame,
    protein_to_gene: dict,
    gauss_width: float = 0.3,
    gauss_downshift: float = 1.8,
    gauss_seed: int = 42,
    default_layer: str = "maxLFQ_gaussian",
    nbalfa_anchor: str = "NBALFA_ST",
) -> ad.AnnData:
    """Build a samples × proteins AnnData with intensity layers.

    Layers (8 total):
      maxLFQ_log2, maxLFQ_gaussian, maxLFQ_bottom10,
      maxLFQ_log2_nbnorm, maxLFQ_gaussian_nbnorm,
      directLFQ_log2, directLFQ_gaussian, directLFQ_bottom10.

    The `_nbnorm` layers subtract per-sample NbALFA log2 intensity (the anti-ALFA
    nanobody coating every well) from every protein, controlling for per-sample
    loading variation. Skipped if the anchor is not found in maxLFQ.

    .X is set to `default_layer`. var['in_directlfq'] flags proteins in directLFQ.
    obs is sample_map aligned to maxLFQ ∩ sample_map run intersection.
    """
    # Imputed versions of the raw maxLFQ + directLFQ matrices
    maxlfq_gaussian = gaussian_impute(maxlfq_log2, gauss_width, gauss_downshift, gauss_seed)
    maxlfq_bottom10 = bottom10_impute(maxlfq_log2)
    dlfq_gaussian = gaussian_impute(dlfq_log2, gauss_width, gauss_downshift, gauss_seed)
    dlfq_bottom10 = bottom10_impute(dlfq_log2)

    # NbALFA-normalized maxLFQ (subtract anchor BEFORE imputation, then Gaussian-impute)
    if nbalfa_anchor in maxlfq_log2.columns:
        maxlfq_log2_nbnorm = nbalfa_normalize(maxlfq_log2, nbalfa_anchor)
        maxlfq_gaussian_nbnorm = gaussian_impute(
            maxlfq_log2_nbnorm, gauss_width, gauss_downshift, gauss_seed
        )
    else:
        print(f"  WARNING: anchor '{nbalfa_anchor}' not in maxLFQ; skipping nbnorm layers")
        maxlfq_log2_nbnorm = None
        maxlfq_gaussian_nbnorm = None

    # Align samples and proteins
    valid_runs = sorted(set(maxlfq_log2.index) & set(sample_map["run"]))
    all_proteins = sorted(maxlfq_log2.columns)
    dlfq_proteins_set = set(dlfq_log2.columns)
    in_dlfq = [p in dlfq_proteins_set for p in all_proteins]

    def _align(df):
        return df.reindex(index=valid_runs, columns=all_proteins).values.astype(np.float32)

    layers = {
        "maxLFQ_log2": _align(maxlfq_log2),
        "maxLFQ_gaussian": _align(maxlfq_gaussian),
        "maxLFQ_bottom10": _align(maxlfq_bottom10),
        "directLFQ_log2": _align(dlfq_log2),
        "directLFQ_gaussian": _align(dlfq_gaussian),
        "directLFQ_bottom10": _align(dlfq_bottom10),
    }
    if maxlfq_log2_nbnorm is not None:
        layers["maxLFQ_log2_nbnorm"] = _align(maxlfq_log2_nbnorm)
        layers["maxLFQ_gaussian_nbnorm"] = _align(maxlfq_gaussian_nbnorm)

    obs = sample_map.set_index("run").reindex(valid_runs)
    obs.index.name = None

    var = pd.DataFrame(index=all_proteins)
    var["in_directlfq"] = in_dlfq
    var["gene"] = [protein_to_gene.get(p, "") for p in all_proteins]
    var.index.name = None

    adata = ad.AnnData(X=layers[default_layer].copy(), obs=obs, var=var, layers=layers)
    adata.uns["nbalfa_anchor"] = nbalfa_anchor
    return adata
