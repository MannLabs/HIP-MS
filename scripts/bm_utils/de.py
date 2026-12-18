"""Differential expression: eBayes + Welch's t-test."""

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from statsmodels.stats.multitest import multipletests


def _classify(df: pd.DataFrame, fdr_thr: float, lfc_thr: float) -> pd.DataFrame:
    df = df.copy()
    df["significant"] = (df["FDR"] < fdr_thr) & (df["log2FC"].abs() > lfc_thr)
    df["direction"] = "NS"
    df.loc[(df["FDR"] < fdr_thr) & (df["log2FC"] > lfc_thr), "direction"] = "Up"
    df.loc[(df["FDR"] < fdr_thr) & (df["log2FC"] < -lfc_thr), "direction"] = "Down"
    return df


# Minimum fraction of a contrast's target wells in which a protein must be
# quantified (finite value in the raw, un-imputed layer) for its eBayes / t-test
# result to count. Below this the test statistic rests mainly on imputed values:
# a protein never measured in any bait well can still come out "enriched" when
# its imputed bait values happen to fall above the background wells. Half of the
# wells mirrors the requirement of the Fisher detection test (``min_fraction``),
# so both tests follow one rule. Set to 0 to disable.
MIN_QUANTIFIED_FRACTION = 0.5
QUANT_LAYER = "directLFQ_log2"


def quantified_fraction(adata: ad.AnnData, target_mask: np.ndarray, layer: str = QUANT_LAYER) -> np.ndarray:
    """Fraction of the target wells with a finite value in ``layer``, per protein."""
    values = np.asarray(adata.layers[layer] if layer in adata.layers else adata.X, dtype=float)
    n_target = int(np.asarray(target_mask).sum())
    if n_target == 0:
        return np.zeros(values.shape[1])
    return np.isfinite(values[np.asarray(target_mask), :]).sum(axis=0) / n_target


def apply_quantification_rule(
    df: pd.DataFrame, frac: np.ndarray, min_fraction: float = MIN_QUANTIFIED_FRACTION
) -> pd.DataFrame:
    """Blank the test result (pvalue, FDR, significant, direction) of proteins quantified
    in fewer than ``min_fraction`` of the target wells. log2FC is kept so that fold-change
    panels still show the (imputation-driven) estimate; only the *call* is withdrawn."""
    if not min_fraction or min_fraction <= 0:
        return df
    df = df.copy()
    fail = np.asarray(frac) < min_fraction
    df.loc[fail, ["pvalue", "FDR"]] = np.nan
    if "significant" in df.columns:
        df.loc[fail, "significant"] = False
    if "direction" in df.columns:
        df.loc[fail, "direction"] = "NS"
    return df


def run_ebayes_de(
    adata: ad.AnnData,
    target_genes: list[str],
    fdr_threshold: float = 0.05,
    log2fc_threshold: float = 1.0,
    min_quantified_fraction: float = MIN_QUANTIFIED_FRACTION,
    quant_layer: str = QUANT_LAYER,
) -> dict[str, pd.DataFrame]:
    """Per-gene empirical Bayes DE (target = gene replicates, control = all others).

    Requires adata.X to be the layer used for testing (e.g., directLFQ_gaussian).
    Returns dict[gene] → DataFrame with columns log2FC, pvalue, FDR, significant, direction.
    Skips genes with fewer than 2 replicates. Results of proteins quantified in fewer
    than ``min_quantified_fraction`` of the target wells (raw ``quant_layer``) are
    blanked, see ``apply_quantification_rule``.
    """
    from alphapepttools.tl import diff_exp_ebayes

    results: dict[str, pd.DataFrame] = {}
    for gene in target_genes:
        mask = (adata.obs["gene"] == gene).values
        if mask.sum() < 2:
            continue
        adata.obs["de_group"] = "control"
        adata.obs.loc[mask, "de_group"] = "target"
        try:
            _, df = diff_exp_ebayes(
                adata, between_column="de_group", comparison=("target", "control")
            )
        except Exception as e:
            print(f"  ERROR {gene}: {e}")
            continue
        df = df.rename(columns={"log2fc": "log2FC", "p_value": "pvalue", "fdr": "FDR"})
        df = _classify(df, fdr_threshold, log2fc_threshold).reindex(adata.var_names)
        results[gene] = apply_quantification_rule(
            df, quantified_fraction(adata, mask, quant_layer), min_quantified_fraction
        )
    if "de_group" in adata.obs.columns:
        del adata.obs["de_group"]
    return results


def run_ttest_de(
    adata: ad.AnnData,
    target_genes: list[str],
    fdr_threshold: float = 0.05,
    log2fc_threshold: float = 1.0,
    min_quantified_fraction: float = MIN_QUANTIFIED_FRACTION,
    quant_layer: str = QUANT_LAYER,
) -> dict[str, pd.DataFrame]:
    """Per-gene Welch's t-test with BH FDR correction (same quantification rule as eBayes)."""
    X = np.array(adata.X, dtype=np.float64)
    n_proteins = X.shape[1]
    results: dict[str, pd.DataFrame] = {}
    for gene in target_genes:
        mask = (adata.obs["gene"] == gene).values
        if mask.sum() < 2:
            continue
        X_t, X_o = X[mask], X[~mask]
        log2fc = np.full(n_proteins, np.nan)
        pvals = np.full(n_proteins, np.nan)
        for j in range(n_proteins):
            tv = X_t[:, j][np.isfinite(X_t[:, j])]
            ov = X_o[:, j][np.isfinite(X_o[:, j])]
            if len(tv) >= 2 and len(ov) >= 2:
                log2fc[j] = tv.mean() - ov.mean()
                _, pvals[j] = scipy_stats.ttest_ind(tv, ov, equal_var=False)
        valid = np.isfinite(pvals)
        fdr = np.full(n_proteins, np.nan)
        if valid.any():
            _, fdr[valid], _, _ = multipletests(pvals[valid], method="fdr_bh")
        df = pd.DataFrame(
            {"log2FC": log2fc, "pvalue": pvals, "FDR": fdr}, index=adata.var_names
        )
        results[gene] = apply_quantification_rule(
            _classify(df, fdr_threshold, log2fc_threshold),
            quantified_fraction(adata, mask, quant_layer), min_quantified_fraction,
        )
    return results


def run_ebayes_matched(
    adata: ad.AnnData,
    contrasts: dict[str, dict[str, list]],
    fdr_threshold: float = 0.05,
    log2fc_threshold: float = 1.0,
    min_quantified_fraction: float = MIN_QUANTIFIED_FRACTION,
    quant_layer: str = QUANT_LAYER,
) -> dict[str, pd.DataFrame]:
    """Per-contrast eBayes DE where target and control samples are listed explicitly.

    Unlike `run_ebayes_de` (which uses gene = target vs all-other-samples), this
    helper accepts arbitrary contrasts whose target and control sample IDs are
    given per contrast. Use it when controls are matched (e.g., per-plate
    GFP-ALFA controls in the rapamycin time-course, drug-induced Rapa-vs-DMSO,
    or N-term-vs-C-term tag comparisons).

    `contrasts` is a dict mapping `contrast_key -> {"target": [sample_ids],
    "control": [sample_ids]}`. Sample IDs must be present in `adata.obs_names`.
    Requires adata.X to be the layer used for testing.

    Skips contrasts with fewer than 2 samples per arm. Results of proteins quantified
    in fewer than ``min_quantified_fraction`` of the target samples are blanked.
    Returns dict[contrast_key] -> DataFrame indexed by adata.var_names.
    """
    from alphapepttools.tl import diff_exp_ebayes

    results: dict[str, pd.DataFrame] = {}
    obs_index = adata.obs_names

    for key, spec in contrasts.items():
        target_ids = [s for s in spec["target"] if s in obs_index]
        control_ids = [s for s in spec["control"] if s in obs_index]
        if len(target_ids) < 2 or len(control_ids) < 2:
            continue

        # Subset to the samples involved in this contrast so the design matrix
        # only sees the two groups (no spillover from the rest of the screen).
        sub = adata[target_ids + control_ids].copy()
        sub.obs["de_group"] = (
            ["target"] * len(target_ids) + ["control"] * len(control_ids)
        )
        try:
            _, df = diff_exp_ebayes(
                sub, between_column="de_group", comparison=("target", "control")
            )
        except Exception as e:
            print(f"  ERROR {key}: {e}")
            continue
        df = df.rename(columns={"log2fc": "log2FC", "p_value": "pvalue", "fdr": "FDR"})
        df = _classify(df, fdr_threshold, log2fc_threshold)
        df = df.reindex(adata.var_names)
        tmask = adata.obs_names.isin(target_ids)
        results[key] = apply_quantification_rule(
            df, quantified_fraction(adata, tmask, quant_layer), min_quantified_fraction
        )
    return results


def build_de_varm(
    results_dict: dict[str, pd.DataFrame], protein_index: pd.Index
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert per-gene DE result dict to (proteins × genes) matrices.

    Returns (gene_ids, log2FC, raw_pvalue, FDR, significant) — all matrices have
    shape (n_proteins, n_genes); the raw_pvalue matrix is included so downstream
    code (e.g. π-score calculations in figure 3) can use uncorrected p-values
    instead of FDR.
    """
    gene_ids = sorted(results_dict.keys())
    n_p, n_g = len(protein_index), len(gene_ids)
    lfc = np.full((n_p, n_g), np.nan, dtype=np.float32)
    pvalue = np.full((n_p, n_g), np.nan, dtype=np.float32)
    fdr = np.full((n_p, n_g), np.nan, dtype=np.float32)
    sig = np.zeros((n_p, n_g), dtype=bool)
    for j, gene in enumerate(gene_ids):
        df = results_dict[gene].reindex(protein_index)
        lfc[:, j] = df["log2FC"].values
        pvalue[:, j] = df["pvalue"].values
        fdr[:, j] = df["FDR"].values
        sig[:, j] = df["significant"].fillna(False).values
    return gene_ids, lfc, pvalue, fdr, sig


def write_de_summary(
    ebayes_results: dict[str, pd.DataFrame],
    adata: ad.AnnData,
    out_csv: Path,
    gene_to_protein: dict | None = None,
) -> None:
    """Write per-gene DE summary CSV (counts + bait self-detection)."""
    rows = []
    for gene, df in ebayes_results.items():
        n_reps = int((adata.obs["gene"] == gene).sum())
        n_up = int((df["direction"] == "Up").sum())
        n_dn = int((df["direction"] == "Down").sum())
        row = {
            "gene": gene,
            "n_replicates": n_reps,
            "n_enriched": n_up,
            "n_depleted": n_dn,
            "n_significant": n_up + n_dn,
        }
        if gene_to_protein:
            protein = gene_to_protein.get(gene)
            if protein and protein in df.index:
                row["bait_detected"] = True
                row["bait_log2FC"] = float(df.loc[protein, "log2FC"])
                row["bait_FDR"] = float(df.loc[protein, "FDR"])
                row["bait_enriched"] = bool(df.loc[protein, "direction"] == "Up")
            else:
                row["bait_detected"] = False
                row["bait_log2FC"] = np.nan
                row["bait_FDR"] = np.nan
                row["bait_enriched"] = False
        rows.append(row)
    pd.DataFrame(rows).sort_values("gene").to_csv(out_csv, index=False)


def fisher_detection_test(
    adata,
    target_genes: list[str],
    layer: str = "directLFQ_log2",
    fdr_threshold: float = 0.05,
    min_detected: int = 2,
    min_fraction: float = 0.5,
):
    """One-sided Fisher exact test on DETECTION, per bait x protein.

    Complements the eBayes test rather than replacing it. eBayes asks "is this
    protein more abundant in the bait wells?", which for a protein never observed
    in any control well can only be answered by inventing the control values --
    circular however it is done. This asks "is it detected more often in the bait
    wells?", which the observed data answers directly, with no imputation.

    2x2 table per protein: (detected / not detected) x (bait wells / control wells),
    evaluated as a hypergeometric survival function and BH-corrected within bait.

    A protein is called only if it also clears `min_detected` bait wells and is seen
    in at least `min_fraction` of them, so a single stray identification cannot pass.

    Returns dict[bait] -> DataFrame indexed like ``adata.var_names`` with columns
    n_detected_target, n_detected_control, pvalue, FDR, significant.

    LIMITATION worth stating in Methods: the smallest reachable p is set by replicate
    count. With 4 replicates p_min = 7.4e-9; with 3, 4.4e-7; with 2, 3.5e-5, which
    cannot reach significance after correction. Two-replicate baits therefore miss
    on/off interactors no matter how clean the detection pattern.
    """
    import numpy as np
    import pandas as pd
    from scipy.stats import hypergeom
    from statsmodels.stats.multitest import multipletests

    values = np.asarray(
        adata.layers[layer] if layer in adata.layers else adata.X, dtype=float
    )
    detected = np.isfinite(values)
    n_samples = detected.shape[0]
    n_detected_total = detected.sum(axis=0)

    results: dict[str, pd.DataFrame] = {}
    for gene in target_genes:
        mask = (adata.obs["gene"] == gene).values
        n_target = int(mask.sum())
        if n_target < 2:
            continue
        k = detected[mask, :].sum(axis=0)
        # P(X >= k) for X ~ Hypergeom(n_samples, n_detected_total, n_target)
        pvalue = hypergeom.sf(k - 1, n_samples, n_detected_total, n_target)
        pvalue = np.clip(np.where(n_detected_total > 0, pvalue, 1.0), 0.0, 1.0)
        fdr = multipletests(pvalue, method="fdr_bh")[1]
        results[gene] = pd.DataFrame(
            {
                "n_detected_target": k,
                "n_detected_control": n_detected_total - k,
                "pvalue": pvalue,
                "FDR": fdr,
                "significant": (fdr < fdr_threshold)
                & (k >= min_detected)
                & (k / n_target >= min_fraction),
            },
            index=adata.var_names,
        )
    return results
