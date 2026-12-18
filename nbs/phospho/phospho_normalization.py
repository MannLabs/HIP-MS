import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re # regular expression module: needed for pattern matching with regular expressions (e.g. to find phosphorylation sites in the sequences)
from collections import Counter
from scipy import stats
# from scipy.stats import ttest_ind # not needed as stats module is imported as a whole
from statsmodels.stats.multitest import multipletests # for FDR correction
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Use class to group all related methods/functions for PhosphoProteomics DA (differential analysis) together (like a toolbox)
# The class can store data that persists between method calls, so you don't have to keep passing the same dataframes around
# The analysis can be run step-by-step while keeping track of the progress
class PhosphoProteomicsNORM:
    # Initialize empty storage containers for your data
    def __init__(self):
        self.sample_info = None # stores the metadata about samples/conditions
        self.data = None # stores the dataframe with experimental results
        # self refers to the specific instance of the class (e.g. the sample_info that belongs to this specific analysis)
        
    def aggregate_whole_proteome_df_to_protein_level(self, df, sample_info):
        """
        aggregate whole proteome df to protein level for normalization of phosphosite intensities:
        - columns: samples (R.FileName) with intensity values in EG.TotalQuantity (Settings)
        - rows/index: PG.ProteinGroups
        - perform log2 on intensity values
        - rename column headers from long sample names to shorter Condition_Rep values

        Parameters:
        df: DataFrame (imported Spectronaut report.tsv) with precursors of all identified peptides (phosphorylated and not) in rows and several columns with Spectronaut analysis results (e.g. PG.ProteinGroups, R.FileName, EG.TotalQuantity (Settings))
        sample_columns: list of sample column names
        sample_info: dataframe with the columns Sample (short), Sample_Name (long), Condition, Replicate, Treatment, Status, Condition_Rep (also required for QC analysis)

        Returns:
        protein_abundance_renamed: df with PG.ProteinGroups (e.g. "Q9Y6X3") as index, samples with short 'Condition_Rep' values and protein intensities (summed over all peptides per protein) in cells
        """
            
        protein_abundance = pd.pivot_table(
            df, 
            index="PG.ProteinGroups", 
            columns="R.FileName",
            values="EG.TotalQuantity (Settings)", 
            aggfunc="sum"  # Sum all precursors from the same protein
        ).rename_axis(None, axis=1)
            # .rename_axis(None, axis=0) removes the index name (PG.ProteinGroups);
            # .rename_axis(None, axis=1) removes the column name (R.FileName).

        print(f"Proteins quantified: {len(protein_abundance)}")

        # Logarithmise EG.TotalQuantity (Settings) values
        protein_abundance = np.log2(protein_abundance)

        # Change column headers from long sample names to shorter 'Condition_Rep' values created in sample_info:
        name_mapping = dict(zip(sample_info['Sample_Name'], sample_info['Condition_Rep'])) # Create mapping from long names to short names

        # Rename columns in your dataframe to 'Condition_Rep' values (Change long 'R.FileName' to e.g. "EGF+_Rep1")
        self.protein_abundance_renamed = protein_abundance.rename(columns=name_mapping)

        return self.protein_abundance_renamed
    


    def normalize_phosphosite_intensities_with_filtering(self, phospho_sites, protein_abundance, min_protein_intensity=1):
        """
        Normalize phosphosite intensities with filtering out of low protein intensities (turning them into NaN)
        
        Parameters:
        -----------
        phospho_sites: sample_data_renamed df = restructured and renamed df after phosphosite collapse 
            with PTM_Collapse_key as index and samples with short 'Condition_Rep' names in columns and log2 phosphosite intensities in cells (also required for differential analysis)
        protein_abundance: whole proteome df aggregated to protein level 
            with PG.ProteinGroups (e.g. "Q9Y6X3") as index, samples with short 'Condition_Rep' values as columns and protein intensities (summed over all peptides per protein) in cells
            get with function: aggregate_whole_proteome_df_to_protein_level()
        sample_cols
        min_protein_intensity : Minimum log2 protein intensity threshold (default=1, i.e., intensity > 2)

        Returns:
        -----------
        2 dataframes:
        normalized_data_filtered: PTM_Collapse_key as first column, followed by sample columns for phosphosites ("_phospho"), proteins ("_protein"), and normalized phosphosite intensities ("_normalized")
            -> needed for plotting intensity distributions before and after normalization for a quality check
        normalized_filtered_final: PTM_Collapse_key as index, samples_normalized in columns, normalized intensity values in cells
            -> needed for differential analysis
        """
        
        ### 0. Check and align sample columns between phospho and protein datasets ###
        # Get sample columns from both datasets (excluding metadata), e.g. "EGF+_Rep1"
        phospho_sample_cols = [col for col in phospho_sites.columns if col not in ['PTM_Collapse_key']]
        protein_sample_cols = [col for col in protein_abundance.columns if col != 'PG.ProteinGroups']
        
        # Find common samples
        common_samples = list(set(phospho_sample_cols) & set(protein_sample_cols))
        common_samples.sort()  # Keep consistent order
        
        # Find samples only in phospho
        phospho_only = list(set(phospho_sample_cols) - set(protein_sample_cols))
        
        # Find samples only in protein
        protein_only = list(set(protein_sample_cols) - set(common_samples))
        
        # Report differences
        print("=" * 60)
        print("SAMPLE COLUMN ALIGNMENT CHECK")
        print("=" * 60)
        print(f"Phospho samples: {len(phospho_sample_cols)}")
        print(f"Protein samples: {len(protein_sample_cols)}")
        print(f"Common samples: {len(common_samples)}")
        
        if phospho_only:
            print(f"\n⚠ Samples only in phospho data (will be removed): {phospho_only}")
        if protein_only:
            print(f"\n⚠ Samples only in protein data (will be removed): {protein_only}")
        
        if not common_samples:
            raise ValueError("No common sample columns found between phospho and protein datasets!")
        
        print(f"\n✓ Using {len(common_samples)} common samples for normalization:")
        print(f"  {', '.join(common_samples)}")
        print("=" * 60 + "\n")
        
        # Filter both datasets to keep only common samples
        phospho_sites = phospho_sites[['PTM_Collapse_key'] + common_samples].copy() if 'PTM_Collapse_key' in phospho_sites.columns else phospho_sites[common_samples].copy()
        protein_abundance = protein_abundance[common_samples + ['PG.Genes']].copy() if 'PG.Genes' in protein_abundance.columns else protein_abundance[common_samples].copy()
        
        # Use filtered sample columns for rest of function
        sample_cols = common_samples


        ### 1. Prepare phospho_sites df ###
        # Reset index to make PTM_Collapse_key a column
        phospho_sites = phospho_sites.reset_index()

        # Extract the protein group (before the ~) from PTM_Collapse_key
            # Your PTM_Collapse_key format: "Q9Y6Y8~SEC23IP_S138_M1" (= "ProteinID~GeneID_Phosphosite_multiplicity")
        phospho_sites['Protein_group'] = phospho_sites['PTM_Collapse_key'].str.split('~').str[0]
        
        
        ### 2. Match phospho_sites df to protein_abundance df ###
        protein_abundance_reset = protein_abundance.reset_index() # Reset index on protein_abundance to make PG.ProteinGroups a column

        # Merge phosphosites df with protein abundance df:
        phospho_with_protein = phospho_sites.merge(
            protein_abundance_reset,
            left_on='Protein_group', # left: phosphosite df
            right_on='PG.ProteinGroups', # right: protein_abundance df
            how='left',
            suffixes=('_phospho', '_protein')
        )

        # Check matching success
        matched = phospho_with_protein['PG.ProteinGroups'].notna().sum() # phosphosites where no proteins could be identified got a NaN
        total = len(phospho_with_protein)
        print(f"\nPhosphosites matched to proteins: {matched}/{total} ({100*matched/total:.1f}%)")

        
        ### 3. Filter out proteins with insufficient quantification before normalization ###

        for sample_col in sample_cols:
            protein_col = f'{sample_col}_protein' # attach "_protein" to protein sample cols -> e.g. "EGF+_Rep1_protein"
                
            # Mark rows where protein intensity is too low
            low_protein = phospho_with_protein[protein_col] < min_protein_intensity # minimal protein intensity that is not filtered out, set as function parameter
                
            print(f"{sample_col}: {low_protein.sum()} sites with low protein intensity (< {min_protein_intensity})")
                
            # Set values < min_protein_intensity to NaN instead of calculating (avoids dividing by zero/inf during normalization)
            phospho_with_protein.loc[low_protein, protein_col] = np.nan


        ### 4. log2 Normalization of phosphosite intensities with protein intensities to get phosphosite stoichiometries (=percentage of phosphorylated protein in total protein
        normalized_data = phospho_with_protein.copy()

        for sample_col in sample_cols:
            # Determine actual column names after merge (may have suffixes)
            if f'{sample_col}_phospho' in normalized_data.columns:
                phospho_col = f'{sample_col}_phospho'
                protein_col = f'{sample_col}_protein'
            else:
                # No suffix means the column name is unchanged
                phospho_col = sample_col
                protein_col = sample_col if f'{sample_col}_protein' not in normalized_data.columns else f'{sample_col}_protein'
            
            # Log2 normalization: subtract 
            # Normalized = log2(phosphosite) - log2(protein) = log2(phosphosite / protein)
            normalized_data[f'{sample_col}_normalized'] = (
                normalized_data[phospho_col] - normalized_data[protein_col]
            )

        print("Normalization complete!") 
        # Negative normalized value = phosphorylation stoichiometry is less than 100% -> biologically expected as only a small fraction of the total protein pool is phosphorylated at any given time

        
        ### 5. Filtering
        # Clean-up and filter to keep only phosphosites where protein was quantified
        self.normalized_data_filtered = normalized_data[
            normalized_data[f'{sample_cols[0]}_protein'].notna()
        ].copy()
            # normalized_data_filtered can be used for quality check to plot intensity distributions of phosphosites, proteins and normalized phosphosites

        print(f"\nPhosphosites after filtering: {len(self.normalized_data_filtered)}")
        print(f"Phosphosites removed (no protein data): {len(normalized_data) - len(self.normalized_data_filtered)}")

        # Get normalized columns
        normalized_cols = [f'{col}_normalized' for col in sample_cols]

        # Create a clean output with just the key columns for differential analysis
        output_cols = (['PTM_Collapse_key'] + normalized_cols)

        self.normalized_filtered_final = self.normalized_data_filtered[
            [col for col in output_cols if col in self.normalized_data_filtered.columns]
        ].set_index('PTM_Collapse_key') # set column "PTM_Collapse_key as index to have the same df format as unnormalized phosphosites to use for differential analysis"
            # normalized_filtered can be used for differential analysis
        
        return self.normalized_data_filtered, self.normalized_filtered_final


    def plot_intensity_distributions_all_samples(self, normalized_data_filtered, condition_name):
        """
        Generates intensity distribution plots for QC check
        Combines all samples/intensities over all samples
        
        Parameters
        ----------
        normalized_data_filtered: PTM_Collapse_key as first column, followed by sample columns for phosphosites ("_phospho"), proteins ("_protein"), and normalized phosphosite intensities ("_normalized")
            -> output from normalize_phosphosite_intensities_with_filtering() function
        condition_name: string, e.g. "EGF+" or "294/control"
        
        Returns
        -------
        fig, ax or axes : matplotlib Figure and Axes
        """

        # Check distribution of normalized values - combine all samples for an overview plot
        normalized_cols = [col for col in normalized_data_filtered.columns if 'normalized' in col]

        # Get corresponding phospho and protein columns
        phospho_cols = [col.replace('_normalized', '_phospho') for col in normalized_cols]
        protein_cols = [col.replace('_normalized', '_protein') for col in normalized_cols]

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Combine all samples into single arrays
        all_phospho = normalized_data_filtered[phospho_cols].values.flatten()
        all_protein = normalized_data_filtered[protein_cols].values.flatten()
        all_normalized = normalized_data_filtered[normalized_cols].values.flatten()

        # Remove NaN values
        all_phospho = all_phospho[~np.isnan(all_phospho)]
        all_protein = all_protein[~np.isnan(all_protein)]
        all_normalized = all_normalized[~np.isnan(all_normalized)]

        # Calculate medians
        phospho_median = np.median(all_phospho)
        protein_median = np.median(all_protein)
        normalized_median = np.median(all_normalized)
        normalized_median_pct = 2 ** normalized_median * 100

        # 1. Raw phospho distribution (all samples)
        axes[0, 0].hist(all_phospho, bins=50, alpha=0.7)
        axes[0, 0].set_xlabel('Log2 Phosphosite Intensity')
        axes[0, 0].set_title(f'Phosphosite Intensities (All {len(phospho_cols)} Samples)')
        axes[0, 0].axvline(phospho_median, color='red', linestyle='--', label=f'Median = {phospho_median:.2f}')
        axes[0, 0].legend()

        # 2. Protein distribution (all samples)
        axes[0, 1].hist(all_protein, bins=50, alpha=0.7, color='green')
        axes[0, 1].set_xlabel('Log2 Protein Intensity')
        axes[0, 1].set_title(f'Protein Abundances (All {len(protein_cols)} Samples)')
        axes[0, 1].axvline(protein_median, color='red', linestyle='--', label=f'Median = {protein_median:.2f}')
        axes[0, 1].legend()

        # 3. Normalized distribution (all samples)
        axes[1, 0].hist(all_normalized, bins=50, alpha=0.7, color='orange')
        axes[1, 0].set_xlabel('Log2 (Phospho/Protein)')
        axes[1, 0].set_title(f'Normalized Phosphosite Intensities (All {len(normalized_cols)} Samples)')
        axes[1, 0].axvline(normalized_median, color='red', linestyle='--', label=f'Median = {normalized_median:.2f} or {normalized_median_pct:.2f} %')
        axes[1, 0].axvline(0, color='black', linestyle=':', label='100% stoichiometry', alpha=0.5)
        axes[1, 0].legend()

        # 4. Stoichiometry in linear space (%)
        all_stoichiometry_pct = (2 ** all_normalized) * 100
        stoichiometry_median = np.median(all_stoichiometry_pct)

        axes[1, 1].hist(all_stoichiometry_pct, bins=50, alpha=0.7, color='purple', range=(0, 100))
        axes[1, 1].set_xlabel('Phosphorylation Stoichiometry (%)')
        axes[1, 1].set_title(f'Stoichiometry (All {len(normalized_cols)} Samples)')
        axes[1, 1].set_xlim(0, 100) 
        axes[1, 1].axvline(stoichiometry_median, color='red', linestyle='--', label=f'Median = {stoichiometry_median:.2f}%')
        axes[1, 1].legend()

        fig.suptitle(f'{condition_name}: Intensity and stoichiometry distributions before and after normalization for all samples combined', fontsize=16, y=0.98)
        plt.tight_layout()
        plt.show()

        # Print summary statistics
        print("Summary of normalized values (log2 scale) - ALL SAMPLES:")
        print(f"  Count: {len(all_normalized)}")
        print(f"  Mean: {np.mean(all_normalized):.2f}")
        print(f"  Median: {normalized_median:.2f}")
        print(f"  Std: {np.std(all_normalized):.2f}")
        print(f"  Min: {np.min(all_normalized):.2f}")
        print(f"  Max: {np.max(all_normalized):.2f}")

        print("\nSummary of stoichiometry (% of protein phosphorylated) - ALL SAMPLES:")
        print(f"  Count: {len(all_stoichiometry_pct)}")
        print(f"  Mean: {np.mean(all_stoichiometry_pct):.2f}%")
        print(f"  Median: {stoichiometry_median:.2f}%")
        print(f"  Std: {np.std(all_stoichiometry_pct):.2f}%")

        print(f"\nNumber of samples included: {len(normalized_cols)}")

    

    def plot_normalized_distribution_all_samples_separately(self, normalized_data_filtered, condition_name):
        # Check normalized distribution for all samples separately
        normalized_cols = [col for col in normalized_data_filtered.columns if 'normalized' in col]
        n_samples = len(normalized_cols)

        # Create subplots for each sample
        fig, axes = plt.subplots(2, (n_samples + 1) // 2, figsize=(5 * ((n_samples + 1) // 2), 8))
        axes = axes.flatten()

        for i, norm_col in enumerate(normalized_cols):
            data = normalized_data_filtered[norm_col].dropna()
            median_val = data.median()
            median_val_pct = 2 ** median_val * 100
            
            axes[i].hist(data, bins=50, alpha=0.7, color='orange')
            axes[i].set_xlabel('Log2 (Phospho/Protein)')
            axes[i].set_title(f'{norm_col}\nMedian = {median_val:.2f} or {median_val_pct:.2f} %')
            axes[i].axvline(median_val, color='red', linestyle='--')
            axes[i].axvline(0, color='black', linestyle=':', alpha=0.5)

        # Hide unused subplots
        for i in range(n_samples, len(axes)):
            axes[i].axis('off')

        fig.suptitle(f'{condition_name}: Normalized Intensity Distributions for all Samples separately', fontsize=16, y=0.98)
        plt.tight_layout()
        plt.show()
