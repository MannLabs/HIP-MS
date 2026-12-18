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
class PhosphoProteomicsDA:
    # Initialize empty storage containers for your data
    def __init__(self):
        self.sample_info = None # stores the metadata about samples/conditions
        self.data = None # stores the dataframe with experimental results
        # self refers to the specific instance of the class (e.g. the sample_info that belongs to this specific analysis)


    def perform_differential_analysis(self, sample_data_renamed, sample_info, 
                                    control_condition, treatment_condition,
                                    min_valid_samples=2, log2fc_threshold=0.5, 
                                    pvalue_threshold=0.05):
        """
        Perform differential analysis between two conditions
        
        Parameters:
        sample_data_renamed: DataFrame with phosphosites as rows, samples as columns, PTM_Collapse-key as index
        sample_info: Sample metadata with Condition_Rep and Condition columns
        control_condition: Name of control condition (e.g., 'EGF-')
        treatment_condition: Name of treatment condition (e.g., 'EGF+')
        min_valid_samples: Minimum number of valid values required per condition
        log2fc_threshold: Log2 fold change threshold for significance
        pvalue_threshold: P-value threshold for significance
        
        Returns:
        DataFrame with differential analysis results
        """
        
        # Get sample names for each condition, split in control (-) and treatment (+)
        control_samples = sample_info[sample_info['Condition'] == control_condition]['Condition_Rep'].tolist() # e.g. ['EGF-_Rep1', 'EGF-_Rep2', 'EGF-_Rep3', 'EGF-_Rep4']
        treatment_samples = sample_info[sample_info['Condition'] == treatment_condition]['Condition_Rep'].tolist() # e.g. ['EGF+_Rep1', 'EGF+_Rep2', 'EGF+_Rep3', 'EGF+_Rep4']
        
        print(f"\nControl ({control_condition}): {len(control_samples)} samples")
        print(f"Treatment ({treatment_condition}): {len(treatment_samples)} samples")
        
        # Initialize results list
        results = []
        
        # Analyze each phosphosite
        for phosphosite_key in sample_data_renamed.index:
            # Get values for control and treatment
            control_values = sample_data_renamed.loc[phosphosite_key, control_samples].dropna()
            treatment_values = sample_data_renamed.loc[phosphosite_key, treatment_samples].dropna()
            
            # Check if we have enough valid values
            if len(control_values) < min_valid_samples or len(treatment_values) < min_valid_samples:
                continue
            
            # Calculate means and fold change
            control_mean = control_values.mean()
            treatment_mean = treatment_values.mean()
            log2fc = treatment_mean - control_mean
            
            # Calculate standard deviations
            control_std = control_values.std()
            treatment_std = treatment_values.std()
            
            # Perform Two-sample t-test (assumes normal distribution)
            statistic, pvalue = stats.ttest_ind(treatment_values, control_values)
            
            # Store results
            results.append({
                'PTM_Collapse_key': phosphosite_key,
                'Control_Mean': control_mean,
                'Treatment_Mean': treatment_mean,
                'Log2FC': log2fc, 
                'Control_Std': control_std,
                'Treatment_Std': treatment_std,
                'Control_Count': len(control_values),
                'Treatment_Count': len(treatment_values),
                'P_value': pvalue,
                'Statistic': statistic
            })
        
        # Convert to DataFrame
        results_df_da = pd.DataFrame(results)
        

        # Multiple testing correction
        valid_pvalues = ~results_df_da['P_value'].isna()
        if valid_pvalues.sum() > 0: # if we have more than 0 p-values
            _, p_adjusted, _, _ = multipletests(
                results_df_da.loc[valid_pvalues, 'P_value'], # returns the non-missing values in the p-value column of results_df
                method='fdr_bh' # Benjamini-Hochberg FDR method
            )
            results_df_da.loc[valid_pvalues, 'P_adj'] = p_adjusted # Add corrected p-values back to dataframe
            results_df_da.loc[~valid_pvalues, 'P_adj'] = 1.0 # it avoids leaving NaN, which could break filtering, sorting, or plotting

        # Add significance categories
        results_df_da['Significance'] = 'Not Significant'
        
        # Define significant phosphosites
        significant_mask = (
            (results_df_da['P_adj'] < pvalue_threshold) & # pvalue_threshold=0.05
            (abs(results_df_da['Log2FC']) >= log2fc_threshold) # log2fc_threshold=0.5
        )
        
        upregulated_mask = significant_mask & (results_df_da['Log2FC'] > 0)
        downregulated_mask = significant_mask & (results_df_da['Log2FC'] < 0)
        
        results_df_da.loc[upregulated_mask, 'Significance'] = 'Upregulated'
        results_df_da.loc[downregulated_mask, 'Significance'] = 'Downregulated'
        
        # Sort by significance
        self.results_df_da = results_df_da.sort_values('P_adj')
        
        print(f"Differential Analysis Results:")
        print(f"Total phosphosites analyzed: {len(results_df_da)}")
        print(f"Upregulated: {sum(results_df_da['Significance'] == 'Upregulated')}")
        print(f"Downregulated: {sum(results_df_da['Significance'] == 'Downregulated')}")
        print(f"Not significant: {sum(results_df_da['Significance'] == 'Not Significant')}")
        
        return self.results_df_da
    

    def perform_differential_analysis_rawp(self, sample_data_renamed, sample_info, 
                                    control_condition, treatment_condition,
                                    min_valid_samples=2, log2fc_threshold=1.0, 
                                    pvalue_threshold=0.05):
        """
        Perform differential analysis between two conditions without multiple testing correction (use raw p-values!)
        
        Parameters:
        sample_data_renamed: DataFrame with phosphosites as rows, samples as columns, PTM_Collapse-key as index
        sample_info: Sample metadata with Condition_Rep and Condition columns
        control_condition: Name of control condition (e.g., 'EGF-')
        treatment_condition: Name of treatment condition (e.g., 'EGF+')
        min_valid_samples: Minimum number of valid values required per condition
        log2fc_threshold: Log2 fold change threshold for significance
        pvalue_threshold: P-value threshold for significance
        
        Returns:
        DataFrame with differential analysis results
        """
        
        # Get sample names for each condition, split in control (-) and treatment (+)
        control_samples = sample_info[sample_info['Condition'] == control_condition]['Condition_Rep'].tolist() # e.g. ['EGF-_Rep1', 'EGF-_Rep2', 'EGF-_Rep3', 'EGF-_Rep4']
        treatment_samples = sample_info[sample_info['Condition'] == treatment_condition]['Condition_Rep'].tolist() # e.g. ['EGF+_Rep1', 'EGF+_Rep2', 'EGF+_Rep3', 'EGF+_Rep4']
        
        print(f"\nControl ({control_condition}): {len(control_samples)} samples")
        print(f"Treatment ({treatment_condition}): {len(treatment_samples)} samples")
        
        # Initialize results list
        results = []
        
        # Analyze each phosphosite
        for phosphosite_key in sample_data_renamed.index:
            # Get values for control and treatment
            control_values = sample_data_renamed.loc[phosphosite_key, control_samples].dropna()
            treatment_values = sample_data_renamed.loc[phosphosite_key, treatment_samples].dropna()
            
            # Check if we have enough valid values
            if len(control_values) < min_valid_samples or len(treatment_values) < min_valid_samples:
                continue
            
            # Calculate means and fold change
            control_mean = control_values.mean()
            treatment_mean = treatment_values.mean()
            log2fc = treatment_mean - control_mean
            
            # Calculate standard deviations
            control_std = control_values.std()
            treatment_std = treatment_values.std()
            
            # Perform Two-sample t-test (assumes normal distribution)
            statistic, pvalue = stats.ttest_ind(treatment_values, control_values, 
                                        equal_var=False, nan_policy='omit')
            
            # Store results
            results.append({
                'PTM_Collapse_key': phosphosite_key,
                'Control_Mean': control_mean,
                'Treatment_Mean': treatment_mean,
                'Log2FC': log2fc,
                'Control_Std': control_std,
                'Treatment_Std': treatment_std,
                'Control_Count': len(control_values),
                'Treatment_Count': len(treatment_values),
                'P_value': pvalue,
                'Statistic': statistic
            })
        
        # Convert to DataFrame
        results_df_da = pd.DataFrame(results)
        

        # Multiple testing correction
        valid_pvalues = ~results_df_da['P_value'].isna()
        if valid_pvalues.sum() > 0:
            corrected_pvalues = np.full(len(results_df_da), np.nan)
            corrected_pvalues[valid_pvalues] = multipletests(
                results_df_da.loc[valid_pvalues, 'P_value'], 
                method='fdr_bh'
            )[1]  # Benjamini-Hochberg FDR
            results_df_da['P_adj'] = corrected_pvalues
        else:
            results_df_da['P_adj'] = np.nan
        

        # Add significance categories
        results_df_da['Significance'] = 'Not Significant'
        
        # Define significant phosphosites
        significant_mask = (
            (results_df_da['P_value'] < pvalue_threshold) & # pvalue_threshold=0.05
            (abs(results_df_da['Log2FC']) >= log2fc_threshold) # log2fc_threshold=1.0
        )
        
        upregulated_mask = significant_mask & (results_df_da['Log2FC'] > 0)
        downregulated_mask = significant_mask & (results_df_da['Log2FC'] < 0)
        
        results_df_da.loc[upregulated_mask, 'Significance'] = 'Upregulated'
        results_df_da.loc[downregulated_mask, 'Significance'] = 'Downregulated'
        
        # Sort by significance
        self.results_df_da = results_df_da.sort_values('P_value')
        
        print(f"Differential Analysis Results:")
        print(f"Total phosphosites analyzed: {len(results_df_da)}")
        print(f"Upregulated: {sum(results_df_da['Significance'] == 'Upregulated')}")
        print(f"Downregulated: {sum(results_df_da['Significance'] == 'Downregulated')}")
        print(f"Not significant: {sum(results_df_da['Significance'] == 'Not Significant')}")
        
        return self.results_df_da
    

    def create_volcano_plot(self, results_df_da, log2fc_threshold=1.0, pvalue_threshold=0.05, 
                        title="Volcano Plot", figsize=(10, 8)):
        """
        Create a volcano plot for differential analysis results
        """

        # Calculate -log10(p-value)
        results_df_da['-log10_p_adj'] = -np.log10(results_df_da['P_adj'].replace(0, 1e-300)) # Creates new column '-log10_p_adj' where this info is stored
            
        # Create the plot
        fig, ax = plt.subplots(figsize=figsize)
            
        # Define colors for different categories
        colors = {
            'Upregulated': '#4ECDC4',
            'Downregulated': '#FF6B6B', 
            'Not Significant': '#95A5A6'
        }
            
        # Plot each category
        for category in ['Not Significant', 'Downregulated', 'Upregulated']:
            mask = results_df_da['Significance'] == category
            if mask.sum() > 0: # mask.sum() counts/sums phosphosites in each category
                ax.scatter(results_df_da.loc[mask, 'Log2FC'], 
                        results_df_da.loc[mask, '-log10_p_adj'],
                        c=colors[category], alpha=0.6, s=20, label=f'{category} (n={mask.sum()})')
            
        # Add significance thresholds
        ax.axhline(y=-np.log10(pvalue_threshold), color='gray', linestyle='--', alpha=0.7)
        ax.axvline(x=log2fc_threshold, color='gray', linestyle='--', alpha=0.7)
        ax.axvline(x=-log2fc_threshold, color='gray', linestyle='--', alpha=0.7)
            
        # Formatting
        ax.set_xlabel('Log2 Fold Change')
        ax.set_ylabel('-Log10 Adjusted P-value')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
            
        # Add text annotations for thresholds
        ax.text(log2fc_threshold + 0.1, ax.get_ylim()[1] * 0.05, 
                f'Log2FC ≥ {log2fc_threshold:.1f}', rotation=90, va='bottom')
        ax.text(-log2fc_threshold - 0.5, ax.get_ylim()[1] * 0.05, 
                f'Log2FC ≤ -{log2fc_threshold:.1f}', rotation=90, va='bottom')
        ax.text(ax.get_xlim()[0] * 0.5, -np.log10(pvalue_threshold) - 0.15, 
                f'p-adj < {pvalue_threshold}', ha='right')

        plt.tight_layout()
        return fig, ax
    

    def create_volcano_plot_rawp(self, results_df_da, log2fc_threshold=1.0, pvalue_threshold=0.05, 
                        title="Volcano Plot", figsize=(10, 8)):
        """
        Create a volcano plot for differential analysis results
        """

        # Calculate -log10(p-value)
        results_df_da['-log10_raw_p'] = -np.log10(results_df_da['P_value'].replace(0, 1e-300)) # Creates new column '-log10_raw_p' where this info is stored
            
        # Create the plot
        fig, ax = plt.subplots(figsize=figsize)
            
        # Define colors for different categories
        colors = {
            'Upregulated': '#4ECDC4',
            'Downregulated': '#FF6B6B', 
            'Not Significant': '#95A5A6'
        }
            
        # Plot each category
        for category in ['Not Significant', 'Downregulated', 'Upregulated']:
            mask = results_df_da['Significance'] == category
            if mask.sum() > 0: # mask.sum() counts/sums phosphosites in each category
                ax.scatter(results_df_da.loc[mask, 'Log2FC'], 
                        results_df_da.loc[mask, '-log10_raw_p'],
                        c=colors[category], alpha=0.6, s=20, label=f'{category} (n={mask.sum()})')
            
        # Add significance thresholds
        ax.axhline(y=-np.log10(pvalue_threshold), color='gray', linestyle='--', alpha=0.7)
        ax.axvline(x=log2fc_threshold, color='gray', linestyle='--', alpha=0.7)
        ax.axvline(x=-log2fc_threshold, color='gray', linestyle='--', alpha=0.7)
            
        # Formatting
        ax.set_xlabel('Log2 Fold Change')
        ax.set_ylabel('-Log10 Raw P-value')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
            
        # Add text annotations for thresholds
        ax.text(log2fc_threshold + 0.1, ax.get_ylim()[1] * 0.05, 
                f'FC ≥ {2**log2fc_threshold:.1f}', rotation=90, va='bottom')
        ax.text(-log2fc_threshold - 0.1, ax.get_ylim()[1] * 0.05, 
                f'FC ≤ {1/(2**log2fc_threshold):.1f}', rotation=90, va='bottom')
        ax.text(ax.get_xlim()[0] * 0.5, -np.log10(pvalue_threshold) - 0.15, 
                f'raw-p < {pvalue_threshold}', ha='right')

        plt.tight_layout()
        return fig, ax
    

    def create_heatmap_top_phosphosites(self, sample_data_renamed, results_df_da, sample_info, 
                                       n_top=100, title="Top Differential Phosphosites", figsize=(12, 10)):
        """
        Create a heatmap of top differentially regulated phosphosites
        """

        # Get top significant phosphosites
        significant_results = results_df_da[results_df_da['Significance'] != 'Not Significant']
        top_phosphosites = significant_results.head(n_top)['PTM_Collapse_key'].tolist()
        
        if len(top_phosphosites) == 0:
            print("No significant phosphosites found for heatmap")
            return None, None
        
        # Get data for these phosphosites
        heatmap_data = sample_data_renamed.loc[top_phosphosites].copy()
        
        # Z-score normalization (row-wise)
        heatmap_data_zscore = heatmap_data.sub(heatmap_data.mean(axis=1), axis=0).div(heatmap_data.std(axis=1), axis=0)
            # Z-score represents standardized expression values across all samples: Z-score = (Individual intensity - mean intensity) / standard deviation
            # Enables comparison across phosphosites, shows relative changes within each phosphosite
        
        # Create condition color map for samples
        unique_conditions = sample_info['Condition'].unique()
        condition_colors = dict(zip(unique_conditions, sns.color_palette("Set2", len(unique_conditions))))
        
        # Create color annotations
        sample_colors = [condition_colors[sample_info[sample_info['Condition_Rep'] == col]['Condition'].iloc[0]] 
                        for col in heatmap_data_zscore.columns]
        
        # Create the heatmap
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot heatmap
        sns.heatmap(heatmap_data_zscore, 
                    cmap='RdBu_r', center=0,
                    yticklabels=False, xticklabels=True,
                    cbar_kws={'label': 'Z-score'},
                    ax=ax)
        
        ax.set_title(title)
        
        # Add sample condition colors
        for i, color in enumerate(sample_colors):
            ax.add_patch(plt.Rectangle((i, len(top_phosphosites)), 1, 1.5, # 1.5 defines thickness of color bar
                                    facecolor=color, clip_on=False))
        
        # Create legend for conditions
        legend_elements = [plt.Rectangle((0,0),1,1, facecolor=color, label=condition) 
                        for condition, color in condition_colors.items()]
        ax.legend(handles=legend_elements, bbox_to_anchor=(1.3, 1), loc='upper left')
        
        # ax.set_title(f'Top {len(top_phosphosites)} Differentially Regulated Phosphosites')
        plt.tight_layout()
        
        return fig, ax


    def compare_with_known_egf_sites(self, results_df_da, known_egf_sites):
        """
        Compare your differential results with EGF-regulated phosphosites (e.g. from Jensen 2020)
        Phosphosite (PTM_collapse_key) in the .csv data in the form: e.g. SAFB_S20_M1 (Gene-UniProt-ID_PhosphorylatedAApos_Multiplication)
        """
        
        # Clean your PTM_Collapse_key by removing the UniProtKB protein group identifier to get the same nomenclature as in the known/jensen_egf_sites list for matching
        results_df_da['Phosphosite'] = results_df_da['PTM_Collapse_key'].str.replace(r'^[^~]+~', '', regex=True) 
            # ^ = Start of string
            # [^~]+ = One or more characters that are NOT a tilde
            # ~ = The tilde character itself
            # '' = Replace with empty string
        
        # Find overlaps
        your_upregulated = set(results_df_da[results_df_da['Significance'] == 'Upregulated']['Phosphosite'].dropna()) # list with all Phosphosites/PTM_Collapse_keys that are significantly upregulated
        your_downregulated = set(results_df_da[results_df_da['Significance'] == 'Downregulated']['Phosphosite'].dropna())
        your_all_significant = your_upregulated | your_downregulated
    
        # Calculate overlaps
        self.validated_sites_up = your_upregulated & known_egf_sites # list with matches of upregulated phosphosites that were found in known_egf_sites
        self.validated_sites_down = your_downregulated & known_egf_sites
        known_found_total = your_all_significant & known_egf_sites
        
        print(f"\nKnown EGF sites found upregulated: {len(self.validated_sites_up)}")
        print(f"Known EGF sites found downregulated: {len(self.validated_sites_down)}")
        print(f"Total known EGF sites in your data: {len(known_found_total)} / {len(known_egf_sites)}")
        
        if self.validated_sites_up:
            #print(f"\nUpregulated known sites:")
            for site in sorted(self.validated_sites_up):
                fc = results_df_da[results_df_da['Phosphosite'] == site]['Log2FC'].iloc[0] # results_df_da contains two columns where determined Log2FC and P_adj values were added after differential analysis
                pval = results_df_da[results_df_da['Phosphosite'] == site]['P_adj'].iloc[0]
                #print(f"  {site}: Log2FC = {fc:.2f}, P_adj = {pval:.2e}")
        
        if self.validated_sites_down:
            #print(f"\nDownregulated known sites:")
            for site in sorted(self.validated_sites_down):
                fc = results_df_da[results_df_da['Phosphosite'] == site]['Log2FC'].iloc[0]
                pval = results_df_da[results_df_da['Phosphosite'] == site]['P_adj'].iloc[0]
                #print(f"  {site}: Log2FC = {fc:.2f}, P_adj = {pval:.2e}")
    
        # Calculate validation metrics
        validation_summary = {
            'Known_Sites_Total': len(known_egf_sites),
            'Known_Sites_Found': len(known_found_total),
            'Validation_Rate': len(known_found_total) / len(known_egf_sites) * 100,
            'Expected_Direction': len(self.validated_sites_up),  # Most should be upregulated
            'Unexpected_Direction': len(self.validated_sites_down),
            'Your_Total_Significant': len(your_all_significant),
            'Overlap_Rate': len(known_found_total) / len(your_all_significant) * 100 if len(your_all_significant) > 0 else 0
        }
        
        print(f"Validation Summary:")
        print(f"-> Validation rate: {validation_summary['Validation_Rate']:.1f}% ({validation_summary['Known_Sites_Found']}/{validation_summary['Known_Sites_Total']})")
        print(f"Significant sites (up & down): {validation_summary['Your_Total_Significant']}")
        print(f"-> Overlap with Jensen sites: {validation_summary['Overlap_Rate']:.1f}% ({validation_summary['Known_Sites_Found']}/{validation_summary['Your_Total_Significant']})")
        
        return validation_summary, self.validated_sites_up, self.validated_sites_down
    


    def create_volcano_plot_with_validated_sites(self, results_df_da, validated_sites, log2fc_threshold=1.0, pvalue_threshold=0.05, 
                       title="Volcano Plot", figsize=(10, 8)):
        """
        Create a volcano plot for differential analysis results
        """

        # Try to import adjust_text, fall back to regular annotations if not available
        try:
            from adjustText import adjust_text
            use_adjust_text = True
        except ImportError:
            print("adjustText not available. Install with: pip install adjustText")
            use_adjust_text = False


        # Calculate -log10(p-value)
        results_df_da['-log10_p_adj'] = -np.log10(results_df_da['P_adj'].replace(0, 1e-300)) # Creates new column '-log10_p_adj' where this info is stored

        # Clean PTM_Collapse_key to match your validated sites format (by removing the UniProtKB protein group identifier to get the same nomenclature as in the known/jensen_egf_sites list for matching)
        results_df_da['Phosphosite'] = results_df_da['PTM_Collapse_key'].str.replace(r'^[^~]+~', '', regex=True) # Creates new column 'Phosphosite' where this info is stored

        # Create the plot
        fig, ax = plt.subplots(figsize=figsize)
        
        # Define colors for different categories
        colors = {
            'Upregulated': '#FF6B6B',
            'Downregulated': '#4ECDC4', 
            'Not Significant': '#95A5A6',
            'Upregulated (validated)': "#820707"  # Dark red for validated sites
        }
        
        # Plot each category: Plot non-validated sites first (so validated sites appear on top)
        for category in ['Not Significant', 'Downregulated', 'Upregulated']: 
            mask = (results_df_da['Significance'] == category) & (~results_df_da['Phosphosite'].isin(validated_sites))
            count = mask.sum()
            if count > 0: # mask.sum() counts/sums phosphosites in each category
                ax.scatter(results_df_da.loc[mask, 'Log2FC'], 
                        results_df_da.loc[mask, '-log10_p_adj'],
                        c=colors[category], alpha=0.6, s=20, label=f'{category} (n={count})')
                
        # Plot validated sites with special highlighting
        validated_mask = results_df_da['Phosphosite'].isin(validated_sites)
        validated_count = validated_mask.sum()

        texts = []  # Store text objects for adjust_text

        if validated_count > 0:
            # Plot validated sites with dark red markers
            ax.scatter(results_df_da.loc[validated_mask, 'Log2FC'], 
                    results_df_da.loc[validated_mask, '-log10_p_adj'],
                    c=colors['Upregulated (validated)'], alpha=0.9, s=10, 
                    label=f'Upregulated (validated) (n={validated_count})')
            
            # Add labels for validated sites
            for idx, row in results_df_da[validated_mask].iterrows():
                # Create a clean label (remove protein prefix if desired)
                label = row['Phosphosite'].replace('_M1', '').replace('_M2', '')
                
                if use_adjust_text:
                    # Create text object for adjust_text
                    text = ax.text(row['Log2FC'], row['-log10_p_adj'], label,
                                fontsize=8, fontweight='bold',
                                bbox=dict(boxstyle='round,pad=0.3', 
                                        facecolor='yellow', alpha=0.0, edgecolor='none'))  # Invisible box needed to avoid connecting lines overlap with labels/text
                    texts.append(text)
                else:
                    # Fallback to regular annotation
                    ax.annotate(label, 
                            (row['Log2FC'], row['-log10_p_adj']),
                            xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        # Adjust text positions to avoid overlaps
        if use_adjust_text and texts:
            adjust_text(texts, 
                    arrowprops=dict(arrowstyle='-', color='black', alpha=0.7, linewidth=1),
                    expand_points=(1.2, 1.2),  # Buffer around data points
                    expand_text=(1.1, 1.1),   # Buffer around text labels
                    force_points=0.3,         # How strongly to move away from points
                    force_text=0.3,           # How strongly to move away from other text
                    avoid_self_intersect=True, # Avoid lines going through text
                    avoid_text_collision=True, # Better text positioning
                    ax=ax)

        
        # Add significance thresholds
        ax.axhline(y=-np.log10(pvalue_threshold), color='gray', linestyle='--', alpha=0.7)
        ax.axvline(x=log2fc_threshold, color='gray', linestyle='--', alpha=0.7)
        ax.axvline(x=-log2fc_threshold, color='gray', linestyle='--', alpha=0.7)
        
        # Formatting
        ax.set_xlabel('Log2 Fold Change')
        ax.set_ylabel('-Log10 Adjusted P-value')
        ax.set_title(title)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        
        # Add text annotations for thresholds
        ax.text(log2fc_threshold + 0.1, ax.get_ylim()[1] * 0.05, 
                f'FC ≥ {2**log2fc_threshold:.1f}', rotation=90, va='bottom')
        ax.text(-log2fc_threshold - 0.1, ax.get_ylim()[1] * 0.05, 
                f'FC ≤ {1/(2**log2fc_threshold):.1f}', rotation=90, va='bottom')
        ax.text(ax.get_xlim()[0] * 0.5, -np.log10(pvalue_threshold) - 0.15, 
                f'p-adj < {pvalue_threshold}', ha='right')

        plt.tight_layout()
        return fig, ax
    

    def create_volcano_plot_with_validated_sites_rawp(self, results_df_da, validated_sites, log2fc_threshold=1.0, pvalue_threshold=0.05, 
                       title="Volcano Plot", figsize=(10, 8)):
        """
        Create a volcano plot for differential analysis results with raw p-values
        """

        # Try to import adjust_text, fall back to regular annotations if not available
        try:
            from adjustText import adjust_text
            use_adjust_text = True
        except ImportError:
            print("adjustText not available. Install with: pip install adjustText")
            use_adjust_text = False


        # Calculate -log10(p-value)
        results_df_da['-log10_p_raw'] = -np.log10(results_df_da['P_value'].replace(0, 1e-300)) # Creates new column '-log10_p_raw' where this info is stored

        # Clean PTM_Collapse_key to match your validated sites format (by removing the UniProtKB protein group identifier to get the same nomenclature as in the known/jensen_egf_sites list for matching)
        results_df_da['Phosphosite'] = results_df_da['PTM_Collapse_key'].str.replace(r'^[^~]+~', '', regex=True) # Creates new column 'Phosphosite' where this info is stored

        # Create the plot
        fig, ax = plt.subplots(figsize=figsize)
        
        # Define colors for different categories
        colors = {
            'Upregulated': '#FF6B6B',
            'Downregulated': '#4ECDC4', 
            'Not Significant': '#95A5A6',
            'Validated': "#820707"  # Dark red for validated sites
        }
        
        # Plot each category: Plot non-validated sites first (so validated sites appear on top)
        for category in ['Not Significant', 'Downregulated', 'Upregulated']: 
            mask = (results_df_da['Significance'] == category) & (~results_df_da['Phosphosite'].isin(validated_sites))
            count = mask.sum()
            if count > 0: # mask.sum() counts/sums phosphosites in each category
                ax.scatter(results_df_da.loc[mask, 'Log2FC'], 
                        results_df_da.loc[mask, '-log10_p_raw'],
                        c=colors[category], alpha=0.6, s=20, label=f'{category} (n={count})')
                
        # Plot validated sites with special highlighting
        validated_mask = results_df_da['Phosphosite'].isin(validated_sites)
        validated_count = validated_mask.sum()

        texts = []  # Store text objects for adjust_text

        if validated_count > 0:
            # Plot validated sites with dark red markers
            ax.scatter(results_df_da.loc[validated_mask, 'Log2FC'], 
                    results_df_da.loc[validated_mask, '-log10_p_raw'],
                    c=colors['Validated'], alpha=0.9, s=10, 
                    label=f'Validated EGF sites (n={validated_count})')
            
            # Add labels for validated sites
            for idx, row in results_df_da[validated_mask].iterrows():
                # Create a clean label (remove protein prefix if desired)
                label = row['Phosphosite'].replace('_M1', '').replace('_M2', '')
                
                if use_adjust_text:
                    # Create text object for adjust_text
                    text = ax.text(row['Log2FC'], row['-log10_p_raw'], label,
                                fontsize=8, fontweight='bold',
                                bbox=dict(boxstyle='round,pad=0.3', 
                                        facecolor='yellow', alpha=0.0, edgecolor='none'))  # Invisible box needed to avoid connecting lines overlap with labels/text
                    texts.append(text)
                else:
                    # Fallback to regular annotation
                    ax.annotate(label, 
                            (row['Log2FC'], row['-log10_p_raw']),
                            xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        # Adjust text positions to avoid overlaps
        if use_adjust_text and texts:
            adjust_text(texts, 
                    arrowprops=dict(arrowstyle='-', color='black', alpha=0.7, linewidth=1),
                    expand_points=(1.2, 1.2),  # Buffer around data points
                    expand_text=(1.1, 1.1),   # Buffer around text labels
                    force_points=0.3,         # How strongly to move away from points
                    force_text=0.3,           # How strongly to move away from other text
                    avoid_self_intersect=True, # Avoid lines going through text
                    avoid_text_collision=True, # Better text positioning
                    ax=ax)

        
        # Add significance thresholds
        ax.axhline(y=-np.log10(pvalue_threshold), color='gray', linestyle='--', alpha=0.7)
        ax.axvline(x=log2fc_threshold, color='gray', linestyle='--', alpha=0.7)
        ax.axvline(x=-log2fc_threshold, color='gray', linestyle='--', alpha=0.7)
        
        # Formatting
        ax.set_xlabel('Log2 Fold Change')
        ax.set_ylabel('-Log10 Raw P-value')
        ax.set_title(title)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        
        # Add text annotations for thresholds
        ax.text(log2fc_threshold + 0.1, ax.get_ylim()[1] * 0.05, 
                f'FC ≥ {2**log2fc_threshold:.1f}', rotation=90, va='bottom')
        ax.text(-log2fc_threshold - 0.1, ax.get_ylim()[1] * 0.05, 
                f'FC ≤ {1/(2**log2fc_threshold):.1f}', rotation=90, va='bottom')
        ax.text(ax.get_xlim()[0] * 0.5, -np.log10(pvalue_threshold) - 0.15, 
                f'p-raw < {pvalue_threshold}', ha='right')

        plt.tight_layout()
        return fig, ax


    def compare_differential_phosphoproteomics(self, differential_analysis_dfs, 
                                            comparison_dataset_key=None,
                                            selectivities=None, 
                                            median_cvs=None, 
                                            price_per_sample=None,
                                            include_secondary_metrics=True):
        """
        Compare differential phosphoproteomics results across multiple datasets
        
        Parameters:
        differential_analysis_dfs: Dict with dataset names/analyzed parameter as keys and differential analysis DataFrames as values
        comparison_dataset_key: Key for the comparison dataset (default: last dataset in dict)
        selectivities: List of selectivity values (optional, same order as datasets)
        median_cvs: List of median CV values (optional, same order as datasets)  
        price_per_sample: List of price per sample values (optional, same order as datasets)
        include_secondary_metrics: Whether to include selectivity/CV/price on secondary axis
        
        Returns:
        summary_df: DataFrame with all comparison metrics
        """
        
        # Use last dataset as comparison if not specified
        if comparison_dataset_key is None:
            comparison_dataset_key = list(differential_analysis_dfs.keys())[-1]
        
        print(f"Using '{comparison_dataset_key}' as comparison dataset...")
        
        # Extract upregulated and downregulated sets for each dataset
        upregulated_sets = {}
        downregulated_sets = {}
        
        for dataset_name, df in differential_analysis_dfs.items():
            upregulated_sets[dataset_name] = set(
                df[df['Significance'] == 'Upregulated']['PTM_Collapse_key']
            )
            downregulated_sets[dataset_name] = set(
                df[df['Significance'] == 'Downregulated']['PTM_Collapse_key']
            )
            
            print(f"{dataset_name}: {len(upregulated_sets[dataset_name])} up, {len(downregulated_sets[dataset_name])} down")
        
        # Get comparison dataset sets
        upregulated_comparison = upregulated_sets[comparison_dataset_key]
        downregulated_comparison = downregulated_sets[comparison_dataset_key]
        
        print(f"\nComparison dataset ({comparison_dataset_key}):")
        print(f"  Upregulated: {len(upregulated_comparison)} phosphopeptides")
        print(f"  Downregulated: {len(downregulated_comparison)} phosphopeptides")
        
        # Calculate matches with comparison dataset
        upregulated_matches_sets = {}
        downregulated_matches_sets = {}
        
        for dataset_name in differential_analysis_dfs.keys():
            upregulated_matches_sets[dataset_name] = (
                upregulated_sets[dataset_name] & upregulated_comparison
            )
            downregulated_matches_sets[dataset_name] = (
                downregulated_sets[dataset_name] & downregulated_comparison
            )
        
        # Extract parameters names (ensuring consistent order)
        parameters = list(differential_analysis_dfs.keys())
        
        # Get counts
        up_counts = [len(upregulated_sets[c]) for c in parameters]
        down_counts = [len(downregulated_sets[c]) for c in parameters]
        
        # Matching peptides (subset counts)
        matching_up_counts = [len(upregulated_matches_sets[c]) for c in parameters]
        matching_down_counts = [len(downregulated_matches_sets[c]) for c in parameters]
        
        # Calculate overlap percentages
        up_overlap_pct = [
            (matching_up_counts[i] / up_counts[i] * 100) if up_counts[i] > 0 else 0 
            for i in range(len(parameters))
        ]
        down_overlap_pct = [
            (matching_down_counts[i] / down_counts[i] * 100) if down_counts[i] > 0 else 0 
            for i in range(len(parameters))
        ]
        
        print(f"\nCalculated overlaps with {comparison_dataset_key}...")
        
        # Create the plot
        # Plot set-up:
        x = np.arange(len(parameters))
        width = 0.35  # width of bars
        
        if include_secondary_metrics and any([selectivities, median_cvs, price_per_sample]):
            fig, ax1 = plt.subplots(figsize=(16, 8))
        else:
            fig, ax1 = plt.subplots(figsize=(14, 6))
        
        # Create stacked bars
        # Upregulated bars (left)
        bars_up = ax1.bar(x - width/2, up_counts, width, 
                                    label="Upregulated", color='#4ECDC4', edgecolor="black")
        
        bars_up_matching = ax1.bar(x - width/2, matching_up_counts, width,
                                    label=f"Upregulated (matching with {comparison_dataset_key})", 
                                    color="#4ECDC4", alpha=1.0, hatch="///", edgecolor="black")

        # Downregulated bars (right)  
        bars_down = ax1.bar(x + width/2, down_counts, width, 
                                    label="Downregulated", color='#FF6B6B', edgecolor="black")
        
        bars_down_matching = ax1.bar(x + width/2, matching_down_counts, width, 
                                    label=f"Downregulated (matching with {comparison_dataset_key})", 
                                    color="#FF6B6B", alpha=1.0, hatch="...", edgecolor="black")
        
        # Labels and formatting for counts
        ax1.set_ylabel("Number of phosphopeptides", fontsize=12)
        ax1.set_xlabel("Dataset/Analyzed parameter", fontsize=12)
        ax1.set_xticks(x)
        ax1.set_xticklabels(parameters, rotation=45, ha="right")

        
        # Add secondary metrics if provided
        if include_secondary_metrics and any([selectivities, median_cvs, price_per_sample]):
            ax2 = ax1.twinx()
            ax2.set_ylabel("Enrichment Selectivity (%) / Median CV (%) / Price (€)", fontsize=12)
            
            # Determine y-axis range for secondary metrics
            all_secondary_values = []
            if selectivities:
                all_secondary_values.extend(selectivities)
            if median_cvs:
                all_secondary_values.extend(median_cvs)
            if price_per_sample:
                all_secondary_values.extend(price_per_sample)
            
            if all_secondary_values:
                ax2.set_ylim(0, max(all_secondary_values) * 1.1)
            
            secondary_lines = []
            secondary_labels = []
            
            # Plot selectivity
            if selectivities:
                line1 = ax2.plot(x, selectivities, marker="o", color="steelblue", linewidth=2, 
                                markersize=8, label="Enrichment Selectivity (%)")
                secondary_lines.extend(line1)
                secondary_labels.append("Enrichment Selectivity (%)")
                
                # Add selectivity value labels
                for xi, sel in zip(x, selectivities):
                    ax2.text(xi, sel + max(all_secondary_values)*0.02, f"{sel:.1f}%", 
                            ha="center", va="bottom", color="steelblue", fontsize=10)
            
            # Plot median CV
            if median_cvs:
                line2 = ax2.plot(x, median_cvs, marker="s", color="darkgreen", linewidth=2, 
                                markersize=8, label="Median CV (%)")
                secondary_lines.extend(line2)
                secondary_labels.append("Median CV (%)")
                
                # Add CV value labels
                for xi, cv in zip(x, median_cvs):
                    ax2.text(xi, cv - max(all_secondary_values)*0.02, f"{cv:.1f}%", 
                            ha="center", va="top", color="darkgreen", fontsize=10)
            
            # Plot price per sample
            if price_per_sample:
                line3 = ax2.plot(x, price_per_sample, marker="v", color="black", linewidth=2, 
                                markersize=8, label="Price per sample (€)")
                secondary_lines.extend(line3)
                secondary_labels.append("Price per sample (€)")
                
                # Add price value labels
                for xi, pps in zip(x, price_per_sample):
                    ax2.text(xi, pps + max(all_secondary_values)*0.02, f"{pps:.2f}€", 
                            ha="center", va="bottom", color="black", fontsize=10)
            
            # Combined legend
            bar_handles, bar_labels = ax1.get_legend_handles_labels()
            ax1.legend(bar_handles + secondary_lines, bar_labels + secondary_labels, 
                    loc="center left", bbox_to_anchor=(1.06, 0.5))
        else:
            ax1.legend(loc="upper left")
        
        # Title
        title = f"Differential Phosphopeptides Comparison\n(Overlap with {comparison_dataset_key})"
        ax1.set_title(title, fontsize=14, fontweight='bold')
        
        # Add subtle grid
        ax1.grid(axis='y', alpha=0.3, linestyle='--')
        ax1.set_axisbelow(True)
        
        plt.tight_layout()
        #plt.savefig('differential_phosphoproteomics_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Create summary DataFrame
        summary_data = []
        for i, dataset in enumerate(parameters):
            row = {
                'Dataset': dataset,
                'Upregulated_Total': up_counts[i],
                'Downregulated_Total': down_counts[i],
                'Upregulated_Matching': matching_up_counts[i],
                'Downregulated_Matching': matching_down_counts[i],
                'Upregulated_Overlap_Pct': up_overlap_pct[i],
                'Downregulated_Overlap_Pct': down_overlap_pct[i],
            }
            
            # Add secondary metrics if provided
            if selectivities and i < len(selectivities):
                row['Enrichment_Selectivity'] = selectivities[i]
            if median_cvs and i < len(median_cvs):
                row['Median_CV'] = median_cvs[i]
            if price_per_sample and i < len(price_per_sample):
                row['Price_Per_Sample'] = price_per_sample[i]
                
            summary_data.append(row)
        
        summary_df = pd.DataFrame(summary_data)
        self.summary_df = summary_df.round(1)
        
        # Print summary table
        print(f"\n=== DIFFERENTIAL ANALYSIS COMPARISON ===")
        print(f"Comparison dataset: {comparison_dataset_key}")
        print("\nSummary table:")
        display_cols = ['Dataset', 'Upregulated_Total', 'Upregulated_Matching', 'Upregulated_Overlap_Pct',
                    'Downregulated_Total', 'Downregulated_Matching', 'Downregulated_Overlap_Pct']
        print(self.summary_df[display_cols].round(1))
        
        # Save results
        #summary_df.to_csv('differential_phosphoproteomics_comparison.csv', index=False)
        #print(f"\nResults saved to 'differential_phosphoproteomics_comparison.csv'")
        
        return self.summary_df



