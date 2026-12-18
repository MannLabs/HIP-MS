import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re # regular expression module: needed for pattern matching with regular expressions (e.g. to find phosphorylation sites in the sequences)
import warnings
warnings.filterwarnings('ignore')

# Use class to group all related methods/functions for PhosphoProteomics EA (enrichment analysis) together (like a toolbox)
# The class can store data that persists between method calls, so you don't have to keep passing the same dataframes around
# The analysis can be run step-by-step while keeping track of the progress
class PhosphoProteomicsEA:
    # Initialize empty storage containers for your data
    def __init__(self):
        self.sample_info = None # stores the metadata about samples/conditions
        self.data = None # stores the dataframe with experimental results
        # self refers to the specific instance of the class (e.g. the sample_info that belongs to this specific analysis)

    def analyze_phosphoproteomics_enrichment(self, df_precollapse, df_collapsed=None, subplot_index=None, ax=None, title="Phosphoenrichment Analysis"):
        """
        Parameters:
        -----------
        df_precollapse: DataFrame with Spectronaut results (from Spectronaut Report.tsv file)
            Used for: total peptide counts, enrichment selectivity
        df_collapsed: DataFrame with collapsed phosphosites (optional)
            Used for: Class I analysis, S/T/Y distribution, multiplicity analysis
            Should have columns: UPD_seq, PTM_localization, PTM_Collapse_key
            If None, falls back to using df_precollapse for all analyses
        subplot_index: int or None
            If None, returns all 4 subplots.
            If int (0-3), returns only that subplot.
        ax: matplotlib.axes.Axes or None
            If provided and subplot_index != None, draws on this Axes instead of creating new figure
        
        Returns:
        --------
        tuple: (unique_phosphopeptides_df, fig, axes)
        """
        
        use_collapsed = df_collapsed is not None
        
        # ============================================================
        # PART 1: ENRICHMENT SELECTIVITY (from precollapse data)
        # ============================================================
        
        # Identify phosphopeptides in precollapse
        phospho_pattern = r'\(UniMod:21\)|\[Phospho.*?\]|\(Phospho.*?\)|\+79\.966|\+80'
        df_precollapse['is_phosphopeptide'] = df_precollapse['EG.ModifiedSequence'].str.contains(
            phospho_pattern, case=False, na=False, regex=True)
        
        # Count unique sequences
        total_peptides = len(df_precollapse['EG.ModifiedSequence'].unique())
        n_phosphopeptides = len(df_precollapse[df_precollapse['is_phosphopeptide']]['EG.ModifiedSequence'].unique())
        n_non_phosphopeptides = len(df_precollapse[~df_precollapse['is_phosphopeptide']]['EG.ModifiedSequence'].unique())
        
        # Calculate enrichment
        enrichment_percentage = n_phosphopeptides / total_peptides * 100
        
        print(f"\n=== ENRICHMENT SELECTIVITY ANALYSIS (from precollapse data) ===")
        print(f"1. Total unique peptide sequences identified: {total_peptides}")
        print(f"2. Unique phosphopeptide sequences: {n_phosphopeptides}")
        print(f"   Unique non-phosphopeptide sequences: {n_non_phosphopeptides}")
        print(f"   Phosphopeptide enrichment: {enrichment_percentage:.1f}%")
        
        # ============================================================
        # PART 2: PHOSPHOSITE QUALITY ANALYSIS (from collapsed data)
        # ============================================================
        
        if use_collapsed:
            print(f"\n=== PHOSPHOSITE QUALITY ANALYSIS (from collapsed data) ===")
            unique_phosphopeptides_df = df_collapsed.copy()
            n_total_phosphosites = len(unique_phosphopeptides_df)
            print(f"3. Total unique phosphosites: {n_total_phosphosites}")
            
            # Class I analysis
            unique_phosphopeptides_df['PTM_localization'] = unique_phosphopeptides_df['PTM_localization'].fillna(0)
            class_I_peptides = unique_phosphopeptides_df[unique_phosphopeptides_df['PTM_localization'] > 0.75].copy()
            n_class_I_phosphosites = len(class_I_peptides)
            percentage_class_I = n_class_I_phosphosites / n_total_phosphosites * 100 if n_total_phosphosites > 0 else 0
            
            print(f"4. Class I phosphosites (localization > 0.75): {n_class_I_phosphosites}")
            print(f"   Class I percentage: {percentage_class_I:.1f}% of phosphosites")
            print(f"   Average phosphosite localization confidence: {unique_phosphopeptides_df['PTM_localization'].mean():.3f}")
            print(f"   Median phosphosite localization confidence: {unique_phosphopeptides_df['PTM_localization'].median():.3f}")
            print(f"   Localization confidence distribution:")
            print(f"     >0.9: {sum(unique_phosphopeptides_df['PTM_localization'] > 0.9)} sites ({sum(unique_phosphopeptides_df['PTM_localization'] > 0.9)/n_total_phosphosites*100:.1f}%)")
            print(f"     0.75-0.9: {sum((unique_phosphopeptides_df['PTM_localization'] > 0.75) & (unique_phosphopeptides_df['PTM_localization'] <= 0.9))} sites ({sum((unique_phosphopeptides_df['PTM_localization'] > 0.75) & (unique_phosphopeptides_df['PTM_localization'] <= 0.9))/n_total_phosphosites*100:.1f}%)")
            print(f"     <=0.75: {sum(unique_phosphopeptides_df['PTM_localization'] <= 0.75)} sites ({sum(unique_phosphopeptides_df['PTM_localization'] <= 0.75)/n_total_phosphosites*100:.1f}%)")
            
            # ============================================================
            # PART 3: AMINO ACID TYPE ANALYSIS (S/T/Y) (from collapsed data)
            # ============================================================
            
            def extract_residue_from_collapse_key(key):
                """Extract phosphorylated residue (S/T/Y) from PTM_Collapse_key"""
                if pd.isna(key):
                    return None
                match = re.search(r'_([STY])\d+', str(key))
                return match.group(1) if match else None
            
            unique_phosphopeptides_df['residue_type'] = unique_phosphopeptides_df['PTM_Collapse_key'].apply(
                extract_residue_from_collapse_key)
            
            # Count each residue type
            total_s = sum(unique_phosphopeptides_df['residue_type'] == 'S')
            total_t = sum(unique_phosphopeptides_df['residue_type'] == 'T')
            total_y = sum(unique_phosphopeptides_df['residue_type'] == 'Y')
            total_sty = total_s + total_t + total_y
            
            print(f"5. Phosphorylation sites by residue type:")
            print(f"   Serine (S): {total_s} ({total_s/total_sty*100:.1f}%)")
            print(f"   Threonine (T): {total_t} ({total_t/total_sty*100:.1f}%)")
            print(f"   Tyrosine (Y): {total_y} ({total_y/total_sty*100:.1f}%)")
            
            # ============================================================
            # PART 4: MULTIPLICITY ANALYSIS (from collapsed data)
            # ============================================================
            
            def get_base_peptide(upd_seq):
                """Remove phosphorylation markers to get base sequence"""
                if pd.isna(upd_seq):
                    return None
                return str(upd_seq).replace('*', '').upper()
            
            unique_phosphopeptides_df['base_peptide'] = unique_phosphopeptides_df['UPD_seq'].apply(get_base_peptide)
            
            # Count phosphosites per base peptide
            peptide_phosphosite_counts = unique_phosphopeptides_df.groupby('base_peptide').size()
            unique_phosphopeptides_df['high_confidence_sites'] = unique_phosphopeptides_df['base_peptide'].map(
                peptide_phosphosite_counts)
            
            # For distribution: take only ONE ROW per base peptide
            unique_peptides_for_distribution = unique_phosphopeptides_df.drop_duplicates(subset='base_peptide')
            phospho_site_distribution = unique_peptides_for_distribution['high_confidence_sites'].value_counts().sort_index()
            
            n_unique_base_peptides = len(unique_peptides_for_distribution)
            
            print(f"6. Phosphorylation multiplicity (based on {n_unique_base_peptides} unique base peptides):")
            for n_sites, count in phospho_site_distribution.items():
                if n_sites > 0:
                    percentage = count / n_unique_base_peptides * 100
                    multiplicity = "mono" if n_sites == 1 else "multi"
                    print(f"   {multiplicity}-phosphorylated ({n_sites} sites): {count} peptides ({percentage:.1f}%)")
            
        else:
            # ============================================================
            # FALLBACK: Use precollapse for everything (original behavior)
            # ============================================================
            print(f"\n=== PHOSPHOSITE ANALYSIS (from precollapse data - WARNING: may overcount) ===")
            
            phosphopeptides = df_precollapse[df_precollapse['is_phosphopeptide']]
            unique_phosphopeptides_df = (phosphopeptides
                                        .loc[phosphopeptides.groupby('EG.ModifiedSequence')['EG.PTMAssayProbability'].idxmax()]
                                        .copy())
            
            n_total_phosphosites = len(unique_phosphopeptides_df)
            
            # Class I analysis
            unique_phosphopeptides_df['PTM_localization'] = unique_phosphopeptides_df['EG.PTMAssayProbability'].fillna(0)
            class_I_peptides = unique_phosphopeptides_df[unique_phosphopeptides_df['PTM_localization'] > 0.75].copy()
            n_class_I_phosphosites = len(class_I_peptides)
            percentage_class_I = n_class_I_phosphosites / n_total_phosphosites * 100 if n_total_phosphosites > 0 else 0
            
            print(f"3. Unique phosphopeptide sequences: {n_total_phosphosites}")
            print(f"4. Class I phosphopeptides (localization > 0.75): {n_class_I_phosphosites}")
            print(f"   Class I percentage: {percentage_class_I:.1f}%")
            
            # Phosphosite analysis (S/T/Y)
            def analyze_phospho_sites(modified_seq, confidence_threshold=10):
                if pd.isna(modified_seq):
                    return {'S': 0, 'T': 0, 'Y': 0, 'high_confidence_sites': 0, 'low_confidence_sites': 0}
                
                phospho_matches = list(re.finditer(r'([STY])\[Phospho \(STY\): ([0-9.]+)%\]', modified_seq))
                residue_counts = {'S': 0, 'T': 0, 'Y': 0}
                low_confidence_count = 0
                
                for match in phospho_matches:
                    residue = match.group(1)
                    confidence = float(match.group(2))
                    
                    if confidence > confidence_threshold:
                        if residue in residue_counts:
                            residue_counts[residue] += 1
                    else:
                        low_confidence_count += 1
                
                residue_counts['high_confidence_sites'] = sum(residue_counts.values())
                residue_counts['low_confidence_sites'] = low_confidence_count
                residue_counts['total_sites'] = sum(residue_counts.values()) + low_confidence_count
                return residue_counts
            
            unique_phosphopeptides_df['phospho_analysis'] = unique_phosphopeptides_df['EG.PTMLocalizationProbabilities'].apply(
                lambda x: analyze_phospho_sites(x, confidence_threshold=10))
            
            # Extract S/T/Y counts
            total_s = unique_phosphopeptides_df['phospho_analysis'].apply(lambda x: x['S']).sum()
            total_t = unique_phosphopeptides_df['phospho_analysis'].apply(lambda x: x['T']).sum()
            total_y = unique_phosphopeptides_df['phospho_analysis'].apply(lambda x: x['Y']).sum()
            total_sty = total_s + total_t + total_y
            
            print(f"5. Phosphorylation sites by residue type:")
            print(f"   Serine (S): {total_s} ({total_s/total_sty*100:.1f}%)")
            print(f"   Threonine (T): {total_t} ({total_t/total_sty*100:.1f}%)")
            print(f"   Tyrosine (Y): {total_y} ({total_y/total_sty*100:.1f}%)")
            
            # Multiplicity
            unique_phosphopeptides_df['high_confidence_sites'] = unique_phosphopeptides_df['phospho_analysis'].apply(
                lambda x: x['high_confidence_sites'])
            phospho_site_distribution = unique_phosphopeptides_df['high_confidence_sites'].value_counts().sort_index()
            
            print(f"6. Phosphorylation multiplicity:")
            for n_sites, count in phospho_site_distribution.items():
                if n_sites > 0:
                    percentage = count / len(unique_phosphopeptides_df) * 100
                    multiplicity = "mono" if n_sites == 1 else "multi"
                    print(f"   {multiplicity}-phosphorylated ({n_sites} sites): {count} peptides ({percentage:.1f}%)")
        
        # ============================================================
        # SUMMARY STATISTICS
        # ============================================================
        
        self.unique_phosphopeptides_df = unique_phosphopeptides_df.sort_values('PTM_localization')
        
        summary_stats = {
            'Total_Peptides': total_peptides,
            'Phosphopeptides': n_phosphopeptides,
            'Non_Phosphopeptides': n_non_phosphopeptides,
            'Enrichment_Percentage': enrichment_percentage,
            'Total_Phosphosites': n_total_phosphosites if use_collapsed else n_phosphopeptides,
            'Class_I_Phosphosites': n_class_I_phosphosites,
            'Class_I_Percentage': percentage_class_I,
            'Serine_Sites': total_s,
            'Threonine_Sites': total_t,
            'Tyrosine_Sites': total_y,
            'Mono_Phosphopeptides': phospho_site_distribution.get(1, 0),
            'Multi_Phosphopeptides': sum(phospho_site_distribution[phospho_site_distribution.index > 1]) if len(phospho_site_distribution[phospho_site_distribution.index > 1]) > 0 else 0
        }
        
        summary_df = pd.DataFrame([summary_stats])
        print(f"\n--- SUMMARY ---")
        print(summary_df)
        print(f"\nNote: Enrichment calculated from precollapse data (peptide sequences).")
        if use_collapsed:
            print(f"      Quality metrics calculated from collapsed data (unique phosphosites).")
        
        # ============================================================
        # PLOTTING
        # ============================================================
        
        def plot_subplot(ax, idx, custom_title=None):
            """Helper function to draw a single subplot by index."""
            if idx == 0:
                # Plot 1: Enrichment overview (from precollapse)
                enrichment_data = [n_phosphopeptides, n_non_phosphopeptides]
                enrichment_labels = ['Phospho\npeptide', 'Non-phospho\npeptide']
                ax.pie(enrichment_data, labels=enrichment_labels, autopct='%1.1f%%', startangle=90, 
                            textprops={'fontsize': 13})
                ax.set_title(custom_title or 'Peptide Enrichment Selectivity', fontsize=14)
        
            elif idx == 1:
                # Plot 2: Class I vs other phosphosites (from collapsed)
                if use_collapsed:
                    class_site_data = [n_class_I_phosphosites, n_total_phosphosites - n_class_I_phosphosites]
                else:
                    class_site_data = [n_class_I_phosphosites, n_total_phosphosites - n_class_I_phosphosites]
                class_site_labels = ['Class I \n(>0.75)', 'Other \n(≤0.75)']
                ax.pie(class_site_data, labels=class_site_labels, autopct='%1.1f%%', startangle=90, 
                    colors=('green', 'pink'), textprops={'fontsize': 13})
                ax.set_title(custom_title or 'Phosphosite Localization Quality', fontsize=14)
            
            elif idx == 2:
                # Plot 3: Residue type distribution (from collapsed)
                residue_data = [total_s, total_t, total_y]
                residue_labels = ['Serine', 'Threonine', 'Tyrosine']
                colors = sns.color_palette("Blues")
                ax.pie(residue_data, labels=residue_labels, autopct='%1.1f%%', startangle=90, 
                    colors=colors, textprops={'fontsize': 13})
                ax.set_title(custom_title or 'Phosphorylated Residue Types', fontsize=14)
            
            elif idx == 3:
                # Plot 4: Multiplicity distribution (from collapsed, unique base peptides)
                multiplicity_counts = phospho_site_distribution[phospho_site_distribution.index > 0]
                multiplicity_counts_limited = multiplicity_counts.head(5)
                
                # Use unique base peptides for percentage calculation
                if use_collapsed:
                    total_for_percentage = len(unique_peptides_for_distribution)
                else:
                    total_for_percentage = len(unique_phosphopeptides_df)
                
                multiplicity_percentages = (multiplicity_counts_limited / total_for_percentage) * 100
                bars = ax.bar(range(len(multiplicity_percentages)), multiplicity_percentages.values, color='darkblue')
                ax.set_xticks(range(len(multiplicity_percentages)))
                ax.set_xticklabels([f'{n} sites' for n in multiplicity_percentages.index])
                ax.set_title(custom_title or 'Phosphorylation Multiplicity (1-5 sites)', fontsize=14)
                ax.set_ylabel('Percentage of Phosphopeptides (%)', fontsize=13)

                # Add percentage labels on top of bars
                for bar, percentage in zip(bars, multiplicity_percentages.values):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                                f'{percentage:.1f}%', 
                                ha='center', va='bottom', fontsize=9)
                    
                # Show info about excluded data if any
                total_shown = multiplicity_percentages.sum()
                if total_shown < 99.9:
                    excluded_percentage = 100 - total_shown
                    ax.text(0.98, 0.98, f'>{len(multiplicity_counts_limited)} sites: {excluded_percentage:.1f}%', 
                                transform=ax.transAxes, ha='right', va='top', 
                                fontsize=8, style='italic')

        # Draw plots
        if subplot_index is None:
            fig, axes = plt.subplots(1, 4, figsize=(24, 5))
            fig.suptitle(title, fontsize=18, y=0.98)
            for idx in range(4):
                plot_subplot(axes[idx], idx)
            plt.subplots_adjust(top=0.90)
            fig.tight_layout()
            return self.unique_phosphopeptides_df, fig, axes
        else:
            if ax is None:
                fig, single_ax = plt.subplots(figsize=(6, 4))
                plot_subplot(single_ax, subplot_index, custom_title=title)
                return self.unique_phosphopeptides_df, fig, single_ax
            else:
                plot_subplot(ax, subplot_index, custom_title=title)
                return self.unique_phosphopeptides_df, ax

    

    def compare_phosphoproteomics_datasets(self, dataset_dict_precollapse, dataset_dict_collapsed=None, confidence_threshold=10):
        """
        Compare multiple phosphoproteomics datasets
        
        Parameters:
        -----------
        dataset_dict_precollapse: Dictionary with dataset names as keys and precollapse DataFrames as values
                                e.g., {'200ng': df_precollapse1, '500ng': df_precollapse2}
                                Used for: total peptide counts, enrichment selectivity, CV calculations
        dataset_dict_collapsed: Dictionary with dataset names as keys and collapsed DataFrames as values
                            e.g., {'200ng': df_collapsed1, '500ng': df_collapsed2}
                            Used for: Class I analysis, S/T/Y distribution, multiplicity
                            If None, uses precollapse data for all analyses.
        confidence_threshold: Minimum confidence for phosphosite counting (default 10%, only used if collapsed=None)
        
        Returns:
        --------
        comparison_df: DataFrame with all metrics for comparison
        Bar plot: with percentages of non-phosphopeptides & phosphopeptides as well as 
                non-class I phosphosites and class I phosphosites & plotted line with median CV values
        """
        
        def analyze_phosphoproteomics_enrichment_single_dataset(df_precollapse, df_collapsed, name):
            """Analyze a single dataset and return metrics"""
            print(f"Analyzing {name}...")
            
            use_collapsed = df_collapsed is not None
            
            # ============================================================
            # PART 1: ENRICHMENT SELECTIVITY (from precollapse data)
            # ============================================================
            
            # Filter out decoys
            df_filtered = df_precollapse[df_precollapse['EG.IsDecoy'] == False].copy()
            
            # Identify phosphopeptides in precollapse
            phospho_pattern = r'\[Phospho \(STY\)'
            df_filtered['is_phosphopeptide'] = df_filtered['EG.ModifiedSequence'].str.contains(
                phospho_pattern, case=False, na=False, regex=True
            )
            
            # Count unique sequences (all from precollapse for consistent enrichment calculation)
            n_total_peptides = len(df_filtered['EG.ModifiedSequence'].unique())
            n_phosphopeptides = len(df_filtered[df_filtered['is_phosphopeptide']]['EG.ModifiedSequence'].unique())
            n_non_phosphopeptides = len(df_filtered[~df_filtered['is_phosphopeptide']]['EG.ModifiedSequence'].unique())
            
            # Calculate enrichment (from precollapse)
            enrichment_percentage = n_phosphopeptides / n_total_peptides * 100 if n_total_peptides > 0 else 0
            
            # ============================================================
            # PART 2: PHOSPHOSITE QUALITY ANALYSIS (from collapsed data)
            # ============================================================
            
            if use_collapsed:
                print(f"   Using collapsed data for quality metrics")
                
                df_collapsed_copy = df_collapsed.copy()
                
                # Total phosphosites = number of rows in collapsed data
                n_total_phosphosites = len(df_collapsed_copy)
                
                # Class I analysis
                df_collapsed_copy['PTM_localization'] = df_collapsed_copy['PTM_localization'].fillna(0)
                class_I_sites = df_collapsed_copy[df_collapsed_copy['PTM_localization'] > 0.75]
                n_class_I_phosphosites = len(class_I_sites)
                class_I_percentage = n_class_I_phosphosites / n_total_phosphosites * 100 if n_total_phosphosites > 0 else 0
                
            else:
                print(f"   Using precollapse data for quality metrics (WARNING: may overcount phosphosites)")
                
                # Original behavior - use precollapse
                phosphopeptides_all = df_filtered[df_filtered['is_phosphopeptide']]
                
                # Get unique phosphopeptides with best confidence
                unique_phosphopeptides_df = (phosphopeptides_all
                                        .loc[phosphopeptides_all.groupby('EG.ModifiedSequence')['EG.PTMAssayProbability'].idxmax()]
                                        .copy())
                
                # Phosphosite analysis (S/T/Y) with confidence filtering
                def analyze_phospho_sites(modified_seq, confidence_threshold):
                    if pd.isna(modified_seq):
                        return {'S': 0, 'T': 0, 'Y': 0, 'high_confidence_sites': 0, 'low_confidence_sites': 0}
                    
                    phospho_matches = list(re.finditer(r'([STY])\[Phospho \(STY\): ([0-9.]+)%\]', modified_seq))
                    
                    residue_counts = {'S': 0, 'T': 0, 'Y': 0}
                    low_confidence_count = 0
                    
                    for match in phospho_matches:
                        residue = match.group(1)
                        confidence = float(match.group(2))
                        
                        if confidence > confidence_threshold:
                            if residue in residue_counts:
                                residue_counts[residue] += 1
                        else:
                            low_confidence_count += 1
                    
                    residue_counts['high_confidence_sites'] = sum(residue_counts.values())
                    residue_counts['low_confidence_sites'] = low_confidence_count
                    residue_counts['total_sites'] = sum(residue_counts.values()) + low_confidence_count
                    return residue_counts
                
                # Apply phosphosite analysis to get all phosphosites
                unique_phosphopeptides_df['phospho_analysis'] = unique_phosphopeptides_df['EG.PTMLocalizationProbabilities'].apply(
                    lambda x: analyze_phospho_sites(x, confidence_threshold)
                )
                n_total_phosphosites = unique_phosphopeptides_df['phospho_analysis'].apply(
                    lambda x: x['total_sites']
                ).sum()
                
                # Class I peptide analysis
                unique_phosphopeptides_df['PTM_localization'] = unique_phosphopeptides_df['EG.PTMAssayProbability'].fillna(0)
                class_I_peptides = unique_phosphopeptides_df[unique_phosphopeptides_df['PTM_localization'] > 0.75].copy()
                
                # Apply phosphosite analysis to get class I phosphosites
                class_I_peptides['phospho_analysis'] = class_I_peptides['EG.PTMLocalizationProbabilities'].apply(
                    lambda x: analyze_phospho_sites(x, confidence_threshold)
                )
                n_class_I_phosphosites = class_I_peptides['phospho_analysis'].apply(
                    lambda x: x['total_sites']
                ).sum()
                
                class_I_percentage = n_class_I_phosphosites / n_total_phosphosites * 100 if n_total_phosphosites > 0 else 0
            
            # ============================================================
            # PART 3: MEDIAN CV CALCULATION (from precollapse)
            # ============================================================
            
            df_by_precursor = pd.pivot_table(
                df_precollapse, index="EG.PrecursorId", columns="R.FileName",
                values="EG.TotalQuantity (Settings)", aggfunc="first"
            ).rename_axis(None, axis=0).rename_axis(None, axis=1)
            
            # Logarithmize values
            df_by_precursor = np.log2(df_by_precursor)
            
            # Calculate CV values
            cv_values = []
            for _, row in df_by_precursor.iterrows():
                values = row.dropna()
                if len(values) > 1:
                    cv = np.power(2, values).std() / np.power(2, values).mean()
                    cv_values.append(cv)
            median_cv = np.median(cv_values) * 100 if cv_values else 0  # in percent
            
            return {
                'Dataset': name,
                'Total_Peptides': n_total_peptides,
                'Phosphopeptides': n_phosphopeptides,
                'Non_Phosphopeptides': n_non_phosphopeptides,
                'Enrichment_Percentage': enrichment_percentage,
                'Total_Phosphosites': n_total_phosphosites,
                'Class_I_Phosphosites': n_class_I_phosphosites,
                'Class_I_Phosphosite_Percentage': class_I_percentage,
                'Median_CV': median_cv
            }
        
        # ==== Analyze all datasets ====
        results = []
        for name in dataset_dict_precollapse.keys():
            df_precollapse = dataset_dict_precollapse[name]
            df_collapsed = dataset_dict_collapsed.get(name) if dataset_dict_collapsed else None
            
            if dataset_dict_collapsed and name not in dataset_dict_collapsed:
                print(f"WARNING: No collapsed data found for {name}, using precollapse only")
            
            result = analyze_phosphoproteomics_enrichment_single_dataset(df_precollapse, df_collapsed, name)
            results.append(result)
        
        # Create comparison DataFrame
        comparison_df = pd.DataFrame(results)
        
        # ==== Create the comparison plot ====
        fig, ax = plt.subplots(1, 1, figsize=(15, 8))
        
        datasets = comparison_df['Dataset']
        x = np.arange(len(datasets))
        width = 0.35
        
        # Bar 1: Peptide Overview (Stacked: Non-phospho + Phospho) - FROM PRECOLLAPSE
        bars1_bottom = ax.bar(x - width/2, comparison_df['Non_Phosphopeptides'], width, 
                            label='Non-phosphopeptides', color='lightgray', alpha=0.8)
        bars1_top = ax.bar(x - width/2, comparison_df['Phosphopeptides'], width,
                        bottom=comparison_df['Non_Phosphopeptides'],
                        label='Phosphopeptides', color='steelblue', alpha=0.8)
        
        # Bar 2: Phosphosite Quality (Stacked: Non-Class I + Class I) - FROM COLLAPSED
        non_class_I = comparison_df['Total_Phosphosites'] - comparison_df['Class_I_Phosphosites']
        bars2_bottom = ax.bar(x + width/2, non_class_I, width,
                            label='Non-Class I phosphosites (≤75%)', color='lightcoral', alpha=0.8)
        bars2_top = ax.bar(x + width/2, comparison_df['Class_I_Phosphosites'], width,
                        bottom=non_class_I,
                        label='Class I phosphosites (>75%)', color='darkred', alpha=0.8)
        
        # Add value labels on bars
        # Labels for peptide bars (left bars) - show enrichment percentage
        for i, (total, phospho, enrichment) in enumerate(zip(
            comparison_df['Total_Peptides'], 
            comparison_df['Phosphopeptides'],
            comparison_df['Enrichment_Percentage']
        )):
            ax.text(i - width/2, total - 0.5 * phospho, f'{enrichment:.1f}\n%', 
                ha='center', va='center', fontsize=10, fontweight='bold')
        
        # Labels for phosphosite bars (right bars) - show Class I percentage
        for i, (total_sites, class_I, class_I_pct) in enumerate(zip(
            comparison_df['Total_Phosphosites'],
            comparison_df['Class_I_Phosphosites'],
            comparison_df['Class_I_Phosphosite_Percentage']
        )):
            if total_sites > 0:
                ax.text(i + width/2, total_sites - 0.5 * class_I, f'{class_I_pct:.1f}\n%', 
                    ha='center', va='center', fontsize=10, fontweight='bold')
        
        # Add median CV values
        median_cvs = comparison_df['Median_CV'].tolist()
        
        # Create secondary axis for median CV values
        ax2 = ax.twinx()
        ax2.set_ylabel("Median CV (%)", fontsize=12)
        
        # Plot median CV
        ax2.plot(x, median_cvs, marker="s", color="darkgreen", label="Median CV (%)")
        
        # Add median values as labels
        for xi, cv in zip(x, median_cvs):
            ax2.text(xi, cv + 1, f"{cv:.1f}%", ha="center", va="bottom", fontsize=10, fontweight='bold', color="darkgreen")
        
        # Formatting
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title('Comparison of Analyzed Parameters', fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, rotation=45, ha='right')
        
        # Show both legends
        lines, labels = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines + lines2, labels + labels2, loc="center left", bbox_to_anchor=(1.06, 0.9))
        
        # Add subtle grid for better readability
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)
        
        plt.tight_layout()
        plt.show()
        
        # Print summary table
        print("\n=== DATASET COMPARISON SUMMARY ===")
        print(f"Note: Enrichment % calculated from precollapse data (peptide sequences)")
        print(f"      Class I % calculated from collapsed data (unique phosphosites)")
        print(comparison_df.round(1))
        
        # Store for later use
        self.comparison_df = comparison_df.round(1)
        
        return self.comparison_df





    #########################################
    #########################################
    #########################################

    # OLD FUNCTIONS, USE PRECOLLAPSED DATA for total phosphosites and non-phosphosites and collapsed data for phosphosites -> mixed enrichment analysis as in pre-collapsed data we have more phosphosites/modified sequences (e.g. from different peptide lengths covering the same site which are collapsed during phosphosite collapse)


    def analyze_phosphoproteomics_enrichment_mixed(self, df_precollapse, df_collapsed=None, subplot_index=None, ax=None, title="Phosphoenrichment Analysis"):
            """
            Parameters:
            -----------
            df_precollapse: DataFrame with Spectronaut results (from Spectronaut Report.tsv file)
                Used for total peptide counts and non-phosphopeptide count
                One row per modified sequence (phosphosite isoforms are separate rows)
            df_collapsed: DataFrame with collapsed phosphosites but no localization probablity cutoff (optional)
                If provided, used for phosphopeptide counts and quality metrics
                Should have columns: UPD_seq, PTM_localization, PTM_Collapse_key, etc.
                If None, falls back to original behavior using df_precollapse
            subplot_index: int or None
                If None, returns all 4 subplots.
                If int (0-3), returns only that subplot.
            ax: matplotlib.axes.Axes or None
                If provided and subplot_index != None, draws on this Axes instead of creating new figure
            
            Returns:
            --------
            tuple: (unique_phosphopeptides_df, fig, axes)
            """
            
            # 1. Total peptides identified (from precollapse data)
            total_peptides = len(df_precollapse['EG.ModifiedSequence'].unique())
            print(f"\n=== ENRICHMENT SELECTIVITY ANALYSIS ===")
            print(f"1. Total unique peptides identified: {total_peptides}")
            
            # Determine which dataframe to use for phosphopeptide analysis
            if df_collapsed is not None:
                print("   Using collapsed phosphosite data for phosphopeptide counts")
                use_collapsed = True
            else:
                print("   Using precollapse data (WARNING: may overcount phosphosites)")
                use_collapsed = False
            
            # 2. Phosphopeptide identification and analysis
            if use_collapsed:
                # Use collapsed data - each row is a unique phosphosite
                unique_phosphopeptides_df = df_collapsed.copy()
                n_phosphopeptides = len(unique_phosphopeptides_df)
                
                # For non-phosphopeptides, still use precollapse
                phospho_pattern = r'\(UniMod:21\)|\[Phospho.*?\]|\(Phospho.*?\)|\+79\.966|\+80'
                df_precollapse['is_phosphopeptide'] = df_precollapse['EG.ModifiedSequence'].str.contains(
                    phospho_pattern, case=False, na=False, regex=True)
                non_phosphopeptides = df_precollapse[~df_precollapse['is_phosphopeptide']]
                n_non_phosphopeptides = len(non_phosphopeptides['EG.ModifiedSequence'].unique())
                
            else:
                # Original behavior - use precollapse for everything
                phospho_pattern = r'\(UniMod:21\)|\[Phospho.*?\]|\(Phospho.*?\)|\+79\.966|\+80'
                df_precollapse['is_phosphopeptide'] = df_precollapse['EG.ModifiedSequence'].str.contains(
                    phospho_pattern, case=False, na=False, regex=True)
                
                phosphopeptides = df_precollapse[df_precollapse['is_phosphopeptide']]
                non_phosphopeptides = df_precollapse[~df_precollapse['is_phosphopeptide']]
                
                unique_phosphopeptides_df = (phosphopeptides
                                            .loc[phosphopeptides.groupby('EG.ModifiedSequence')['EG.PTMAssayProbability'].idxmax()]
                                            .copy())
                
                n_phosphopeptides = len(unique_phosphopeptides_df['EG.ModifiedSequence'])
                n_non_phosphopeptides = len(non_phosphopeptides['EG.ModifiedSequence'].unique())
            
            print(f"2. Unique phosphopeptides identified: {n_phosphopeptides}")
            print(f"   Unique non-phosphopeptides identified: {n_non_phosphopeptides}")
            print(f"   Phosphopeptide enrichment: {n_phosphopeptides/total_peptides*100:.1f}%")
            
            # 3. Class I phosphopeptides (localization probability > 0.75)
            if use_collapsed:
                # PTM_localization column already exists in collapsed data
                unique_phosphopeptides_df['PTM_localization'] = unique_phosphopeptides_df['PTM_localization'].fillna(0)
            else:
                # Use EG.PTMAssayProbability from precollapse
                unique_phosphopeptides_df['PTM_localization'] = unique_phosphopeptides_df['EG.PTMAssayProbability'].fillna(0)
            
            class_I_peptides = unique_phosphopeptides_df[unique_phosphopeptides_df['PTM_localization'] > 0.75]
            n_class_I_peptides = len(class_I_peptides)
            percentage_class_I_peptides = n_class_I_peptides/n_phosphopeptides*100 if n_phosphopeptides > 0 else 0
            
            print(f"3. Unique class I phosphopeptides (localization > 0.75): {n_class_I_peptides}")
            print(f"   Class I peptide percentage: {percentage_class_I_peptides:.1f}% of phosphopeptides")
            print(f"   Average peptide localization confidence: {unique_phosphopeptides_df['PTM_localization'].mean():.3f}")
            print(f"   Median peptide localization confidence: {unique_phosphopeptides_df['PTM_localization'].median():.3f}")
            print(f"   Peptide Confidence distribution:")
            print(f"     >0.9: {sum(unique_phosphopeptides_df['PTM_localization'] > 0.9)} peptides ({sum(unique_phosphopeptides_df['PTM_localization'] > 0.9)/n_phosphopeptides*100:.1f}%)")
            print(f"     0.75-0.9: {sum((unique_phosphopeptides_df['PTM_localization'] > 0.75) & (unique_phosphopeptides_df['PTM_localization'] <= 0.9))} peptides ({sum((unique_phosphopeptides_df['PTM_localization'] > 0.75) & (unique_phosphopeptides_df['PTM_localization'] <= 0.9))/n_phosphopeptides*100:.1f}%)")
            print(f"     <=0.75: {sum(unique_phosphopeptides_df['PTM_localization'] <= 0.75)} peptides ({sum(unique_phosphopeptides_df['PTM_localization'] <= 0.75)/n_phosphopeptides*100:.1f}%)")
            
            # 4. Analyze amino acid types (S/T/Y) from the collapsed data
            if use_collapsed:
                # Extract residue type and count from PTM_Collapse_key
                # Format: A0A2R8YFR7~SEC23IP_S1125_M1 or similar
                def extract_residue_from_collapse_key(key):
                    """Extract phosphorylated residue (S/T/Y) from PTM_Collapse_key"""
                    if pd.isna(key):
                        return None
                    # Pattern to match residue type (S/T/Y followed by number)
                    match = re.search(r'_([STY])\d+', str(key))
                    return match.group(1) if match else None
                
                unique_phosphopeptides_df['residue_type'] = unique_phosphopeptides_df['PTM_Collapse_key'].apply(
                    extract_residue_from_collapse_key)
                
                # Count each residue type
                total_s = sum(unique_phosphopeptides_df['residue_type'] == 'S')
                total_t = sum(unique_phosphopeptides_df['residue_type'] == 'T')
                total_y = sum(unique_phosphopeptides_df['residue_type'] == 'Y')
                n_total_phosphosites = total_s + total_t + total_y
                
                # Class I sites
                # Class I sites - need to extract residue_type from class_I_peptides too
                class_I_peptides = class_I_peptides.copy()  # Avoid SettingWithCopyWarning
                class_I_peptides['residue_type'] = class_I_peptides['PTM_Collapse_key'].apply(
                    extract_residue_from_collapse_key)
                n_class_I_phosphosites = len(class_I_peptides)
                
            else:
                # Original behavior using sequence analysis
                def analyze_phospho_sites(modified_seq, confidence_threshold=10):
                    if pd.isna(modified_seq):
                        return {'S': 0, 'T': 0, 'Y': 0, 'high_confidence_sites': 0, 'low_confidence_sites': 0}
                    
                    phospho_matches = list(re.finditer(r'([STY])\[Phospho \(STY\): ([0-9.]+)%\]', modified_seq))
                    residue_counts = {'S': 0, 'T': 0, 'Y': 0}
                    low_confidence_count = 0
                    
                    for match in phospho_matches:
                        residue = match.group(1)
                        confidence = float(match.group(2))
                        
                        if confidence > confidence_threshold:
                            if residue in residue_counts:
                                residue_counts[residue] += 1
                        else:
                            low_confidence_count += 1
                    
                    residue_counts['high_confidence_sites'] = sum(residue_counts.values())
                    residue_counts['low_confidence_sites'] = low_confidence_count
                    residue_counts['total_sites'] = (sum(residue_counts.values()) + low_confidence_count)/2
                    return residue_counts
                
                unique_phosphopeptides_df['phospho_analysis'] = unique_phosphopeptides_df['EG.PTMLocalizationProbabilities'].apply(
                    lambda x: analyze_phospho_sites(x, confidence_threshold=10))
                
                n_total_phosphosites = unique_phosphopeptides_df['phospho_analysis'].apply(
                    lambda x: x['total_sites']).sum()
                
                class_I_peptides['phospho_analysis'] = class_I_peptides['EG.PTMLocalizationProbabilities'].apply(
                    lambda x: analyze_phospho_sites(x, confidence_threshold=10))
                n_class_I_phosphosites = class_I_peptides['phospho_analysis'].apply(
                    lambda x: x['total_sites']).sum()
                
                total_s = unique_phosphopeptides_df['phospho_analysis'].apply(lambda x: x['S']).sum()
                total_t = unique_phosphopeptides_df['phospho_analysis'].apply(lambda x: x['T']).sum()
                total_y = unique_phosphopeptides_df['phospho_analysis'].apply(lambda x: x['Y']).sum()
            
            total_high_confidence_sites = total_s + total_t + total_y
            
            print(f"4. Phosphorylation sites by residue type:")
            print(f"   Class I phosphosites (>0.75): {n_class_I_phosphosites:.0f} ({n_class_I_phosphosites/n_total_phosphosites*100:.1f}%)")
            print(f"   Total phosphosites: {n_total_phosphosites:.0f}")
            print(f"   Serine (S): {total_s} ({total_s/total_high_confidence_sites*100:.1f}%)")
            print(f"   Threonine (T): {total_t} ({total_t/total_high_confidence_sites*100:.1f}%)")
            print(f"   Tyrosine (Y): {total_y} ({total_y/total_high_confidence_sites*100:.1f}%)")
            
            # 5. Multiple phosphorylation analysis
            if use_collapsed:
                # For collapsed data: each row = 1 unique phosphosite
                # To get multiplicity, group by base peptide and count phosphosites per peptide
                # This ensures that: A doubly-phosphorylated peptide (2 rows in collapsed data) is counted as 1 peptide with 2 sites
                # Not as 2 peptides each with 2 sites
                
                def get_base_peptide(upd_seq):
                    """Remove phosphorylation markers to get base sequence"""
                    if pd.isna(upd_seq):
                        return None
                    seq_str = str(upd_seq)
                    # Remove asterisks and convert all letters to uppercase
                    base = seq_str.replace('*', '').upper()
                    return base
                
                unique_phosphopeptides_df['base_peptide'] = unique_phosphopeptides_df['UPD_seq'].apply(
                    get_base_peptide)
                
                # Count how many phosphosites each base peptide has
                peptide_phosphosite_counts = unique_phosphopeptides_df.groupby('base_peptide').size()
                
                # Create a dataframe with unique base peptides and their phosphosite counts
                unique_base_peptides_df = pd.DataFrame({
                    'base_peptide': peptide_phosphosite_counts.index,
                    'high_confidence_sites': peptide_phosphosite_counts.values
                })
                
                # For plotting, use the unique base peptides
                phospho_site_distribution = unique_base_peptides_df['high_confidence_sites'].value_counts().sort_index()
                
                # But keep the full mapping for the returned dataframe
                unique_phosphopeptides_df['high_confidence_sites'] = unique_phosphopeptides_df['base_peptide'].map(
                    peptide_phosphosite_counts)
                
                # Debug: Check if counting works correctly
                print("\nDEBUG - Phosphosite multiplicity:")
                print(f"Total phosphosites (rows): {len(unique_phosphopeptides_df)}")
                print(f"Unique base peptides: {len(unique_base_peptides_df)}")
                print(f"Multiplicity distribution (unique peptides):\n{phospho_site_distribution}")
                
            else:
                unique_phosphopeptides_df['high_confidence_sites'] = unique_phosphopeptides_df['phospho_analysis'].apply(
                    lambda x: x['high_confidence_sites'])
                
                phospho_site_distribution = unique_phosphopeptides_df['high_confidence_sites'].value_counts().sort_index()

            print(f"5. Phosphorylation multiplicity:")
            for n_sites, count in phospho_site_distribution.items():
                if n_sites > 0:
                    percentage = count / len(unique_phosphopeptides_df) * 100
                    multiplicity = "mono" if n_sites == 1 else "multiple"
                    print(f"   {multiplicity}-phosphorylated ({n_sites} sites): {count} peptides ({percentage:.1f}%)")
            
            # Sort and save
            self.unique_phosphopeptides_df = unique_phosphopeptides_df.sort_values('PTM_localization')
            
            # Summary statistics
            summary_stats = {
                'Total_Peptides': total_peptides,
                'Phosphopeptides': n_phosphopeptides,
                'Non_Phosphopeptides': n_non_phosphopeptides,
                'Enrichment_Percentage': n_phosphopeptides/total_peptides*100,
                'Class_I_Peptides': n_class_I_peptides,
                'Class_I_Peptide_Percentage': percentage_class_I_peptides,
                'Class_I_Phosphosites': n_class_I_phosphosites,
                'Class_I_Phosphosite_Percentage': n_class_I_phosphosites/n_total_phosphosites*100 if n_total_phosphosites > 0 else 0,
                'Serine_Sites': total_s,
                'Threonine_Sites': total_t,
                'Tyrosine_Sites': total_y,
                'Total_Phospho_Sites': n_total_phosphosites,
                'Mono_Phosphopeptides': phospho_site_distribution.get(1, 0),
                'Multi_Phosphopeptides': sum(phospho_site_distribution[phospho_site_distribution.index > 1])
            }
            
            summary_df = pd.DataFrame([summary_stats])
            print(f"\n--- SUMMARY ---")
            print(summary_df)
            print(f"\nNote: Counts based on {'collapsed phosphosites' if use_collapsed else 'unique peptide sequences'}.")
            
            # [Plotting code remains the same as your original function]
            def plot_subplot(ax, idx, custom_title=None):
                """Helper function to draw a single subplot by index."""
                if idx == 0:
                    enrichment_data = [n_phosphopeptides, n_non_phosphopeptides]
                    enrichment_labels = ['Phospho\npeptide', 'Non-phospho\npeptide']
                    ax.pie(enrichment_data, labels=enrichment_labels, autopct='%1.1f%%', startangle=90, 
                                textprops={'fontsize': 13})
                    ax.set_title(custom_title or 'Peptide Enrichment Selectivity', fontsize=14)
                    
                elif idx == 1:
                    class_site_data = [n_class_I_phosphosites, n_total_phosphosites - n_class_I_phosphosites]
                    class_site_labels = ['Class I \n(>0.75)', 'Other \n(<0.75)']
                    ax.pie(class_site_data, labels=class_site_labels, autopct='%1.1f%%', startangle=90, colors=('green', 'pink'), textprops={'fontsize': 13})
                    ax.set_title(custom_title or 'Phosphosite Localization Quality', fontsize=14)
                
                elif idx == 2:
                    residue_data = [total_s, total_t, total_y]
                    residue_labels = ['Serine', 'Threonine', 'Tyrosine']
                    colors = sns.color_palette("Blues")
                    ax.pie(residue_data, labels=residue_labels, autopct='%1.1f%%', startangle=90, colors=colors, textprops={'fontsize': 13})
                    ax.set_title(custom_title or 'Phosphorylated Residue Types', fontsize=14)
                
                elif idx == 3:
                    multiplicity_counts = phospho_site_distribution[phospho_site_distribution.index > 0]
                    multiplicity_counts_limited = multiplicity_counts.head(5)
                    total_phosphopeptides = multiplicity_counts.sum()
                    multiplicity_percentages = (multiplicity_counts_limited / total_phosphopeptides) * 100
                    bars = ax.bar(range(len(multiplicity_percentages)), multiplicity_percentages.values, color='darkblue')
                    ax.set_xticks(range(len(multiplicity_percentages)))
                    ax.set_xticklabels([f'{n} sites' for n in multiplicity_percentages.index])
                    ax.set_title(custom_title or 'Phosphorylation Multiplicity (1-5 sites)', fontsize=14)
                    ax.set_ylabel('Percentage of Phosphopeptides (%)', fontsize=13)
                    
                    for bar, percentage in zip(bars, multiplicity_percentages.values):
                        height = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                                    f'{percentage:.1f}%', 
                                    ha='center', va='bottom', fontsize=9)
                    
                    total_shown = multiplicity_percentages.sum()
                    if total_shown < 99.9:
                        excluded_percentage = 100 - total_shown
                        ax.text(0.98, 0.98, f'>{len(multiplicity_counts_limited)} sites: {excluded_percentage:.1f}%', 
                                    transform=ax.transAxes, ha='right', va='top', 
                                    fontsize=8, style='italic')
            
            # Draw plots
            if subplot_index is None:
                fig, axes = plt.subplots(1, 4, figsize=(24, 5))
                fig.suptitle(title, fontsize=18, y=0.98)
                for idx in range(4):
                    plot_subplot(axes[idx], idx)
                plt.subplots_adjust(top=0.90)
                fig.tight_layout()
                return self.unique_phosphopeptides_df, fig, axes
            else:
                if ax is None:
                    fig, single_ax = plt.subplots(figsize=(6, 4))
                    plot_subplot(single_ax, subplot_index, custom_title=title)
                    return self.unique_phosphopeptides_df, fig, single_ax
                else:
                    plot_subplot(ax, subplot_index, custom_title=title)
                    return self.unique_phosphopeptides_df, ax



    def compare_phosphoproteomics_datasets_mixed(self, dataset_dict_precollapse, dataset_dict_collapsed=None, confidence_threshold=10):
        """
        Compare multiple phosphoproteomics datasets
        
        Parameters:
        -----------
        dataset_dict_precollapse: Dictionary with dataset names as keys and precollapse DataFrames as values
                                e.g., {'200ng': df_precollapse1, '500ng': df_precollapse2}
                                Used for total peptide counts and CV calculations
        dataset_dict_collapsed: Dictionary with dataset names as keys and collapsed DataFrames as values
                            e.g., {'200ng': df_collapsed1, '500ng': df_collapsed2}
                            Used for phosphopeptide counts. If None, uses precollapse data.
        confidence_threshold: Minimum confidence for phosphosite counting (default 10%, only used if collapsed=None)
        
        Returns:
        --------
        comparison_df: DataFrame with all metrics for comparison
        Bar plot: with percentages of non-phosphopeptides & phosphopeptides as well as 
                non-class I phosphosites and class I phosphosites & plotted line with median CV values
        """
        
        def analyze_phosphoproteomics_enrichment_single_dataset(df_precollapse, df_collapsed, name):
            """Analyze a single dataset and return metrics"""
            print(f"Analyzing {name}...")
            
            use_collapsed = df_collapsed is not None
            
            # ==== TOTAL PEPTIDES (from precollapse) ====
            df_filtered = df_precollapse[df_precollapse['EG.IsDecoy'] == False].copy()
            n_total_peptides = len(df_filtered['EG.ModifiedSequence'].unique())
            
            # Identify phosphopeptides in precollapse for non-phosphopeptide count
            phospho_pattern = r'\[Phospho \(STY\)'
            df_filtered['is_phosphopeptide'] = df_filtered['EG.ModifiedSequence'].str.contains(
                phospho_pattern, case=False, na=False, regex=True
            )
            non_phosphopeptides_all = df_filtered[~df_filtered['is_phosphopeptide']]
            n_non_phosphopeptides = len(non_phosphopeptides_all['EG.ModifiedSequence'].unique())
            
            # ==== PHOSPHOPEPTIDE ANALYSIS ====
            if use_collapsed:
                print(f"   Using collapsed data for {name}")
                
                # Phosphopeptide counts from collapsed data
                n_phosphopeptides = len(df_collapsed)
                
                # Class I analysis
                df_collapsed['PTM_localization'] = df_collapsed['PTM_localization'].fillna(0)
                class_I_peptides = df_collapsed[df_collapsed['PTM_localization'] > 0.75].copy()
                n_class_I_peptides = len(class_I_peptides)
                
                # Extract residue type from PTM_Collapse_key
                def extract_residue_from_collapse_key(key):
                    """Extract phosphorylated residue (S/T/Y) from PTM_Collapse_key"""
                    if pd.isna(key):
                        return None
                    match = re.search(r'_([STY])\d+', str(key))
                    return match.group(1) if match else None
                
                df_collapsed['residue_type'] = df_collapsed['PTM_Collapse_key'].apply(
                    extract_residue_from_collapse_key)
                
                # Total phosphosites = number of rows in collapsed data
                n_total_phosphosites = len(df_collapsed)
                
                # Class I phosphosites
                n_class_I_phosphosites = len(class_I_peptides)
                
            else:
                print(f"   Using precollapse data for {name} (WARNING: may overcount phosphosites)")
                
                # Original behavior - use precollapse
                phosphopeptides_all = df_filtered[df_filtered['is_phosphopeptide']]
                n_phosphopeptides = len(phosphopeptides_all['EG.ModifiedSequence'].unique())
                
                # Get unique phosphopeptides with best confidence
                unique_phosphopeptides_df = (phosphopeptides_all
                                        .loc[phosphopeptides_all.groupby('EG.ModifiedSequence')['EG.PTMAssayProbability'].idxmax()]
                                        .copy())
                
                # Class I peptide analysis
                unique_phosphopeptides_df['PTM_localization'] = unique_phosphopeptides_df['EG.PTMAssayProbability'].fillna(0)
                class_I_peptides = unique_phosphopeptides_df[unique_phosphopeptides_df['PTM_localization'] > 0.75].copy()
                n_class_I_peptides = len(class_I_peptides)
                
                # Phosphosite analysis (S/T/Y) with confidence filtering
                def analyze_phospho_sites(modified_seq, confidence_threshold):
                    if pd.isna(modified_seq):
                        return {'S': 0, 'T': 0, 'Y': 0, 'high_confidence_sites': 0, 'low_confidence_sites': 0}
                    
                    phospho_matches = list(re.finditer(r'([STY])\[Phospho \(STY\): ([0-9.]+)%\]', modified_seq))
                    
                    residue_counts = {'S': 0, 'T': 0, 'Y': 0}
                    low_confidence_count = 0
                    
                    for match in phospho_matches:
                        residue = match.group(1)
                        confidence = float(match.group(2))
                        
                        if confidence > confidence_threshold:
                            if residue in residue_counts:
                                residue_counts[residue] += 1
                        else:
                            low_confidence_count += 1
                    
                    residue_counts['high_confidence_sites'] = sum(residue_counts.values())
                    residue_counts['low_confidence_sites'] = low_confidence_count
                    residue_counts['total_sites'] = (sum(residue_counts.values()) + low_confidence_count)/2
                    return residue_counts
                
                # Apply phosphosite analysis to get all phosphosites
                unique_phosphopeptides_df['phospho_analysis'] = unique_phosphopeptides_df['EG.PTMLocalizationProbabilities'].apply(
                    lambda x: analyze_phospho_sites(x, confidence_threshold)
                )
                n_total_phosphosites = unique_phosphopeptides_df['phospho_analysis'].apply(
                    lambda x: x['total_sites']
                ).sum()
                
                # Apply phosphosite analysis to get class I phosphosites
                class_I_peptides['phospho_analysis'] = class_I_peptides['EG.PTMLocalizationProbabilities'].apply(
                    lambda x: analyze_phospho_sites(x, confidence_threshold)
                )
                n_class_I_phosphosites = class_I_peptides['phospho_analysis'].apply(
                    lambda x: x['total_sites']
                ).sum()
            
            # ==== MEDIAN CV CALCULATION (from precollapse) ====
            df_by_precursor = pd.pivot_table(
                df_precollapse, index="EG.PrecursorId", columns="R.FileName",
                values="EG.TotalQuantity (Settings)", aggfunc="first"
            ).rename_axis(None, axis=0).rename_axis(None, axis=1)
            
            # Logarithmize values
            df_by_precursor = np.log2(df_by_precursor)
            
            # Calculate CV values
            cv_values = []
            for _, row in df_by_precursor.iterrows():
                values = row.dropna()
                if len(values) > 1:
                    cv = np.power(2, values).std() / np.power(2, values).mean()
                    cv_values.append(cv)
            median_cv = np.median(cv_values)*100  # in percent
            
            return {
                'Dataset': name,
                'Total_Peptides': n_total_peptides,
                'Phosphopeptides': n_phosphopeptides,
                'Non_Phosphopeptides': n_non_phosphopeptides,
                'Class_I_Peptides': n_class_I_peptides,
                'Class_I_Peptide_Percentage': n_class_I_peptides/n_phosphopeptides*100 if n_phosphopeptides > 0 else 0,
                'Class_I_Phosphosites': n_class_I_phosphosites,
                'Class_I_Phosphosite_Percentage': n_class_I_phosphosites/n_total_phosphosites*100 if n_total_phosphosites > 0 else 0,
                'Total_Phosphosites': n_total_phosphosites,
                'Enrichment_Percentage': (n_phosphopeptides / n_total_peptides) * 100,
                'Median_CV': median_cv
            }
        
        # ==== Analyze all datasets ====
        results = []
        for name in dataset_dict_precollapse.keys():
            df_precollapse = dataset_dict_precollapse[name]
            df_collapsed = dataset_dict_collapsed.get(name) if dataset_dict_collapsed else None
            
            if dataset_dict_collapsed and name not in dataset_dict_collapsed:
                print(f"WARNING: No collapsed data found for {name}, using precollapse only")
            
            result = analyze_phosphoproteomics_enrichment_single_dataset(df_precollapse, df_collapsed, name)
            results.append(result)
        
        # Create comparison DataFrame
        comparison_df = pd.DataFrame(results)
        
        # ==== Create the comparison plot ====
        fig, ax = plt.subplots(1, 1, figsize=(15, 8))
        
        datasets = comparison_df['Dataset']
        x = np.arange(len(datasets))
        width = 0.35
        
        # Bar 1: Peptide Overview (Stacked: Non-phospho + Phospho)
        bars1_bottom = ax.bar(x - width/2, comparison_df['Non_Phosphopeptides'], width, 
                            label='Non-phosphopeptides', color='lightgray', alpha=0.8)
        bars1_top = ax.bar(x - width/2, comparison_df['Phosphopeptides'], width,
                        bottom=comparison_df['Non_Phosphopeptides'],
                        label='Phosphopeptides', color='steelblue', alpha=0.8)
        
        # Bar 2: Phosphosite Quality (Stacked: Non-Class I + Class I)
        non_class_I = comparison_df['Total_Phosphosites'] - comparison_df['Class_I_Phosphosites']
        bars2_bottom = ax.bar(x + width/2, non_class_I, width,
                            label='Non-Class I phosphosites (<75%)', color='lightcoral', alpha=0.8)
        bars2_top = ax.bar(x + width/2, comparison_df['Class_I_Phosphosites'], width,
                        bottom=non_class_I,
                        label='Class I phosphosites (>75%)', color='darkred', alpha=0.8)
        
        # Add value labels on bars
        for i, (total, phospho, enrichment) in enumerate(zip(
            comparison_df['Total_Peptides'], 
            comparison_df['Phosphopeptides'],
            comparison_df['Enrichment_Percentage']
        )):
            ax.text(i - width/2, total-0.5*phospho, f'{enrichment:.1f}\n%', 
                ha='center', va='center', fontsize=10, fontweight='bold')
        
        for i, (total_sites, class_I, class_I_pct) in enumerate(zip(
            comparison_df['Total_Phosphosites'],
            comparison_df['Class_I_Phosphosites'],
            comparison_df['Class_I_Phosphosite_Percentage']
        )):
            if total_sites > 0:
                ax.text(i + width/2, total_sites-0.5*class_I, f'{class_I_pct:.1f}\n%', 
                    ha='center', va='center', fontsize=10, fontweight='bold')
        
        # Add median CV values
        median_cvs = comparison_df['Median_CV'].tolist()
        
        # Create secondary axis for median CV values
        ax2 = ax.twinx()
        ax2.set_ylabel("Median CV (%)", fontsize=12)
        
        # Plot median CV
        ax2.plot(x, median_cvs, marker="s", color="darkgreen", label="Median CV (%)")
        
        # Add median values as labels
        for xi, cv in zip(x, median_cvs):
            ax2.text(xi, cv + 1, f"{cv:.1f}%", ha="center", va="bottom", fontsize=10, fontweight='bold', color="darkgreen")
        
        # Formatting
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title('Comparison of Analyzed Parameters', fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, rotation=45, ha='right')
        
        # Show both legends
        lines, labels = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines + lines2, labels + labels2, loc="center left", bbox_to_anchor=(1.06, 0.9))
        
        # Add subtle grid for better readability
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)
        
        plt.tight_layout()
        plt.show()
        
        # Print summary table
        print("\n=== DATASET COMPARISON SUMMARY ===")
        print(comparison_df.round(1))
        
        # Store for later use
        self.comparison_df = comparison_df.round(1)
        
        return self.comparison_df


    #########################################
    #########################################
    #########################################

    # OLD FUNCTIONS, USE ONLY PRECOLLAPSED DATA -> count too many phosphosites as no phosphosite collapse is performed

    def analyze_phosphoproteomics_enrichment_old(self, df_precollapse, subplot_index=None, ax=None, title="Phosphoenrichment Analysis"):
        """
        Parameters:
        df_precollapse: DataFrame with Spectronaut results (from Spectronaut Report.tsv file)
            load like this: df_precollapse = pd.read_csv("/Users/lisa/python/Raw_Data/nanoPhos data/nanoPhos_dilser_withEGF_repeat_10ng_Report.tsv", sep='\t')
        subplot_index: int or None
            If None, returns all 4 subplots.
            If int (0-3), returns only that subplot.
        ax: matplotlib.axes.Axes or None
            If provided and subplot_index != None, draws on this Axes instead of creating new figure
        
        Returns
        -------
        fig, ax or axes : matplotlib Figure and Axes
        
        Returns:
        tuple
            (unique_phosphopeptides_df, fig, axes)
            fig is None if ax was provided externally; axes is a list or single Axes depending on context.

            DataFrame with unique phosphopeptides and their localization score with site results (S/T/Y/high & low confidence sites)
            Creates 3 pie charts:
                - Phospho-peptide vs non-phospho-peptide
                - Class I peptides (>0.75 localization probability score) vs other (<=0.75)
                - Phosphorylated residue types: percentages of S/T/Y sites
            Creates 1 bar chart with phosphorylation multiplicity distribution (percentage of peptides with x p-sites)
        """
    
        # 1. Total peptides identified
        total_peptides = len(df_precollapse['EG.ModifiedSequence'].unique())
        print(f"\n=== ENRICHMENT SELECTIVITY ANALYSIS ===")
        print(f"1. Total unique peptides identified: {total_peptides}")


        # 2. Total phosphopeptides identified
            # Look for phosphorylation modifications in the modified sequence
            # Common phospho modifications: (UniMod:21) for phosphorylation
        phospho_pattern = r'\(UniMod:21\)|\[Phospho.*?\]|\(Phospho.*?\)|\+79\.966|\+80'

        # Create new column in dataframe that says True if the peptide is phosphorylated or False if not
        df_precollapse['is_phosphopeptide'] = df_precollapse['EG.ModifiedSequence'].str.contains(
            phospho_pattern, case=False, na=False, regex=True)

        # Create new dataframes that only contain phosphopeptides / no phosphopeptides
        phosphopeptides = df_precollapse[df_precollapse['is_phosphopeptide']]
        non_phosphopeptides = df_precollapse[~df_precollapse['is_phosphopeptide']]
            # same peptide with multiple precursors (different charge states) is listed multiple times!
            # for counting identified p-peptides, filter for unique ones!
            
        # Create a df with unique phosphopeptides
            # For each unique sequence, we take the observation with the highest confidence:
        unique_phosphopeptides_df = (phosphopeptides
                                    .loc[phosphopeptides.groupby('EG.ModifiedSequence')['EG.PTMAssayProbability'].idxmax()]
                                    .copy())
            # 43018 rows (=unique phosphopeptides identified) from 305982 rows in phosphopeptides (same peptide with different charge states)
            
        n_phosphopeptides = len(unique_phosphopeptides_df['EG.ModifiedSequence'])
        n_non_phosphopeptides = total_peptides - n_phosphopeptides
            
        print(f"2. Unique phosphopeptides identified: {n_phosphopeptides}")
        print(f"   Unique non-phosphopeptides identified: {n_non_phosphopeptides}")
        print(f"   Phosphopeptide enrichment: {n_phosphopeptides/total_peptides*100:.1f}%")


        # 3. Class I phosphopeptides (localization probability > 0.75)
            # Use EG.PTMAssayProbability for Class I determination
            # This column directly contains the localization confidence as a float (0-1)
            
        # Use EG.PTMAssayProbability for Class I determination - Fill NaN values with 0 (non-phosphopeptides)
        unique_phosphopeptides_df['PTM_localization'] = unique_phosphopeptides_df['EG.PTMAssayProbability'].fillna(0)
            
        # Count class I peptides (>0.75 localization probability)
        unique_phosphopeptides_df['PTM_localization'] = unique_phosphopeptides_df['EG.PTMAssayProbability'].fillna(0)
        class_I_peptides = unique_phosphopeptides_df[unique_phosphopeptides_df['PTM_localization'] > 0.75]
        n_class_I_peptides = len(class_I_peptides)
        percentage_class_I_peptides = n_class_I_peptides/n_phosphopeptides*100

        print(f"3. Unique class I phosphopeptides (localization > 0.75): {n_class_I_peptides}")
        print(f"   Class I peptide percentage: {n_class_I_peptides/n_phosphopeptides*100:.1f}% of phosphopeptides")

        print(f"   Average peptide localization confidence: {unique_phosphopeptides_df['PTM_localization'].mean():.3f}")
        print(f"   Median peptide localization confidence: {unique_phosphopeptides_df['PTM_localization'].median():.3f}")
        print(f"   Peptide Confidence distribution:")
        print(f"     >0.9: {sum(unique_phosphopeptides_df['PTM_localization'] > 0.9)} peptides ({sum(unique_phosphopeptides_df['PTM_localization'] > 0.9)/n_phosphopeptides*100:.1f}%)")
        print(f"     0.75-0.9: {sum((unique_phosphopeptides_df['PTM_localization'] > 0.75) & (unique_phosphopeptides_df['PTM_localization'] <= 0.9))} peptides ({percentage_class_I_peptides:.1f}%)")
        print(f"     <=0.75: {sum(unique_phosphopeptides_df['PTM_localization'] <= 0.75)} peptides ({100-percentage_class_I_peptides:.1f}%)")
        

        # 4. Analyze amino acid types (S/T/Y) and detect multiple phosphorylations
        # Work with unique phosphopeptides for consistency
        def analyze_phospho_sites(modified_seq, confidence_threshold=10):
            """
            Analyze phosphorylation sites in a modified sequence (EG.PTMLocalizationProbabilities - sequence and localization probabilities at each p-site, 
            e.g. # _S[Phospho (STY): 36.4%]ES[Phospho (STY): 63.6...)
            Count S, T, and Y p-sites in each peptide sequence
            Only count sites with confidence > threshold (default 10%)
            Returns dict with residue counts (S, T, Y), total phospho sites, and low confidence sites
            """
            if pd.isna(modified_seq):
                return {'S': 0, 'T': 0, 'Y': 0, 'high_confidence_sites': 0, 'low_confidence_sites': 0}
                
            # Find all phospho sites with their confidence percentage
            phospho_matches = list(re.finditer(r'([STY])\[Phospho \(STY\): ([0-9.]+)%\]', modified_seq))
                # Example: S[Phospho (STY): 85.2%] → residue='S', confidence=85.2

            residue_counts = {'S': 0, 'T': 0, 'Y': 0} # count how often each residue p-site occur in a peptide sequence
            low_confidence_count = 0
                
            for match in phospho_matches:
                residue = match.group(1)  # Extract S, T, or Y
                confidence = float(match.group(2))  # Extract confidence percentage
                
                # Optional: only count sites with >10% confidence
                if confidence > confidence_threshold:  
                    if residue in residue_counts:
                        residue_counts[residue] += 1
                else:
                    low_confidence_count += 1
                
                
            residue_counts['high_confidence_sites'] = sum(residue_counts.values()) # all p-sites with >=10% confidence
            residue_counts['low_confidence_sites'] = low_confidence_count # all p-sites with <10% confidence
            residue_counts['total_sites'] = (sum(residue_counts.values()) + low_confidence_count)/2
            return residue_counts        

        # Apply phosphosite analysis to get all phosphosites
            # Use the localization probabilities column which contains the actual sequence info
            # Apply with confidence filtering (default >10%)
            # create a new column phospho_analysis with the phosphosites (S/T/Y) in each peptide sequence:
        unique_phosphopeptides_df['phospho_analysis'] = unique_phosphopeptides_df['EG.PTMLocalizationProbabilities'].apply( # apply() takes each value from the EG.PTMLocalizationProbabilities column
            lambda x: analyze_phospho_sites(x, confidence_threshold=10)) 
            # lambda x: creates a temporary function that takes one input (x), adds the second parameter (confidence_threshold) and passes it to analyze_phospho_sites function
                # x represents each individual cell value (each peptide sequence)
            # analyze_phospho_sites(x, confidence_threshold=10) calls your function with that sequence and the threshold parameter added by lambda
        
        # Count total phosphosites
        n_total_phosphosites = unique_phosphopeptides_df['phospho_analysis'].apply(
            lambda x: x['total_sites']).sum()
        
        # Apply phosphosite analysis to get class I phosphosites
        class_I_peptides['phospho_analysis'] = class_I_peptides['EG.PTMLocalizationProbabilities'].apply(
            lambda x: analyze_phospho_sites(x, confidence_threshold=10))
        # Count Class I phosphosites
        class_I_phosphosites = class_I_peptides['phospho_analysis'].apply(
            lambda x: x['total_sites'])
        n_class_I_phosphosites = class_I_phosphosites.sum()

        # Get S/T/Y sites
        # Extract individual counts from the phospho_analysis column (contains S, T, Y sites, high_confidence_sites, low_confidence_sites, total sites)
        unique_phosphopeptides_df['total_sites'] = unique_phosphopeptides_df['phospho_analysis'].apply(
            lambda x: x['total_sites']) # extract total p-sites
        unique_phosphopeptides_df['high_confidence_sites'] = unique_phosphopeptides_df['phospho_analysis'].apply(
            lambda x: x['high_confidence_sites']) # extract high-confidence p-sites
        unique_phosphopeptides_df['low_confidence_sites'] = unique_phosphopeptides_df['phospho_analysis'].apply(
            lambda x: x['low_confidence_sites']) # extract low_confidence p-sites
        unique_phosphopeptides_df['S_sites'] = unique_phosphopeptides_df['phospho_analysis'].apply(lambda x: x['S'])  # extract S p-sites (with confidence >10%)
        unique_phosphopeptides_df['T_sites'] = unique_phosphopeptides_df['phospho_analysis'].apply(lambda x: x['T'])  # extract T p-sites (with confidence >10%)
        unique_phosphopeptides_df['Y_sites'] = unique_phosphopeptides_df['phospho_analysis'].apply(lambda x: x['Y'])  # extract Y p-sites (with confidence >10%)


        # Sum up all residue types across all unique peptides
        total_s = unique_phosphopeptides_df['S_sites'].sum()
        total_t = unique_phosphopeptides_df['T_sites'].sum()
        total_y = unique_phosphopeptides_df['Y_sites'].sum()
        total_high_confidence_sites = total_s + total_t + total_y
        total_low_confidence_sites = unique_phosphopeptides_df['low_confidence_sites'].sum()

        print(f"4. Phosphorylation site by residue type:")
        print(f"   Class I phosphosites (>75%): {n_class_I_phosphosites:.0f} ({n_class_I_phosphosites/n_total_phosphosites*100:.1f}%)")
        print(f"   High-confidence sites (>10%): {total_high_confidence_sites} ({total_high_confidence_sites/n_total_phosphosites*100:.1f}%)")
        print(f"   Low-confidence sites (≤10%): {total_low_confidence_sites} ({total_low_confidence_sites/n_total_phosphosites*100:.1f}%)")
        print(f"   Total annotated sites: {n_total_phosphosites:.0f}")
            
        print(f"   Serine (S): {total_s} ({total_s/total_high_confidence_sites*100:.1f}%)")
        print(f"   Threonine (T): {total_t} ({total_t/total_high_confidence_sites*100:.1f}%)")
        print(f"   Tyrosine (Y): {total_y} ({total_y/total_high_confidence_sites*100:.1f}%)")


        # 5. Multiple phosphorylation analysis (already calculated above)
        phospho_site_distribution = unique_phosphopeptides_df['high_confidence_sites'].value_counts().sort_index()
            # for each peptide sequence count number of high confidence p-sites
            # sort by number of p-sites (e.g. start with 0, 1, 2, ...)
            
        # Count number of peptides with multiple phosphorylations (e.g. number of peptides with 1, 2, 3, ... p-sites)
        print(f"5. Phosphorylation multiplicity:")
        for n_sites, count in phospho_site_distribution.items():
            if n_sites > 0:
                percentage = count / len(unique_phosphopeptides_df) * 100
                multiplicity = "mono" if n_sites == 1 else "multiple"
                print(f"   {multiplicity}-phosphorylated ({n_sites} sites): {count} peptides ({percentage:.1f}%)")


        # Sort unique_phosphopeptides_df by localization score and pass it to self so that it can be returned at the end with the plots (fig, axes)
        self.unique_phosphopeptides_df = unique_phosphopeptides_df.sort_values('PTM_localization')


        # ---- Create summary statistics ----
        summary_stats = {
            'Total_Peptides': total_peptides,
            'Phosphopeptides': n_phosphopeptides,
            'Non_Phosphopeptides': n_non_phosphopeptides,
            'Enrichment_Percentage': n_phosphopeptides/total_peptides*100,
            'Class_I_Peptides': n_class_I_peptides, # Number of peptides with >0.75 localization
            'Class_I_Peptide_Percentage': n_class_I_peptides/n_phosphopeptides*100 if n_phosphopeptides > 0 else 0,
            'Class_I_Phosphosites': n_class_I_phosphosites, # Number of phosphosites in those peptides
            'Class_I_Phosphosite_Percentage': n_class_I_phosphosites/n_total_phosphosites*100 if n_total_phosphosites > 0 else 0,
            'Serine_Sites': total_s,
            'Threonine_Sites': total_t,
            'Tyrosine_Sites': total_y,
            'Total_Phospho_Sites': n_total_phosphosites,
            'Mono_Phosphopeptides': phospho_site_distribution.get(1, 0),
            'Multi_Phosphopeptides': sum(phospho_site_distribution[phospho_site_distribution.index > 1])
        }
            
        # Save summary to file
        summary_df = pd.DataFrame([summary_stats])
        # summary_df.to_csv('phosphoproteomics_summary_stats.csv', index=False)
            
        print(f"\n--- SUMMARY ---")
        print(summary_df)
        #print(f"Analysis complete! Summary statistics saved to 'phosphoproteomics_summary_stats.csv'")
        #print(f"Plots saved to 'phosphoproteomics_enrichment_analysis.png'")
        print(f"\nNote: All counts are based on unique peptide sequences.")
        print(f"Multiple observations/precursors of the same sequence (different charges) are counted once.")



        # ---- Create summary plots ----
        def plot_subplot(ax, idx, custom_title=None):
            """Helper function to draw a single subplot by index."""
            if idx == 0:
                # Plot 1: Enrichment overview
                enrichment_data = [n_phosphopeptides, n_non_phosphopeptides]
                enrichment_labels = ['Phospho\npeptide', 'Non-phospho\npeptide']
                ax.pie(enrichment_data, labels=enrichment_labels, autopct='%1.1f%%', startangle=90, 
                            textprops={'fontsize': 13})  # <-- controls font size for both labels and percentages)
                ax.set_title(custom_title or 'Peptide Enrichment Selectivity', fontsize=14)
                
                #class_peptide_data = [len(class_I_peptides), n_phosphopeptides - len(class_I_peptides)]
                #class_peptide_labels = ['Class I \n(>0.75)', 'Other \n(<0.75)']
                #ax.pie(class_peptide_data, labels=class_peptide_labels, autopct='%1.1f%%', startangle=90, colors=('green', 'pink'), textprops={'fontsize': 13})
                #ax.set_title(custom_title or 'Phosphopeptide Localization Quality', fontsize=14)
        
            elif idx == 1:
                # Plot 2: Class I vs other phosphopeptides
                class_site_data = [n_class_I_phosphosites, n_total_phosphosites - n_class_I_phosphosites]
                class_site_labels = ['Class I \n(>0.75)', 'Other \n(<0.75)']
                ax.pie(class_site_data, labels=class_site_labels, autopct='%1.1f%%', startangle=90, colors=('green', 'pink'), textprops={'fontsize': 13})
                ax.set_title(custom_title or 'Phosphosite Localization Quality', fontsize=14)
            
            elif idx == 2:
                # Plot 3: Residue type distribution
                residue_data = [total_s, total_t, total_y]
                residue_labels = ['Serine', 'Threonine', 'Tyrosine']
                colors = sns.color_palette("Blues")
                ax.pie(residue_data, labels=residue_labels, autopct='%1.1f%%', startangle=90, colors=colors, textprops={'fontsize': 13})
                ax.set_title(custom_title or 'Phosphorylated Residue Types', fontsize=14)
            
            elif idx == 3:
                # Plot 4: Multiplicity distribution
                multiplicity_counts = phospho_site_distribution[phospho_site_distribution.index > 0]
                # Limit to first 5 bars (1 to 5 sites)
                multiplicity_counts_limited = multiplicity_counts.head(5)
                total_phosphopeptides = multiplicity_counts.sum() # Use total for percentage calculation
                multiplicity_percentages = (multiplicity_counts_limited / total_phosphopeptides) * 100
                bars = ax.bar(range(len(multiplicity_percentages)), multiplicity_percentages.values, color='darkblue')
                ax.set_xticks(range(len(multiplicity_percentages)))
                ax.set_xticklabels([f'{n} sites' for n in multiplicity_percentages.index])
                ax.set_title(custom_title or 'Phosphorylation Multiplicity (1-5 sites)', fontsize=14)
                ax.set_ylabel('Percentage of Phosphopeptides (%)', fontsize=13)

                # Add percentage labels on top of bars
                for bar, percentage in zip(bars, multiplicity_percentages.values):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                                f'{percentage:.1f}%', 
                                ha='center', va='bottom', fontsize=9)
                    
                # Show info about excluded data if any: add a small text note in the top-right corner showing what percentage of peptides have >5 phosphorylation sites (if any)
                total_shown = multiplicity_percentages.sum()
                if total_shown < 99.9:  # Account for rounding
                    excluded_percentage = 100 - total_shown
                    ax.text(0.98, 0.98, f'>{len(multiplicity_counts_limited)} sites: {excluded_percentage:.1f}%', 
                                transform=ax.transAxes, ha='right', va='top', 
                                fontsize=8, style='italic')

        # Draw plots
        if subplot_index is None:
            # Default: Draw all four subplots with default titles
            fig, axes = plt.subplots(1, 4, figsize=(24, 5))
            fig.suptitle(title, fontsize=18, y=0.98)
            for idx in range(4):
                plot_subplot(axes[idx], idx)
            plt.subplots_adjust(top=0.90) # add top margin for title
            fig.tight_layout()
            return self.unique_phosphopeptides_df, fig, axes
        else:
            # Plot a single subplot with custom title
            if ax is None:
                fig, single_ax = plt.subplots(figsize=(6, 4))
                plot_subplot(single_ax, subplot_index, custom_title=title)
                return self.unique_phosphopeptides_df, fig, single_ax
            else:
                plot_subplot(ax, subplot_index, custom_title=title)
                return self.unique_phosphopeptides_df, ax
            







    def compare_phosphoproteomics_datasets_old(self, dataset_dict, confidence_threshold=10):
        """
        Compare multiple phosphoproteomics datasets
        
        Parameters:
        dataset_dict: Dictionary with dataset names as keys and DataFrames as values
                    e.g., {'200ng': df1, '500ng': df2, '1ug': df3}
        confidence_threshold: Minimum confidence for phosphosite counting (default 10%)
        
        Returns:
        comparison_df: DataFrame with all metrics for comparison
        Bar plot: with percentages of non-phosphopeptides & phosphopeptides as well as non-class I phosphosites and class I phosphosites & plotted line with median CV values per analyzed parameter/dataset 
        """
        
        def analyze_phosphoproteomics_enrichment_single_dataset(df, name): # Similar to calculations in function analyze_phosphoproteomics_enrichment()
            """Analyze a single dataset and return metrics"""
            print(f"Analyzing {name}...")
            
            # Remove decoys
            df_filtered = df[df['EG.IsDecoy'] == False].copy()
            
            # Identify phosphopeptides
            phospho_pattern = r'\[Phospho \(STY\)'
            df_filtered['is_phosphopeptide'] = df_filtered['EG.ModifiedSequence'].str.contains(
                phospho_pattern, case=False, na=False, regex=True
            )
            
            phosphopeptides_all = df_filtered[df_filtered['is_phosphopeptide']]
            non_phosphopeptides_all = df_filtered[~df_filtered['is_phosphopeptide']]
            
            # Get unique sequences
            n_total_peptides = len(df_filtered['EG.ModifiedSequence'].unique())
            n_phosphopeptides = len(phosphopeptides_all['EG.ModifiedSequence'].unique())
            n_non_phosphopeptides = len(non_phosphopeptides_all['EG.ModifiedSequence'].unique())
            
            # Get unique phosphopeptides with best confidence
            unique_phosphopeptides_df = (phosphopeptides_all
                                    .loc[phosphopeptides_all.groupby('EG.ModifiedSequence')['EG.PTMAssayProbability'].idxmax()]
                                    .copy())
            
            # Class I peptide analysis
            unique_phosphopeptides_df['PTM_localization'] = unique_phosphopeptides_df['EG.PTMAssayProbability'].fillna(0)
            class_I_peptides = unique_phosphopeptides_df[unique_phosphopeptides_df['PTM_localization'] > 0.75]
            n_class_I_peptides = len(class_I_peptides)

            # Median CV values
            # Create dataframe/matrix with samples as columns (long sample names in R.FileName) and EG.PrecursorId as index and EG.TotalQuantity (Settings) as values (similar to phospho_qc_analysis)
            df_by_precursor = pd.pivot_table(
                df, index="EG.PrecursorId", columns="R.FileName",
                values="EG.TotalQuantity (Settings)", aggfunc="first"
            ).rename_axis(None, axis=0).rename_axis(None, axis=1)
                # .rename_axis(None, axis=0) removes the index name (EG.PrecursorId)
                # .rename_axis(None, axis=1) removes the column name (R.FileName)

            # Logarithmise EG.TotalQuantity (Settings) values
            df_by_precursor = np.log2(df_by_precursor)

            # Calculate CV values for each precursor (across samples/conditions) and then median CV value for whole dataset
            cv_values = []
            for _, row in df_by_precursor.iterrows(): # iterates through all precursors/phosphosites
                values = row.dropna()
                if len(values) > 1:
                    cv = np.power(2, values).std() / np.power(2, values).mean()
                    cv_values.append(cv)
            median_cv = np.median(cv_values)*100 # in percent


            # Phosphosite analysis (S/T/Y) with confidence filtering
            def analyze_phospho_sites(modified_seq, confidence_threshold):
                if pd.isna(modified_seq):
                    return {'S': 0, 'T': 0, 'Y': 0, 'high_confidence_sites': 0, 'low_confidence_sites': 0}
                
                phospho_matches = list(re.finditer(r'([STY])\[Phospho \(STY\): ([0-9.]+)%\]', modified_seq))
                
                residue_counts = {'S': 0, 'T': 0, 'Y': 0}
                low_confidence_count = 0
                
                for match in phospho_matches:
                    residue = match.group(1) # Extract S, T, or Y
                    confidence = float(match.group(2)) # Extract confidence percentage
                    
                    if confidence > confidence_threshold:
                        if residue in residue_counts:
                            residue_counts[residue] += 1
                    else:
                        low_confidence_count += 1
                
                residue_counts['high_confidence_sites'] = sum(residue_counts.values())
                residue_counts['low_confidence_sites'] = low_confidence_count
                residue_counts['total_sites'] = (sum(residue_counts.values()) + low_confidence_count)/2
                return residue_counts
            
            # Apply phosphosite analysis to get all phosphosites
            unique_phosphopeptides_df['phospho_analysis'] = unique_phosphopeptides_df['EG.PTMLocalizationProbabilities'].apply(
                lambda x: analyze_phospho_sites(x, confidence_threshold)
            )
            # Count total phosphosites
            n_total_phosphosites = unique_phosphopeptides_df['phospho_analysis'].apply(
                lambda x: x['total_sites']
            ).sum()
            
            # Apply phosphosite analysis to get class I phosphosites
            class_I_peptides['phospho_analysis'] = class_I_peptides['EG.PTMLocalizationProbabilities'].apply(
                lambda x: analyze_phospho_sites(x, confidence_threshold)
            )
            # Count Class I phosphosites
            n_class_I_phosphosites = class_I_peptides['phospho_analysis'].apply(
                lambda x: x['total_sites']
            ).sum()
            
            return {
                'Dataset': name,
                'Total_Peptides': n_total_peptides,
                'Phosphopeptides': n_phosphopeptides,
                'Non_Phosphopeptides': n_non_phosphopeptides,
                'Class_I_Peptides': n_class_I_peptides, # Number of peptides with >0.75 localization
                'Class_I_Peptide_Percentage': n_class_I_peptides/n_phosphopeptides*100 if n_phosphopeptides > 0 else 0,
                'Class_I_Phosphosites': n_class_I_phosphosites, # Number of phosphosites in those peptides
                'Class_I_Phosphosite_Percentage': n_class_I_phosphosites/n_total_phosphosites*100 if n_total_phosphosites > 0 else 0,
                'Total_Phosphosites': n_total_phosphosites,
                'Enrichment_Percentage': (n_phosphopeptides / n_total_peptides) * 100,
                'Median_CV': median_cv
            }
        


        # ==== Analyze all datasets ====
        results = []
        for name, df in dataset_dict.items():
            result = analyze_phosphoproteomics_enrichment_single_dataset(df, name)
            results.append(result)
        
        # Create comparison DataFrame
        comparison_df = pd.DataFrame(results)
        
        # Create the comparison plot - Single plot with grouped bars
        fig, ax = plt.subplots(1, 1, figsize=(15, 8))
        
        datasets = comparison_df['Dataset']
        x = np.arange(len(datasets))
        width = 0.35  # Width of bars
        
        # Bar 1: Peptide Overview (Stacked: Non-phospho + Phospho)
        bars1_bottom = ax.bar(x - width/2, comparison_df['Non_Phosphopeptides'], width, 
                            label='Non-phosphopeptides', color='lightgray', alpha=0.8)
        bars1_top = ax.bar(x - width/2, comparison_df['Phosphopeptides'], width,
                        bottom=comparison_df['Non_Phosphopeptides'],
                        label='Phosphopeptides', color='steelblue', alpha=0.8)
        
        # Bar 2: Phosphosite Quality (Stacked: Non-Class I + Class I)
        non_class_I = comparison_df['Total_Phosphosites'] - comparison_df['Class_I_Phosphosites']
        bars2_bottom = ax.bar(x + width/2, non_class_I, width,
                            label='Non-Class I phosphosites (<75%)', color='lightcoral', alpha=0.8)
        bars2_top = ax.bar(x + width/2, comparison_df['Class_I_Phosphosites'], width,
                        bottom=non_class_I,
                        label='Class I phosphosites (>75%)', color='darkred', alpha=0.8)
        
        # Add value labels on bars
        # Labels for peptide bars (left bars)
        for i, (total, phospho, enrichment) in enumerate(zip(
            comparison_df['Total_Peptides'], 
            comparison_df['Phosphopeptides'],
            comparison_df['Enrichment_Percentage']
        )):
            # Total count on top
            #ax.text(i - width/2, total + total*0.02, f'{total:,}', 
            #       ha='center', va='bottom', fontweight='bold', fontsize=10)
            # Enrichment percentage in middle of phosphopeptide bar
            ax.text(i - width/2, total-0.5*phospho, f'{enrichment:.1f}\n%', 
                ha='center', va='center', fontsize=10, fontweight='bold')
        
        # Labels for phosphosite bars (right bars)  
        for i, (total_sites, class_I, class_I_pct) in enumerate(zip(
            comparison_df['Total_Phosphosites'],
            comparison_df['Class_I_Phosphosites'],
            comparison_df['Class_I_Phosphosite_Percentage']
        )):
            # Total count on top
            #ax.text(i + width/2, total_sites + total_sites*0.02, f'{total_sites:,}', 
            #       ha='center', va='bottom', fontweight='bold', fontsize=10)
            # Class I percentage in middle of class_I bar
            if total_sites > 0:
                ax.text(i + width/2, total_sites-0.5*class_I, f'{class_I_pct:.1f}\n%', 
                    ha='center', va='center', fontsize=10, fontweight='bold')

        # Add median CV values 
        median_cvs = comparison_df['Median_CV'].tolist()

        # Create secondary axis for median CV values
        ax2 = ax.twinx()
        ax2.set_ylabel("Median CV (%)", fontsize=12)
        #ax2.set_ylim(0, 55)

        # Plot median CV
        ax2.plot(x, median_cvs, marker="s", color="darkgreen", label="Median CV (%)")

        # Add median values as labels
        for xi, cv in zip(x, median_cvs):
            ax2.text(xi, cv + 1, f"{cv:.1f}%", ha="center", va="bottom", fontsize=10, fontweight='bold', color="darkgreen")

        # Formatting
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title('Comparison of Analyzed Parameters', fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, rotation=45, ha='right')

        # Show both legends
        lines, labels = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines + lines2, labels + labels2, loc="center left", bbox_to_anchor=(1.06, 0.9))

        # Add subtle grid for better readability
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)
        
        plt.tight_layout()
        #plt.savefig('phosphoproteomics_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print summary table
        print("\n=== DATASET COMPARISON SUMMARY ===")
        print(comparison_df.round(1))
        
        # Save comparison data
        #comparison_df.to_csv('phosphoproteomics_comparison_summary.csv', index=False)

        # modify comparison_df to self.comparison_df in order to return it for later use
        self.comparison_df = comparison_df.round(1)
        
        return self.comparison_df
    



