import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse # for ellipses in PCA scatter plot
import seaborn as sns
from scipy import stats
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests # for FDR correction
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Use class to group all related methods/functions for PhosphoProteomics QC together (like a toolbox)
# The class can store data that persists between method calls, so you don't have to keep passing the same dataframes around
# The analysis can be run step-by-step while keeping track of the progress
class PhosphoProteomicsQC:
    # Initialize empty storage containers for your data
    def __init__(self):
        self.sample_info = None # stores the metadata about samples/conditions
        self.data = None # stores the dataframe with experimental results
        # self refers to the specific instance of the class (e.g. the sample_info that belongs to this specific analysis)

    # Get sample columns
    def get_sample_columns(self, df, exclude_cols=None):
        """
        Automatically identify sample columns in a pivoted dataframe
        
        Parameters:
        df: DataFrame after phosphosite collapse with sample columns and collumns from phosphosite collapse
        exclude_cols: List of column names to exclude (peptide collapse columns)
        
        Returns:
        List of sample column names
        """

        if exclude_cols is None:
            # Default peptide collapse columns to exclude
            exclude_cols = ['PTM_Collapse_key', 'Protein_group', 'Gene_group', 'kinase_sequence', 
                        'UPD_seq', 'PTM_localization']
        
        # Get all columns except the excluded ones
        self.sample_cols = [col for col in df.columns if col not in exclude_cols]
            # self. to store in the class instance for later use (access this data later in other methods or from outside the class)
        
        return self.sample_cols # also return sample_info for immediate use


    def get_sample_columns_whole_proteome(self, df):
        """
        Automatically identify sample columns in a dataframe
        
        Parameters:
        df: DataFrame before phosphosite collapse / whole proteome data with precursors in rows and columns from Spectronaut report 
        (necessary here: "EG.ModifiedSequence", "R.FileName", and "EG.TotalQuantity (Settings)")
        
        Returns:
        List of sample column names
        """

        # Create pivot dataframe with sample names (R.Filename) in columns to extract the sample names from the column headers
        sample_data = pd.pivot_table(
            df, index="EG.ModifiedSequence", columns="R.FileName",
            values="EG.TotalQuantity (Settings)", aggfunc="first"
        ).rename_axis(None, axis=0).rename_axis(None, axis=1) 
            # .rename_axis(None, axis=0) removes the index name (EG.ModifiedSequence);
            # .rename_axis(None, axis=1) removes the column name (R.FileName).

        # Get all columns
        self.sample_cols = [col for col in sample_data.columns]
            # self. to store in the class instance for later use (access this data later in other methods or from outside the class)
        
        return self.sample_cols # also return sample_info for immediate use



    def create_sample_metadata(self, sample_columns, conditions, replicates):
        """
        Create sample metadata dataframe

        Parameters:
        sample_columns: list of sample column names
        """
        
        sample_info = []
        sample_counter = 0
        
        for condition in conditions:
            for replicate in replicates:
                sample_info.append({
                    'Sample': f'Sample_{sample_counter+1:02d}',
                    'Sample_Name': sample_columns[sample_counter],
                    'Condition': condition,
                    'Replicate': replicate,
                    'Treatment': condition.split('+')[0] if '+' in condition else condition.split('-')[0],
                    'Status': 'Treated' if '+' in condition else 'Control',
                    'Condition_Rep': f'{condition}_Rep{replicate}' # Creating a new column combining 'condition' and 'replicate' for plotting later
                })
                sample_counter += 1
        
        self.sample_info = pd.DataFrame(sample_info)
        return self.sample_info
    

    def prepare_precollapsed_df_for_analysis(self, df, sample_info):
        """
        Prepare precollapsed df for easier analysis and plotting:
        - columns: samples (R.FileName) with intensity values in EG.TotalQuantity (Settings)
        - rows/index: EG.PrecursorId
        - perform log2 on intensity values
        - rename column headers from long sample names to shorter Condition_Rep values

        Parameters:
        df: DataFrame before phosphosite collapse with precursors of all identified peptides (phosphorylated and not) in rows and several columns with Spectronaut analysis results (e.g. EG.PrecursorId, R.FileName, EG.TotalQuantity (Settings))
        sample_columns: list of sample column names
        sample_info: dataframe with the columns Sample (short), Sample_Name (long), Condition, Replicate, Treatment, Status, Condition_Rep
        """
        # Step 1: Create dataframe/matrix with samples as columns (long sample names in R.FileName) and EG.PrecursorId as index and EG.TotalQuantity (Settings) as values
        sample_data = pd.pivot_table(
            df, index="EG.PrecursorId", columns="R.FileName",
            values="EG.TotalQuantity (Settings)", aggfunc="first" # each precursor occurs only once per sample, so all precursors are kept/not aggregated, just reshaped!
        ).rename_axis(None, axis=0).rename_axis(None, axis=1) 
            # .rename_axis(None, axis=0) removes the index name (EG.PrecursorId);
            # .rename_axis(None, axis=1) removes the column name (R.FileName).

        # Logarithmise EG.TotalQuantity (Settings) values
        sample_data = np.log2(sample_data)

        # Change column headers from long sample names to shorter 'Condition_Rep' values created in sample_info:
        name_mapping = dict(zip(sample_info['Sample_Name'], sample_info['Condition_Rep'])) # Create mapping from long names to short names

        # Rename columns in your dataframe
        sample_data_renamed = sample_data.rename(columns=name_mapping)

        # Keep only those columns that exist in sample_info['Condition_Rep']
        valid_columns = sample_info['Condition_Rep'].unique()
        sample_data_renamed = sample_data_renamed.loc[:, sample_data_renamed.columns.isin(valid_columns)]

        self.sample_data_renamed = sample_data_renamed

        return self.sample_data_renamed
    
    def prepare_precollapsed_df_for_analysis_include_run(self, df, sample_info): # -> use when the sample picking was randomized to also include the run number!!!
        """
        Prepare precollapsed df for easier analysis and plotting:
        - columns: samples (R.FileName) with intensity values in EG.TotalQuantity (Settings)
        - rows/index: EG.PrecursorId
        - perform log2 on intensity values
        - rename column headers from long sample names to shorter Condition_Rep_Run values
        -> use when the sample picking was randomized to also include the run number!!!

        Parameters:
        df: DataFrame before phosphosite collapse with precursors of all identified peptides (phosphorylated and not) in rows and several columns with Spectronaut analysis results (e.g. EG.PrecursorId, R.FileName, EG.TotalQuantity (Settings))
        sample_columns: list of sample column names
        sample_info: dataframe with the columns Sample (short), Sample_Name (long), Condition, Replicate, Treatment, Status, Condition_Rep_Run
        """
        # Step 1: Create dataframe/matrix with samples as columns (long sample names in R.FileName) and EG.PrecursorId as index and EG.TotalQuantity (Settings) as values
        sample_data = pd.pivot_table(
            df, index="EG.PrecursorId", columns="R.FileName",
            values="EG.TotalQuantity (Settings)", aggfunc="first"
        ).rename_axis(None, axis=0).rename_axis(None, axis=1) 
            # .rename_axis(None, axis=0) removes the index name (EG.PrecursorId);
            # .rename_axis(None, axis=1) removes the column name (R.FileName).

        # Logarithmise EG.TotalQuantity (Settings) values
        sample_data = np.log2(sample_data)

        # Change column headers from long sample names to shorter 'Condition_Rep_Run' values created in sample_info:
        name_mapping = dict(zip(sample_info['Sample_Name'], sample_info['Condition_Rep_Run'])) # Create mapping from long names to short names

        # Rename columns in your dataframe
        sample_data_renamed = sample_data.rename(columns=name_mapping)

        # Keep only those columns that exist in sample_info['Condition_Rep_Run']
        valid_columns = sample_info['Condition_Rep_Run'].unique()
        sample_data_renamed = sample_data_renamed.loc[:, sample_data_renamed.columns.isin(valid_columns)]

        self.sample_data_renamed = sample_data_renamed

        return self.sample_data_renamed


    def prepare_collapsed_df_for_analysis(self, df, sample_columns, sample_info):
        """
        Prepare collapsed df for easier analysis and plotting:
        - keep only sample_columns with log2 intensities of phosphosites
        - keep PTM_Collapse_key the index of the dataframe
        - rename column headers from long sample names to shorter Condition_Rep values

        Parameters:
        df: DataFrame after phosphosite collapse with sample columns and columns from phosphosite collapse
        sample_columns: list of sample column names
        sample_info: dataframe with the columns Sample (short), Sample_Name (long), Condition, Replicate, Treatment, Status, Condition_Rep
        """
        # Create dataframe with samples as columns and phosphosites as rows and keep PTM_Collapse_key as index
        sample_data = df.set_index('PTM_Collapse_key')[sample_columns] # keep only sample columns (remove columns from phosphosite collapse)

        # Change column headers from long sample names to shorter 'Condition_Rep' values created in sample_info_denys/lisa:
        name_mapping = dict(zip(sample_info['Sample_Name'], sample_info['Condition_Rep'])) # Create mapping from long names to short names

        # Rename columns in your dataframe
        sample_data_renamed = sample_data.rename(columns=name_mapping)

        # Keep only those columns that exist in sample_info['Condition_Rep']
        valid_columns = sample_info['Condition_Rep'].unique()
        sample_data_renamed = sample_data_renamed.loc[:, sample_data_renamed.columns.isin(valid_columns)]

        self.sample_data_renamed = sample_data_renamed

        return self.sample_data_renamed
    
    def prepare_collapsed_df_for_analysis_include_run(self, df, sample_columns, sample_info): # -> use when the sample picking was randomized to also include the run number!!!
        """
        Prepare collapsed df for easier analysis and plotting:
        - keep only sample_columns with log2 intensities of phosphosites
        - keep PTM_Collapse_key the index of the dataframe
        - rename column headers from long sample names to shorter Condition_Rep_Run values
        -> use when the sample picking was randomized to also include the run number!!!

        Parameters:
        df: DataFrame after phosphosite collapse with sample columns and columns from phosphosite collapse
        sample_columns: list of sample column names
        sample_info: dataframe with the columns Sample (short), Sample_Name (long), Condition, Replicate, Treatment, Status, Condition_Rep_Run
        """
        # Create dataframe with samples as columns and phosphosites as rows and keep PTM_Collapse_key as index
        sample_data = df.set_index('PTM_Collapse_key')[sample_columns] # keep only sample columns (remove columns from phosphosite collapse)

        # Change column headers from long sample names to shorter 'Condition_Rep_Run' values created in sample_info_denys/lisa:
        name_mapping = dict(zip(sample_info['Sample_Name'], sample_info['Condition_Rep_Run'])) # Create mapping from long names to short names

        # Rename columns in your dataframe
        sample_data_renamed = sample_data.rename(columns=name_mapping)

        # Keep only those columns that exist in sample_info['Condition_Rep_Run']
        valid_columns = sample_info['Condition_Rep_Run'].unique()
        sample_data_renamed = sample_data_renamed.loc[:, sample_data_renamed.columns.isin(valid_columns)]

        self.sample_data_renamed = sample_data_renamed

        return self.sample_data_renamed
    


    def missing_value_plots(self, sample_data_renamed, sample_info, conditions, subplot_index=None, ax=None, title="Missing Value Analysis"):
        """
        Generates missing value QC plots.
        Works for dataframes with either 'Condition_Rep' or 'Condition_Rep_Run' as columns.
        
        Parameters
        ----------
        sample_data_renamed : pd.DataFrame
            Data with samples as columns and precursors as rows.
        sample_info : pd.DataFrame
            Metadata for samples, must contain 'Condition' and 'Condition_Rep'.
        conditions : list
            Ordered list of conditions for plotting.
        title : str
            Title for full figure (when subplot_index=None) or single subplot (when subplot_index is int).
        subplot_index : int or None
            If None, returns all 4 subplots.
            If int (0-3), returns only that subplot.
        ax : matplotlib.axes.Axes or None
            If provided and subplot_index != None, draws on this Axes.
        
        Returns
        -------
        fig, ax or axes : matplotlib Figure and Axes
        """
        
        # Calculate missing percentages per sample and precursor
        missing_per_sample = (sample_data_renamed.isnull().sum() / len(sample_data_renamed) * 100)
            ## sample_data_renamed.isnull().sum(): Count NaN values per sample (column) -> how many precursors are missing in this sample?
            ## len(sample_data_renamed): Total number of precursors (result: 28,653)
        
        missing_per_row = (sample_data_renamed.isnull().sum(axis=1) / sample_data_renamed.shape[1] * 100)
            ## sample_data_renamed.isnull().sum(axis=1): Count NaN values per precursor (row) -> in how many samples is this precursor missing?
            ## sample_data_renamed.shape[1]: Total number of samples (result: 16)

        # --- Adapt column handling ---
        colnames = pd.Index(missing_per_sample.index)

        def extract_condition_rep(name):
            parts = name.split("_")
            if parts[-1].isdigit():  # only remove the Run number after the underscore if final part is digits
                return "_".join(parts[:-1])
            else:
                return name

        condition_rep = colnames.map(extract_condition_rep)

        # Calculate missing percentages per condition
        # Join missing % per sample with sample_info
        sample_missing_df = pd.DataFrame({
            'ColumnName': colnames,
            'Condition_Rep': condition_rep,
            'missing_percent': missing_per_sample.values}) 
            # create new dataframe with 2 columns 'Sample_Name' and 'missing_percent' (missing percentage of precursors per sample)

        sample_missing_df = sample_missing_df.merge(sample_info, on='Condition_Rep') # adds columns 'Sample', 'Condition', 'Replicate', 'Treatment', and 'Status' from sample_info dataframe
        
        # Group samples by condition ('EGF+', 'EGF-', 'ASP+', 'ASP-') and compute average missing %
        missing_per_condition = sample_missing_df.groupby('Condition')['missing_percent'].mean()
        
        # Reorder the missing values data similar to the order in conditions list
        missing_per_condition = missing_per_condition.reindex(conditions)

        # Create missing value dataframes for missing value heatmap
        missing_data = sample_data_renamed.isnull().astype(int)
            ## sample_data_renamed contains phosphopeptide intensity values (numbers) or NaN
            ## .isnull() converts numbers to False and NaN to True
            ## .astype(int) converts True/False to 1 (missing)/0 (detected)

        def plot_subplot(ax, idx, custom_title=None):
            """Helper function to draw a single subplot by index."""
            if idx == 0:
                # Bar chart- Missing values per sample
                colors = ['green' if x < 10 else 'orange' if x < 30 else 'red'
                        for x in missing_per_sample] # Color-code bars based on missing value thresholds
                missing_per_sample.plot(kind='bar', ax=ax, color=colors)
                ax.set_title(custom_title or 'Missing Values per Sample (%)')
                ax.set_xlabel('Samples')
                ax.set_ylabel('Missing %')
                ax.tick_params(axis='x', rotation=45)
                for label in ax.get_xticklabels():
                    label.set_ha('right')
                ## Percentages > 30/40%: Failed samples, consider excluding
                ## Pattern across run oder: Random = OK, trend = instrument problems

            elif idx == 1:
                # Histogram - Distribution of missing values per precursor
                ax.hist(missing_per_row, bins=30, color='skyblue', alpha=0.7)
                ax.set_title(custom_title or 'Distribution of Missing Values per Precursor')
                ax.set_xlabel('Missing Values per Precursor (%)')
                ax.set_ylabel('Count')
                ## Left sharp peak at 0-10%: Many precursors with few missing values (reliable peptides)
                ## Right tail: Few precursors with many missing values (unreliable peptides)

            elif idx == 2:
                # Missing Value Heatmap (Pattern Visualization)
                sns.heatmap(missing_data, cmap='Reds', ax=ax, # for each missing value red field, otherwise white
                            cbar_kws={'label': 'Missing (1) vs Present (0)'},
                            yticklabels=False)
                ax.set_title(custom_title or 'Missing Value Pattern')
                ax.tick_params(axis='x', rotation=45)
                for label in ax.get_xticklabels():
                    label.set_ha('right')

            elif idx == 3:
                # Average missing values per condition
                missing_df = missing_per_condition.reset_index() # Convert to DataFrame format for seaborn (to use Set2 for color coding of conditions)
                missing_df.columns = ['Condition', 'Missing_Percent']
                sns.barplot(data=missing_df, x='Condition', y='Missing_Percent',
                            hue='Condition', ax=ax, palette='Set2', legend=False)
                ax.set_title(custom_title or 'Average Missing Values per Condition (%)')
                ax.set_ylabel('Missing %')
                ax.tick_params(axis='x', rotation=45)

        if subplot_index is None:
            # Default: Draw all 4 subplots with default titles
            fig, axes = plt.subplots(1, 4, figsize=(24, 6))
            fig.suptitle(title, fontsize=16, y=0.98)
            for idx in range(4):
                plot_subplot(axes[idx], idx)
            plt.subplots_adjust(top=0.90) # add top margin for title
            fig.tight_layout()
            return fig, axes
        else:
            # Draw single subplot with custom title
            if ax is None:
                fig, single_ax = plt.subplots(figsize=(6, 4))
                plot_subplot(single_ax, subplot_index, custom_title=title)
                return fig, single_ax
            else:
                plot_subplot(ax, subplot_index, custom_title=title)
                return ax


    def phosphosite_intensities_and_identifications(self, sample_data_renamed, sample_info, subplot_index=None, ax=None, title="Precursor intensities and identifications (reproducibility analysis)"):
        """
        SHOULD ACTUALLY BE CALLED PRECURSOR_INTENSITIES_AND_IDENTIFICATIONS INSTEAD OF PHOSPHOSITE... -> from old times where QC was done with collapsed data/phosphosites!!!

        Generate plots with precursor intensity distributions
        and precursor identifications.
        Works for dataframes with either 'Condition_Rep' or 'Condition_Rep_Run' as columns.

        Parameters
        ----------
        sample_data_renamed : pd.DataFrame
            Data with samples as columns and precursors as rows.
        sample_info : pd.DataFrame
            Metadata for samples, must contain 'Condition' and 'Condition_Rep'.
        title : str
            TTitle for full figure (when subplot_index=None) or single subplot (when subplot_index is int).
        subplot_index : int or None
            If None, returns all 4 subplots.
            If int (0-3), returns only that subplot.
        ax : matplotlib.axes.Axes or None
            If provided with subplot_index != None, draws directly on this Axes.

        Returns
        -------
        fig, ax or axes : matplotlib Figure and Axes
        """

        # --- helper to normalize Condition_Rep from colnames so that it works for dataframes with either 'Condition_Rep' or 'Condition_Rep_Run' as columns ---
        def extract_condition_rep(name):
            parts = name.split("_")
            if parts[-1].isdigit():  # last part is run number
                return "_".join(parts[:-1])
            else:
                return name

        def plot_subplot(ax, idx, custom_title=None):
            """Helper function to draw a single subplot by index."""
            if idx == 0:
                # Plot 1: Density distribution (KDE) of precursor intensities per sample
                for col in sample_data_renamed:
                    data = sample_data_renamed[col].dropna()
                    if len(data) > 0:
                        sns.kdeplot(x=data, alpha=0.6, ax=ax, label=col) # kde creates a smoothed histogram (instead of plotting bars)
                ax.legend(loc='center right', frameon=True)
                ax.set_title(custom_title or 'Intensity Density Distribution')
                ax.set_xlabel('Log2 Intensity')
                ax.set_ylabel('Density')

            elif idx == 1:
                # Plot 2: Boxplot per sample
                sample_data_renamed.boxplot(ax=ax)
                ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
                ax.set_title(custom_title or 'Intensity Distribution per Sample')
                ax.set_ylabel('Log2 Intensity')

            elif idx == 2:
                # Plot 3: Boxplot distribution of precursor intensities per sample and condition
                unique_conditions = sample_info['Condition'].unique() # ['EGF+', 'EGF-', 'ASP+', 'ASP-']
                condition_data = []
                labels = []
                for condition in unique_conditions:
                    # Get samples for this condition:
                    condition_samples = sample_info[sample_info['Condition'] == condition]['Condition_Rep'].tolist()

                    # Get data for these samples within a condition, flatten and remove NaNs:
                    # Map to actual column headers in sample_data_renamed
                    cols_in_df = [c for c in sample_data_renamed.columns 
                                  if extract_condition_rep(c) in condition_samples]

                    if cols_in_df:  # only if we found matching samples
                        condition_values = sample_data_renamed[cols_in_df].values.flatten()
                        # .values: 2D array where rows = precursors, columns = samples
                        # .flatten(): converts 2D array into 1D array by concatenating all values -> Takes all values from all samples in that condition and puts them in one long list
                        # as boxplots need 1D data (single list of values per group): combine all precursor measurements from all replicates in that condition
                        condition_values = condition_values[~pd.isna(condition_values)]
                        condition_data.append(condition_values)
                        labels.append(condition)

                # Create boxplot
                box_plot = ax.boxplot(condition_data, labels=labels, patch_artist=True)
                # Color the boxes
                colors = sns.color_palette("Set2", len(unique_conditions))
                for patch, color in zip(box_plot['boxes'], colors):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.7)
                ax.set_title(custom_title or "Intensity Distribution per Condition")
                ax.set_ylabel('Log2 Intensity')
                ax.tick_params(axis='x', rotation=45)

            elif idx == 3:
                # Plot 4: Bar chart - Number of identified precursors per sample
                # Define condition-to-color mapping:
                unique_conditions = sample_info['Condition'].unique()
                condition_colors = dict(zip(unique_conditions, sns.color_palette("Set2", len(unique_conditions))))
                id_counts = sample_data_renamed.notna().sum() # counts/sums all rows/precursors that don't contain NaN
                # Generate a list of colors for each bar based on the prefix
                bar_colors = []
                for col in id_counts.index:
                    cond_rep = extract_condition_rep(col)
                    condition = sample_info.set_index("Condition_Rep").loc[cond_rep, "Condition"]
                    bar_colors.append(condition_colors.get(condition, 'gray'))
            
                # Plot bar chart with custom colors:
                id_counts.plot(kind='bar', ax=ax, color=bar_colors)
                ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
                ax.set_title(custom_title or 'Identified Precursors per Sample')
                ax.set_ylabel('Count')

        if subplot_index is None:
            # Default: Create all 4 subplots with default titles
            fig, axes = plt.subplots(1, 4, figsize=(24, 6))
            fig.suptitle(title, fontsize=16, y=0.98)
            for idx in range(4):
                plot_subplot(axes[idx], idx)
            plt.subplots_adjust(top=0.90) # add top margin for title
            fig.tight_layout()
            return fig, axes
        else:
            # Plot a single subplot with custom title
            if ax is None:
                fig, single_ax = plt.subplots(figsize=(6, 4))
                plot_subplot(single_ax, subplot_index, custom_title=title)
                return fig, single_ax
            else:
                plot_subplot(ax, subplot_index, custom_title=title)
                return ax


    def phosphosite_identifications_per_run(self, df_precollapse, sample_info, ax=None, title="Identified Phosphosites per Run"):
        """
        Generates a barplot of unique phosphosite identifications per run,
        calculated from the pre-collapse dataframe (Uses 'Eg.ModifiedSequence' and not 'EG.PrecursorId', which also includes different charge states of the same sequence).

        Parameters
        ----------
        df_precollapse : pd.DataFrame
            Long-format precursor data containing at minimum:
            'R.FileName', 'EG.IsDecoy', 'EG.ModifiedSequence'
        sample_info : pd.DataFrame
            Metadata for samples, must contain 'Condition', 'Condition_Rep',
            and 'Sample_Name' (matching R.FileName values).
        ax : matplotlib.axes.Axes or None
            If provided, draws on this Axes. Otherwise creates a new figure.
        title : str
            Plot title.

        Returns
        -------
        fig, ax : matplotlib Figure and Axes
            (fig is None if an external ax was provided)
        """

        # --- Filter decoys ---
        df_filtered = df_precollapse[df_precollapse['EG.IsDecoy'] == False].copy()

        # --- Identify phosphopeptides ---
        phospho_pattern = r'\[Phospho \(STY\)'
        df_filtered['is_phosphopeptide'] = df_filtered['EG.ModifiedSequence'].str.contains(
            phospho_pattern, case=False, na=False, regex=True
        )

        # --- Count unique phospho ModifiedSequences per run ---
        phospho_only = df_filtered[df_filtered['is_phosphopeptide']]
        phospho_counts_per_run = (
            phospho_only.groupby('R.FileName')['EG.ModifiedSequence']
            .nunique()
            .reset_index()
        )
        phospho_counts_per_run.columns = ['Sample_Name', 'n_phosphosites']

        # --- Merge with sample_info to get short names and conditions ---
        phospho_counts_per_run = phospho_counts_per_run.merge(
            sample_info[['Sample_Name', 'Condition_Rep', 'Condition']],
            on='Sample_Name',
            how='left'
        )

        # --- Define condition colors (consistent with other QC plots) ---
        unique_conditions = sample_info['Condition'].unique()
        condition_colors = dict(zip(unique_conditions, sns.color_palette("Set2", len(unique_conditions))))
        bar_colors = [condition_colors.get(c, 'gray') for c in phospho_counts_per_run['Condition']]

        # --- Plot ---
        fig = None
        if ax is None:
            fig, ax = plt.subplots(figsize=(20, 5))

        ax.bar(phospho_counts_per_run['Condition_Rep'], phospho_counts_per_run['n_phosphosites'], color=bar_colors)
        ax.set_xticklabels(phospho_counts_per_run['Condition_Rep'], rotation=45, ha='right')
        ax.set_title(title)
        ax.set_ylabel('Unique Phosphosites (EG.ModifiedSequence)')
        ax.set_xlabel('Sample_Name')

        # --- Add legend for conditions ---
        legend_handles = [
            plt.Rectangle((0, 0), 1, 1, color=condition_colors[c], label=c)
            for c in unique_conditions
        ]
        ax.legend(handles=legend_handles, title='Condition', loc='upper right')

        if fig is not None:
            fig.tight_layout()

        return fig, ax

    
    def cv_analysis(self, sample_data_renamed, conditions, subplot_index=None, ax=None, title = "CV analysis"):
        """
        Generate CV analysis plots.

        Parameters
        ----------
        sample_data_renamed : pd.DataFrame
            Data with samples as columns.
        conditions : list
            List of condition names.
        title : str
            Title for the full figure (subplot_index=None) or single subplot.
        subplot_index : int or None
            If None, plots both subplots with descriptive titles.
            If int (0 or 1), plots only that subplot with the title provided.
        ax : matplotlib.axes.Axes or None
            If provided and subplot_index != None, draws on this Axes.

        Returns
        -------
        fig, ax or axes : matplotlib Figure and Axes
        """

        def plot_subplot(ax, idx, custom_title=None):
            """Helper function to draw a single subplot by index."""
            if idx == 0:
                # CV distribution for each precursor over all samples
                # Calculate CV for each precursor
                cv_values = []
                for _, row in sample_data_renamed.iterrows(): # iterates through all precursors
                    values = row.dropna()
                    if len(values) > 1:
                        cv = np.power(2, values).std() / np.power(2, values).mean()
                        cv_values.append(cv)

                if cv_values:
                    ax.hist(cv_values, bins=50, alpha=0.7)
                    ax.axvline(
                        np.median(cv_values), color='red', linestyle='--',
                        label=f'Median CV: {np.median(cv_values):.3f}'
                    )
                    ax.set_xlabel('Coefficient of Variation')
                    ax.set_ylabel('Frequency') # Number of precursors with this CV
                    ax.set_title(custom_title or 'CV Distribution over all Samples')
                    ax.legend()

            elif idx == 1:
                # Plot 2: CV distribution by condition - CVs for each precursor in each condition (3-4 replicates)
                # Dynamically extract replicate columns per condition
                conditions_reps = {
                    cond: [col for col in sample_data_renamed.columns if col.startswith(cond)]
                    for cond in conditions
                } # returns dictionary with 'EGF+' etc. as key and list with ['EGF+_Rep1', 'EGF+_Rep2', 'EGF+_Rep3', 'EGF+_Rep4'] etc. as value

                # Compute CVs per condition
                cv_by_condition = {cond: [] for cond in conditions} # dictionary with conditions as key and empty values 
                for _, row in sample_data_renamed.iterrows(): # iterates through all precursors
                    for cond, cols in conditions_reps.items(): # iterates through each condition
                        values = row[cols].dropna()
                        if len(values) > 1:
                            cv = np.power(2, values).std() / np.power(2, values).mean()
                            cv_by_condition[cond].append(cv) # appends all CVs for a certain condition to the values for a certain condition key
                            # cv_by_condition = {'EGF+': [...], 'EGF-': [...], 'ASP+': [...], 'ASP-': [...]}

                # Convert CV dictionary to a long-format DataFrame
                cv_data_long = []
                for cond, cvs in cv_by_condition.items():
                    for cv in cvs:
                        cv_data_long.append({'Condition': cond, 'CV': cv})
                cv_by_condition_df = pd.DataFrame(cv_data_long) # 98273 rows x 2 columns (Condition, CV) 
                # -> each precursor is listed multiple times as it was identified in multiple samples, therefore higher row number than unique precursors (phosphosites df_denys: 28653, df_lisa: 29941)

                # Plot CV distribution by condition as boxplots
                sns.boxplot(
                    data=cv_by_condition_df, x='Condition', y='CV',
                    palette='Set2', ax=ax)
                ax.set_title(custom_title or 'CV Distribution by Condition')
                ax.set_ylabel('Coefficient of Variation')
                ax.set_xlabel('Condition')

                # Calculate median and Q3 per condition
                summary_stats = cv_by_condition_df.groupby('Condition')['CV'].agg(
                    median='median', q3=lambda x: x.quantile(0.75)
                ).reindex(conditions)
                # Reorder the missing values data (similar to order in conditions list) to match the boxplot order

                # Add labels above Q3
                for i, (_, row) in enumerate(summary_stats.iterrows()):
                    y_pos = row['q3'] + 0.04 # small padding above Q3
                    ax.text(
                        i + 0.1, y_pos,
                        f"Median CV:\n {row['median']:.3f}",
                        ha='left', va='bottom', fontsize=8
                    )

                print("Medians per condition:")
                print(summary_stats['median'])

        if subplot_index is None:
            # Default: Draw both subplots with default titles
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            fig.suptitle(title, fontsize=16, y=0.98)
            for idx in range(2):
                plot_subplot(axes[idx], idx)
            fig.tight_layout()
            return fig, axes
        else:
            # Plot a single subplot with custom title
            if ax is None:
                fig, single_ax = plt.subplots(figsize=(6, 4))
                plot_subplot(single_ax, subplot_index, custom_title=title)
                return fig, single_ax
            else:
                plot_subplot(ax, subplot_index, custom_title=title)
                return ax


    def conditional_imputation(self, sample_data_renamed, sample_info, min_values_per_condition=2):
        """
        Prepare data for PCA - Impute missing values with condition-specific values (otherwise, precursors/phosphosites might be included in samples where no phosphorylation took place, e.g. EGF-)
        """

         # --- Helper to normalize column names (handles Condition_Rep_Run or Condition_Rep) ---
        def extract_condition_rep(name):
            parts = name.split("_")
            if parts[-1].isdigit():  # last part is run number
                return "_".join(parts[:-1])
            else:
                return name
        
        self.sample_data_imputed = sample_data_renamed.copy()
        
        # Get condition groups
        conditions = sample_info['Condition'].unique()
        
        for condition in conditions:
            # Find samples for this condition
            condition_samples = sample_info[sample_info['Condition'] == condition]['Condition_Rep'].tolist()

            # Handle both Condition_Rep and Condition_Rep_Run column formats
            condition_cols = [
                col for col in sample_data_renamed.columns
                if extract_condition_rep(col) in condition_samples  # e.g. ['ASP-_Rep1', 'ASP-_Rep2', 'ASP-_Rep3', 'ASP-_Rep4']
            ]
            
            # For each precursor/phosphosite, impute missing values within condition
            for idx in self.sample_data_imputed.index: # go through all precursors/phosphosites
                condition_values = self.sample_data_imputed.loc[idx, condition_cols] # .loc extracts a group of rows/phosphopeptides within a condition (all 4 replicates)
                
                # Only impute if we have enough values (>=2) in this condition
                if condition_values.notna().sum() >= min_values_per_condition:
                    condition_mean = condition_values.mean() # impute with mean value per condition
                    self.sample_data_imputed.loc[idx, condition_cols] = condition_values.fillna(condition_mean)
                else:
                    # If not enough values in condition, use global minimum for missing value imputation
                    global_min = self.sample_data_imputed.loc[idx].min() - 2  # .min() finds the lowest intensity value for that precursor/phosphosite -> -2: value lower than any actual measurement -> Below detection limit
                    self.sample_data_imputed.loc[idx, condition_cols] = condition_values.fillna(global_min)

        # Remove rows where all values are NaN (introduced during phosphosite collapse)
        self.sample_data_imputed.dropna(how='all', inplace=True)
        
        return self.sample_data_imputed



    def gaussian_imputation_per_column(self, intensity_matrix, DOWNSHIFT = 1.8, WIDTH = 0.3):
        """
        Imputes missing values per column by sampling from a Gaussian distribution that is shifted left (lower mean intensity) and narrower (smaller standard deviation) than the observed data distribution.
        Perseus-style imputation
        Imputation is done per-column, so different conditions in one dataframe will be imputed independently based on its own statistics --> the imputed values will naturally segregate into two groups (for two conditions) --> bimodal intensity distribution

        Parameters:
        intensity_matrix : sample_data_precollapse_renamed_xxx with precursors per row ('EG.PrecursorId'), samples ('Condition_Rep') per column and intensity values ('EG.TotalQuantity (Settings)') in cells
        DOWNSHIFT : Centers the imputation distribution 1.8 standard deviations below the mean of observed values
        WIDTH : The imputed distribution has SD = 30% of the observed SD

        Returns:
        intensity_matrix_imputed : similar to intensity_matrix but with imputed NaN values

        """

        # Filtering samples
        intensity_matrix_filtered = intensity_matrix.copy()

        # Remove precursors with all missing values
        proteins_with_data = intensity_matrix.notna().sum(axis=1) > 0
        intensity_matrix_filtered = intensity_matrix_filtered[proteins_with_data]

        print(f"  Precursors with data: {intensity_matrix_filtered.shape[0]}") # gives number of rows/precursors

        # Gaussian imputation
        print("Gaussian imputation (Perseus-style)...")
        print(f"  Parameters: downshift={DOWNSHIFT}, width={WIDTH}")

        intensity_matrix_imputed = intensity_matrix_filtered.copy()

        n_missing_before = intensity_matrix_imputed.isna().sum().sum()
        print(f"  Before: {n_missing_before:,} missing ({100 * n_missing_before / intensity_matrix_imputed.size:.1f}%)")

        # Impute column-wise
        np.random.seed(42) # reproducibility seed

        for col in intensity_matrix_imputed.columns:
            col_data = intensity_matrix_imputed[col]
            
            if col_data.isna().any():
                col_mean = col_data.mean()
                col_std = col_data.std()
                
                if pd.isna(col_std) or col_std == 0:
                    col_std = 1
                
                impute_mean = col_mean - DOWNSHIFT * col_std
                impute_sd = WIDTH * col_std
                n_missing = col_data.isna().sum()
                
                imputed_values = np.random.normal(impute_mean, impute_sd, n_missing)
                intensity_matrix_imputed.loc[col_data.isna(), col] = imputed_values

        n_missing_after = intensity_matrix_imputed.isna().sum().sum()
        print(f"  After: {n_missing_after:,} missing ({100 * n_missing_after / intensity_matrix_imputed.size:.1f}%)")
        
        self.intensity_matrix_imputed = intensity_matrix_imputed

        return self.intensity_matrix_imputed


    def plot_intensity_distribution_before_and_after_imputation(self, df_before, df_after, condition_name):
        """
        Parameters:
        df_before : sample_data_precollapse_renamed_xxx with precursors per row ('EG.PrecursorId'), samples ('Condition_Rep') per column and intensity values ('EG.TotalQuantity (Settings)') in cells
        df_after : similar to df_before but with imputed NaN values
        condition_name : string, e.g. "EGF+" or "294/control"
        """
        # Plot intensity distributions of phosphosites before and after imputation

        # df_before can contain more rows/precursors as during imputation, precursors with all missing are removed --> filter df_before to remove precursors with all missing values
        proteins_with_data = df_before.notna().sum(axis=1) > 0
        df_before_filtered = df_before[proteins_with_data]

        # Flatten all intensity values (ignore NaNs for "before")
        before_values = df_before_filtered.values.flatten()
        before_values = before_values[~np.isnan(before_values)]

        after_values = df_after.values.flatten()
        after_values = after_values[~np.isnan(after_values)]

        # Extract only the imputed values (were NaN before, now have values)
        mask_imputed = np.isnan(df_before_filtered.values) & ~np.isnan(df_after.values)
        imputed_values = df_after.values[mask_imputed]

        # Plot
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(before_values, bins=50, alpha=0.6, label='Before imputation', 
                color='blue')
        ax.hist(after_values, bins=50, alpha=0.6, label='After imputation', 
                color='red')
        ax.hist(imputed_values, bins=50, alpha=0.7, label='Imputed values only', 
                color='orange')

        ax.set_xlabel('Log2 Intensity')
        ax.set_ylabel('Count')
        ax.set_title(f'{condition_name}: Intensity Distribution: Before vs After Gaussian Imputation and Imputed Values Only')
        ax.legend()
        plt.tight_layout()
        plt.show()



    def sample_correlation_and_PCA(self, sample_data_renamed, sample_data_imputed, sample_info, subplot_index=None, ax=None, title="Sample correlation heatmap and PCA analysis"):
        """
        Generate sample correlation heatmap and PCA analysis plots.
        Works with both column header formats:
            - 'Condition_Rep' (e.g. 'EGF+_Rep1')
            - 'Condition_Rep_Run' (e.g. 'EGF+_Rep1_5')

        Parameters
        ----------
        sample_data_renamed : pd.DataFrame
            Data with samples as columns (original).
        sample_data_imputed : pd.DataFrame
            Data with missing values imputed (for PCA).
        sample_info : pd.DataFrame
            Metadata with 'Condition' and 'Condition_Rep' columns.
        title : str
            Figure title or single subplot title.
        subplot_index : int or None
            If None, draw all subplots (0=heatmap, 1=PCA scatter, 2=Scree).
            If int, draw only that subplot.
        ax : matplotlib.axes.Axes or None
            Axes to draw on for single subplot.
        
        Returns
        -------
        fig, ax or axes : matplotlib Figure and Axes
        """

        # --- Helper to normalize Condition_Rep from column names ---
        def extract_condition_rep(name):
            parts = name.split("_")
            if parts[-1].isdigit():  # last part is run number
                return "_".join(parts[:-1])
            else:
                return name

        # --- PCA ---
        pca_data = sample_data_imputed.T # Transpose for PCA (samples as rows)
        # Standardize:
        scaler = StandardScaler()
        pca_scaled = scaler.fit_transform(pca_data)
            # centers each precursor/phosphosite intensity (row) to mean=0, std=1
            # returns array with a list for each sample (16 lists) that comprises the standardized intensity values of each precursor/phosphosite in the sample
            # crucial to prevent high-abundance proteins from dominating PCA: without scaling, albumin (high intensity) would dominate over viral peptides

        # Perform PCA
        n_components = min(pca_scaled.shape[0], pca_scaled.shape[1])
        pca = PCA(n_components=n_components)
        pca_result = pca.fit_transform(pca_scaled)
            # fit_transform() computes eigenvectors and projects the data
            # pca_result: returns array with a list for each sample (16 lists) with 10 PCAs in each list
            # pca_result[:, 0] is PC1, pca_result[:, 1] is PC2, etc

        explained_var = pca.explained_variance_ratio_ # pca.explained_variance_ratio_ shows how much variance each PC explains (important to interpret results)
        cumulative_var = np.cumsum(explained_var)

        def confidence_ellipse(x, y, ax, n_std=2.0, **kwargs):
            """
            Draws a confidence ellipse of width/height based on the covariance of x (e.g. PC1) and y (e.g. PC2).
            n_std defines the size (e.g., 1.96 ≈ 95% confidence interval).
            It shows the percentage of data points that are expected to lie inside the ellipse 
            if the data for that condition follow a bivariate normal distribution.

            Parameters
            ----------
            x, y : Coordinates of the data points in the group/condition (x: PC1 values, y: PC2 values)
            ax : The matplotlib Axes object on which to draw the ellipse.
            n_std : The radius of the ellipse in standard deviations. For example, n_std=1 corresponds to ~68% coverage,
                n_std=2 corresponds to ~95%, and n_std=3 corresponds to ~99.7% coverage, assuming normally distributed data.
            **kwargs: Additional keyword arguments passed to Ellipse (e.g., edgecolor, facecolor, alpha, linestyle).
            """
            if x.size != y.size:
                raise ValueError("x and y must be the same size")

            # Calculate covariance and means
            cov = np.cov(x, y)
            mean_x = np.mean(x)
            mean_y = np.mean(y)

            # Eigen decomposition to get ellipse orientation and axes lengths
            eigvals, eigvecs = np.linalg.eigh(cov)
            order = eigvals.argsort()[::-1]
            eigvals, eigvecs = eigvals[order], eigvecs[:, order]

            # Angle in degrees
            angle = np.degrees(np.arctan2(*eigvecs[:, 0][::-1]))

            # Width and height (scaled to desired n_std)
            width, height = 2 * n_std * np.sqrt(eigvals)

            ellipse = Ellipse((mean_x, mean_y),
                            width=width, height=height,
                            angle=angle, **kwargs)
            ax.add_patch(ellipse)

        def plot_subplot(idx, ax, custom_title=None):
            """Helper function to draw a single subplot by index."""
            if idx == 0:
                # Plot 1: Sample correlation heatmap
                corr_matrix = sample_data_renamed.corr() 
                sns.heatmap(
                    corr_matrix, annot=False, cmap='RdYlBu_r', center=0.7, # Color map: reversed Red-Yellow-Blue (so red = high, blue = low); Center color gradient around 0.7 (helps highlight deviations from high correlation)
                    square=True, ax=ax,
                    cbar_kws={'label': 'Pearson Correlation'},
                    cbar_ax=ax.inset_axes([1.05, 0, 0.03, 1]) # cbar position: [x, y, width, height] in relative coordinates
                )
                ax.set_title(custom_title or 'Sample Correlation Matrix')

            elif idx == 1:
                # Plot 2: PCA scatter PC1 vs PC2
                
                # Create color mapping for conditions
                unique_conditions = sample_info['Condition'].unique()
                color_map = dict(zip(unique_conditions, sns.color_palette("Set2", len(unique_conditions))))

                # Map 'Condition_Rep' to conditions for coloring and normalize column names before mapping (both condition and condition_rep are possible!)# ✅ FIX: Normalize column names before mapping
                sample_to_condition = {}
                for s in sample_data_imputed.columns:
                    cond_rep = extract_condition_rep(s)
                    if cond_rep in sample_info['Condition_Rep'].values:
                        sample_to_condition[s] = sample_info.loc[
                            sample_info['Condition_Rep'] == cond_rep, 'Condition'
                        ].values[0]
                    else:
                        sample_to_condition[s] = 'Unknown'

                colors = [color_map.get(sample_to_condition.get(s, 'Unknown'), 'gray') for s in sample_data_imputed.columns]

                # Plot PCA1 vs PCA2
                ax.scatter(pca_result[:, 0], pca_result[:, 1], c=colors, alpha=0.7, s=100)
                ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
                ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
                ax.set_title(custom_title or 'PC1 vs PC2')
                ax.grid(True, alpha=0.3)

                # Draw ellipses per condition
                pc_df = pd.DataFrame({
                    'PC1': pca_result[:, 0],
                    'PC2': pca_result[:, 1],
                    'Condition': [sample_to_condition.get(s, 'Unknown') for s in sample_data_imputed.columns]
                })

                for cond in unique_conditions:
                    subset = pc_df[pc_df['Condition'] == cond]
                    confidence_ellipse(subset['PC1'].values, subset['PC2'].values, ax,
                                    n_std=2.0, edgecolor=color_map[cond], facecolor=color_map[cond], alpha=0.2)

                # Add single legend to the last subplot
                for cond, color in color_map.items():
                    ax.scatter([], [], c=color, label=cond, s=100)
                ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

                print(f"First 3 PCs explain {np.cumsum(pca.explained_variance_ratio_)[2]:.1%} of variance") 
                print(f"PC1 explains {pca.explained_variance_ratio_[0]:.1%} - check for batch effects")

            elif idx == 2:
                # Plot 3: Scree Plot showing the percentage of total variance explained by each PC
                ax.plot(range(1, len(explained_var)+1), explained_var, 'bo-', label='Individual')
                ax.plot(range(1, len(cumulative_var)+1), cumulative_var, 'ro-', label='Cumulative')
                ax.set_xlabel('Principal Component')
                ax.set_ylabel('Explained Variance Ratio')
                ax.set_title(custom_title or 'PCA Scree Plot')
                ax.legend()
                ax.grid(True, alpha=0.3)

        # Main logic
        if subplot_index is None:
        # Default: Create all 4 subplots with default titles
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            fig.suptitle(title, fontsize=16, y=0.98)
            for idx in range(3):
                plot_subplot(idx, axes[idx])
            fig.tight_layout()
            return fig, axes
        else:
        # Create a single subplot with custom title
            if ax is None: 
                fig, single_ax = plt.subplots(figsize=(5, 5))
                plot_subplot(subplot_index, single_ax, custom_title=title)
                return fig, single_ax
            else:
                plot_subplot(subplot_index, ax, custom_title=title)
                return ax
  