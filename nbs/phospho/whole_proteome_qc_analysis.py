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
class WholeProteomeQC:
    # Initialize empty storage containers for your data
    def __init__(self):
        self.sample_info = None # stores the metadata about samples/conditions
        self.data = None # stores the dataframe with experimental results
        # self refers to the specific instance of the class (e.g. the sample_info that belongs to this specific analysis)

    # Get sample columns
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


    def create_sample_metadata_whole_proteome(self, sample_columns, conditions, replicates): # same as in phospho_qc function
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


    def prepare_whole_proteome_df_for_analysis(self, df, sample_info):
        """
        Prepare whole_proteome df for easier analysis and plotting:
        - columns: samples (R.FileName) with intensity values in EG.TotalQuantity (Settings)
        - rows/index: EG.ModifiedSequence PG.Genes
        - perform log2 on intensity values
        - rename column headers from long sample names to shorter Condition_Rep values

        Parameters:
        df: whole_proteome DataFrame with precursors of all identified peptides (modified and not) in rows and several columns with Spectronaut analysis results (e.g. EG.ModifiedSequence, R.FileName, EG.TotalQuantity (Settings))
        sample_columns: list of sample column names
        sample_info: dataframe with the columns Sample (short), Sample_Name (long), Condition, Replicate, Treatment, Status, Condition_Rep
        """
        # Step 1: Create dataframe/matrix with samples as columns (long sample names in R.FileName) and EG.ModifiedSequence (or PG.Genes) as index and EG.TotalQuantity (Settings) as values
        sample_data = pd.pivot_table(
            df, index="EG.ModifiedSequence", columns="R.FileName",
            values="EG.TotalQuantity (Settings)", aggfunc="first"
        ).rename_axis(None, axis=0).rename_axis(None, axis=1) 
            # .rename_axis(None, axis=0) removes the index name (EG.ModifiedSequence);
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
    