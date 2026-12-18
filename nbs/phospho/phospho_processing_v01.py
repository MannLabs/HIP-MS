import re
import sys
import time
import warnings
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


def get_required_columns() -> Dict[str, List[str]]:
    """
    Define the required columns for Spectronaut phosphoproteomics data analysis.

    Returns:
    --------
    Dict[str, List[str]]
        Dictionary containing column requirements:
        - 'essential': Columns that must be present for analysis
        - 'optional': Columns that enhance analysis but are not required

    Example:
    --------
    >>> required_cols = get_required_columns()
    >>> essential_cols = required_cols['essential']
    """
    return {
        "essential": [
            "R.FileName",  # Sample/file identifier
            "EG.PrecursorId",  # Peptide sequence with modifications
            "EG.TotalQuantity (Settings)",  # Quantitative values
            "PEP.PeptidePosition",  # Peptide position in protein
            "EG.PTMAssayProbability",  # PTM localization probability
            "PG.Genes",  # Gene names
            "PG.ProteinGroups",  # Protein group identifiers
        ],
        "optional": [
            "R.Condition",  # Experimental conditions (useful for QC)
            "EG.PTMLocalizationProbabilities",  # Detailed localization info
            "EG.ProteinPTMLocations",  # Protein-level PTM positions
            "PEP.StrippedSequence",  # Clean peptide sequence
            "PG.UniProtIds",  # UniProt identifiers
        ],
    }


def validate_input_data(data: pd.DataFrame, required_columns: List[str]) -> None:
    """
    Validate that the input DataFrame contains all required columns.

    Performs column validation and exits with detailed error message if any
    required columns are missing from the input dataframe.

    Parameters:
    -----------
    data : pd.DataFrame
        The input Spectronaut dataframe to validate
    required_columns : List[str]
        List of column names that must be present in the dataframe

    Raises:
    -------
    SystemExit
        If any required columns are missing from the dataframe

    Example:
    --------
    >>> required_cols = get_required_columns()['essential']
    >>> validate_input_data(df, required_cols)
    """
    print("Validating input dataset columns...")

    missing_columns = []
    present_columns = []

    # Check each required column
    for column in required_columns:
        if column in data.columns:
            present_columns.append(column)
            print(f"✓ {column} - present")
        else:
            missing_columns.append(column)
            print(f"✗ {column} - MISSING")

    # Exit with detailed error message if columns are missing
    if missing_columns:
        print(f"\nERROR: Missing {len(missing_columns)} required column(s):")
        for col in missing_columns:
            print(f"  - {col}")
        print("\nAvailable columns in dataset:")
        for col in sorted(data.columns):
            print(f"  - {col}")
        sys.exit("Function stopped due to missing required columns")

    print(f"✓ All {len(required_columns)} required columns are present")


def calculate_phospho_positions(phospho_sequence: str) -> List[int]:
    """
    Calculate phosphorylation positions from sequence with phospho modifications.

    Parses a peptide sequence containing phospho modifications and returns
    the 1-indexed positions where phosphorylations occur within the sequence.

    Parameters:
    -----------
    phospho_sequence : str
        Peptide sequence with phospho modifications
        (e.g., "MYPEPT[Phospho (STY)]IDE")

    Returns:
    --------
    List[int]
        List of 1-indexed positions where phosphorylations occur.
        Empty list if no phosphorylations are found.

    Example:
    --------
    >>> seq = "MYPEPT[Phospho (STY)]IDE"
    >>> calculate_phospho_positions(seq)
    [6]

    >>> seq = "MY[Phospho (STY)]PEPT[Phospho (STY)]IDE"
    >>> calculate_phospho_positions(seq)
    [2, 7]
    """
    # Return empty list if no phosphorylations present
    if "[Phospho (STY)]" not in phospho_sequence:
        return []

    # Split sequence by phospho modification markers
    segments = phospho_sequence.split("[Phospho (STY)]")

    # Calculate cumulative positions of modifications
    positions = []
    current_pos = 0

    # Process each segment except the last (no modification follows last segment)
    for i in range(len(segments) - 1):
        current_pos += len(segments[i])
        positions.append(current_pos)  # 1-indexed position of modified residue
    return positions


def extract_sequence_modifications(sequence: str) -> Dict[str, Union[List[int], str, int]]:
    """
    Extract modification information from Spectronaut precursor sequences.

    Parses Spectronaut precursor sequences to extract clean sequences,
    modification information, and phosphorylation site positions. Handles
    terminal amino acids, charge states, and various modification formats.

    Parameters:
    -----------
    sequence : str
        Spectronaut precursor sequence with terminal amino acids and modifications
        (e.g., "*.MYPEPT[Phospho (STY)]IDE.*" or "_SEQUENCE_.2")

    Returns:
    --------
    Dict[str, Union[List[int], str, int]]
        Dictionary containing:
        - clean_sequence: peptide sequence without modifications or terminal amino acids
        - phospho_positions: list of phosphorylation positions (1-indexed)
        - phospho_count: number of phosphorylation sites
        - all_modifications: list of all modifications found
        - phospho_sequence: sequence with only phospho modifications retained
        - base_sequence: sequence after terminal amino acid removal

    Example:
    --------
    >>> seq = "*.MYPEPT[Phospho (STY)]IDE.*"
    >>> result = extract_sequence_modifications(seq)
    >>> result['clean_sequence']
    'MYPEPTIDE'
    >>> result['phospho_positions']
    [6]
    """
    # Remove terminal amino acids and charge states
    # Handle formats like: *.SEQUENCE.* or *.SEQUENCE*.charge
    base_sequence = sequence

    if len(sequence) >= 4:
        # Remove leading terminal characters (*. or _.)
        if sequence.startswith("*.") or sequence.startswith("_."):
            base_sequence = base_sequence[2:]
        elif sequence.startswith("*") or sequence.startswith("_"):
            base_sequence = base_sequence[1:]

        # Remove trailing terminal characters and charge states
        if ".*" in base_sequence:
            base_sequence = base_sequence.split(".*")[0]
        elif "._" in base_sequence:
            base_sequence = base_sequence.split("._")[0]
        elif base_sequence.endswith("*"):
            base_sequence = base_sequence[:-1]
        elif base_sequence.endswith("_"):
            base_sequence = base_sequence[:-1]

        # Remove charge states (numbers after the last dot)
        parts = base_sequence.split(".")
        if len(parts) > 1 and parts[-1].isdigit():
            base_sequence = ".".join(parts[:-1])

    # Define pattern to remove non-phospho modifications
    pat_del_all = r"\[(?!Phospho \(STY\))[^\]]*\]"

    # Create sequence with only phospho modifications
    phospho_only_sequence = re.sub(pat_del_all, "", base_sequence)

    # Create clean sequence (remove all modifications and underscores)
    clean_sequence = re.sub(r"\[[^\]]*\]", "", base_sequence)
    clean_sequence = clean_sequence.replace("_", "")

    # Count total phosphorylations
    phospho_count = len(sequence.split("[Phospho (STY)]")) - 1

    # Extract all modification types
    all_modifications = re.findall(r"\[([^\]]+)\]", base_sequence)

    # Calculate phosphorylation positions if any exist
    phospho_positions = []
    if phospho_count > 0:
        phospho_positions = calculate_phospho_positions(phospho_only_sequence)
    return {
        "clean_sequence": clean_sequence,
        "phospho_positions": phospho_positions,
        "phospho_count": phospho_count,
        "all_modifications": all_modifications,
        "phospho_sequence": phospho_only_sequence,
        "base_sequence": base_sequence,
    }


def get_phospho_amino_acid(sequence: str, position: int) -> str:
    """
    Extract the amino acid at a specific position in a peptide sequence.

    Returns the amino acid at the specified 1-indexed position within
    the sequence. Returns 'X' for invalid positions or errors.

    Parameters:
    -----------
    sequence : str
        Clean peptide sequence without modifications
    position : int
        1-indexed position within the sequence

    Returns:
    --------
    str
        Single-letter amino acid code at the specified position.
        Returns 'X' if position is out of bounds or invalid.

    Example:
    --------
    >>> get_phospho_amino_acid("MYPEPTIDE", 3)
    'P'
    >>> get_phospho_amino_acid("MYPEPTIDE", 0)
    'X'
    >>> get_phospho_amino_acid("MYPEPTIDE", 20)
    'X'
    """
    try:
        # Check if position is within valid range
        if position < 1 or position > len(sequence):
            return "X"
        # Extract single character at 1-indexed position
        result = sequence[position - 1 : position]
        return result if result else "X"
    except (IndexError, TypeError):
        return "X"


def _extract_first_valid_position(position_str: str) -> Optional[int]:
    """
    Extract the first valid peptide position from Spectronaut position string.

    Parses position strings that may contain multiple positions separated
    by semicolons or commas, returning the first valid integer position.

    Parameters:
    -----------
    position_str : str
        Position string from PEP.PeptidePosition column
        Examples: "123", "123;456", "123,456", "123;456,789"

    Returns:
    --------
    Optional[int]
        First valid integer position, or None if no valid position found

    Example:
    --------
    >>> _extract_first_valid_position("123;456")
    123
    >>> _extract_first_valid_position("123,456;789")
    123
    >>> _extract_first_valid_position("None")
    None
    >>> _extract_first_valid_position("")
    None
    """
    # Handle missing or invalid input
    if pd.isna(position_str) or position_str == "None" or position_str == "":
        return None

    try:
        # Split by semicolon first, then by comma to handle nested separators
        parts = str(position_str).split(";")
        if parts:
            first_part = parts[0].split(",")[0].strip()
            if first_part and first_part != "None":
                return int(first_part)
    except (ValueError, AttributeError):
        pass
    return None


def preprocess_spectronaut_data(data: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess Spectronaut data to extract modification information and clean sequences.

    Performs comprehensive preprocessing of raw Spectronaut data including
    modification extraction, sequence cleaning, gene name formatting, and
    data filtering for phosphoproteomics analysis.

    Processing steps:
    1. Extracts modification information from all precursor sequences
    2. Creates clean sequences and modification annotations
    3. Handles gene name formatting issues (underscores)
    4. Filters for phosphorylated peptides only
    5. Validates and cleans peptide position information
    6. Adds multiplicity information for phosphorylation sites

    Parameters:
    -----------
    data : pd.DataFrame
        Raw Spectronaut dataframe containing phosphoproteomics data

    Returns:
    --------
    pd.DataFrame
        Preprocessed dataframe with additional columns:
        - clean_sequence: peptide sequence without modifications
        - phospho_positions: list of phosphorylation positions
        - phospho_count: number of phosphorylation sites
        - all_modifications: list of all modifications found
        - phospho_sequence: sequence with only phospho modifications
        - peptide_start_position: validated peptide start position
        - phospho_multiplicity: phosphorylation multiplicity (capped at 3)

    Example:
    --------
    >>> preprocessed_df = preprocess_spectronaut_data(raw_spectronaut_df)
    >>> print(preprocessed_df['clean_sequence'].head())
    """
    print("\nPreprocessing Spectronaut data...")
    initial_rows = len(data)

    # Create a copy to avoid modifying the original dataframe
    df = data.copy()

    # Handle gene name underscore conflicts
    # Replace underscores with '#' to avoid conflicts in downstream processing
    underscore_count = df["PG.Genes"].str.contains("_", na=False).sum()
    if underscore_count > 0:
        df["PG.Genes"] = df["PG.Genes"].str.replace("_", "#", regex=False)
        warnings.warn(
            f"{underscore_count} gene names contained underscores and have been replaced with '#'."
        )
    else:
        print("No gene names contained underscores.")

    # Extract modification information from precursor sequences
    print("Extracting modification information from sequences...")
    modification_info = df["EG.PrecursorId"].apply(extract_sequence_modifications)

    # Create new columns from extracted modification information
    df["clean_sequence"] = [info["clean_sequence"] for info in modification_info]
    df["phospho_positions"] = [info["phospho_positions"] for info in modification_info]
    df["phospho_count"] = [info["phospho_count"] for info in modification_info]
    df["all_modifications"] = [info["all_modifications"] for info in modification_info]
    df["phospho_sequence"] = [info["phospho_sequence"] for info in modification_info]

    # Filter for phosphorylated peptides only
    phospho_rows = len(df)
    df = df[df["phospho_count"] > 0].copy()
    removed_non_phospho = phospho_rows - len(df)
    print(f"Removed {removed_non_phospho:,} non-phosphorylated entries")

    # Process and validate peptide position information
    print("Processing peptide position information...")
    initial_with_phospho = len(df)

    # Extract first valid peptide position from potentially complex position strings
    df["peptide_start_position"] = (
        df["PEP.PeptidePosition"].astype(str).apply(lambda x: _extract_first_valid_position(x))
    )

    # Remove entries without valid peptide positions
    df = df.dropna(subset=["peptide_start_position"]).copy()
    df["peptide_start_position"] = df["peptide_start_position"].astype(int)

    removed_invalid_pos = initial_with_phospho - len(df)
    if removed_invalid_pos > 0:
        print(f"Removed {removed_invalid_pos:,} entries with invalid peptide positions")

    # Add phosphorylation multiplicity information (capped at 3)
    df["phospho_multiplicity"] = df["phospho_count"].apply(lambda x: min(x, 3))

    # Report preprocessing summary
    print("Preprocessing complete:")
    print(f"  - Started with: {initial_rows:,} rows")
    print(f"  - Final dataset: {len(df):,} rows")
    print(f"  - Phosphorylated peptides retained: {len(df):,}")
    return df


def create_modified_sequence(clean_sequence: str, phospho_position: int) -> str:
    """
    Create modified sequence with lowercase + asterisk marking phospho site.

    Generates a modified peptide sequence where the phosphorylated amino acid
    is marked with lowercase formatting followed by an asterisk (*) to clearly
    indicate the site of phosphorylation.

    Parameters:
    -----------
    clean_sequence : str
        Clean peptide sequence without modifications
    phospho_position : int
        1-indexed position of phosphorylation within the sequence

    Returns:
    --------
    str
        Modified sequence with phospho site marked as lowercase + asterisk.
        Returns original sequence unchanged if position is invalid.

    Example:
    --------
    >>> create_modified_sequence("MYPEPTIDE", 3)
    'MYp*EPTIDE'
    >>> create_modified_sequence("SERINE", 1)
    's*ERINE'
    >>> create_modified_sequence("PEPTIDE", 0)  # Invalid position
    'PEPTIDE'
    """
    # Return unchanged sequence if position is out of bounds
    if phospho_position < 1 or phospho_position > len(clean_sequence):
        return clean_sequence

    # Convert to 0-indexed for Python string manipulation
    pos_idx = phospho_position - 1

    # Create modified sequence: prefix + lowercase_AA* + suffix
    modified_seq = (
        clean_sequence[:pos_idx]
        + clean_sequence[pos_idx].lower()
        + "*"
        + clean_sequence[pos_idx + 1 :]
    )
    return modified_seq


def create_collapse_key(entry0, entry1, entry2, entry3, entry4, entry5):
    """
    Create collapse key for phosphorylation sites.

    Generates a unique identifier for phosphorylation sites by combining
    protein information, gene names, amino acid details, and position data
    into a standardized key format.

    Parameters:
    -----------
    entry0 : str
        Protein groups identifier
    entry1 : str
        Gene names
    entry2 : str
        Amino acid at phosphorylation site (single letter code)
    entry3 : int
        Position within peptide sequence (1-indexed)
    entry4 : int
        Peptide start position in protein (1-indexed)
    entry5 : int
        Phosphorylation multiplicity value

    Returns:
    --------
    str
        Formatted collapse key in format: "ProteinGroup~Gene_AA+AbsolutePosition_M+Multiplicity"
        Returns "Error_key" if key generation fails.

    Example:
    --------
    >>> create_collapse_key("P12345", "GENE1", "S", 5, 10, 1)
    'P12345~GENE1_S14_M1'
    >>> create_collapse_key("P67890", "GENE2", "T", 3, 20, 2)
    'P67890~GENE2_T22_M2'
    """
    try:
        # Calculate absolute position in protein: peptide_start + peptide_position - 1
        absolute_position = int(entry3 + entry4 - 1)

        # Format: ProteinGroup~Gene_AA+Position_M+Multiplicity
        result = (
            str(entry0)
            + "~"
            + str(entry1)
            + "_"
            + str(entry2)
            + str(absolute_position)
            + "_M"
            + str(int(entry5))
        )
        return result
    except Exception as e:
        print(f"Error creating collapse key: {e}")
        return "Error_key"


def create_peptide_key(
    row: pd.Series, collapse_level: str, exclude_carbamidomethyl: bool = True
) -> str:
    """
    Create unique key for peptide-level collapse.

    Generates a unique identifier for peptides by combining protein information,
    gene names, sequence data, position, and modification information into a
    standardized key format for peptide-level analysis.

    Parameters:
    -----------
    row : pd.Series
        Row of data containing peptide information with required columns:
        PG.ProteinGroups, PG.Genes, clean_sequence, peptide_start_position, all_modifications
    collapse_level : str
        Protein grouping level:
        - 'PG': Use first protein group only
        - 'P': Use all protein groups
    exclude_carbamidomethyl : bool, default=True
        Whether to exclude Carbamidomethyl modifications from the key.
        Recommended as Carbamidomethyl is typically a sample preparation artifact.

    Returns:
    --------
    str
        Unique peptide collapse key in format: "Protein~Gene_Sequence_Position_Modifications"
        Returns error key if generation fails.

    Example:
    --------
    >>> # Mock row data
    >>> row = pd.Series({
    ...     'PG.ProteinGroups': 'P12345',
    ...     'PG.Genes': 'GENE1',
    ...     'clean_sequence': 'PEPTIDE',
    ...     'peptide_start_position': 10,
    ...     'all_modifications': ['Phospho (STY)', 'Oxidation (M)']
    ... })
    >>> create_peptide_key(row, 'PG', True)
    'P12345~GENE1_PEPTIDE_10_Oxidation (M)_Phospho (STY)'
    """
    try:
        # Extract protein group information
        protein_groups = row["PG.ProteinGroups"]
        if pd.isna(protein_groups):
            protein_part = "Unknown"
        else:
            protein_groups_str = str(protein_groups)
            if collapse_level == "PG":
                protein_part = protein_groups_str.split(";")[0]  # First protein group only
            else:  # collapse_level == 'P'
                protein_part = protein_groups_str  # All protein groups

        # Extract gene information
        genes = row["PG.Genes"]
        if pd.isna(genes):
            gene_part = "Unknown"
        else:
            genes_str = str(genes).replace("#", "_")  # Convert back to underscore
            gene_part = genes_str.split(";")[0]  # First gene only

        # Extract sequence information
        clean_seq = row["clean_sequence"]
        sequence_part = str(clean_seq) if pd.notna(clean_seq) else "Unknown"

        # Extract position information
        peptide_pos = row["peptide_start_position"]
        position_part = str(int(peptide_pos)) if pd.notna(peptide_pos) else "0"

        # Process modifications with carbamidomethyl filtering
        all_mods = row["all_modifications"]
        try:
            if all_mods is None or (isinstance(all_mods, float) and np.isnan(all_mods)):
                mod_part = "NoMods"
            elif isinstance(all_mods, (list, tuple, np.ndarray)):
                if len(all_mods) > 0:
                    # Filter out Carbamidomethyl modifications if requested
                    filtered_mods = all_mods
                    if exclude_carbamidomethyl:
                        filtered_mods = [
                            mod
                            for mod in all_mods
                            if not (isinstance(mod, str) and "Carbamidomethyl" in mod)
                        ]

                    if len(filtered_mods) > 0:
                        mod_part = "_".join(sorted([str(mod) for mod in filtered_mods]))
                    else:
                        mod_part = "NoMods"
                else:
                    mod_part = "NoMods"
            else:
                # Handle single modification or string
                single_mod = str(all_mods) if all_mods else ""
                if exclude_carbamidomethyl and "Carbamidomethyl" in single_mod:
                    mod_part = "NoMods"
                else:
                    mod_part = single_mod if single_mod else "NoMods"
        except (TypeError, AttributeError, ValueError) as e:
            # Handle errors in modification processing (type issues, attribute errors, value conversion)
            print(f"Warning: Error processing modifications for peptide key: {e}")
            mod_part = "NoMods"

        # Combine all parts into final key
        key = f"{protein_part}~{gene_part}_{sequence_part}_{position_part}_{mod_part}"
        return key

    except Exception as e:
        print(f"Error creating peptide key: {e}")
        return "Error_peptide_key"


def create_peptide_level_collapse(
    data: pd.DataFrame,
    cutoff: float,
    collapse_level: str,
    aggregation_method: str,
    exclude_carbamidomethyl: bool = True,
) -> pd.DataFrame:
    """
    Create peptide-level collapsed data keeping whole peptides with all modifications.

    Processes phosphoproteomics data at the peptide level, preserving all modifications
    and creating unique peptide identifiers. Applies localization probability filtering
    after aggregation to maximize data retention.

    Parameters:
    -----------
    data : pd.DataFrame
        Preprocessed Spectronaut data containing phosphoproteomics measurements
    cutoff : float
        PTM localization probability cutoff (0-1). Applied after aggregation.
    collapse_level : str
        Protein grouping level:
        - 'PG': Protein group level (recommended for most analyses)
        - 'P': Individual protein level (useful for isoform analysis)
    aggregation_method : str
        Method for aggregating multiple measurements of the same peptide:
        - 'median': Robust to outliers (recommended)
        - 'mean': Simple average
        - 'max': Maximum value
    exclude_carbamidomethyl : bool, default=True
        Whether to exclude Carbamidomethyl modifications from collapse keys.
        Recommended as Carbamidomethyl is typically a sample preparation artifact.

    Returns:
    --------
    pd.DataFrame
        Peptide-level collapsed data with columns:
        - peptide_collapse_key: Unique peptide identifier
        - Sample columns: Log2-transformed quantitative values
        - PG.Genes, PG.ProteinGroups: Protein annotation
        - clean_sequence: Peptide sequence without modifications
        - all_modifications: List of all modifications found
        - phospho_count: Number of phosphorylation sites
        - EG.PTMAssayProbability: Maximum localization probability

    Example:
    --------
    >>> peptide_data = create_peptide_level_collapse(
    ...     preprocessed_df, cutoff=0.75, collapse_level='PG',
    ...     aggregation_method='median', exclude_carbamidomethyl=True
    ... )
    """
    print("Creating peptide-level collapse...")

    # Include all data for aggregation (no early filtering by cutoff)
    df = data.copy()

    # Re-extract modifications to ensure consistency
    print("Re-extracting modifications for peptide-level...")
    modification_info = df["EG.PrecursorId"].apply(extract_sequence_modifications)

    # Create modification-related columns
    df["clean_sequence"] = [info["clean_sequence"] for info in modification_info]
    df["phospho_positions"] = [info["phospho_positions"] for info in modification_info]
    df["phospho_count"] = [info["phospho_count"] for info in modification_info]
    df["all_modifications"] = [info["all_modifications"] for info in modification_info]

    # Filter for phosphorylated peptides only
    df = df[df["phospho_count"] > 0].copy()

    if len(df) == 0:
        print("Warning: No phosphorylated peptides found")
        return pd.DataFrame()

    # Process gene names (convert # back to _ for processing)
    df["genes_processed"] = df["PG.Genes"].astype(str).str.replace("#", "_", regex=False)

    # Generate unique peptide collapse keys
    df["peptide_collapse_key"] = df.apply(
        lambda row: create_peptide_key(row, collapse_level, exclude_carbamidomethyl), axis=1
    )

    # Remove entries with key generation errors
    error_keys = df["peptide_collapse_key"].str.startswith("Error_")
    if error_keys.any():
        print(f"Warning: {error_keys.sum()} rows had errors in peptide key creation")
        df = df[~error_keys].copy()

    if len(df) == 0:
        print("Warning: No valid peptides remain after key creation")
        return pd.DataFrame()

    print("Creating peptide-level pivot tables...")

    # Create pivot table for quantitative data
    quant_pivot = df.pivot_table(
        index="peptide_collapse_key",
        columns="R.FileName",
        values="EG.TotalQuantity (Settings)",
        aggfunc="first",
    )

    # Apply log2 transformation (replace 0 with NaN before log transformation)
    quant_pivot = np.log2(quant_pivot.replace([0], np.nan))

    # Create pivot table for localization probabilities
    loc_pivot = df.pivot_table(
        index="peptide_collapse_key",
        columns="R.FileName",
        values="EG.PTMAssayProbability",
        aggfunc="first",
    )
    loc_pivot = loc_pivot.fillna(-1)
    loc_pivot = pd.DataFrame({"EG.PTMAssayProbability": loc_pivot.apply(max, axis=1)})

    # Create pivot table for metadata
    metadata_cols = [
        "PG.Genes",
        "PG.ProteinGroups",
        "clean_sequence",
        "all_modifications",
        "phospho_count",
    ]
    available_metadata_cols = [col for col in metadata_cols if col in df.columns]

    if available_metadata_cols:
        metadata_pivot = df.pivot_table(
            index="peptide_collapse_key", values=available_metadata_cols, aggfunc="first"
        )
    else:
        metadata_pivot = pd.DataFrame(index=quant_pivot.index)

    # Aggregate quantitative data using specified method
    if aggregation_method == "median":
        quant_final = quant_pivot.groupby(level=0).median()
    elif aggregation_method == "mean":
        quant_final = quant_pivot.groupby(level=0).mean()
    elif aggregation_method == "max":
        quant_final = quant_pivot.groupby(level=0).max()
    else:
        quant_final = quant_pivot.groupby(level=0).median()  # Default to median

    # Apply value cleaning (conservative approach for peptide level)
    quant_final = quant_final.replace(0, np.nan)
    quant_final = quant_final.replace("Filtered", np.nan)

    # Get maximum localization probability per peptide
    loc_final = loc_pivot.groupby(level=0).max()

    # Combine quantitative, metadata, and localization data
    result = pd.concat([quant_final, metadata_pivot, loc_final], axis=1)
    result = result.reset_index()

    # Apply localization cutoff after aggregation (key difference from early filtering)
    result["EG.PTMAssayProbability"] = result["EG.PTMAssayProbability"].replace(-1, np.nan)
    pre_filter_count = len(result)
    result = result[result["EG.PTMAssayProbability"] >= cutoff]
    post_filter_count = len(result)

    print(f"Filtered {pre_filter_count - post_filter_count} peptides below cutoff {cutoff}")

    # Clean up column names (remove pandas MultiIndex tuple formatting)
    new_columns = []
    for col in result.columns:
        if isinstance(col, tuple):
            new_columns.append(col[1] if len(col) > 1 else col[0])
        else:
            new_columns.append(col)
    result.columns = new_columns

    # Restore original gene name formatting
    if "PG.Genes" in result.columns:
        result["PG.Genes"] = result["PG.Genes"].astype(str).str.replace("#", "_", regex=False)

    print(f"Peptide-level collapse completed: {len(result)} unique peptides")
    return result


def create_site_level_collapse(
    data: pd.DataFrame, cutoff: float, collapse_level: str, aggregation_method: str
) -> pd.DataFrame:
    """
    Create site-level collapsed data with individual phosphorylation sites.

    Processes phosphoproteomics data at the individual phosphorylation site level,
    creating separate entries for each phosphorylated residue. Sites are identified
    by their protein context, amino acid, and absolute position within the protein.
    Applies localization probability filtering after aggregation to maximize data retention.

    Parameters:
    -----------
    data : pd.DataFrame
        Preprocessed Spectronaut data containing phosphoproteomics measurements
    cutoff : float
        PTM localization probability cutoff (0-1). Applied after aggregation.
    collapse_level : str
        Protein grouping level:
        - 'PG': Protein group level (recommended for most analyses)
        - 'P': Individual protein level (useful for isoform analysis)
    aggregation_method : str
        Method for aggregating measurements of the same phosphorylation site:
        - 'median': Robust to outliers (recommended)
        - 'mean': Simple average
        - 'max': Maximum value

    Returns:
    --------
    pd.DataFrame
        Site-level collapsed data with columns:
        - PTM_Collapse_key: Unique phosphorylation site identifier
        - Sample columns: Log2-transformed quantitative values
        - PG.Genes, PG.ProteinGroups: Protein annotation
        - UPD_seq: Modified sequence with phosphorylation marked
        - PTM_localization: Maximum localization probability
        Additional columns depend on collapse_level ('PG' vs 'P')

    Example:
    --------
    >>> site_data = create_site_level_collapse(
    ...     preprocessed_df, cutoff=0.75, collapse_level='PG',
    ...     aggregation_method='median'
    ... )
    """
    print("Creating site-level collapse...")

    # Include all data for aggregation (no early filtering by cutoff)
    df = data.copy()

    # Re-extract modifications to ensure consistency
    print("Re-extracting modifications...")
    modification_info = df["EG.PrecursorId"].apply(extract_sequence_modifications)

    # Create modification-related columns with phosphoproteomics naming convention
    df["PTM_base_seq"] = [info["clean_sequence"] for info in modification_info]
    df["PTM_0_pos_val"] = [info["phospho_positions"] for info in modification_info]
    df["PTM_0_num"] = [info["phospho_count"] for info in modification_info]
    df["PTM_group"] = df["EG.PrecursorId"]

    # Filter for phosphorylated peptides only
    df = df[df["PTM_0_num"] > 0]

    # Explode phosphorylation positions to create one row per phosphorylation site
    df = df.explode("PTM_0_pos_val")

    # Create modified sequences with asterisk marking phosphorylation sites
    df["UPD_seq"] = df.apply(
        lambda x: create_modified_sequence(x["PTM_base_seq"], x["PTM_0_pos_val"]), axis=1
    )

    # Reset index for proper row handling
    df = df.reset_index()

    # Extract amino acid at each phosphorylation site
    df["PTM_0_aa"] = df.apply(
        lambda x: get_phospho_amino_acid(x["PTM_base_seq"], x["PTM_0_pos_val"]), axis=1
    )

    # Set index for downstream processing
    df = df.set_index("index")

    # Create localization probability column (no filtering yet)
    df["PTM_localization"] = df["EG.PTMAssayProbability"].astype(np.float64)

    # Validate that we're extracting phosphorylatable residues
    sty_count = df["PTM_0_aa"].isin(["S", "T", "Y"]).sum()
    total_count = len(df)
    print(
        f"Phosphorylatable residues (S/T/Y): {sty_count}/{total_count} ({sty_count/total_count*100:.1f}%)"
    )

    # Create pivot tables for data aggregation
    print("Creating pivot tables...")

    # Get sample identifiers
    fine_names = list(data["R.FileName"].unique())

    # Pivot table 1: Quantitative data
    df2 = pd.pivot_table(
        df,
        index=["PTM_group", "PTM_0_pos_val"],
        columns=["R.FileName"],
        values=["EG.TotalQuantity (Settings)"],
        aggfunc="first",
    )
    df2 = np.log2(df2)

    # Pivot table 2: Localization probabilities
    df3 = pd.pivot_table(
        df,
        index=["PTM_group", "PTM_0_pos_val"],
        columns=["R.FileName"],
        values=["PTM_localization"],
        aggfunc="first",
    )
    df3 = df3.fillna(-1)  # Use -1 as placeholder for missing values
    df3 = pd.DataFrame({"PTM_localization": df3.apply(max, axis=1)})

    # Pivot table 3: Metadata
    keep = ["PEP.PeptidePosition", "PG.ProteinGroups", "PG.Genes", "PTM_0_num", "PTM_0_aa"]
    df4 = pd.pivot_table(df, index=["PTM_group", "PTM_0_pos_val"], values=keep, aggfunc="first")

    # Pivot table 4: Modified sequences
    df5 = pd.pivot_table(
        df, index=["PTM_group", "PTM_0_pos_val"], values=["UPD_seq"], aggfunc="first"
    )

    # Combine all pivot tables
    data_combined = pd.concat([df2, df4, df3, df5], axis=1).reset_index()
    print("Long-to-wide formatting done")

    # Process gene names for collapse key generation
    data_combined["PTM_Genprot"] = data_combined["PG.Genes"].astype(str)

    # Extract and validate peptide positions
    data_combined["PTM_pep_pos"] = (
        data_combined["PEP.PeptidePosition"]
        .astype(str)
        .apply(lambda row: list(filter(None, row.split(";")))[0])
    )
    data_combined["PTM_pep_pos"] = (
        data_combined["PTM_pep_pos"]
        .astype(str)
        .apply(lambda row: list(filter(None, row.split(",")))[0])
    )
    data_combined = data_combined[data_combined["PTM_pep_pos"] != "None"]
    data_combined["PTM_pep_pos"] = data_combined["PTM_pep_pos"].astype(np.int64)

    # Create multiplicity information (capped at 3)
    data_combined["PTM_mult123"] = data_combined["PTM_0_num"].astype(np.int64)
    data_combined["PTM_mult123"] = data_combined["PTM_mult123"].apply(lambda x: min(x, 3))

    # Generate unique collapse keys for each phosphorylation site
    data_combined["PTM_Collapse_key"] = data_combined.apply(
        lambda x: create_collapse_key(
            x["PG.ProteinGroups"],
            x["PTM_Genprot"],
            x["PTM_0_aa"],
            x["PTM_0_pos_val"],
            x["PTM_pep_pos"],
            x["PTM_mult123"],
        ),
        axis=1,
    )

    # Perform final aggregation of quantitative data
    cols = []
    for c in fine_names:
        cols.append([col for col in data_combined.columns if c in col][0])

    df1 = data_combined.set_index("PTM_Collapse_key")
    df2_agg = df1[df1.columns[df1.columns.isin(cols)]]
    df2_agg = df2_agg.reset_index()

    # Aggregate using specified method
    if aggregation_method == "median":
        df3_agg = df2_agg.groupby("PTM_Collapse_key").median()
    elif aggregation_method == "mean":
        df3_agg = df2_agg.groupby("PTM_Collapse_key").mean()
    elif aggregation_method == "max":
        df3_agg = df2_agg.groupby("PTM_Collapse_key").max()
    else:
        df3_agg = df2_agg.groupby("PTM_Collapse_key").median()  # Default to median

    # Apply data cleaning (replace problematic values with NaN)
    df3_agg = df3_agg.replace(0, np.nan).replace(1, np.nan)
    df3_agg = df3_agg.replace("Filtered", np.nan)

    # Aggregate localization probabilities (take maximum per site)
    df4_agg = df1[df1.columns[df1.columns == "PTM_localization"]]
    df4_agg = df4_agg.reset_index()
    df5_agg = df4_agg.groupby("PTM_Collapse_key").max()

    # Aggregate metadata (take first occurrence per site)
    protgen = ["PG.Genes", "PG.ProteinGroups", "UPD_seq"]
    df6_agg = df1[df1.columns[df1.columns.isin(protgen)]]
    df6_agg = df6_agg.reset_index()
    df7_agg = df6_agg.groupby("PTM_Collapse_key").first()

    # Combine aggregated quantitative, localization, and metadata
    result = pd.concat([df3_agg, df7_agg, df5_agg], axis=1).reset_index()

    # Apply localization cutoff after aggregation (critical for data retention)
    result["PTM_localization"] = result["PTM_localization"].replace(-1, np.nan)
    result = result[result["PTM_localization"] >= cutoff]

    # Clean up column names (remove pandas MultiIndex tuple formatting)
    cols = []
    for c in list(result.columns):
        if type(c) == tuple:
            cols.append(c[1])
        else:
            cols.append(c)
    result.columns = cols

    # Apply final processing based on collapse level
    final_result = finalize_collapsed_output(result, collapse_level)

    print(f"Site-level collapse completed: {len(final_result)} unique phosphosites")
    return final_result


def process_protein_level_output(data: pd.DataFrame) -> pd.DataFrame:
    """
    Process collapsed data for protein-level output by expanding protein groups to individual proteins.

    Takes collapsed phosphoproteomics data containing protein groups and creates separate entries
    for each individual protein within those groups. This allows for protein-specific analysis
    while maintaining all phosphorylation site information and quantitative data.

    Parameters:
    -----------
    data : pd.DataFrame
        Collapsed phosphoproteomics data containing protein groups in PTM_Collapse_key column.
        Must contain columns: 'PTM_Collapse_key', 'PG.Genes', 'PG.ProteinGroups'

    Returns:
    --------
    pd.DataFrame
        Expanded data with individual protein entries. Contains new columns:
        - 'Protein_name': Individual protein identifiers
        - 'Protein_group': First protein from the group (reference protein)
        - 'Gene_group': First gene name from the group
        - 'PTM_Collapse_key': Updated collapse key for protein groups
        - 'Protein_Collapse_key': New collapse key for individual proteins

    Example:
    --------
    >>> # Input data with protein group "P12345;P67890"
    >>> input_df = pd.DataFrame({
    ...     'PTM_Collapse_key': ['P12345;P67890~GENE1;GENE2_S14_M1'],
    ...     'PG.Genes': ['GENE1;GENE2'],
    ...     'PG.ProteinGroups': ['P12345;P67890'],
    ...     'Intensity': [1000.0]
    ... })
    >>> result = process_protein_level_output(input_df)
    >>> # Output will have 2 rows, one for each protein
    >>> print(result['Protein_name'].tolist())
    ['P12345', 'P67890']
    """
    # Extract protein information from the collapse key (before '~' separator)
    data["Protein_name"] = data["PTM_Collapse_key"].apply(lambda row: row.split("~")[0])

    # Split protein groups into individual proteins and get reference protein
    data["Protein_group"] = data["Protein_name"].str.split(";")
    data["Protein_group"] = data["Protein_group"].apply(
        lambda row: row[0]
    )  # First protein as reference
    data["Protein_name"] = data["Protein_name"].str.split(";")  # Keep as list for explosion

    # Extract PTM information from collapse key (after '~' separator)
    data["PTM"] = data["PTM_Collapse_key"].apply(lambda row: row.split("~")[1])

    # Parse PTM components: Gene_Site_Multiplicity format
    data[["Gene_name", "Site", "Mult"]] = data["PTM"].str.split("_", expand=True)
    data["Gene_name"] = data["Gene_name"].str.split(";")  # Split gene groups
    data["Gene_group"] = data["Gene_name"].apply(lambda row: row[0])  # First gene as reference

    # Remove intermediate processing columns that are no longer needed
    data = data.drop(
        ["Gene_name", "PTM", "PTM_Collapse_key", "PG.Genes", "PG.ProteinGroups"], axis=1
    )

    # Explode protein list to create separate rows for each individual protein
    data = data.explode("Protein_name", ignore_index=True)

    # Create new collapse keys for both protein group and individual protein levels
    data["PTM_Collapse_key"] = (
        data["Protein_group"] + "~" + data["Gene_group"] + "_" + data["Site"] + "_" + data["Mult"]
    )
    data["Protein_Collapse_key"] = (
        data["Protein_name"] + "~" + data["Gene_group"] + "_" + data["Site"] + "_" + data["Mult"]
    )

    # Remove temporary parsing columns
    data = data.drop(["Site", "Mult"], axis=1)

    # Convert hash symbols back to underscores (reverse of preprocessing step)
    data["PTM_Collapse_key"] = data["PTM_Collapse_key"].str.replace("#", "_", regex=False)
    data["Gene_group"] = data["Gene_group"].str.replace("#", "_", regex=False)
    return data


def process_protein_group_output(data: pd.DataFrame) -> pd.DataFrame:
    """
    Process collapsed data for protein group-level output without expanding to individual proteins.

    Maintains protein groups as single entities while extracting and organizing protein and gene
    information for consistent output formatting. This preserves the grouped protein structure
    for analyses that require protein group-level quantification.

    Parameters:
    -----------
    data : pd.DataFrame
        Collapsed phosphoproteomics data containing protein groups in PTM_Collapse_key column.
        Must contain columns: 'PTM_Collapse_key', 'PG.Genes', 'PG.ProteinGroups'

    Returns:
    --------
    pd.DataFrame
        Data organized at protein group level. Contains new columns:
        - 'Protein_group': First protein from the group (reference protein)
        - 'Gene_group': First gene name from the group
        - 'PTM_Collapse_key': Updated collapse key for protein groups
        Removes: 'PG.Genes', 'PG.ProteinGroups', and intermediate processing columns

    Example:
    --------
    >>> # Input data with protein group "P12345;P67890"
    >>> input_df = pd.DataFrame({
    ...     'PTM_Collapse_key': ['P12345;P67890~GENE1;GENE2_S14_M1'],
    ...     'PG.Genes': ['GENE1;GENE2'],
    ...     'PG.ProteinGroups': ['P12345;P67890'],
    ...     'Intensity': [1000.0]
    ... })
    >>> result = process_protein_group_output(input_df)
    >>> # Output maintains single row with protein group reference
    >>> print(result['Protein_group'].iloc[0])
    'P12345'
    """
    # Extract protein information from the collapse key (before '~' separator)
    data["Protein_name"] = data["PTM_Collapse_key"].apply(lambda row: row.split("~")[0])

    # Get reference protein from the group (first protein in semicolon-separated list)
    data["Protein_group"] = data["Protein_name"].str.split(";")
    data["Protein_group"] = data["Protein_group"].apply(
        lambda row: row[0]
    )  # First protein as reference

    # Extract PTM information from collapse key (after '~' separator)
    data["PTM"] = data["PTM_Collapse_key"].apply(lambda row: row.split("~")[1])

    # Parse PTM components: Gene_Site_Multiplicity format
    data[["Gene_name", "Site", "Mult"]] = data["PTM"].str.split("_", expand=True)
    data["Gene_name"] = data["Gene_name"].str.split(";")  # Split gene groups
    data["Gene_group"] = data["Gene_name"].apply(lambda row: row[0])  # First gene as reference

    # Remove intermediate processing columns and original protein group columns
    data = data.drop(
        ["Gene_name", "Protein_name", "PTM", "PTM_Collapse_key", "PG.Genes", "PG.ProteinGroups"],
        axis=1,
    )

    # Create final collapse key maintaining protein group level
    data["PTM_Collapse_key"] = (
        data["Protein_group"] + "~" + data["Gene_group"] + "_" + data["Site"] + "_" + data["Mult"]
    )

    # Remove temporary parsing columns
    data = data.drop(["Site", "Mult"], axis=1)

    # Convert hash symbols back to underscores (reverse of preprocessing step)
    data["PTM_Collapse_key"] = data["PTM_Collapse_key"].str.replace("#", "_", regex=False)
    data["Gene_group"] = data["Gene_group"].str.replace("#", "_", regex=False)
    return data


def finalize_collapsed_output(data: pd.DataFrame, collapse_level: str) -> pd.DataFrame:
    """
    Apply final processing to collapsed phosphoproteomics data based on specified collapse level.

    Routes the collapsed data through the appropriate processing pipeline depending on whether
    protein group-level or individual protein-level output is desired. Provides user feedback
    on the number of unique phosphosite profiles generated.

    Parameters:
    -----------
    data : pd.DataFrame
        Raw collapsed phosphoproteomics data containing protein groups and PTM information.
        Must contain columns required by the respective processing functions:
        'PTM_Collapse_key', 'PG.Genes', 'PG.ProteinGroups'
    collapse_level : str
        Processing level specification:
        - 'PG': Protein group level - maintains protein groups as single entities
        - 'P': Individual protein level - expands protein groups to separate proteins

    Returns:
    --------
    pd.DataFrame
        Finalized collapsed data processed according to the specified collapse level.
        Structure depends on collapse_level:
        - 'PG': One row per phosphosite per protein group
        - 'P': One row per phosphosite per individual protein

    Raises:
    -------
    ValueError
        If collapse_level is not 'P' or 'PG'

    Example:
    --------
    >>> # Process at protein group level
    >>> collapsed_data = finalize_collapsed_output(raw_data, 'PG')
    Collapse done successfully; 1250 unique phosphosite profiles

    >>> # Process at individual protein level
    >>> collapsed_data = finalize_collapsed_output(raw_data, 'P')
    Collapse done successfully; 1847 unique phosphosite profiles
    """
    # Route to appropriate processing function based on collapse level
    if collapse_level == "P":
        # Process for individual protein level output
        result = process_protein_level_output(data)
        print(f"Collapse done successfully; {result.shape[0]} unique phosphosite profiles")
    elif collapse_level == "PG":
        # Process for protein group level output
        result = process_protein_group_output(data)
        print(f"Collapse done successfully; {result.shape[0]} unique phosphosite profiles")
    else:
        # Invalid collapse level specified
        raise ValueError(f"collapse_level must be 'P' or 'PG', got '{collapse_level}'")
    return result


def load_fasta_to_dict(fasta_path: str) -> dict:
    """
    Load FASTA file and return dictionary mapping protein IDs to sequences.

    Parses FASTA files with headers in format: >sp|A0A087X1C5|CP2D7_HUMAN
    and creates a mapping dictionary for protein sequence lookup.

    Parameters:
    -----------
    fasta_path : str
        Path to the FASTA file containing protein sequences

    Returns:
    --------
    dict
        Dictionary with protein IDs as keys and protein sequences as values.
        Keys are extracted from FASTA headers (e.g., "A0A087X1C5" from ">sp|A0A087X1C5|CP2D7_HUMAN")

    Raises:
    -------
    FileNotFoundError
        If the FASTA file cannot be found at the specified path
    ValueError
        If the FASTA file format is invalid or contains no sequences

    Example:
    --------
    >>> fasta_dict = load_fasta_to_dict("proteins.fasta")
    >>> print(f"Loaded {len(fasta_dict)} protein sequences")
    Loaded 20187 protein sequences
    >>> print(fasta_dict["A0A087X1C5"][:50])
    MGLEALVPLAVIVAIFLLLVDLMHRRQRWAARYPPGPLYLPFGLPTIN...
    """
    try:
        with open(fasta_path, "r") as file:
            fasta_dict = {}
            current_id = None
            current_sequence = []

            for line in file:
                line = line.strip()
                if line.startswith(">"):
                    # Save previous sequence if exists
                    if current_id is not None:
                        fasta_dict[current_id] = "".join(current_sequence)

                    # Parse new header: >sp|A0A087X1C5|CP2D7_HUMAN
                    try:
                        header_parts = line[1:].split("|")  # Remove '>' and split by '|'
                        if len(header_parts) >= 2:
                            current_id = header_parts[1]  # Extract protein ID (A0A087X1C5)
                        else:
                            # Handle alternative formats or malformed headers
                            current_id = line[1:].split()[0]  # Take first part after '>'
                        current_sequence = []
                    except Exception as e:
                        raise ValueError(f"Invalid FASTA header format: {line}") from e

                elif line and current_id is not None:
                    # Accumulate sequence lines
                    current_sequence.append(line.upper())  # Convert to uppercase for consistency

            # Save the last sequence
            if current_id is not None:
                fasta_dict[current_id] = "".join(current_sequence)

            if not fasta_dict:
                raise ValueError("No valid protein sequences found in FASTA file")

            print(f"Successfully loaded {len(fasta_dict)} protein sequences from FASTA file")
            return fasta_dict

    except FileNotFoundError:
        raise FileNotFoundError(f"FASTA file not found: {fasta_path}")
    except Exception as e:
        raise ValueError(f"Error reading FASTA file: {e}")


def create_kinase_sequence(
    protein_id: str, position: int, amino_acid: str, fasta_dict: dict, window_size: int = 6
) -> str:
    """
    Create kinase analysis sequence with modified amino acid at center.

    Generates a sequence window around a phosphorylation site for kinase substrate
    analysis. The modified amino acid is placed at the center with equal flanking
    regions on both sides. Missing amino acids (due to protein termini) are
    represented as underscores.

    Parameters:
    -----------
    protein_id : str
        Protein identifier to look up in FASTA dictionary
    position : int
        1-indexed position of the modified amino acid in the protein sequence
    amino_acid : str
        Single letter code of the modified amino acid (for validation)
    fasta_dict : dict
        Dictionary mapping protein IDs to protein sequences
    window_size : int, default=6
        Number of amino acids to include on each side of the modified residue

    Returns:
    --------
    str
        Kinase substrate sequence in format: '_RRKKRT*S*IETNIR_'
        Total length: 2 + (2 * window_size) + 1 characters
        Underscores represent missing amino acids at protein termini
        Returns warning message if protein not found or sequence mismatch occurs

    Example:
    --------
    >>> fasta_dict = {"P12345": "MRRKKRTSIETNIRKKL"}
    >>> create_kinase_sequence("P12345", 8, "S", fasta_dict, window_size=6)
    '_RRKKRT*S*IETNIR_'
    >>> create_kinase_sequence("P12345", 2, "R", fasta_dict, window_size=6)
    '______M*R*RKKRTS_'
    """
    # Validate protein exists in FASTA dictionary
    if protein_id not in fasta_dict:
        warning_msg = f"FASTA_ERROR: Protein '{protein_id}' not found in FASTA dictionary"
        warnings.warn(warning_msg)
        return warning_msg

    protein_sequence = fasta_dict[protein_id]
    sequence_length = len(protein_sequence)

    # Convert to 0-indexed position for array access
    zero_indexed_position = position - 1

    # Validate position is within sequence bounds
    if zero_indexed_position < 0 or zero_indexed_position >= sequence_length:
        warning_msg = f"POSITION_ERROR: Position {position} out of bounds for protein '{protein_id}' (length: {sequence_length})"
        warnings.warn(warning_msg)
        return warning_msg

    # Check amino acid match - treat mismatch as error
    actual_amino_acid = protein_sequence[zero_indexed_position]
    if actual_amino_acid != amino_acid.upper():
        warning_msg = f"SEQUENCE_MISMATCH: Expected '{amino_acid}' at position {position} in '{protein_id}', found '{actual_amino_acid}'"
        warnings.warn(warning_msg)
        # Return error message instead of continuing
        return warning_msg

    # Calculate window boundaries
    start_pos = zero_indexed_position - window_size
    end_pos = zero_indexed_position + window_size

    # Extract sequence with padding for missing amino acids
    sequence_parts = []

    # Add leading underscores if start position is before sequence start
    if start_pos < 0:
        sequence_parts.append("_" * abs(start_pos))
        actual_start = 0
    else:
        actual_start = start_pos

    # Add the actual sequence portion
    actual_end = min(end_pos, sequence_length - 1)
    sequence_parts.append(protein_sequence[actual_start:zero_indexed_position])
    sequence_parts.append(f"*{amino_acid.upper()}*")  # Mark modified amino acid
    sequence_parts.append(protein_sequence[zero_indexed_position + 1 : actual_end + 1])

    # Add trailing underscores if end position is beyond sequence end
    if end_pos >= sequence_length:
        missing_chars = end_pos - sequence_length + 1
        sequence_parts.append("_" * missing_chars)

    # Combine all parts and add flanking underscores
    kinase_sequence = "_" + "".join(sequence_parts) + "_"
    return kinase_sequence


def generate_kinase_sequences(
    data: pd.DataFrame, fasta_dict: dict, window_size: int = 6
) -> pd.DataFrame:
    """
    Generate kinase_sequence column for collapsed phosphoproteomics data.

    Processes each row in the collapsed data to generate kinase substrate sequences
    by extracting protein ID, position, and amino acid information from existing
    columns and looking up sequences in the provided FASTA dictionary. Handles
    errors gracefully by issuing warnings and inserting error messages in the
    kinase_sequence column.

    Parameters:
    -----------
    data : pd.DataFrame
        Collapsed phosphoproteomics data containing columns:
        - 'Protein_group': Protein identifier
        - 'PTM_Collapse_key': Contains position and amino acid information
    fasta_dict : dict
        Dictionary mapping protein IDs to protein sequences
    window_size : int, default=6
        Number of amino acids to include on each side of modified residue

    Returns:
    --------
    pd.DataFrame
        Input dataframe with added 'kinase_sequence' column containing
        substrate sequences for kinase analysis or error messages for
        problematic entries

    Example:
    --------
    >>> # Input data with PTM information
    >>> data = pd.DataFrame({
    ...     'Protein_group': ['P12345'],
    ...     'PTM_Collapse_key': ['P12345~GENE1_S14_M1'],
    ...     'Intensity': [1000.0]
    ... })
    >>> fasta_dict = load_fasta_to_dict("proteins.fasta")
    >>> result = generate_kinase_sequences(data, fasta_dict)
    >>> print(result['kinase_sequence'].iloc[0])
    '_RRKKRT*S*IETNIR_'
    """
    # Create a copy to avoid modifying original data
    result_data = data.copy()
    kinase_sequences = []

    print(f"Generating kinase sequences for {len(data)} phosphosites...")

    # Track statistics for summary
    success_count = 0
    error_count = 0
    mismatch_count = 0

    for index, row in data.iterrows():
        try:
            # Extract protein ID from Protein_group column
            protein_id = row["Protein_group"]

            # Parse PTM_Collapse_key to extract position and amino acid
            # Format: "P12345~GENE1_S14_M1"
            collapse_key = row["PTM_Collapse_key"]
            ptm_part = collapse_key.split("~")[1]  # Get "GENE1_S14_M1"
            site_info = ptm_part.split("_")[1]  # Get "S14"

            # Extract amino acid (first character) and position (remaining digits)
            amino_acid = site_info[0]  # "S"
            position = int(site_info[1:])  # 14

            # Generate kinase sequence
            kinase_seq = create_kinase_sequence(
                protein_id=protein_id,
                position=position,
                amino_acid=amino_acid,
                fasta_dict=fasta_dict,
                window_size=window_size,
            )

            # Check if result is an error message
            if kinase_seq.startswith(("FASTA_ERROR:", "POSITION_ERROR:")):
                error_count += 1
            elif kinase_seq.startswith("SEQUENCE_MISMATCH:"):
                mismatch_count += 1
                error_count += 1  # Count mismatches as errors too
            else:
                success_count += 1

            kinase_sequences.append(kinase_seq)

        except Exception as e:
            # Handle any unexpected errors
            error_msg = f"PARSING_ERROR: Row {index} - {str(e)}"
            kinase_sequences.append(error_msg)
            error_count += 1
            warnings.warn(f"Unexpected error processing row {index}: {e}")

    # Add kinase sequences as new column
    result_data["kinase_sequence"] = kinase_sequences

    # Provide summary statistics
    print("Kinase sequence generation complete:")
    print(f"  - Successfully generated: {success_count}")
    print(f"  - Sequence mismatches: {mismatch_count}")
    print(f"  - Other errors: {error_count - mismatch_count}")
    print(f"  - Total processed: {len(kinase_sequences)}")

    if mismatch_count > 0:
        print(f"\nWarning: {mismatch_count} sequence mismatches detected.")
        print("This often occurs due to:")
        print("  - Different database versions between Spectronaut and FASTA")
        print("  - Different protein isoforms")
        print("  - Database source differences (UniProt vs RefSeq)")
        print("Check warnings above for specific mismatches.")
    return result_data


def peptide_collapse(
    data: pd.DataFrame,
    cutoff: float = 0.75,
    collapse_level: str = "PG",
    aggregation_method: str = "median",
    return_both: bool = False,
    exclude_carbamidomethyl: bool = True,
    validate_columns: bool = True,
    fasta_path: Optional[str] = None,
    add_kinase_sequences: bool = False,
    kinase_window_size: int = 6,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Collapse phosphoproteomics data from Spectronaut output to peptide and/or site level.

    Main function for processing raw Spectronaut phosphoproteomics data into collapsed,
    analysis-ready formats. Supports both peptide-level (retaining full modification context)
    and site-level (individual phosphorylation sites) collapse with flexible output options.
    Includes data validation, quality filtering, kinase sequence generation, and comprehensive error handling.

    The function processes data through several key steps:
    1. Input validation and preprocessing
    2. PTM localization probability filtering
    3. Peptide-level collapse (always performed for efficiency)
    4. Optional site-level collapse (if return_both=True or default behavior)
    5. Final output formatting based on collapse_level
    6. Optional kinase sequence generation for substrate analysis

    Parameters:
    -----------
    data : pd.DataFrame
        Raw Spectronaut output dataframe containing phosphoproteomics data.
        Must include essential columns: PG.ProteinGroups, PG.Genes, EG.ModifiedSequence,
        PTM localization scores, and quantitative intensity columns.
    cutoff : float, default=0.75
        PTM localization probability cutoff threshold (0.0-1.0).
        Sites with localization probability below this threshold are excluded.
        Higher values (0.75-0.9) ensure high-confidence site assignments.
    collapse_level : str, default='PG'
        Final output organization level:
        - 'PG': Protein group level - maintains protein groups as single entities
        - 'P': Individual protein level - expands protein groups to separate proteins
    aggregation_method : str, default='median'
        Method for aggregating multiple measurements of the same entity:
        - 'median': Robust against outliers (recommended)
        - 'mean': Standard arithmetic average
        - 'max': Maximum intensity value
    return_both : bool, default=False
        Output format control:
        - False: Returns only site-level data (traditional behavior)
        - True: Returns tuple of (peptide_level_data, site_level_data)
    exclude_carbamidomethyl : bool, default=True
        Whether to exclude Carbamidomethyl modifications from analysis.
        Recommended as True since Carbamidomethyl is typically a sample preparation
        artifact rather than a biological post-translational modification.
    validate_columns : bool, default=True
        Whether to perform input column validation. Set to False only if you're
        certain the input data contains all required columns.
    fasta_path : str, optional
        Path to FASTA file containing protein sequences for kinase sequence generation.
        Required when add_kinase_sequences=True. FASTA headers should be in format:
        >sp|A0A087X1C5|CP2D7_HUMAN
    add_kinase_sequences : bool, default=True
        Whether to generate kinase substrate sequences for kinase analysis.
        Requires fasta_path to be provided. Adds 'kinase_sequence' column with
        sequences in format: '_RRKKRT*S*IETNIR_'
    kinase_window_size : int, default=6
        Number of amino acids to include on each side of the modified residue
        in kinase sequences. Total sequence length will be 2 + (2 * window_size) + 1.

    Returns:
    --------
    pd.DataFrame or Tuple[pd.DataFrame, pd.DataFrame]
        Return type depends on return_both parameter:

        If return_both=False (default):
            pd.DataFrame: Site-level collapsed data with one row per phosphorylation site

        If return_both=True:
            Tuple containing:
            - peptide_level_data (pd.DataFrame): One row per unique modified peptide
            - site_level_data (pd.DataFrame): One row per phosphorylation site

        Both outputs contain quantitative data aggregated according to aggregation_method
        and organized according to collapse_level. If add_kinase_sequences=True,
        includes 'kinase_sequence' column for substrate analysis.

    Raises:
    -------
    ValueError
        - If cutoff is not between 0 and 1
        - If collapse_level is not 'PG' or 'P'
        - If aggregation_method is not 'median', 'mean', or 'max'
        - If required columns are missing (when validate_columns=True)
        - If add_kinase_sequences=True but fasta_path is not provided
        - If FASTA file contains invalid format or missing proteins

    Example:
    --------
    >>> # Standard site-level analysis with kinase sequences
    >>> site_data = peptide_collapse(
    ...     data=spectronaut_output,
    ...     cutoff=0.85,
    ...     fasta_path="human_proteins.fasta"
    ... )
    Successfully loaded 20187 protein sequences from FASTA file
    Starting phosphoproteomics data collapse:
      - Input dataset: 45,231 rows
      - Return both levels: False
    Generating kinase sequences for 3,247 phosphosites...
    Successfully generated 3,247 kinase sequences
    Results:
      - Site-level data: 3,247 unique phosphosites
    Function executed in 4.12 seconds

    >>> # Get both levels without kinase sequences
    >>> peptide_data, site_data = peptide_collapse(
    ...     data=spectronaut_output,
    ...     return_both=True,
    ...     add_kinase_sequences=False
    ... )
    """
    # Record start time for performance tracking and user feedback
    start_time = time.time()

    # Validate input parameters to ensure they are within acceptable ranges
    if not 0 <= cutoff <= 1:
        raise ValueError("cutoff must be between 0 and 1")
    if collapse_level not in ["PG", "P"]:
        raise ValueError("collapse_level must be 'PG' or 'P'")
    if aggregation_method not in ["median", "mean", "max"]:
        raise ValueError("aggregation_method must be 'median', 'mean', or 'max'")

    # Validate kinase sequence parameters
    if add_kinase_sequences and fasta_path is None:
        raise ValueError("fasta_path must be provided when add_kinase_sequences=True")

    # Load FASTA dictionary if kinase sequences are requested
    fasta_dict = None
    if add_kinase_sequences:
        fasta_dict = load_fasta_to_dict(fasta_path)

    # Validate input dataframe contains all required columns
    if validate_columns:
        required_cols = get_required_columns()["essential"]
        validate_input_data(data, required_cols)

    # Provide user feedback on processing parameters
    print("\nStarting phosphoproteomics data collapse:")
    print(f"  - Input dataset: {data.shape[0]:,} rows")
    print(f"  - Return both levels: {return_both}")

    # Preprocess raw Spectronaut data to standardize format and extract PTM information
    df_processed = preprocess_spectronaut_data(data.copy())

    # Create peptide-level collapsed data (always performed for computational efficiency)
    # This maintains full modification context for each unique peptide sequence
    peptide_level_data = create_peptide_level_collapse(
        df_processed, cutoff, collapse_level, aggregation_method, exclude_carbamidomethyl
    )

    # Determine output format based on return_both parameter
    if return_both:
        # Create both peptide-level and site-level collapsed datasets
        site_level_data = create_site_level_collapse(
            df_processed, cutoff, collapse_level, aggregation_method
        )

        # Add kinase sequences if requested
        if add_kinase_sequences:
            peptide_level_data = generate_kinase_sequences(
                peptide_level_data, fasta_dict, kinase_window_size
            )
            site_level_data = generate_kinase_sequences(
                site_level_data, fasta_dict, kinase_window_size
            )

        # Provide summary statistics for both output datasets
        print("\nResults:")
        print(f"  - Peptide-level data: {len(peptide_level_data)} unique peptides")
        print(f"  - Site-level data: {len(site_level_data)} unique phosphosites")
        print(f"Function executed in {time.time() - start_time:.2f} seconds")
        return peptide_level_data, site_level_data
    else:
        # Create only site-level collapsed data (traditional behavior)
        site_level_data = create_site_level_collapse(
            df_processed, cutoff, collapse_level, aggregation_method
        )

        # Add kinase sequences if requested
        if add_kinase_sequences:
            site_level_data = generate_kinase_sequences(
                site_level_data, fasta_dict, kinase_window_size
            )

        # Provide summary statistics for site-level output
        print("\nResults:")
        print(f"  - Site-level data: {len(site_level_data)} unique phosphosites")
        print(f"Function executed in {time.time() - start_time:.2f} seconds")
        return site_level_data


def clean_and_reformat_phospho_data(df):
    """
    Reformats phosphoproteomics dataframe to have samples as index and PTM sites as columns.

    This function transforms the phosphoproteomics data from wide format (where each sample
    is a column) to a transposed format where samples become the index and PTM_Collapse_key
    values become the column headers. Metadata columns are excluded from the transformation.

    Parameters
    ----------
    df : pandas.DataFrame
        The input phosphoproteomics dataframe with sample columns and PTM_Collapse_key
        Expected to contain metadata columns: 'UPD_seq', 'PTM_localization',
        'Protein_group', 'Gene_group', 'PTM_Collapse_key'

    Returns
    -------
    pandas.DataFrame
        Reformatted dataframe with samples as unnamed index and PTM_Collapse_key
        values as column names. Values represent phosphopeptide intensities.

    Notes
    -----
    - Metadata columns are automatically identified and excluded from sample columns
    - Uses 'first' aggregation function in case of duplicate PTM_Collapse_key values
    - Both column and index names are removed for clean output format
    """
    # Identify sample columns (exclude metadata columns)
    metadata_cols = [
        "UPD_seq",
        "PTM_localization",
        "Protein_group",
        "Gene_group",
        "PTM_Collapse_key",
        "kinase_sequence",
    ]
    sample_cols = [col for col in df.columns if col not in metadata_cols]

    # Melt the dataframe to long format
    df_melted = df.melt(
        id_vars=["PTM_Collapse_key"],
        value_vars=sample_cols,
        var_name="sample_name",
        value_name="intensity",
    )

    # Pivot to get PTM_Collapse_key as columns and samples as index
    df_reformatted = df_melted.pivot_table(
        index="sample_name", columns="PTM_Collapse_key", values="intensity", aggfunc="first"
    )

    # Clean up column names and index name
    df_reformatted.columns.name = None
    df_reformatted.index.name = None
    return df_reformatted
