"""
Helper utility functions for the truck delay prediction pipeline.

This module contains common utility functions used across different
components of the pipeline.
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Union
from pathlib import Path


def convert_hour_to_time(df: pd.DataFrame, hour_col: str = 'hour') -> pd.DataFrame:
    """
    Convert hour column (integer) to time format and create custom_date column.

    Args:
        df: DataFrame with hour column
        hour_col: Name of the hour column

    Returns:
        pd.DataFrame: DataFrame with converted hour and custom_date columns
    """
    df = df.copy()

    # Convert hour to 4-digit string format
    df[hour_col] = df[hour_col].apply(lambda x: f'{x:04d}')

    # Convert hour to time format
    df[hour_col] = pd.to_datetime(df[hour_col], format='%H%M').dt.time

    return df


def create_custom_date(
    df: pd.DataFrame,
    date_col: str = 'date',
    hour_col: str = 'hour'
) -> pd.DataFrame:
    """
    Create custom_date column by combining date and hour columns.

    Args:
        df: DataFrame with date and hour columns
        date_col: Name of the date column
        hour_col: Name of the hour column

    Returns:
        pd.DataFrame: DataFrame with custom_date column added
    """
    df = df.copy()

    # Combine date and hour to create custom_date
    custom_date = pd.to_datetime(
        df[date_col].astype('str') + ' ' + df[hour_col].astype('str')
    )

    # Insert custom_date column after the first column
    df.insert(loc=1, column='custom_date', value=custom_date)

    return df


def round_to_nearest_interval(
    timestamp: pd.Timestamp,
    freq: str,
    round_type: str = 'floor'
) -> pd.Timestamp:
    """
    Round timestamp to nearest interval.

    Args:
        timestamp: Timestamp to round
        freq: Frequency string (e.g., '6H', '1H')
        round_type: Type of rounding ('floor', 'ceil', 'round')

    Returns:
        pd.Timestamp: Rounded timestamp
    """
    if round_type == 'floor':
        return timestamp.floor(freq)
    elif round_type == 'ceil':
        return timestamp.ceil(freq)
    elif round_type == 'round':
        return timestamp.round(freq)
    else:
        raise ValueError(f"Invalid round_type: {round_type}")


def calculate_class_weights(y: pd.Series) -> dict:
    """
    Calculate class weights for imbalanced datasets.

    Formula: weight_class = n_obs / (no_of_classes * n_obs_class)

    Args:
        y: Target variable series

    Returns:
        dict: Dictionary mapping class labels to weights
    """
    n_obs = len(y)
    n_classes = y.nunique()
    class_counts = y.value_counts()

    weights = {}
    for class_label, count in class_counts.items():
        weights[class_label] = n_obs / (n_classes * count)

    return weights


def validate_dataframe(
    df: pd.DataFrame,
    required_columns: List[str],
    allow_missing: bool = False
) -> Tuple[bool, List[str]]:
    """
    Validate that DataFrame contains required columns.

    Args:
        df: DataFrame to validate
        required_columns: List of required column names
        allow_missing: Whether to allow missing values

    Returns:
        Tuple[bool, List[str]]: (is_valid, missing_columns)
    """
    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        return False, missing_columns

    if not allow_missing:
        # Check for missing values in required columns
        columns_with_missing = []
        for col in required_columns:
            if df[col].isnull().any():
                columns_with_missing.append(col)

        if columns_with_missing:
            return False, columns_with_missing

    return True, []


def save_dataframe(
    df: pd.DataFrame,
    filepath: Union[str, Path],
    format: str = 'csv',
    **kwargs
) -> None:
    """
    Save DataFrame to file.

    Args:
        df: DataFrame to save
        filepath: Path to save file
        format: File format ('csv', 'parquet', 'pickle')
        **kwargs: Additional arguments passed to save function
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    if format == 'csv':
        df.to_csv(filepath, index=False, **kwargs)
    elif format == 'parquet':
        df.to_parquet(filepath, index=False, **kwargs)
    elif format == 'pickle':
        df.to_pickle(filepath, **kwargs)
    else:
        raise ValueError(f"Unsupported format: {format}")


def load_dataframe(
    filepath: Union[str, Path],
    format: str = None,
    **kwargs
) -> pd.DataFrame:
    """
    Load DataFrame from file.

    Args:
        filepath: Path to file
        format: File format (if None, inferred from extension)
        **kwargs: Additional arguments passed to read function

    Returns:
        pd.DataFrame: Loaded DataFrame
    """
    filepath = Path(filepath)

    if format is None:
        # Infer format from extension
        extension = filepath.suffix.lower()
        if extension == '.csv':
            format = 'csv'
        elif extension in ['.parquet', '.pq']:
            format = 'parquet'
        elif extension in ['.pkl', '.pickle']:
            format = 'pickle'
        else:
            raise ValueError(f"Cannot infer format from extension: {extension}")

    if format == 'csv':
        return pd.read_csv(filepath, **kwargs)
    elif format == 'parquet':
        return pd.read_parquet(filepath, **kwargs)
    elif format == 'pickle':
        return pd.read_pickle(filepath, **kwargs)
    else:
        raise ValueError(f"Unsupported format: {format}")


def get_project_root() -> Path:
    """
    Get the project root directory.

    Returns:
        Path: Project root directory
    """
    return Path(__file__).parent.parent


def ensure_directory(path: Union[str, Path]) -> Path:
    """
    Ensure directory exists, create if it doesn't.

    Args:
        path: Directory path

    Returns:
        Path: Path object for the directory
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
