"""
Data loading module for local storage.

This module handles saving the final transformed dataset to local storage.
"""

import pandas as pd
from pathlib import Path
from typing import Optional
import warnings

from utils.logger import setup_logger
from utils.helpers import save_dataframe

warnings.filterwarnings('ignore')
logger = setup_logger(__name__)


def load_to_local(
    df: pd.DataFrame,
    output_path: str = 'data/processed/truck_final.csv',
    format: str = 'csv'
) -> None:
    """
    Save DataFrame to local storage.

    Args:
        df: DataFrame to save
        output_path: Path to save the file
        format: File format ('csv', 'parquet', 'pickle')
    """
    logger.info(f"Saving data to local storage: {output_path}")

    try:
        save_dataframe(df, output_path, format=format)
        logger.info(f"Successfully saved {len(df)} records to {output_path}")
    except Exception as e:
        logger.error(f"Failed to save data locally: {e}")
        raise


def load_data(
    df: pd.DataFrame,
    local_path: str = 'data/processed/truck_final.csv',
    local_format: str = 'csv'
) -> None:
    """
    Load data to local storage.

    Args:
        df: DataFrame to load
        local_path: Path for local file
        local_format: Format for local file
    """
    logger.info("=" * 80)
    logger.info("Starting data loading process")
    logger.info("=" * 80)

    load_to_local(df, local_path, local_format)

    logger.info("=" * 80)
    logger.info("Data loading completed")
    logger.info("=" * 80)
