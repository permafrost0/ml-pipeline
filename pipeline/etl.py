"""
ETL Pipeline orchestration module.

This module provides the main ETL pipeline that orchestrates the
Extract, Transform, and Load operations.
"""

import pandas as pd
from typing import Optional
import warnings

from pipeline.extract_csv import extract_all_data_from_csv
from pipeline.transform import transform_pipeline
from pipeline.load import load_data
from utils.logger import setup_logger

warnings.filterwarnings('ignore')
logger = setup_logger(__name__)


def run_etl_pipeline(
    save_raw: bool = False,
    local_path: str = 'data/processed/truck_final.csv',
    local_format: str = 'csv'
) -> pd.DataFrame:
    """
    Run the complete ETL pipeline.

    This function orchestrates the entire ETL process:
    1. Extract data from raw CSV file
    2. Transform and engineer features
    3. Load to local storage

    Args:
        save_raw: Whether to save raw extracted data
        local_path: Path for local file
        local_format: Format for local file ('csv', 'parquet', 'pickle')

    Returns:
        pd.DataFrame: Final transformed dataset

    Example:
        >>> final_data = run_etl_pipeline(
        ...     save_raw=True,
        ...     local_path='data/processed/truck_final.csv'
        ... )
    """
    logger.info("=" * 80)
    logger.info("STARTING ETL PIPELINE")
    logger.info("=" * 80)

    try:
        # ========== EXTRACT ==========
        logger.info("\n" + "=" * 80)
        logger.info("PHASE 1: EXTRACT")
        logger.info("=" * 80)

        data_dict = extract_all_data_from_csv(csv_path='data/raw/raw_data.csv')

        # Save raw extracted data if requested
        if save_raw:
            from pathlib import Path
            raw_dir = Path('data/raw/extracted')
            raw_dir.mkdir(parents=True, exist_ok=True)

            logger.info("\nSaving raw extracted data...")
            for name, df in data_dict.items():
                raw_file = raw_dir / f'{name}.csv'
                df.to_csv(raw_file, index=False)
                logger.info(f"  - Saved {name} to {raw_file}")

        logger.info("\nExtraction Summary:")
        for name, df in data_dict.items():
            logger.info(f"  - {name}: {len(df)} rows, {len(df.columns)} columns")

        # ========== TRANSFORM ==========
        logger.info("\n" + "=" * 80)
        logger.info("PHASE 2: TRANSFORM")
        logger.info("=" * 80)

        final_data = transform_pipeline(data_dict)

        logger.info("\nTransformation Summary:")
        logger.info(f"  - Final dataset: {len(final_data)} rows, {len(final_data.columns)} columns")
        logger.info(f"  - Missing values: {final_data.isnull().sum().sum()}")
        logger.info(f"  - Delay distribution:")
        logger.info(f"    * No delay (0): {(final_data['delay'] == 0).sum()} ({(final_data['delay'] == 0).sum() / len(final_data) * 100:.1f}%)")
        logger.info(f"    * Delay (1): {(final_data['delay'] == 1).sum()} ({(final_data['delay'] == 1).sum() / len(final_data) * 100:.1f}%)")

        # ========== LOAD ==========
        logger.info("\n" + "=" * 80)
        logger.info("PHASE 3: LOAD")
        logger.info("=" * 80)

        load_data(
            final_data,
            local_path=local_path,
            local_format=local_format
        )

        # ========== COMPLETE ==========
        logger.info("\n" + "=" * 80)
        logger.info("ETL PIPELINE COMPLETED SUCCESSFULLY")
        logger.info("=" * 80)
        logger.info(f"\nFinal dataset shape: {final_data.shape}")
        logger.info(f"Output location: {local_path}")

        return final_data

    except Exception as e:
        logger.error("=" * 80)
        logger.error("ETL PIPELINE FAILED")
        logger.error("=" * 80)
        logger.error(f"Error: {e}", exc_info=True)
        raise


if __name__ == '__main__':
    # Example usage
    final_data = run_etl_pipeline(
        save_raw=True,
        local_path='data/processed/truck_final.csv'
    )
    print(f"\nETL Pipeline completed. Final dataset shape: {final_data.shape}")
