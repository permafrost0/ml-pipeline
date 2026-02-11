#!/usr/bin/env python3
"""
ML Training Pipeline for Truck Delay Prediction

This script trains machine learning models using the processed data from ETL pipeline.
Now uses models/train.py for actual training logic.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import argparse
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Setup logging
import sys
sys.path.append('.')
from utils.logger import setup_logger

# Import training functions from models/train.py
from models.train import (
    train_logistic_regression,
    train_random_forest,
    train_xgboost,
    grid_search_random_forest
)
from models.preprocessor import TruckDelayPreprocessor
from config.model_config import FeatureConfig, TrainingConfig

logger = setup_logger(__name__)


def load_processed_data(data_path: str = 'data/processed/truck_final.csv') -> pd.DataFrame:
    """
    Load processed data from ETL pipeline.

    Args:
        data_path: Path to processed data CSV file

    Returns:
        pd.DataFrame: Loaded dataset
    """
    logger.info(f"Loading processed data from {data_path}")

    if not Path(data_path).exists():
        raise FileNotFoundError(f"Processed data file not found: {data_path}")

    df = pd.read_csv(data_path)
    logger.info(f"Loaded dataset with {len(df)} rows and {len(df.columns)} columns")

    if len(df) == 0:
        raise ValueError("Dataset is empty. Please run ETL pipeline first.")

    # Show basic info
    logger.info(f"Target distribution:")
    logger.info(f"  - No delay (0): {(df['delay'] == 0).sum()} ({(df['delay'] == 0).mean():.1%})")
    logger.info(f"  - Delay (1): {(df['delay'] == 1).sum()} ({(df['delay'] == 1).mean():.1%})")

    return df


def prepare_train_test_split(df: pd.DataFrame) -> tuple:
    """
    Prepare data and split into train/test sets.

    Args:
        df: Input DataFrame

    Returns:
        tuple: (X_train, X_test, y_train, y_test, preprocessor)
    """
    logger.info("Preparing train/test split...")

    # Separate features and target
    y = df[FeatureConfig.TARGET]
    X = df.drop(columns=[FeatureConfig.TARGET] + FeatureConfig.DROP_COLS, errors='ignore')

    # Initialize preprocessor
    preprocessor = TruckDelayPreprocessor()

    # Handle missing values
    X = preprocessor.handle_missing_values(X, is_training=True)

    # Split data (80/20 split)
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=TrainingConfig.RANDOM_STATE, stratify=y
    )

    logger.info(f"Training set: {len(X_train)} samples")
    logger.info(f"Test set: {len(X_test)} samples")

    # Scale and encode
    X_train = preprocessor.scale_numerical(X_train, is_training=True)
    X_test = preprocessor.scale_numerical(X_test, is_training=False)

    X_train = preprocessor.encode_categorical(X_train, is_training=True)
    X_test = preprocessor.encode_categorical(X_test, is_training=False)

    return X_train, X_test, y_train, y_test, preprocessor


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Train truck delay prediction models',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train Random Forest with default parameters
  python scripts/run_training.py --model random_forest

  # Train Random Forest with hyperparameter sweep
  python scripts/run_training.py --model random_forest --sweep

  # Train Logistic Regression
  python scripts/run_training.py --model logistic

  # Train XGBoost
  python scripts/run_training.py --model xgboost

  # Train all models
  python scripts/run_training.py --model all

  # Load data from custom file
  python scripts/run_training.py --model random_forest --data data/my_data.csv
        """
    )

    parser.add_argument(
        '--model',
        type=str,
        choices=['logistic', 'random_forest', 'xgboost', 'all'],
        default='random_forest',
        help='Model to train (default: random_forest)'
    )

    parser.add_argument(
        '--sweep',
        action='store_true',
        help='Perform hyperparameter sweep (grid search)'
    )

    parser.add_argument(
        '--data',
        type=str,
        default='data/processed/truck_final.csv',
        help='Path to processed data file (default: data/processed/truck_final.csv)'
    )

    parser.add_argument(
        '--artifacts-dir',
        type=str,
        default='artifacts',
        help='Directory to save model artifacts (default: artifacts)'
    )

    return parser.parse_args()


def main():
    """Main training pipeline."""
    args = parse_arguments()

    logger.info("Starting ML Training Pipeline")
    logger.info("=" * 80)
    logger.info(f"Model: {args.model}")
    logger.info(f"Hyperparameter sweep: {args.sweep}")
    logger.info(f"Data path: {args.data}")
    logger.info(f"Artifacts directory: {args.artifacts_dir}")
    logger.info("=" * 80)

    try:
        # 1. Load data
        df = load_processed_data(args.data)

        # 2. Prepare train/test split
        X_train, X_test, y_train, y_test, preprocessor = prepare_train_test_split(df)

        # 3. Train model(s)
        trained_models = []

        if args.model == 'logistic' or args.model == 'all':
            logger.info("\n" + "=" * 80)
            logger.info("Training Logistic Regression")
            logger.info("=" * 80)
            model = train_logistic_regression(
                X_train, y_train, X_test, y_test,
                save_model=True,
                artifacts_dir=args.artifacts_dir
            )
            trained_models.append(('Logistic Regression', model))

        if args.model == 'random_forest' or args.model == 'all':
            logger.info("\n" + "=" * 80)
            logger.info("Training Random Forest")
            logger.info("=" * 80)

            if args.sweep:
                logger.info("Performing hyperparameter grid search...")
                model, best_params = grid_search_random_forest(X_train, y_train, X_test, y_test)
                logger.info(f"Best parameters: {best_params}")
            else:
                model = train_random_forest(
                    X_train, y_train, X_test, y_test,
                    save_model=True,
                    artifacts_dir=args.artifacts_dir
                )
            trained_models.append(('Random Forest', model))

        if args.model == 'xgboost' or args.model == 'all':
            logger.info("\n" + "=" * 80)
            logger.info("Training XGBoost")
            logger.info("=" * 80)
            model = train_xgboost(
                X_train, y_train, X_test, y_test,
                save_model=True,
                artifacts_dir=args.artifacts_dir
            )
            trained_models.append(('XGBoost', model))

        # 4. Save preprocessor
        preprocessor_path = Path(args.artifacts_dir)
        preprocessor.save_artifacts(str(preprocessor_path))
        logger.info(f"\nSaved preprocessor to {preprocessor_path}")

        # 5. Summary
        logger.info("\n" + "=" * 80)
        logger.info("TRAINING COMPLETED SUCCESSFULLY")
        logger.info("=" * 80)
        logger.info(f"Trained models: {[name for name, _ in trained_models]}")
        logger.info(f"Artifacts saved to: {args.artifacts_dir}")

        return True

    except Exception as e:
        logger.error(f"Training pipeline failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
