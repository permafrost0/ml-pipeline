"""
Data preprocessing module for truck delay prediction.

This module provides the TruckDelayPreprocessor class that handles
all preprocessing steps including missing value imputation, encoding,
and scaling. It ensures consistency between training and prediction.
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from typing import List, Tuple, Optional
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config.model_config import FeatureConfig, TrainingConfig
from utils.logger import setup_logger

logger = setup_logger(__name__)


class TruckDelayPreprocessor:
    """
    Preprocessing pipeline for truck delay prediction.

    This class handles:
    - Missing value imputation
    - Categorical encoding (OneHotEncoder)
    - Numerical scaling (StandardScaler)
    - Consistent preprocessing for training and prediction
    """

    def __init__(self):
        """Initialize the preprocessor."""
        self.encoder = None
        self.scaler = None
        self.load_capacity_mode = TrainingConfig.LOAD_CAPACITY_MODE
        self.categorical_fill_value = TrainingConfig.CATEGORICAL_FILL_VALUE
        self.num_cols = FeatureConfig.NUM_COLS
        self.cat_cols = FeatureConfig.CAT_COLS

    def handle_missing_values(
        self,
        X: pd.DataFrame,
        is_training: bool = True
    ) -> pd.DataFrame:
        """
        Handle missing values in the dataset.

        Args:
            X: Input DataFrame
            is_training: Whether this is training data (to compute mode)

        Returns:
            pd.DataFrame: DataFrame with missing values handled
        """
        X = X.copy()

        # Handle missing load_capacity_pounds
        if 'load_capacity_pounds' in X.columns:
            if is_training and X['load_capacity_pounds'].mode().shape[0] > 0:
                self.load_capacity_mode = X['load_capacity_pounds'].mode()[0]

            X['load_capacity_pounds'].fillna(self.load_capacity_mode, inplace=True)

        # Handle missing categorical values
        for col in self.cat_cols:
            if col in X.columns:
                X[col].fillna(self.categorical_fill_value, inplace=True)

        return X

    def encode_categorical(
        self,
        X: pd.DataFrame,
        is_training: bool = True
    ) -> pd.DataFrame:
        """
        Encode categorical features using OneHotEncoder.

        Args:
            X: Input DataFrame with categorical columns
            is_training: Whether to fit the encoder (True) or just transform (False)

        Returns:
            pd.DataFrame: DataFrame with encoded categorical features
        """
        X = X.copy()

        # Extract categorical columns
        cat_data = X[self.cat_cols]

        if is_training:
            # Fit and transform
            logger.info("Fitting OneHotEncoder on categorical features...")
            self.encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
            encoded_array = self.encoder.fit_transform(cat_data)
        else:
            # Transform only
            if self.encoder is None:
                raise ValueError("Encoder not fitted. Call fit_transform first or load artifacts.")
            encoded_array = self.encoder.transform(cat_data)

        # Create DataFrame with encoded features
        encoded_df = pd.DataFrame(
            encoded_array,
            columns=self.encoder.get_feature_names_out(self.cat_cols),
            index=X.index
        )

        # Concatenate with original DataFrame and drop original categorical columns
        X = pd.concat([X, encoded_df], axis=1)
        X.drop(columns=self.cat_cols, inplace=True)

        logger.info(f"Categorical encoding complete. Shape: {X.shape}")
        return X

    def scale_numerical(
        self,
        X: pd.DataFrame,
        is_training: bool = True
    ) -> pd.DataFrame:
        """
        Scale numerical features using StandardScaler.

        Args:
            X: Input DataFrame with numerical columns
            is_training: Whether to fit the scaler (True) or just transform (False)

        Returns:
            pd.DataFrame: DataFrame with scaled numerical features
        """
        X = X.copy()

        if is_training:
            # Fit and transform
            logger.info("Fitting StandardScaler on numerical features...")
            self.scaler = StandardScaler()
            X[self.num_cols] = self.scaler.fit_transform(X[self.num_cols])
        else:
            # Transform only
            if self.scaler is None:
                raise ValueError("Scaler not fitted. Call fit_transform first or load artifacts.")
            X[self.num_cols] = self.scaler.transform(X[self.num_cols])

        logger.info(f"Numerical scaling complete. Shape: {X.shape}")
        return X

    def fit_transform(
        self,
        X: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Fit preprocessor and transform training data.

        Args:
            X: Training DataFrame

        Returns:
            pd.DataFrame: Preprocessed training data
        """
        logger.info("Fitting and transforming training data...")
        logger.info(f"Input shape: {X.shape}")

        # Handle missing values
        X = self.handle_missing_values(X, is_training=True)

        # Scale numerical features first (before encoding adds more columns)
        X = self.scale_numerical(X, is_training=True)

        # Encode categorical features
        X = self.encode_categorical(X, is_training=True)

        logger.info(f"Preprocessing complete. Output shape: {X.shape}")
        return X

    def transform(
        self,
        X: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Transform test/new data using fitted preprocessor.

        Args:
            X: Test/new DataFrame

        Returns:
            pd.DataFrame: Preprocessed data
        """
        logger.info("Transforming test/new data...")
        logger.info(f"Input shape: {X.shape}")

        # Handle missing values
        X = self.handle_missing_values(X, is_training=False)

        # Scale numerical features
        X = self.scale_numerical(X, is_training=False)

        # Encode categorical features
        X = self.encode_categorical(X, is_training=False)

        logger.info(f"Preprocessing complete. Output shape: {X.shape}")
        return X

    def save_artifacts(
        self,
        output_dir: str = 'artifacts'
    ) -> None:
        """
        Save encoder and scaler to disk.

        Args:
            output_dir: Directory to save artifacts
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save encoder
        encoder_path = output_path / 'encoder.pkl'
        with open(encoder_path, 'wb') as f:
            pickle.dump(self.encoder, f)
        logger.info(f"Saved encoder to {encoder_path}")

        # Save scaler
        scaler_path = output_path / 'scalar.pkl'
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        logger.info(f"Saved scaler to {scaler_path}")

    def load_artifacts(
        self,
        artifacts_dir: str = 'artifacts'
    ) -> None:
        """
        Load encoder and scaler from disk.

        Args:
            artifacts_dir: Directory containing artifacts
        """
        artifacts_path = Path(artifacts_dir)

        # Load encoder
        encoder_path = artifacts_path / 'encoder.pkl'
        with open(encoder_path, 'rb') as f:
            self.encoder = pickle.load(f)
        logger.info(f"Loaded encoder from {encoder_path}")

        # Load scaler
        scaler_path = artifacts_path / 'scalar.pkl'
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)
        logger.info(f"Loaded scaler from {scaler_path}")


def train_test_split_temporal(
    df: pd.DataFrame,
    split_date: pd.Timestamp = None,
    date_column: str = 'departure_date'
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Perform time-based train-test split.

    Args:
        df: DataFrame with datetime column
        split_date: Date to split on (default from config)
        date_column: Name of datetime column

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: (train_df, test_df)
    """
    if split_date is None:
        split_date = TrainingConfig.SPLIT_DATE

    logger.info(f"Performing temporal train-test split at {split_date}")

    train_df = df[df[date_column] < split_date].copy()
    test_df = df[df[date_column] >= split_date].copy()

    logger.info(f"Train set: {len(train_df)} rows ({len(train_df)/len(df)*100:.1f}%)")
    logger.info(f"Test set: {len(test_df)} rows ({len(test_df)/len(df)*100:.1f}%)")

    return train_df, test_df


def prepare_features_target(
    df: pd.DataFrame,
    target_col: str = None,
    drop_cols: List[str] = None
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Separate features and target, drop unnecessary columns.

    Args:
        df: Input DataFrame
        target_col: Name of target column (default from config)
        drop_cols: Columns to drop (default from config)

    Returns:
        Tuple[pd.DataFrame, pd.Series]: (X, y)
    """
    if target_col is None:
        target_col = FeatureConfig.TARGET

    if drop_cols is None:
        drop_cols = FeatureConfig.DROP_COLS

    # Extract target
    y = df[target_col].copy()

    # Drop target and unnecessary columns
    cols_to_drop = [target_col] + [col for col in drop_cols if col in df.columns]
    X = df.drop(columns=cols_to_drop)

    logger.info(f"Features: {X.shape[1]} columns, Target: {y.name}")

    return X, y
