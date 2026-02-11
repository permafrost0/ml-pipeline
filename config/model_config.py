"""
Model configuration and feature definitions.

This module contains all model-related configurations including:
- Feature column definitions (numerical and categorical)
- Model hyperparameters
- Training configurations
- Class weight settings
"""

import os
import pandas as pd
from dotenv import load_dotenv

load_dotenv()


class FeatureConfig:
    """Feature column definitions for the truck delay prediction model."""

    # Numerical features (27 total)
    NUM_COLS = [
        # Route weather features
        'route_avg_temp', 'route_avg_wind', 'route_avg_precip',
        'route_avg_humidity', 'route_avg_visibility', 'route_avg_pressure',

        # Origin weather features
        'origin_avg_temp', 'origin_avg_wind', 'origin_avg_precip',
        'origin_avg_humidity', 'origin_avg_visibility', 'origin_avg_pressure',

        # Destination weather features
        'dest_avg_temp', 'dest_avg_wind', 'dest_avg_precip',
        'dest_avg_humidity', 'dest_avg_visibility', 'dest_avg_pressure',

        # Traffic features
        'avg_nov',  # Average number of vehicles
        'accident',  # Accident flag (0 or 1)

        # Truck features
        'truck_age', 'load_capacity_pounds', 'mileage_mpg',

        # Driver features
        'age', 'experience', 'ratings', 'average_speed_mph'
    ]

    # Categorical features (6 total)
    CAT_COLS = [
        'route_description',      # Route weather description (43 unique values)
        'origin_description',     # Origin city weather description (14 unique values)
        'dest_description',       # Destination city weather description (16 unique values)
        'fuel_type',             # Truck fuel type (diesel, gas, '')
        'gender',                # Driver gender (male, female, unknown)
        'driving_style'          # Driver style (proactive, conservative, unknown)
    ]

    # Target variable
    TARGET = 'delay'

    # Columns to drop before modeling
    DROP_COLS = [
        'unique_id', 'truck_id', 'route_id', 'departure_date',
        'estimated_arrival', 'origin_id', 'destination_id',
        'driver_id', 'name'
    ]


class TrainingConfig:
    """Training configuration and hyperparameters."""

    # Train/test split date (time-based split)
    SPLIT_DATE = pd.Timestamp('2019-02-06', tz='UTC')

    # Random state for reproducibility
    RANDOM_STATE = 42

    # Class weight settings (calculated from imbalanced classes)
    # Class 0 (no delay): 0.7572436571085422
    # Class 1 (delay): 1.4718412605777649
    CLASS_WEIGHT = {0: 0.757, 1: 1.472}

    # Missing value imputation
    LOAD_CAPACITY_MODE = 3000.0  # Mode for load_capacity_pounds
    CATEGORICAL_FILL_VALUE = 'unknown'  # Fill value for missing categorical data


class ModelHyperparameters:
    """Hyperparameters for different models."""

    # Logistic Regression
    LOGISTIC_PARAMS = {
        'solver': 'liblinear',
        'random_state': TrainingConfig.RANDOM_STATE,
        'class_weight': TrainingConfig.CLASS_WEIGHT
    }

    # Decision Tree
    DECISION_TREE_PARAMS = {
        'random_state': TrainingConfig.RANDOM_STATE,
        'class_weight': TrainingConfig.CLASS_WEIGHT,
    }

    # Decision Tree sweep configuration
    DECISION_TREE_SWEEP = {
        'max_depth': [4, 5, 6, 7, 8, 9, 11],
        'max_leaves': [5, 10, 15, 20]
    }

    # Random Forest
    RANDOM_FOREST_PARAMS = {
        'random_state': TrainingConfig.RANDOM_STATE,
        'class_weight': TrainingConfig.CLASS_WEIGHT,
        'max_features': 0.7
    }

    # Random Forest sweep configuration
    RANDOM_FOREST_SWEEP = {
        'n_estimators': [100, 150, 200],
        'max_depth': [4, 5, 6, 7],
        'max_leaves': [5, 10, 15]
    }

    # XGBoost
    XGBOOST_PARAMS = {
        'n_estimators': 100,
        'max_depth': 4,
        'learning_rate': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.7,
        'random_state': TrainingConfig.RANDOM_STATE,
        'eval_metric': 'logloss',
        'use_label_encoder': False,
    }

    # XGBoost sweep configuration
    XGBOOST_SWEEP = {
        'n_estimators': [100, 150, 200],
        'max_depth': [3, 4, 5],
        'learning_rate': [0.05, 0.1, 0.2],
    }

    # Best model configuration (from experiments)
    BEST_MODEL_PARAMS = {
        'n_estimators': 100,
        'max_depth': 4,
        'max_features': 0.7,
        'max_leaf_nodes': 10,
        'class_weight': TrainingConfig.CLASS_WEIGHT,
        'random_state': TrainingConfig.RANDOM_STATE
    }
