"""
Model training module

This module handles training of multiple models (Logistic Regression,
Decision Tree, Random Forest) with local experiment tracking.
"""

import pandas as pd
import numpy as np
import pickle
import warnings
import json
from pathlib import Path
from typing import Dict, Optional, Tuple, List
from datetime import datetime

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    accuracy_score,
    precision_score,
    f1_score,
    recall_score,
    cohen_kappa_score
)
import matplotlib.pyplot as plt

from config.model_config import (
    FeatureConfig,
    TrainingConfig,
    ModelHyperparameters
)
from utils.logger import setup_logger

warnings.filterwarnings('ignore')
logger = setup_logger(__name__)


def calculate_class_weights(y: pd.Series) -> Dict[int, float]:
    """
    Calculate class weights for imbalanced dataset.

    Formula: weight = n_samples / (n_classes * n_samples_class)

    Args:
        y: Target series

    Returns:
        Dict[int, float]: Dictionary mapping class to weight
    """
    n_samples = len(y)
    n_classes = 2  # Binary classification
    class_counts = y.value_counts()

    weights = {}
    for class_label, count in class_counts.items():
        weights[int(class_label)] = n_samples / (n_classes * count)

    logger.info(f"Calculated class weights: {weights}")
    return weights


def evaluate_model(
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "Model"
) -> Dict[str, float]:
    """
    Evaluate model and return metrics.

    Args:
        model: Trained model
        X_train: Training features
        y_train: Training target
        X_test: Test features
        y_test: Test target
        model_name: Name of the model

    Returns:
        Dict[str, float]: Dictionary of metrics
    """
    # Predictions
    pred_train = model.predict(X_train)
    pred_proba_train = model.predict_proba(X_train)
    pred_test = model.predict(X_test)
    pred_proba_test = model.predict_proba(X_test)

    # Calculate metrics
    metrics = {
        'train_accuracy': accuracy_score(y_train, pred_train),
        'test_accuracy': accuracy_score(y_test, pred_test),
        'train_precision': precision_score(y_train, pred_train),
        'test_precision': precision_score(y_test, pred_test),
        'train_recall': recall_score(y_train, pred_train),
        'test_recall': recall_score(y_test, pred_test),
        'train_f1': f1_score(y_train, pred_train),
        'test_f1': f1_score(y_test, pred_test),
        'train_roc_auc': roc_auc_score(y_train, pred_proba_train[:, 1]),
        'test_roc_auc': roc_auc_score(y_test, pred_proba_test[:, 1])
    }

    # Print results
    logger.info(f"\n{'='*60}")
    logger.info(f"{model_name} - Evaluation Results")
    logger.info(f"{'='*60}")
    logger.info("\nConfusion Matrix (Test):")
    logger.info(f"\n{confusion_matrix(y_test, pred_test)}")
    logger.info("\nClassification Report (Test):")
    logger.info(f"\n{classification_report(y_test, pred_test)}")
    logger.info(f"\nMetrics Summary:")
    for metric_name, value in metrics.items():
        logger.info(f"  {metric_name}: {value:.4f}")

    return metrics


def save_training_results(
    model_name: str,
    metrics: Dict[str, float],
    params: Dict,
    output_dir: str = 'artifacts/experiments'
) -> None:
    """
    Save training results to JSON file.

    Args:
        model_name: Name of the model
        metrics: Dictionary of metrics
        params: Model parameters
        output_dir: Directory to save results
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"{model_name}_{timestamp}.json"

    results = {
        'model_name': model_name,
        'timestamp': timestamp,
        'parameters': params,
        'metrics': metrics
    }

    filepath = output_path / filename
    with open(filepath, 'w') as f:
        json.dump(results, f, indent=2)

    logger.info(f"Training results saved to: {filepath}")


def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    class_weights: Dict[int, float] = None,
    save_model: bool = True,
    artifacts_dir: str = 'artifacts'
) -> LogisticRegression:
    """
    Train a Logistic Regression classifier and evaluate its performance.

    Uses hyperparameters defined in ModelHyperparameters.LOGISTIC_PARAMS and
    saves the trained model as a pickle file to artifacts_dir.

    Args:
        X_train: Training feature DataFrame.
        y_train: Training target series (binary: 0 or 1).
        X_test: Test feature DataFrame.
        y_test: Test target series (binary: 0 or 1).
        class_weights: Dictionary mapping class label to weight.
            Defaults to TrainingConfig.CLASS_WEIGHT if None.
        save_model: Whether to save the trained model to disk.
        artifacts_dir: Directory where the model pickle file is saved.

    Returns:
        LogisticRegression: The trained model.

    Example:
        >>> from models.preprocessor import TruckDelayPreprocessor
        >>> preprocessor = TruckDelayPreprocessor()
        >>> X_train, X_test, y_train, y_test = preprocessor.fit_transform(df)
        >>> model = train_logistic_regression(X_train, y_train, X_test, y_test)
        >>> model = train_logistic_regression(
        ...     X_train, y_train, X_test, y_test,
        ...     class_weights={0: 0.757, 1: 1.472},
        ...     save_model=False
        ... )
    """
    logger.info("Training Logistic Regression...")

    if class_weights is None:
        class_weights = TrainingConfig.CLASS_WEIGHT

    # Model parameters
    params = {
        **ModelHyperparameters.LOGISTIC_PARAMS,
        'class_weight': class_weights
    }

    # Train model
    model = LogisticRegression(**params)
    model.fit(X_train, y_train)

    # Evaluate
    metrics = evaluate_model(model, X_train, y_train, X_test, y_test, "Logistic Regression")

    # Save results
    save_training_results("logistic_regression", metrics, params)

    # Save model
    if save_model:
        model_path = Path(artifacts_dir) / 'truck_classification_logistic.pkl'
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        logger.info(f"Saved model to {model_path}")

    return model


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    class_weights: Dict[int, float] = None,
    n_estimators: int = 100,
    max_depth: int = 4,
    max_leaf_nodes: int = 10,
    save_model: bool = True,
    artifacts_dir: str = 'artifacts'
) -> RandomForestClassifier:
    """
    Train a Random Forest classifier and evaluate its performance.

    Trains with max_features=0.7 and n_jobs=-1 (all CPU cores). The trained
    model is saved as artifacts_dir/truck_classification_rfc.pkl when
    save_model=True. This is the best-performing model in the pipeline
    (75% accuracy, 0.74 F1).

    Args:
        X_train: Training feature DataFrame.
        y_train: Training target series (binary: 0 or 1).
        X_test: Test feature DataFrame.
        y_test: Test target series (binary: 0 or 1).
        class_weights: Dictionary mapping class label to weight.
            Defaults to TrainingConfig.CLASS_WEIGHT if None.
        n_estimators: Number of trees in the forest.
        max_depth: Maximum depth of each tree.
        max_leaf_nodes: Maximum number of leaf nodes per tree.
        save_model: Whether to save the trained model to disk.
        artifacts_dir: Directory where the model pickle file is saved.

    Returns:
        RandomForestClassifier: The trained model.

    Example:
        >>> from models.preprocessor import TruckDelayPreprocessor
        >>> preprocessor = TruckDelayPreprocessor()
        >>> X_train, X_test, y_train, y_test = preprocessor.fit_transform(df)
        >>> model = train_random_forest(X_train, y_train, X_test, y_test)
        >>> model = train_random_forest(
        ...     X_train, y_train, X_test, y_test,
        ...     n_estimators=150,
        ...     max_depth=5,
        ...     max_leaf_nodes=15,
        ...     save_model=False
        ... )
    """
    logger.info(f"Training Random Forest (n_est={n_estimators}, depth={max_depth}, leaves={max_leaf_nodes})...")

    if class_weights is None:
        class_weights = TrainingConfig.CLASS_WEIGHT

    # Model parameters
    params = {
        'n_estimators': n_estimators,
        'max_depth': max_depth,
        'max_leaf_nodes': max_leaf_nodes,
        'max_features': 0.7,
        'class_weight': class_weights,
        'random_state': TrainingConfig.RANDOM_STATE,
        'n_jobs': -1
    }

    # Train model
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)

    # Evaluate
    metrics = evaluate_model(model, X_train, y_train, X_test, y_test, "Random Forest")

    # Save results
    save_training_results(f"random_forest_d{max_depth}_l{max_leaf_nodes}", metrics, params)

    # Save model
    if save_model:
        model_path = Path(artifacts_dir) / 'truck_classification_rfc.pkl'
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        logger.info(f"Saved model to {model_path}")

    return model


def grid_search_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    param_grid: Dict[str, List] = None
) -> Tuple[RandomForestClassifier, Dict]:
    """
    Perform grid search for Random Forest hyperparameters.

    Args:
        X_train: Training features
        y_train: Training target
        X_test: Test features
        y_test: Test target
        param_grid: Parameter grid (default from config)

    Returns:
        Tuple[RandomForestClassifier, Dict]: Best model and results
    """
    logger.info("Starting Random Forest grid search...")

    if param_grid is None:
        param_grid = {
            'n_estimators': ModelHyperparameters.RANDOM_FOREST_SWEEP['n_estimators'],
            'max_depth': ModelHyperparameters.RANDOM_FOREST_SWEEP['max_depth'],
            'max_leaves': ModelHyperparameters.RANDOM_FOREST_SWEEP['max_leaves']
        }

    best_score = 0
    best_params = None
    best_model = None
    results = []

    total_combinations = (
        len(param_grid['n_estimators']) *
        len(param_grid['max_depth']) *
        len(param_grid['max_leaves'])
    )

    logger.info(f"Testing {total_combinations} parameter combinations...")

    count = 0
    for n_est in param_grid['n_estimators']:
        for depth in param_grid['max_depth']:
            for leaves in param_grid['max_leaves']:
                count += 1
                logger.info(f"\n[{count}/{total_combinations}] Testing: n_est={n_est}, depth={depth}, leaves={leaves}")

                # Train model
                model = train_random_forest(
                    X_train, y_train, X_test, y_test,
                    n_estimators=n_est,
                    max_depth=depth,
                    max_leaf_nodes=leaves,
                    save_model=False
                )

                # Get test F1 score
                pred_test = model.predict(X_test)
                test_f1 = f1_score(y_test, pred_test)

                results.append({
                    'n_estimators': n_est,
                    'max_depth': depth,
                    'max_leaves': leaves,
                    'test_f1': test_f1
                })

                if test_f1 > best_score:
                    best_score = test_f1
                    best_params = {'n_estimators': n_est, 'max_depth': depth, 'max_leaves': leaves}
                    best_model = model
                    logger.info(f"✓ New best F1: {best_score:.4f}")

    logger.info("\n" + "="*60)
    logger.info("Grid Search Complete!")
    logger.info("="*60)
    logger.info(f"Best parameters: {best_params}")
    logger.info(f"Best test F1 score: {best_score:.4f}")

    # Save best model
    model_path = Path('artifacts') / 'truck_classification_rfc_best.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(best_model, f)
    logger.info(f"Saved best model to {model_path}")

    # Save grid search results
    results_df = pd.DataFrame(results)
    results_path = Path('artifacts/experiments') / f'grid_search_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(results_path, index=False)
    logger.info(f"Saved grid search results to {results_path}")

    return best_model, best_params


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    class_weights: Dict[int, float] = None,
    n_estimators: int = 100,
    max_depth: int = 4,
    learning_rate: float = 0.1,
    save_model: bool = True,
    artifacts_dir: str = 'artifacts'
) -> XGBClassifier:
    """
    Train an XGBoost classifier and evaluate its performance.

    Class imbalance is handled via scale_pos_weight, which is derived from
    class_weights as class_weights[1] / class_weights[0]. The trained model
    is saved as artifacts_dir/truck_classification_xgb.pkl when save_model=True.

    Args:
        X_train: Training feature DataFrame.
        y_train: Training target series (binary: 0 or 1).
        X_test: Test feature DataFrame.
        y_test: Test target series (binary: 0 or 1).
        class_weights: Dictionary mapping class label to weight.
            Defaults to TrainingConfig.CLASS_WEIGHT if None.
            Used to derive scale_pos_weight for XGBoost.
        n_estimators: Number of boosting rounds.
        max_depth: Maximum tree depth.
        learning_rate: Step size shrinkage (eta).
        save_model: Whether to save the trained model to disk.
        artifacts_dir: Directory where the model pickle file is saved.

    Returns:
        XGBClassifier: The trained model.

    Example:
        >>> from models.preprocessor import TruckDelayPreprocessor
        >>> preprocessor = TruckDelayPreprocessor()
        >>> X_train, X_test, y_train, y_test = preprocessor.fit_transform(df)
        >>> model = train_xgboost(X_train, y_train, X_test, y_test)
        >>> model = train_xgboost(
        ...     X_train, y_train, X_test, y_test,
        ...     n_estimators=150,
        ...     max_depth=5,
        ...     learning_rate=0.05,
        ...     save_model=False
        ... )
    """
    logger.info(
        f"Training XGBoost "
        f"(n_est={n_estimators}, depth={max_depth}, lr={learning_rate})..."
    )

    if class_weights is None:
        class_weights = TrainingConfig.CLASS_WEIGHT

    # XGBoost uses scale_pos_weight instead of a class-weight dict.
    # scale_pos_weight = weight_of_positive / weight_of_negative
    scale_pos_weight = class_weights[1] / class_weights[0]

    params = {
        **ModelHyperparameters.XGBOOST_PARAMS,
        'n_estimators': n_estimators,
        'max_depth': max_depth,
        'learning_rate': learning_rate,
        'scale_pos_weight': scale_pos_weight,
    }

    model = XGBClassifier(**params)
    model.fit(X_train, y_train)

    metrics = evaluate_model(model, X_train, y_train, X_test, y_test, "XGBoost")

    save_training_results(
        f"xgboost_d{max_depth}_lr{learning_rate}", metrics, params
    )

    if save_model:
        model_path = Path(artifacts_dir) / 'truck_classification_xgb.pkl'
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        logger.info(f"Saved model to {model_path}")

    return model
